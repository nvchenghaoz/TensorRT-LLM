# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Praxis-1 functional target: the BF16 DiT, the Wan2.2 VAE and the Qwen3.5 text encoder on one GPU.

One request is one policy call, served offline and as a step of an action session on ``/v1/actions/*``
through the pipeline's ``action_policy_spec``. Opening a session (``open_action_session``) starts its
episode with the session's seed, and closing it frees the episode. The observation rides in
``extra_params``: ``images`` maps each camera view to a ``[T, H, W, 3]`` frame stack (oldest first),
``state`` stacks the robot state rows, and ``session_id`` names the open session the call continues
(without it the call is a first call of an episode of its own). The result is ``action [1, rows, D]``
in float32: per arm the target position, the row-major rotation matrix and the grip, one row per
command. ``extras["commands"]`` holds the same commands as the rig's dicts, and ``return_video`` adds
the predicted video.
"""

import contextlib
import os
import time
from collections.abc import Iterator, Mapping
from typing import Any, Dict, Optional

import numpy as np
import torch

from tensorrt_llm._torch.autotuner import autotune
from tensorrt_llm.logger import logger

from .....action_policy import IMAGES_PARAM, ActionPolicySpec, action_observation_param_specs
from .....output import CudaPhaseTimer, PipelineOutput
from .....pipeline import BasePipeline, ExtraParamSchema
from .....pipeline_registry import PipelineComponent, register_pipeline
from .. import serving
from ..checkpoint import (
    DOWNLOAD_PATTERNS,
    PRAXIS_CONFIG_TYPE,
    PRAXIS_HF_IDS,
    LazyWeights,
    model_keys,
    read_praxis_config,
    to_model_state,
)
from ..components.text_encoder import PraxisTextEncoder
from ..components.transformer import PraxisTransformer
from ..components.vae import PraxisVae
from ..config import PraxisArchConfig
from ..pipeline_registry import route
from ..policy import rig_droid, rig_yam
from ..policy.episode import PraxisEpisode, PraxisPolicy
from ..policy.request import (
    PASSTHROUGH_KEYS,
    ObservationError,
    commands_to_actions,
    missing_request_inputs,
    observation_from_request,
)
from ..policy.sampler import SamplerSettings
from ..policy.sessions import MAX_SESSIONS, SessionExistsError, SessionTable, SessionTableFullError
from ..policy.settings import RIGS, PolicyLayout, praxis_settings, sampler_settings
from ..runtime import ops
from ..runtime import settings as praxis_switches

DEFAULT_TEXT_ENCODER_PATH = "Qwen/Qwen3.5-2B"
# The Diffusers copy of the Wan2.2 VAE; only its ``vae`` folder is downloaded.
DEFAULT_VAE_PATH = "Wan-AI/Wan2.2-TI2V-5B-Diffusers/vae"


class PraxisRequestError(ObservationError):
    """A request the policy cannot run, such as one with two prompts or no camera view."""


class _TimerMarks:
    """The denoising-loop boundaries of an episode call, recorded on a request's ``CudaPhaseTimer``."""

    def __init__(self, timer: CudaPhaseTimer) -> None:
        self._timer = timer

    def denoise_start(self) -> None:
        self._timer.mark_denoise_start()

    def post_start(self) -> None:
        self._timer.mark_post_start()


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Create floating-point tensors in ``dtype``; under the loader's MetaInitMode the DiT cannot be cast."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _local_path(path: str) -> str:
    """A local directory, or a Hugging Face repo (``owner/repo[/subfolder]``) downloaded to one."""
    if os.path.exists(path):
        return path
    from tensorrt_llm.llmapi.utils import download_hf_model

    return str(download_hf_model(path))


@register_pipeline(
    "Praxis1Pipeline",
    hf_ids=list(PRAXIS_HF_IDS),
    defaults={
        "text_encoder_path": DEFAULT_TEXT_ENCODER_PATH,
        "vae_path": DEFAULT_VAE_PATH,
        "max_sessions": MAX_SESSIONS,
    },
    download_patterns=list(DOWNLOAD_PATTERNS),
    doc="Runway Praxis-1 video-action robot policy (DROID single-arm and YAM bimanual).",
    config_types=[PRAXIS_CONFIG_TYPE],
    router=route,
)
class Praxis1Pipeline(BasePipeline):
    """BF16 Praxis-1 on one GPU; every compute step serves the implementation its GPU selects
    (:mod:`..serving`)."""

    def _init_transformer(self) -> None:
        checkpoint_dir = self.config._name_or_path
        self.praxis_config = read_praxis_config(checkpoint_dir)
        self.settings = praxis_settings(self.praxis_config)
        self.layout = PolicyLayout.from_config(self.praxis_config)
        self.arch = PraxisArchConfig.from_model_config(self.praxis_config["model_config"])
        # The served ops and the GPU's tuning profile, before the model is built.
        summary = serving.configure(
            self.device,
            moe_dims=(
                self.arch.num_routed_experts,
                self.arch.dim,
                self.arch.expert_hidden,
                self.arch.top_k,
            ),
            attention_backend=self.arch.attention_backend,
        )
        logger.info(f"Praxis-1: {summary}")
        with _default_dtype(torch.bfloat16):
            self.transformer = PraxisTransformer(self.arch)
        self.policy: Optional[PraxisPolicy] = None
        self.sessions = SessionTable(
            max_sessions=int(self.pipeline_config.extra_attrs.get("max_sessions", MAX_SESSIONS))
        )

    @property
    def embodiment(self) -> str:
        return self.settings.embodiment

    # ------------------------------------------------------------------ loading

    def load_transformer_weights(self, checkpoint_dir: str) -> Mapping[str, torch.Tensor]:
        return LazyWeights(checkpoint_dir)

    def load_weights(self, weights: Mapping[str, torch.Tensor]) -> None:
        """Copy the checkpoint into the DiT one tensor at a time; every key must match.

        The routed expert banks go to the served layout as they load (``to_model_state``): one layer's
        banks are in flight at a time.
        """
        targets = self.transformer.state_dict()
        names = model_keys(weights)
        missing = sorted(set(targets) - set(names))
        unexpected = sorted(set(names) - set(targets))
        if missing or unexpected:
            raise ValueError(
                f"Praxis-1 checkpoint does not match the model: missing {missing[:8]} "
                f"({len(missing)}), unexpected {unexpected[:8]} ({len(unexpected)})"
            )
        for key, source in to_model_state(weights, targets[next(iter(targets))].device):
            target = targets[key]
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError(
                    f"Praxis-1 weight {key}: checkpoint {tuple(source.shape)} {source.dtype}, "
                    f"model {tuple(target.shape)} {target.dtype}"
                )
            target.copy_(source)

    def post_load_weights(self) -> None:
        """Derive the DiT's served tensors (the routed banks' layout for the selected MoE, the packed
        modulators) and, with PRAXIS_MOE_ENCODED_BANKS, the encoder's lossless 12-bit fc1 copies, each
        proven bitwise equal to its bank (fail closed)."""
        super().post_load_weights()
        if praxis_switches.PRAXIS_MOE_ENCODED_BANKS and self.device.type == "cuda":
            from ..kernels import moe_enc

            moe_enc.encode_model(self.transformer)
        logger.info(f"Praxis-1: routed experts run on {ops.selected('praxis.moe_experts')}")

    def load_standard_components(
        self,
        checkpoint_dir: str,
        device: torch.device,
        skip_components: Optional[list] = None,
        **kwargs,
    ) -> None:
        skip = {str(getattr(c, "value", c)) for c in (skip_components or [])}
        attrs = self.pipeline_config.extra_attrs
        if PipelineComponent.TEXT_ENCODER.value not in skip:
            path = _local_path(attrs.get("text_encoder_path", DEFAULT_TEXT_ENCODER_PATH))
            logger.info(f"Praxis-1: loading the text encoder from {path}")
            self.text_encoder = PraxisTextEncoder.from_pretrained(path, device=device)
        if PipelineComponent.VAE.value not in skip:
            path = _local_path(attrs.get("vae_path", DEFAULT_VAE_PATH))
            logger.info(f"Praxis-1: loading the VAE from {path}")
            self.vae = PraxisVae.from_pretrained(path, device=device)
        if self.text_encoder is not None and self.vae is not None:
            vae, text_encoder = self.vae, self.text_encoder
            self.policy = PraxisPolicy(
                layout=self.layout,
                encode_video=lambda frames: ops.call("praxis.vae_encode", vae, frames),
                encode_text=lambda prompt: ops.call("praxis.text_encode", text_encoder, prompt),
                velocity=serving.make_velocity(self.transformer),
                device=device,
                decode_video=lambda latent, keep_last=None: ops.call(
                    "praxis.vae_decode", vae, latent, keep_last=keep_last
                ),
            )

    def torch_compile(self) -> None:
        """Keep the DiT eager; its window attention compiles FlexAttention on its own."""
        logger.info("Praxis-1: torch.compile is not supported yet; the DiT runs eagerly")

    def warmup(self) -> None:
        """Run a synthetic first call and a later call before serving.

        Both window layouts compile their attention kernels, and with ``enable_autotune`` the MoE
        kernels pick their tactics for the two layouts, as the base warmup does for other pipelines.
        """
        if self.policy is None:
            logger.info("Praxis-1: warmup skipped; the text encoder or the VAE was not loaded")
            return
        rig = rig_yam if self.embodiment == "bimanual" else rig_droid
        sampler = sampler_settings(self.settings)
        tune = self.pipeline_config.torch_compile.enable_autotune
        tuning = (
            autotune(
                cache_path=os.environ.get("TLLM_AUTOTUNER_CACHE_PATH"),
                skip_dynamic_tuning_buckets=True,
            )
            if tune
            else contextlib.nullcontext()
        )
        start = time.perf_counter()
        with tuning:
            serving.warmup(
                transformer=self.transformer,
                vae=self.vae,
                episode_factory=lambda: self._new_episode(self.settings.seed),
                rig=rig,
                sampler=sampler,
                device=self.device,
                log=logger.info,
            )
        logger.info(
            "Praxis-1: warmed up the first-call and later-call windows"
            f"{' and tuned the MoE kernels' if tune else ''} in {time.perf_counter() - start:.1f}s"
        )

    # ------------------------------------------------------------------ request schema

    @property
    def default_generation_params(self) -> dict:
        return {
            "num_inference_steps": self.settings.num_steps,
            "guidance_scale": self.settings.cfg_video_scale,
        }

    @property
    def action_policy_spec(self) -> ActionPolicySpec:
        """Cameras, state rows and command rows of this checkpoint's rig."""
        rig = RIGS[self.embodiment]
        return ActionPolicySpec(
            policy_family=PRAXIS_CONFIG_TYPE,
            camera_keys=list(rig.image_keys),
            state_dim=rig.state_dim,
            state_layout=rig.state_layout,
            action_horizon=self.settings.chunk_size,
            action_dim=rig.command_dim,
            action_layout=rig.command_layout,
            sessions=True,
            predicted_video=True,
            max_sessions=self.sessions.max_sessions,
        )

    def open_action_session(self, session_id: str, params: Any) -> ActionPolicySpec:
        """Start the session's episode with the session's seed; every session gets the checkpoint's rig.

        The settings are checked as a step's are, before the episode exists: a recipe the sampler
        refuses or a negative prompt is the client's error, and takes no place in the table.
        """
        self._require_policy()
        self._check_negative_prompt(params)
        self._sampler(params, dict(params.extra_params or {}))
        seed = params.seed if params.seed is not None else self.settings.seed
        self.sessions.open(session_id=session_id, episode=self._new_episode(int(seed)))
        return self.action_policy_spec

    def close_action_session(self, session_id: str) -> None:
        """Free the session's episode; an id that is not open is ignored."""
        self.sessions.close(session_id=session_id)

    @property
    def extra_param_specs(self) -> Dict[str, ExtraParamSchema]:
        specs = action_observation_param_specs(self.action_policy_spec)
        images = specs[IMAGES_PARAM]
        specs[IMAGES_PARAM] = images.model_copy(
            update={
                "description": f"{images.description} A call carries the frames since the "
                "previous call: one on the first call of a session, then the executed rows of "
                "the previous chunk and the current frame. A shorter stack restarts the context."
            }
        )
        specs.update(self._praxis_param_specs())
        return specs

    def _praxis_param_specs(self) -> Dict[str, ExtraParamSchema]:
        specs = {
            "reset_context": ExtraParamSchema(
                type="bool", description="Start the session's context over before this call."
            ),
            "guidance_scale_action": ExtraParamSchema(
                type="float",
                default=self.settings.cfg_scale,
                description="Text guidance of the actions; 1.0 turns it off.",
            ),
        }
        if self.embodiment != "bimanual":
            # Inputs of the DROID rig only: the YAM rig reads poses in its own world frame.
            specs["descriptor"] = ExtraParamSchema(
                type="str", description="Rig descriptor naming the pose frame of the commands."
            )
            specs["robot_state.q"] = ExtraParamSchema(
                type="array", description="Joint positions, checked against the pose."
            )
        return specs

    def classify_request_failure(self, exc: BaseException) -> Optional[str]:
        """Observations the policy refuses and unknown or reused session ids are the client's errors.

        A full session table is a capacity error.
        """
        if isinstance(exc, (ObservationError, SessionExistsError)):
            return "client"
        if isinstance(exc, SessionTableFullError):
            return "capacity"
        return None

    # ------------------------------------------------------------------ inference

    def _new_episode(self, seed: int) -> PraxisEpisode:
        return self.policy.episode(
            seed=seed,
            max_context_chunks=self.settings.max_context_chunks,
            exec_horizon=self.settings.chunk_size,
        )

    def _check_negative_prompt(self, params: Any) -> None:
        """Refuse a negative prompt: the unguided pass always uses the checkpoint's blank caption."""
        negative = (params.negative_prompt or "").strip()
        if negative and negative != self.layout.blank_caption.strip():
            raise PraxisRequestError(
                "Praxis-1 takes no negative_prompt: its unguided pass uses the checkpoint's blank "
                "caption"
            )

    def _sampler(self, params: Any, extra: Mapping[str, Any]) -> SamplerSettings:
        """The sampler recipe of a call; a recipe it refuses is the client's error."""
        try:
            return sampler_settings(
                self.settings,
                num_steps=params.num_inference_steps,
                guidance_scale=params.guidance_scale,
                guidance_scale_action=extra.get("guidance_scale_action"),
            )
        except (TypeError, ValueError) as error:
            raise PraxisRequestError(
                f"Praxis-1 cannot sample with these settings: {error}"
            ) from error

    def _require_policy(self) -> None:
        if self.policy is None:
            raise RuntimeError("Praxis-1 needs its text encoder and VAE; they were not loaded")

    def _episode(self, session_id: Optional[str], params: Any) -> PraxisEpisode:
        """The open session's episode, or a new episode for a call without a session.

        A session's episode draws its noise from the seed it opened with: a call that sets another
        seed explicitly is refused (a seed the SDK drew for the call is not set explicitly).
        """
        seed = params.seed if params.seed is not None else self.settings.seed
        if session_id is None:
            return self._new_episode(int(seed))
        episode = self.sessions.get(session_id=str(session_id))
        if episode is None:
            raise PraxisRequestError(
                f"Praxis-1 has no open session {session_id!r}: open it first "
                "(VisualGen.open_action_session, or POST /v1/actions/sessions)"
            )
        if "seed" in params.model_fields_set and params.seed != episode.seed:
            raise PraxisRequestError(
                f"session {session_id!r} draws from the seed it opened with ({episode.seed}); "
                "leave the seed out of its calls or repeat it, and open a new session for another"
            )
        return episode

    def infer(self, req: Any) -> PipelineOutput:
        self._require_policy()
        params = req.params
        extra = dict(params.extra_params or {})
        prompts = list(req.prompt or [""])
        if len(prompts) != 1:
            raise PraxisRequestError(f"Praxis-1 takes one prompt per call, got {len(prompts)}")

        request_observation: dict[str, Any] = {
            "images": extra.get("images") or {},
            "prompt": prompts[0],
        }
        if extra.get("state") is not None:
            request_observation["state"] = extra["state"]
        for key in PASSTHROUGH_KEYS:
            if extra.get(key) is not None:
                request_observation[key] = extra[key]
        missing = missing_request_inputs(
            observation=request_observation, embodiment=self.embodiment
        )
        if missing:
            raise PraxisRequestError(f"Praxis-1 request is missing: {', '.join(missing)}")
        observation = observation_from_request(
            observation=request_observation, embodiment=self.embodiment
        )

        self._check_negative_prompt(params)
        sampler = self._sampler(params, extra)
        episode = self._episode(extra.get("session_id"), params)

        timer = CudaPhaseTimer()
        timer.mark_pre_start()
        # The profiler's windows follow the sampler's Euler updates.
        profiled = self._profile_denoise_steps(range(sampler.num_steps))
        try:
            # The episode moves on only if the whole call succeeds, the optional video and the
            # timings included: a call that fails leaves it where it was, and the client can
            # send it again.
            with episode.call():
                return_video = bool(extra.get("return_video"))
                result = episode.run(
                    observation,
                    sampler,
                    steps=(step for step, _ in profiled),
                    marks=_TimerMarks(timer),
                    need_video=return_video,
                )
                video = None
                if return_video:
                    frames = episode.decode_video(result)
                    video = frames.permute(0, 2, 3, 1)[None].cpu()
                actions = commands_to_actions(commands=result.commands, embodiment=self.embodiment)
                output = PipelineOutput(
                    action=torch.from_numpy(np.ascontiguousarray(actions, dtype=np.float32))[None],
                    video=video,
                    frame_rate=self.layout.fps if video is not None else None,
                    extras={"commands": result.commands},
                )
                timer.mark_end()
                output = timer.fill(output)
        finally:
            profiled.close()
        return output
