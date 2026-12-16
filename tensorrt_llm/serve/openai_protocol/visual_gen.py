# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from
# https://github.com/vllm-project/vllm/blob/4db5176d9758b720b05460c50ace3c01026eb158/vllm/entrypoints/openai/protocol.py

import time
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import UploadFile
from pydantic import AliasChoices, Field, field_validator, model_validator

from tensorrt_llm.serve.openai_protocol.common import OpenAIBaseModel
from tensorrt_llm.visual_gen.params import MediaRole


class ImageGenerationRequest(OpenAIBaseModel):
    """OpenAI-compatible image generation request.

    Universal per-request fields map 1:1 to :class:`VisualGenParams`.
    Model-specific knobs (``stg_scale``, ``guidance_rescale``, …)
    travel through ``extra_params``; the executor validates each
    key against the loaded pipeline's
    ``extra_param_specs``. Unknown top-level fields are rejected
    with HTTP 422 via the inherited ``extra="forbid"`` policy.
    """

    # Prompt + transport (OpenAI-standard, always honored)
    prompt: str
    response_format: Literal["url", "b64_json", "path"] = "url"
    format: Literal["png", "webp", "jpeg", "safetensors", "pt"] = Field(
        default="png",
        description=(
            "Generation content encoding format. Image encoders write "
            "``png``/``webp``/``jpeg``; tensor encoders write "
            "``safetensors``/``pt`` for programmatic post-processing."),
    )
    seed: Optional[int] = Field(default=None,
                                ge=0,
                                description="Random seed for reproducibility.")

    # Resolution. ``size`` is OpenAI-shaped; ``width`` + ``height`` are an
    # equivalent structured alternative. Exactly one of width/height is
    # rejected by the paired validator below. Numeric fields use
    # ``gt=0`` as a safety net so zero / negative inputs are rejected
    # with HTTP 422 before reaching the pipeline.
    size: Optional[str] = Field(default=None, pattern=r"^(\d+x\d+|auto)$")
    width: Optional[int] = Field(default=None, gt=0)
    height: Optional[int] = Field(default=None, gt=0)

    # TRT-LLM-supported per-request params (1:1 with VisualGenParams fields)
    num_inference_steps: Optional[int] = Field(default=None, gt=0)
    guidance_scale: Optional[float] = Field(default=None, gt=0)
    max_sequence_length: Optional[int] = Field(default=None, gt=0)
    negative_prompt: Optional[str] = None
    n: Optional[int] = Field(
        default=None,
        gt=0,
        le=10,
        description=("Number of images to generate. Capped at 10 to match the "
                     "OpenAI images API and to bound GPU memory / disk usage."),
    )

    # Model-specific overflow
    extra_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Model-specific parameters forwarded to the underlying pipeline. "
            "See per-model docs for accepted keys."),
    )

    # Accepted-but-ignored OpenAI-shaped fields. The conversion no-ops; the
    # server logs WARNING when a client sets ``quality`` or ``style``, and
    # WARNING-on-mismatch for ``model``. Kept in the schema so OpenAI-SDK
    # clients don't trip ``extra="forbid"``.
    model: Optional[str] = None
    quality: Optional[Literal["standard", "hd"]] = None
    style: Optional[Literal["vivid", "natural"]] = None
    user: Optional[str] = None

    @model_validator(mode="after")
    def _check_paired_dimensions(self):
        """Reject sending exactly one of ``width`` / ``height``.

        Either both are sent (structured resolution wins over ``size``)
        or neither is sent (``size`` or pipeline default applies).
        """
        if (self.width is None) != (self.height is None):
            raise ValueError(
                "width and height must be sent together; got width="
                f"{self.width!r}, height={self.height!r}")
        return self


class ImageEditRequest(OpenAIBaseModel):
    """OpenAI-compatible image editing request.

    The server accepts the OpenAI multipart shape and a JSON/base64
    shape for tests and non-SDK clients. Model-specific knobs travel
    through ``extra_params`` and are validated by the loaded visual
    generation pipeline.
    """

    prompt: str
    image: Union[str, UploadFile, List[Union[str, UploadFile]]] = Field(
        description="Input image or images to edit.")
    mask: Optional[Union[str, UploadFile]] = Field(
        default=None,
        description=
        "Optional edit mask. Currently accepted for compatibility but unsupported.",
    )
    response_format: Literal["url", "b64_json", "path"] = "url"
    output_format: Literal["png", "webp", "jpeg"] = Field(
        default="png",
        validation_alias=AliasChoices("output_format", "format"),
        description="Edited image content encoding format.",
    )
    seed: Optional[int] = Field(default=None,
                                ge=0,
                                description="Random seed for reproducibility.")

    size: Optional[str] = Field(default=None, pattern=r"^(\d+x\d+|auto)$")
    width: Optional[int] = Field(default=None, gt=0)
    height: Optional[int] = Field(default=None, gt=0)

    num_inference_steps: Optional[int] = Field(default=None, gt=0)
    guidance_scale: Optional[float] = Field(default=None, gt=0)
    max_sequence_length: Optional[int] = Field(default=None, gt=0)
    negative_prompt: Optional[str] = None
    n: Optional[int] = Field(
        default=None,
        gt=0,
        le=10,
        description=("Number of edited images to generate. Capped at 10 to "
                     "match the OpenAI images API."),
    )

    extra_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Model-specific parameters forwarded to the underlying pipeline. "
            "See per-model docs for accepted keys."),
    )

    model: Optional[str] = None
    quality: Optional[Literal["standard", "hd"]] = None
    user: Optional[str] = None

    @model_validator(mode="after")
    def _check_paired_dimensions(self):
        if isinstance(self.image, list) and not self.image:
            raise ValueError("image must contain at least one input image")
        if (self.width is None) != (self.height is None):
            raise ValueError(
                "width and height must be sent together; got width="
                f"{self.width!r}, height={self.height!r}")
        return self


class ImageObject(OpenAIBaseModel):
    """Generated image object in the response."""
    b64_json: Optional[str] = None
    url: Optional[str] = None
    path: Optional[str] = None
    revised_prompt: Optional[str] = None


class ImageGenerationResponse(OpenAIBaseModel):
    """Response from image generation endpoint.

    ``output_format`` reports the encoding actually applied to the
    returned bytes / files so clients can decode or label the payload
    correctly. Image encoders are ``"png"``/``"webp"``/``"jpeg"``;
    tensor formats are ``"safetensors"``/``"pt"``.
    """

    created: int = Field(default_factory=lambda: int(time.time()))
    data: List[ImageObject]
    output_format: Literal["png", "webp", "jpeg", "safetensors", "pt"] = "png"
    quality: Literal["low", "medium", "high"] = "medium"
    size: Optional[str] = None


class MediaReferenceItem(OpenAIBaseModel):
    """One media reference (image / video / audio) for conditioning (mirrors ``MediaRef``).

    ``format`` declares how to read ``content``; it is required, so no wire form
    is ever guessed. The request field it sits in (``image_reference`` /
    ``video_reference`` / ``audio_reference``) fixes the modality. ``role`` is
    required only when it is ambiguous — a model with more than one required role
    for that modality; a single role, or a single required role (e.g. i2v
    first_frame), is inferred.
    """

    content: str = Field(
        description="The reference payload, in the form declared by ``format``."
    )
    format: Literal["path", "url", "base64"] = Field(description=(
        "Wire form of ``content``: ``path`` (a server-side file under the "
        "directory named by ``TRTLLM_MEDIA_ALLOWED_INPUT_DIR``; a ``file://`` "
        "URI is also accepted; at most 200 MiB per file and 512 MiB across "
        "the ``path`` references of one request), ``url`` (``http(s)``, fetched "
        "through the SSRF-guarded loader), or ``base64`` (a ``data:`` URI is "
        "also accepted). Raw bytes reach the server as a multipart upload, "
        "which carries no ``format`` of its own. Distinct from the top-level "
        "``format``, which selects the *output* encoding."))
    role: Optional[MediaRole] = Field(
        default=None,
        description="Which conditioning slot this reference fills. Required only "
        "when the target model accepts this modality in more than one slot; omit "
        "it when the model leaves no ambiguity.",
    )


class VideoGenerationRequest(OpenAIBaseModel):
    """Video generation request (extended API).

    Universal per-request fields map 1:1 to :class:`VisualGenParams`.
    Model-specific knobs travel through ``extra_params``. Unknown
    top-level fields are rejected with HTTP 422 via the inherited
    ``extra="forbid"`` policy.
    """

    # Prompt + transport
    prompt: str
    response_format: Literal["file", "path"] = "file"
    format: Literal["mp4", "avi", "auto", "safetensors", "pt"] = Field(
        default="auto",
        description=(
            "Generation content encoding format. Video encoders write "
            "``mp4``/``avi``/``auto``; tensor encoders write "
            "``safetensors``/``pt`` and carry video, audio, and scalar "
            "metadata (frame rate, audio sample rate) in one payload."),
    )
    seed: Optional[int] = Field(default=None,
                                ge=0,
                                description="Random seed for reproducibility.")
    image_reference: Optional[Union[UploadFile, MediaReferenceItem, List[Union[
        UploadFile, MediaReferenceItem]]]] = Field(
            default=None,
            description=
            ("Image reference(s) conditioning generation (e.g. image-to-video "
             "first frame). Send a ``{content, format, role}`` object or a list "
             "of them, where ``format`` is ``path`` / ``url`` / ``base64``; or "
             "upload image files via repeated multipart fields, whose format "
             "is implied. "
             "PNG or JPEG only — HEIF/AVIF are not supported."),
        )
    video_reference: Optional[Union[UploadFile, MediaReferenceItem, List[Union[
        UploadFile, MediaReferenceItem]]]] = Field(
            default=None,
            description=
            ("Video reference(s) conditioning generation (video-to-video). Send "
             "a ``{content, format}`` object or a list of them, where ``format`` "
             "is ``path`` / ``url`` / ``base64``; or upload video files "
             "via repeated multipart fields, whose format is implied. MP4 or AVI, "
             "with H.264 the "
             "tested codec and others best-effort."),
        )
    audio_reference: Optional[Union[UploadFile, MediaReferenceItem, List[Union[
        UploadFile, MediaReferenceItem]]]] = Field(
            default=None,
            description=
            ("Audio reference(s) conditioning generation. Send a "
             "``{content, format}`` object or a list of them, where ``format`` "
             "is ``path`` / ``url`` / ``base64``; or upload audio "
             "files via repeated multipart fields, whose format is implied. "
             "Accepted only by "
             "models that declare an audio reference slot."),
        )
    input_reference: Optional[Union[str, UploadFile]] = Field(
        default=None,
        description=
        ("Deprecated. A single image or video reference, routed by content "
         "signature to image-to-video or video-to-video. A JSON request carries "
         "base64 bytes; a multipart request uploads the file. Kept for backward "
         "compatibility; prefer the typed ``image_reference`` / "
         "``video_reference`` fields, which take precedence — this field is "
         "ignored whenever a typed ``image_reference`` or ``video_reference`` "
         "is provided."),
    )

    # Resolution
    size: Optional[str] = Field(default=None, pattern=r"^(\d+x\d+|auto)$")
    width: Optional[int] = Field(default=None, gt=0)
    height: Optional[int] = Field(default=None, gt=0)

    # Frame budget. ``num_frames`` is preferred; if absent the engine
    # derives it from ``seconds * frame_rate``. ``frame_rate`` is the
    # canonical name (matches the Python field); ``fps`` is an alias for
    # OpenAI-shape clients via ``populate_by_name=True``.
    # All three constrain to strictly positive values so a zero
    # ``frame_rate`` (division-by-zero in the AVI fallback) or a
    # negative ``num_frames`` are rejected with HTTP 422 before
    # reaching the encoder.
    # Upper bounds keep request-boundary protection against requests
    # that can exhaust GPU memory or pin the server on unbounded work.
    # The numbers are generous (a minute of video at 120 fps) so common
    # workloads pass; clients that need larger budgets can lift the cap
    # at deployment time.
    num_frames: Optional[int] = Field(default=None, gt=0, le=7200)
    seconds: Optional[float] = Field(default=None, gt=0, le=60.0)
    frame_rate: Optional[float] = Field(default=None,
                                        alias="fps",
                                        gt=0,
                                        le=120.0)

    # TRT-LLM-supported per-request params (1:1 with VisualGenParams)
    num_inference_steps: Optional[int] = Field(default=None, gt=0)
    guidance_scale: Optional[float] = Field(default=None, gt=0)
    max_sequence_length: Optional[int] = Field(default=None, gt=0)
    negative_prompt: Optional[str] = None

    # Model-specific overflow
    extra_params: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Model-specific parameters forwarded to the underlying pipeline. "
            "See per-model docs for accepted keys."),
    )

    # Accepted-but-ignored OpenAI-shaped field
    model: Optional[str] = None

    @model_validator(mode="after")
    def _check_paired_dimensions(self):
        """Reject sending exactly one of ``width`` / ``height``."""
        if (self.width is None) != (self.height is None):
            raise ValueError(
                "width and height must be sent together; got width="
                f"{self.width!r}, height={self.height!r}")
        return self

    @field_validator("response_format", mode="before")
    @classmethod
    def _reject_removed_response_format(cls, value):
        """Give migrating callers an actionable error for removed values.

        ``url``/``b64_json`` were valid before the transport rewrite; run
        before the ``Literal`` check so the error names the replacement
        instead of the generic "Input should be 'file' or 'path'".
        """
        removed = {
            "url":
            ("'url' was removed for video; use 'file' (raw bytes -- the "
             "old 'url' behavior, renamed) or 'path' (server-side path)."),
            "b64_json": ("'b64_json' was removed for video; use 'file' (raw "
                         "bytes) or 'path' (server-side path)."),
        }
        if isinstance(value, str) and value in removed:
            raise ValueError(removed[value])
        return value


class VideoJob(OpenAIBaseModel):
    """Metadata for an asynchronous video generation job.

    Follows the OpenAI Videos API specification:
    https://platform.openai.com/docs/api-reference/videos
    """
    completed_at: Optional[int] = Field(
        default=None, description="Unix timestamp of completion")
    created_at: int = Field(description="Unix timestamp of creation")
    error: Optional[str] = Field(default=None,
                                 description="Error message if failed")
    expires_at: Optional[int] = Field(
        default=None, description="Unix timestamp of expiration")
    id: str = Field(description="Unique identifier for the video")
    model: str = Field(description="The model used for generation")
    object: str = Field(default="video", description="Object type")
    progress: Optional[int] = Field(
        default=None,
        description="Progress of the video generation job (0-100)")
    prompt: str = Field(description="The prompt used to generate the video")
    status: Literal["queued", "generating", "postprocessing", "completed",
                    "failed"] = Field(description=(
                        "Current status of the video generation job. "
                        "``generating`` (model inference) becomes "
                        "``postprocessing`` (encode and/or write the output "
                        "file) when inference finishes, then ``completed`` "
                        "once downloadable via ``/content``."))

    # Video properties
    duration: Optional[float] = Field(default=None,
                                      description="Video duration in seconds")
    fps: Optional[float] = Field(
        default=None,
        description=(
            "Frames per second. Float to preserve cinematic rates such "
            "as 23.976 / 29.97 that some encoders / pipelines use."),
    )
    size: Optional[str] = Field(default=None,
                                description="Video dimensions in 'WxH' format")
    # exclude=True: internal file-location for /content resolution + delete;
    # never on the wire (the path payload is the hand-built {id, output_path}
    # envelope in /content), so status/list model_dump() stays status-only.
    output_path: Optional[str] = Field(
        default=None,
        exclude=True,
        description="Server-side saved path (internal; excluded from the wire)."
    )
    output_paths: Optional[List[str]] = Field(
        default=None,
        exclude=True,
        description=
        "Server-side paths for n>1 (internal; excluded from the wire).")
    # exclude=True internal timings, never on the wire (status/list
    # model_dump() stays status-only). ``request_started`` carries the
    # steady-clock ``server_arrival_time``; the background task computes
    # ``total`` from it and stores the header timings
    # (``generation``/``denoise``/``total``) in ``timing_metrics`` so
    # ``/content`` emits the same Server-Timing header as the sync route.
    request_started: Optional[float] = Field(default=None, exclude=True)
    timing_metrics: Optional[Dict[str, float]] = Field(default=None,
                                                       exclude=True)
    response_format: Optional[Literal["file", "path"]] = Field(
        default=None,
        description=(
            "Transport the client requested. ``GET /v1/videos/{id}/content`` "
            "honors this: ``path`` returns the server-side output path(s) in a "
            "JSON envelope; ``file`` (or unset) returns the file as a "
            "``FileResponse`` download."),
    )


class VideoJobList(OpenAIBaseModel):
    """Response from listing video jobs endpoint."""
    data: List[VideoJob] = Field(description="List of video jobs")
    object: str = Field(default="list", description="Object type")


# ============================================================================
# Action Policy API Protocol Classes (sessions of an action policy)
# ============================================================================


class ActionSessionMeta(OpenAIBaseModel):
    """What the steps of an action session observe and return."""
    policy_family: str = Field(description="Policy family, e.g. 'praxis'.")
    cameras: List[str] = Field(
        description=("Camera views every observation carries, each a frame "
                     "stack [T, H, W, 3]."))
    state_dim: Optional[int] = Field(
        default=None,
        description="Values per state row; null when the policy reads none.")
    state_layout: str = Field(
        default="", description="Meaning of the values of a state row.")
    action_horizon: Optional[int] = Field(
        default=None,
        description=("Rows of a full action chunk; a step can return fewer. "
                     "Null when the policy returns only predicted video."))
    action_dim: Optional[int] = Field(
        default=None,
        description=("Values per action row; null when the policy returns "
                     "only predicted video."))
    action_layout: str = Field(
        default="", description="Meaning of the values of an action row.")
    predicted_video: bool = Field(
        default=False,
        description=("A step can ask for the predicted video with the "
                     "return_video parameter."))


class ActionParameterInfo(OpenAIBaseModel):
    """One model-specific parameter of the served action policy."""
    type: str = Field(description="Type of the value.")
    default: Any = Field(
        default=None,
        description=("Value used when it is left out; null when there is "
                     "none or JSON cannot show it."))
    description: str = Field(default="", description="What the parameter does.")


class ActionSessionLimits(OpenAIBaseModel):
    """How many action sessions the server keeps open, and for how long."""
    max_sessions: int = Field(
        description="Sessions open at once; opening one more answers 429.")
    idle_timeout_s: float = Field(
        description=("Default seconds a session may go without a step before "
                     "the server ends it; an opened session's idle_timeout_s "
                     "is the one that applies to it."))
    open_sessions: int = Field(
        description=("Places taken now, of max_sessions: open sessions, and "
                     "sessions still opening or having their state freed."))


class ActionMetadataResponse(OpenAIBaseModel):
    """Response of ``GET /v1/actions/metadata``: the served action policy."""
    object: Literal["action.metadata"] = Field(default="action.metadata",
                                               description="Object type.")
    model: str = Field(description="The served model.")
    meta: ActionSessionMeta = Field(
        description=("What the steps of a session observe and return, unless "
                     "the session's settings choose otherwise."))
    defaults: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Values a session uses for the parameters it leaves out: the "
            "pipeline's default generation parameters and the non-null "
            "defaults of its extra parameters."))
    parameters: Dict[str, ActionParameterInfo] = Field(
        default_factory=dict,
        description=(
            "The policy's model-specific parameters by name, which a "
            "session's settings or a step's parameters set. The observation "
            "keys are described by 'meta'."))
    sessions: ActionSessionLimits = Field(description="Session limits.")


class ActionSessionCreateRequest(OpenAIBaseModel):
    """Request of ``POST /v1/actions/sessions``: opens an action session.

    The body is JSON or msgpack. Unknown top-level fields are rejected with
    HTTP 422.
    """
    settings: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Parameters of every step of the session, checked when it opens. "
            "seed, guidance_scale, num_inference_steps, negative_prompt, "
            "max_sequence_length, height, width, num_frames and frame_rate "
            "are the VisualGenParams fields of the same name; every other key "
            "is a model-specific extra parameter. A seed left out is drawn "
            "when the session opens, and every step uses the session's seed. "
            "Values are JSON values; an array holds at most 4096 numbers."))
    model: Optional[str] = Field(
        default=None,
        description=(
            "Served model name, accepted for OpenAI-style clients and "
            "routers. A different name is logged and otherwise ignored."))


class ActionSession(OpenAIBaseModel):
    """An action session.

    Response of ``POST /v1/actions/sessions`` (HTTP 201) and of
    ``GET /v1/actions/sessions/{session_id}``.
    """
    id: str = Field(description="Session id: 'as_' and hex digits.")
    object: Literal["action.session"] = Field(default="action.session",
                                              description="Object type.")
    model: str = Field(description="The served model.")
    created_at: int = Field(description="Unix timestamp of the open.")
    status: Literal["idle", "running"] = Field(
        description="'running' while a step runs, 'idle' otherwise.")
    steps: int = Field(description="Steps the session has completed.")
    idle_timeout_s: float = Field(
        description=("Seconds this session may go without a step before the "
                     "server ends it."))
    expires_at: int = Field(
        description=("Unix timestamp at which the session ends unless a step "
                     "arrives first. The server frees its state at the next "
                     "action request after that time."))
    settings: Dict[str, Any] = Field(
        description="The session's settings, with the seed it uses.")
    meta: ActionSessionMeta = Field(
        description="What the session's steps observe and return.")


class ActionStepRequest(OpenAIBaseModel):
    """Request of ``POST /v1/actions/sessions/{session_id}/steps``.

    The body is JSON, or msgpack (``Content-Type: application/msgpack``)
    with arrays as msgpack-numpy maps. The observation keys and the step's
    ``parameters`` reach the pipeline over the session's settings, as
    ``VisualGenParams.extra_params`` and the fields named in the settings.
    Unknown top-level fields are rejected with HTTP 422.
    """
    task: Optional[str] = Field(default=None,
                                description="Language instruction of the step.")
    observation: Dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Observation of the step. 'images' maps each camera name to a "
            "frame stack [T, H, W, 3] (uint8, or floats in [0, 1]) and "
            "'state' holds robot state rows [T, D]. Each key reaches the "
            "pipeline as the extra parameter of the same name; the session's "
            "meta names what the policy reads."))
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description=("Parameters of this step only, such as return_video, "
                     "over the session's settings. The seed is fixed when the "
                     "session opens: leave it out or repeat it."))
    output_format: Optional[Literal["list", "numpy"]] = Field(
        default=None,
        description=(
            "Array encoding of a msgpack response: 'numpy' (msgpack-numpy "
            "maps, the default) or 'list' (nested arrays). JSON responses "
            "always carry nested lists."))
    return_timing: bool = Field(
        default=True, description="Include 'timings' in the response.")


class ActionStepResponse(OpenAIBaseModel):
    """Response of ``POST /v1/actions/sessions/{session_id}/steps``.

    Serialized as msgpack when the request's ``Content-Type`` or ``Accept``
    names msgpack, as JSON otherwise. Arrays are msgpack-numpy maps in a
    msgpack response with output_format 'numpy', nested lists otherwise.
    """
    id: str = Field(description="Step id: 'astep_' and hex digits.")
    object: Literal["action.step"] = Field(default="action.step",
                                           description="Object type.")
    session_id: str = Field(description="The session of the step.")
    index: int = Field(
        description="Position of the step in its session, from 0.")
    created: int = Field(default_factory=lambda: int(time.time()),
                         description="Unix timestamp of the response.")
    model: str = Field(description="The served model.")
    action: Any = Field(
        default=None,
        description=("Action rows [rows, action_dim], float32. Left out when "
                     "the policy returns only predicted video."))
    video: Any = Field(
        default=None,
        description=("Predicted video [T, H, W, 3], uint8, when the step set "
                     "return_video; left out otherwise."))
    extras: Optional[Dict[str, Any]] = Field(
        default=None,
        description=("Model-specific results (VisualGenOutput.extras), such "
                     "as robot commands."))
    timings: Optional[Dict[str, float]] = Field(
        default=None,
        description=(
            "Server-side timings in milliseconds: policy_ms (the engine's "
            "time for the step), the GPU-stream phases pre_denoise_ms, "
            "denoise_ms and post_denoise_ms when measured, and total_ms "
            "(from request arrival to the policy's result)."))
