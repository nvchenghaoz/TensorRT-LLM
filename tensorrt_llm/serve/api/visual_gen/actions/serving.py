# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The serving object of the action policy routes, ``/v1/actions/*``.

A session is a REST resource, as a video job is on ``/v1/videos/{video_id}``: a client
opens a session of the served action policy with its settings, posts steps to it, and
deletes it when the episode ends. :class:`ActionServing` holds the open sessions of one
VisualGen generator and answers the five routes that ``api_router.py`` mounts.

The server keeps at most ``ActionPolicySpec.max_sessions`` sessions, and opening one more
answers 429. A place stays taken until the pipeline has freed the session's state: while
a session opens, while it is open, and while a deleted or timed-out session's state is
being freed. A session that goes its ``session_idle_timeout_s`` without a step is ended as
a deleted one is, by the next action request after that time; its id then answers 404 like
an id that was never opened. A session runs one step at a time, and a step that overlaps a
running one answers 409.

Work that changes a session's state on the workers finishes even when the client goes
away: a cancelled open still opens, and its session is closed again; a cancelled step
still runs, holding the session until it returns; a cancelled delete still frees the
session. A step whose engine call succeeded counts in ``steps`` even when its response
then cannot be built, and that session is ended, so a client never continues an episode
that is ahead of the last chunk it received.

The routes serve any pipeline that declares an ``ActionPolicySpec`` and hold no per-model
code. A step maps onto ``VisualGen.generate_async`` exactly as an offline step does (see
``tensorrt_llm/_torch/visual_gen/action_policy.py``), and nothing goes through media
storage.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
import traceback
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

import numpy as np
from fastapi import Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ValidationError

from tensorrt_llm.logger import logger
from tensorrt_llm.serve._visual_gen_errors import render_visual_gen_validation_error
from tensorrt_llm.serve.openai_protocol.visual_gen import (
    ActionMetadataResponse,
    ActionParameterInfo,
    ActionSession,
    ActionSessionCreateRequest,
    ActionSessionLimits,
    ActionSessionMeta,
    ActionStepRequest,
    ActionStepResponse,
)
from tensorrt_llm.serve.visual_gen_action_utils import (
    MSGPACK_MEDIA_TYPE,
    decode_observation_arrays,
    encode_action_body,
    is_msgpack,
    json_values,
    split_action_inputs,
    to_host_arrays,
    unpack_msgpack,
    wants_msgpack_response,
)
from tensorrt_llm.serve.visual_gen_metrics import (
    VISUAL_GEN_GENERATION_TIMING,
    build_visual_gen_server_timings,
    build_visual_gen_timing_headers,
)

if TYPE_CHECKING:
    # Type-only: the serve process imports the visual_gen runtime only for a
    # VisualGen server.
    from tensorrt_llm._torch.visual_gen.action_policy import ActionPolicySpec
    from tensorrt_llm._utils import AdjustedSteadyClock
    from tensorrt_llm.visual_gen.output import VisualGenOutput
    from tensorrt_llm.visual_gen.params import VisualGenParams
    from tensorrt_llm.visual_gen.visual_gen import VisualGen

__all__ = ["ActionServing"]

_NOT_AN_ACTION_POLICY = (
    "The loaded model is not an action policy: /v1/actions/* serves pipelines that "
    "declare an action_policy_spec."
)
_JSON_MEDIA_TYPE = "application/json"
# These routes reject extra_params, so a 422 for an unknown field points to where the
# keys their schemas do not name belong.
_SESSION_FIELD_HINT = "Send the session's parameters in 'settings'."
_STEP_FIELD_HINT = (
    "Send observation keys in 'observation' and this step's parameters in 'parameters'."
)
# The extra parameter that names a step's session; the server sets it from the path.
_SESSION_ID_KEY = "session_id"
# Observation keys a step carries; a session's settings cannot hold them.
_OBSERVATION_KEYS = ("images", "state")
# The extra parameter that asks a step for the predicted video.
_RETURN_VIDEO_KEY = "return_video"
# Values an array in a session's settings may hold: settings are parameters, not
# observations, and the session reports them as JSON lists.
_MAX_SETTING_VALUES = 4096
# Characters of a session id that the log shows: 'as_' and six hex digits, enough to
# follow a session through the log but not to reuse its id.
_LOGGED_ID_CHARS = 9


def _monotonic() -> float:
    """Clock of the session idle timeouts; replaced in tests."""
    return time.monotonic()


def _wall_clock() -> float:
    """Unix time of ``created_at`` and ``expires_at``; replaced in tests."""
    return time.time()


def _ref(session_id: str) -> str:
    """A session id as the log shows it: the id is the session's only credential."""
    return f"{session_id[:_LOGGED_ID_CHARS]}…"


@dataclass
class _Session:
    """An open session: its settings, its declaration and its idle clock."""

    id: str
    created_at: float  # Unix time
    settings: dict[str, Any]  # as answered: the request's settings with the seed resolved
    fields: dict[str, Any]  # VisualGenParams fields of the settings
    extra_params: dict[str, Any]  # extra parameters of the settings
    spec: ActionPolicySpec
    last_active: float  # _monotonic() of the open, or of the latest step's start or end
    steps: int = 0
    # Held by a running step, and by the close that waits for it.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class _Release:
    """A session out of service whose pipeline state is being freed, or failed to be.

    Deleted or timed out, or opened on the workers for nobody: its client left before
    the open answered, or the open failed but a worker could not close it again.

    It keeps its place under ``max_sessions`` until the pipeline has freed it. ``task``
    is the close in flight, ``None`` once it failed (``error``); a DELETE of the id
    retries it.
    """

    session: _Session
    task: asyncio.Task | None
    error: str | None = None


def _timings_ms(server_timings: Mapping[str, float]) -> dict[str, float]:
    """Response ``timings``: the server timings in ms, the engine's time as ``policy_ms``."""
    return {
        ("policy_ms" if name == VISUAL_GEN_GENERATION_TIMING else f"{name}_ms"): seconds * 1e3
        for name, seconds in server_timings.items()
    }


def _jsonable(value: Any) -> bool:
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_jsonable(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _jsonable(item) for key, item in value.items())
    return False


def _is_parameter(key: str) -> bool:
    """Whether an extra parameter is one a session or a step sets, not an observation key."""
    return key != _SESSION_ID_KEY and key not in _OBSERVATION_KEYS


def _policy_defaults(
    default_generation_params: Mapping[str, Any], extra_param_specs: Mapping[str, Any]
) -> dict[str, Any]:
    """Values a session uses for the parameters it leaves out, as far as JSON can show them."""
    defaults = dict(default_generation_params)
    defaults.update(
        {key: spec.default for key, spec in extra_param_specs.items() if _is_parameter(key)}
    )
    return {key: value for key, value in defaults.items() if value is not None and _jsonable(value)}


def _policy_parameters(extra_param_specs: Mapping[str, Any]) -> dict[str, ActionParameterInfo]:
    """The model-specific parameters a session or a step can set, by name."""
    return {
        key: ActionParameterInfo(
            type=spec.type,
            default=spec.default if _jsonable(spec.default) else None,
            description=spec.description,
        )
        for key, spec in extra_param_specs.items()
        if _is_parameter(key)
    }


def _session_meta(spec: ActionPolicySpec) -> ActionSessionMeta:
    return ActionSessionMeta(
        policy_family=spec.policy_family,
        cameras=list(spec.camera_keys),
        state_dim=spec.state_dim,
        state_layout=spec.state_layout,
        action_horizon=spec.action_horizon,
        action_dim=spec.action_dim,
        action_layout=spec.action_layout,
        predicted_video=spec.predicted_video,
    )


def _step_arrays(
    output: VisualGenOutput, spec: ActionPolicySpec, *, video_requested: bool
) -> tuple[Any, Any]:
    """A step's action rows ``[rows, action_dim]`` and predicted video ``[T, H, W, 3]``.

    Raises:
        RuntimeError: The pipeline's result breaks the session's declaration: actions
            missing, of another width or longer than ``action_horizon``, or a requested
            video missing.
    """
    actions = None
    if output.action is not None:
        actions = np.asarray(to_host_arrays(output.action), dtype=np.float32)
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        if actions.ndim != 2 or 0 in actions.shape:
            raise RuntimeError(
                f"the pipeline returned actions of shape {list(np.shape(output.action))}; "
                "expected [rows, action_dim] or [1, rows, action_dim]"
            )
        if spec.action_dim is not None and actions.shape[1] != spec.action_dim:
            raise RuntimeError(
                f"the pipeline returned action rows of {actions.shape[1]} values; the "
                f"session declares action_dim={spec.action_dim}"
            )
        if spec.action_horizon is not None and actions.shape[0] > spec.action_horizon:
            raise RuntimeError(
                f"the pipeline returned {actions.shape[0]} action rows; the session "
                f"declares action_horizon={spec.action_horizon}"
            )
    elif spec.action_dim is not None:
        raise RuntimeError("the pipeline returned no action")
    video = None
    if output.video is not None:
        video = to_host_arrays(output.video)
        if video.ndim == 5 and video.shape[0] == 1:
            video = video[0]
    elif video_requested and spec.predicted_video:
        raise RuntimeError("the step asked for the predicted video, and the pipeline returned none")
    return actions, video


def _model_body(model: BaseModel) -> dict[str, Any]:
    """A response model as a dict, without the optional fields it leaves unset."""
    body = model.model_dump()
    for key in ("action", "video", "extras", "timings"):
        if key in body and body[key] is None:
            del body[key]
    return body


class ActionServing:
    """The action sessions of one VisualGen generator, and the handlers of their routes.

    Args:
        generator: The served ``VisualGen``.
        model: The served model name.
        clock: The server's steady clock, which stamps ``request.state.server_arrival_time``.
        create_error_response: The server's error-envelope factory, called by keyword
            with ``message``, ``err_type`` and ``status_code``.
    """

    def __init__(
        self,
        *,
        generator: VisualGen,
        model: str,
        clock: AdjustedSteadyClock,
        create_error_response: Callable[..., Response],
    ) -> None:
        self._generator = generator
        self._model = model
        self._clock = clock
        self._create_error_response = create_error_response
        self._sessions: dict[str, _Session] = {}
        # Opens on the workers that the session table does not hold yet.
        self._opening = 0
        # Sessions taken out of the table whose pipeline state is not freed yet.
        self._releasing: dict[str, _Release] = {}
        # Work that outlives the request that started it.
        self._background: set[asyncio.Future] = set()

    # ------------------------------------------------------------------ helpers

    def _action_policy_spec(self) -> ActionPolicySpec | None:
        """The served pipeline's action policy declaration, from the READY handshake."""
        executor = getattr(self._generator, "executor", None)
        return getattr(executor, "action_policy_spec", None)

    def _error(self, message: str, err_type: str, status: HTTPStatus) -> Response:
        return self._create_error_response(message=message, err_type=err_type, status_code=status)

    def _internal_error(self, what: str) -> Response:
        """A 500 with a stable message: the traceback goes to the server log, not the client."""
        logger.error(traceback.format_exc())
        return self._error(
            f"{what} failed on the server; the server log has the details.",
            "InternalServerError",
            HTTPStatus.INTERNAL_SERVER_ERROR,
        )

    def _not_an_action_policy(self) -> Response:
        return self._error(_NOT_AN_ACTION_POLICY, "NotImplementedError", HTTPStatus.NOT_IMPLEMENTED)

    def _session_not_found(self, session_id: str) -> Response:
        return self._error(
            f"Action session {session_id} not found: it was never opened, was deleted, or "
            "timed out.",
            "NotFoundError",
            HTTPStatus.NOT_FOUND,
        )

    def _full(self, spec: ActionPolicySpec) -> Response:
        return self._error(
            f"{spec.max_sessions} action sessions are open, the most this server keeps: "
            "delete one, or retry after one times out.",
            "RateLimitError",
            HTTPStatus.TOO_MANY_REQUESTS,
        )

    def _places_taken(self) -> int:
        """Places under ``max_sessions``: open, opening, and freeing their state."""
        return len(self._sessions) + self._opening + len(self._releasing)

    def _keep(self, future: asyncio.Future) -> None:
        """Hold background work until it finishes, and log a failure nobody awaits."""
        self._background.add(future)
        future.add_done_callback(self._forget)

    def _forget(self, future: asyncio.Future) -> None:
        self._background.discard(future)
        if not future.cancelled() and future.exception() is not None:
            logger.error(f"Action session background work failed: {future.exception()!r}")

    async def settle(self, timeout: float | None) -> int:
        """Wait for the work that outlived its request; return how much is still running.

        The server calls it before it shuts its generator down: opens, steps and closes
        whose clients left, and the closes after a DELETE or a timeout, run on the workers
        until they answer. Work still running after ``timeout`` seconds (``None``: no
        limit, as for the requests themselves) is cancelled and logged; the sessions on
        the workers go with the generator.
        """
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        # Finished work can start more, such as the close after an open nobody received.
        while self._background:
            remaining = None if deadline is None else deadline - loop.time()
            if remaining is not None and remaining <= 0:
                break
            await asyncio.wait(set(self._background), timeout=remaining)
        left = set(self._background)
        if left:
            logger.warning(
                f"{len(left)} action session task(s) still running after {timeout} s at "
                "shutdown; cancelling them"
            )
            for future in left:
                future.cancel()
            await asyncio.wait(left, timeout=1.0)
        return len(left)

    def _expire_idle_sessions(self) -> None:
        """End the sessions idle past their timeout; their state is freed in the background.

        Runs at the start of every action route, so a session ends by the next action
        request after its ``expires_at``.
        """
        now = _monotonic()
        expired = [
            session
            for session in self._sessions.values()
            if not session.lock.locked()
            and now - session.last_active >= session.spec.session_idle_timeout_s
        ]
        for session in expired:
            logger.info(
                f"Action session {_ref(session.id)} timed out after "
                f"{session.spec.session_idle_timeout_s:g} s without a step"
            )
            self._release(session)
        # A close that failed, after a timeout with no client to retry it, is retried by
        # the next action request.
        for release in list(self._releasing.values()):
            if release.task is None:
                self._release(release.session)

    def _release(self, session: _Session) -> asyncio.Task:
        """Take a session out of the table and free its pipeline state in the background.

        Returns the close, which waits for a running step. A close already in flight is
        returned as is; a failed one is retried.
        """
        self._sessions.pop(session.id, None)
        release = self._releasing.get(session.id)
        if release is not None and release.task is not None:
            return release.task
        task = asyncio.ensure_future(self._close_after_step(session))
        self._releasing[session.id] = _Release(session=session, task=task)
        self._keep(task)
        return task

    async def _close_after_step(self, session: _Session) -> str | None:
        """Close a released session on the workers once its running step returns.

        Returns ``None``, or the failure, which keeps the session's place taken until a
        DELETE retries it.
        """
        try:
            async with session.lock:
                await self._generator.close_action_session_async(session.id).aresult()
        except Exception as exc:
            logger.error(f"Freeing action session {_ref(session.id)} failed: {exc}")
            release = self._releasing.get(session.id)
            if release is not None:
                release.task = None
                release.error = str(exc) or type(exc).__name__
            return str(exc) or type(exc).__name__
        self._releasing.pop(session.id, None)
        return None

    async def _room_for_one_more(self, spec: ActionPolicySpec) -> bool:
        """Whether another session fits, after the releases in flight finish if that frees a place."""
        while self._places_taken() >= spec.max_sessions:
            in_flight = [
                release.task
                for release in self._releasing.values()
                if release.task is not None and not release.task.done()
            ]
            if not in_flight or self._places_taken() - len(in_flight) >= spec.max_sessions:
                return False
            await asyncio.wait(in_flight)
        return True

    def _session_body(self, session: _Session) -> dict[str, Any]:
        timeout = session.spec.session_idle_timeout_s
        running = session.lock.locked()
        idle = 0.0 if running else _monotonic() - session.last_active
        return ActionSession(
            id=session.id,
            model=self._model,
            created_at=int(session.created_at),
            status="running" if running else "idle",
            steps=session.steps,
            idle_timeout_s=timeout,
            expires_at=int(_wall_clock() + max(0.0, timeout - idle)),
            settings=session.settings,
            meta=_session_meta(session.spec),
        ).model_dump()

    @staticmethod
    async def _decode_body(raw_request: Request, route: str) -> Any:
        """A JSON or msgpack request body as Python values; msgpack arrays become numpy."""
        content_type = raw_request.headers.get("content-type", "")
        if "multipart/form-data" in content_type.lower():
            raise ValueError(f"{route} takes a JSON or msgpack body, not multipart/form-data")
        body = await raw_request.body()
        if not body:
            return {}
        decode = unpack_msgpack if is_msgpack(content_type) else json.loads
        # Decoded off the event loop: an observation of frame stacks is megabytes.
        return await asyncio.to_thread(decode, body)

    # ------------------------------------------------------------------ routes

    async def metadata(self) -> Response:
        """What a session of the served policy observes and returns, and the session limits."""
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions()
        executor = self._generator.executor
        response = ActionMetadataResponse(
            model=self._model,
            meta=_session_meta(spec),
            defaults=_policy_defaults(
                executor.default_generation_params, executor.extra_param_specs
            ),
            parameters=_policy_parameters(executor.extra_param_specs),
            sessions=ActionSessionLimits(
                max_sessions=spec.max_sessions,
                idle_timeout_s=spec.session_idle_timeout_s,
                open_sessions=self._places_taken(),
            ),
        )
        return JSONResponse(content=response.model_dump())

    def _session_params(self, request: ActionSessionCreateRequest) -> tuple[dict, dict, Any]:
        """The ``VisualGenParams`` fields, extra parameters and params of a session's settings."""
        from tensorrt_llm.visual_gen.params import VisualGenParams

        for key in (_SESSION_ID_KEY, *_OBSERVATION_KEYS):
            if key in request.settings:
                where = (
                    "the server names the session of each step"
                    if key == _SESSION_ID_KEY
                    else "send it in each step's observation"
                )
                raise ValueError(f"'{key}' is not a session setting: {where}")
        fields, extra_params = split_action_inputs({}, request.settings)
        params = VisualGenParams(**fields, extra_params=extra_params or None)
        # Drawn here, not in the engine, so the session reports the seed its episode uses.
        if params.seed is None:
            params.seed = secrets.randbits(63)
            fields["seed"] = params.seed
        return fields, extra_params, params

    async def create_session(self, raw_request: Request) -> Response:
        """Open a session with its settings: 201 with the session, or 429 while it is full."""
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions()
        # Before the body is read, so a full server does not decode requests it refuses.
        if not await self._room_for_one_more(spec):
            return self._full(spec)
        try:
            request = ActionSessionCreateRequest.model_validate(
                await self._decode_body(raw_request, "POST /v1/actions/sessions")
            )
            if request.model is not None and request.model != self._model:
                logger.warning(
                    f"Action session request names model {request.model!r}; "
                    f"serving {self._model!r}."
                )
            fields, extra_params, params = self._session_params(request)
            # As answered: JSON values, so the session can always be reported.
            settings = json_values(
                {**request.settings, "seed": params.seed}, max_array_values=_MAX_SETTING_VALUES
            )
        except ValidationError as exc:
            return render_visual_gen_validation_error(
                exc, self._create_error_response, unknown_field_hint=_SESSION_FIELD_HINT
            )
        except ValueError as exc:
            logger.error(f"Action session request error: {exc}")
            return self._error(str(exc), "BadRequestError", HTTPStatus.BAD_REQUEST)
        except Exception:
            return self._internal_error("Opening the action session")
        if not await self._room_for_one_more(spec):
            return self._full(spec)

        session_id = f"as_{uuid.uuid4().hex}"
        # The session as the server frees it if the open leaves it on the workers unanswered.
        pending = _Session(
            id=session_id,
            created_at=_wall_clock(),
            settings=settings,
            fields=fields,
            extra_params=extra_params,
            spec=spec,
            last_active=_monotonic(),
        )
        self._opening += 1
        opening = asyncio.ensure_future(self._open_on_workers(session_id, params))
        try:
            session_spec = await asyncio.shield(opening)
        except asyncio.CancelledError:
            # The client left: the id never reaches it, so the session is closed again
            # once it opens, and its place stays taken until then.
            self._keep(asyncio.ensure_future(self._close_unanswered_open(opening, pending)))
            raise
        except ValueError as exc:
            self._open_failed(exc, pending)
            logger.error(f"Action session request error: {exc}")
            return self._error(str(exc), "BadRequestError", HTTPStatus.BAD_REQUEST)
        except MemoryError as exc:
            self._open_failed(exc, pending)
            logger.error(f"Action session capacity error: {exc}")
            return self._error(str(exc), "ServiceUnavailableError", HTTPStatus.SERVICE_UNAVAILABLE)
        except Exception as exc:
            self._open_failed(exc, pending)
            return self._internal_error("Opening the action session")

        self._opening -= 1
        session = replace(
            pending, created_at=_wall_clock(), spec=session_spec, last_active=_monotonic()
        )
        try:
            response = JSONResponse(
                content=self._session_body(session), status_code=HTTPStatus.CREATED
            )
        except Exception:
            # Opened on the workers, but the client cannot get its id: free it again.
            self._release(session)
            return self._internal_error("Opening the action session")
        self._sessions[session_id] = session
        logger.info(
            f"Action session {_ref(session_id)} opened with settings {sorted(session.settings)}"
        )
        return response

    async def _open_on_workers(self, session_id: str, params: VisualGenParams) -> ActionPolicySpec:
        handle = self._generator.open_action_session_async(session_id, params)
        return await handle.aresult()

    def _open_failed(self, error: BaseException, session: _Session) -> None:
        """Give back the place of an open that failed, unless a worker still holds its session.

        Such a session is freed as a deleted one is: its place stays taken until a close
        succeeds, and the next action request retries a close that fails.
        """
        self._opening -= 1
        if getattr(error, "session_left_open", False):
            logger.warning(
                f"Action session {_ref(session.id)} failed to open, but a worker still holds "
                "it; freeing it"
            )
            self._release(session)

    async def _close_unanswered_open(self, opening: asyncio.Future, session: _Session) -> None:
        """Free a session whose client left before its open answered, once the open ends.

        A session that opened is closed as a deleted one is: its place stays taken until
        the workers free it, and the next action request retries a close that fails.
        """
        try:
            session_spec = await opening
        except asyncio.CancelledError:
            self._opening -= 1
            raise
        except Exception as exc:
            self._open_failed(exc, session)
            return
        logger.info(f"Action session {_ref(session.id)} opened after its client left; closing it")
        self._opening -= 1
        self._release(replace(session, spec=session_spec))

    async def retrieve_session(self, session_id: str) -> Response:
        """The session, or 404."""
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions()
        session = self._sessions.get(session_id)
        if session is None:
            return self._session_not_found(session_id)
        return JSONResponse(content=self._session_body(session))

    async def delete_session(self, session_id: str) -> Response:
        """End a session and free its pipeline state: 204, or 404 for an id that is not open.

        A running step finishes first. A session whose state is still being freed, after a
        timeout or an earlier DELETE, is waited for; one whose freeing failed is retried.
        """
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions()
        session = self._sessions.get(session_id)
        if session is None:
            release = self._releasing.get(session_id)
            if release is None:
                return self._session_not_found(session_id)
            session = release.session
        # Out of the table at once, so no step starts while a running one finishes; the
        # close runs to the end even if this request is cancelled.
        error = await asyncio.shield(self._release(session))
        if error is not None:
            return self._error(
                f"Action session {session_id} was ended, but freeing its state failed: "
                f"{error}. Its place stays taken; send DELETE again to retry.",
                "InternalServerError",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        logger.info(f"Action session {_ref(session_id)} deleted after {session.steps} steps")
        return Response(status_code=HTTPStatus.NO_CONTENT)

    def _step_inputs(self, session: _Session, request: ActionStepRequest) -> tuple[str, Any]:
        """The prompt and ``VisualGenParams`` of a step: its inputs over the session's settings."""
        from tensorrt_llm.visual_gen.params import VisualGenParams

        observation = decode_observation_arrays(request.observation)
        if _SESSION_ID_KEY in observation or _SESSION_ID_KEY in request.parameters:
            raise ValueError(
                f"'{_SESSION_ID_KEY}' is set by the server: a step belongs to the session in "
                "its path"
            )
        fields, extra_params = split_action_inputs(observation, request.parameters)
        extra_params = {**session.extra_params, **extra_params}
        if session.spec.sessions:
            extra_params[_SESSION_ID_KEY] = session.id
        params = VisualGenParams(**{**session.fields, **fields}, extra_params=extra_params or None)
        if params.seed != session.fields["seed"]:
            raise ValueError(
                f"a session's seed is fixed when it opens ({session.fields['seed']}): leave "
                "'seed' out of a step or repeat it, and open a new session for another seed"
            )
        return request.task or "", params

    async def step(self, session_id: str, raw_request: Request) -> Response:
        """Run one step of a session: its action chunk, or 404 / 409 / an error envelope.

        The body is JSON or msgpack; the response is msgpack when the request's
        ``Content-Type`` or ``Accept`` names msgpack, JSON otherwise.
        """
        request_received = raw_request.state.server_arrival_time
        spec = self._action_policy_spec()
        if spec is None:
            return self._not_an_action_policy()
        self._expire_idle_sessions()
        session = self._sessions.get(session_id)
        if session is None:
            return self._session_not_found(session_id)
        if session.lock.locked():
            return self._error(
                f"Action session {session_id} is running a step: send the next one after it "
                "returns.",
                "ConflictError",
                HTTPStatus.CONFLICT,
            )
        msgpack_response = wants_msgpack_response(
            raw_request.headers.get("content-type", ""), raw_request.headers.get("accept", "")
        )
        # Taken here, where nothing can run in between since the check above, and
        # released by the step's own task: a cancelled request does not let the next
        # step or a DELETE overtake work already handed to the workers.
        await session.lock.acquire()
        session.last_active = _monotonic()
        work = asyncio.ensure_future(
            self._step_holding_lock(session, raw_request, request_received, msgpack_response)
        )
        self._keep(work)
        return await asyncio.shield(work)

    async def _step_holding_lock(
        self,
        session: _Session,
        raw_request: Request,
        request_received: float,
        msgpack_response: bool,
    ) -> Response:
        try:
            return await self._run_step(session, raw_request, request_received, msgpack_response)
        finally:
            session.last_active = _monotonic()
            session.lock.release()

    async def _run_step(
        self,
        session: _Session,
        raw_request: Request,
        request_received: float,
        msgpack_response: bool,
    ) -> Response:
        step_id = f"astep_{uuid.uuid4().hex}"
        try:
            # ValueError here is the client's fault and returns 400; a failure of the
            # engine call leaves the session where it was, and it can take the step again.
            try:
                request = ActionStepRequest.model_validate(
                    await self._decode_body(raw_request, "POST /v1/actions/sessions/{id}/steps")
                )
                # Off the event loop: JSON frame stacks become arrays here.
                prompt, params = await asyncio.to_thread(self._step_inputs, session, request)
                logger.debug(
                    f"Action step {step_id} of session {_ref(session.id)}: "
                    f"extra_params={sorted(params.extra_params or {})}"
                )
                handle = await asyncio.to_thread(self._generator.generate_async, prompt, params)
                output = await handle.aresult()
            except ValidationError as exc:
                return render_visual_gen_validation_error(
                    exc, self._create_error_response, unknown_field_hint=_STEP_FIELD_HINT
                )
            except ValueError as exc:
                logger.error(f"Action step error: {exc}")
                return self._error(str(exc), "BadRequestError", HTTPStatus.BAD_REQUEST)
            except MemoryError as exc:
                # A valid request that does not fit this deployment.
                logger.error(f"Action step capacity error: {exc}")
                return self._error(
                    str(exc), "ServiceUnavailableError", HTTPStatus.SERVICE_UNAVAILABLE
                )
        except Exception:
            return self._internal_error(f"Action step {step_id}")

        # The engine ran the step: the episode is past it whether or not the client
        # receives its chunk.
        index = session.steps
        session.steps += 1
        try:
            video_requested = bool((params.extra_params or {}).get(_RETURN_VIDEO_KEY))
            actions, video = _step_arrays(output, session.spec, video_requested=video_requested)
            server_timings = build_visual_gen_server_timings(
                output.metrics, total=self._clock.now() - request_received
            )
            body = _model_body(
                ActionStepResponse(
                    id=step_id,
                    session_id=session.id,
                    index=index,
                    model=self._model,
                    action=actions,
                    video=video,
                    extras=to_host_arrays(output.extras) if output.extras else None,
                    timings=_timings_ms(server_timings) if request.return_timing else None,
                )
            )
            # Off the event loop: a predicted video is tens of megabytes.
            content = await asyncio.to_thread(
                encode_action_body,
                body,
                msgpack_body=msgpack_response,
                numpy_arrays=request.output_format != "list",
            )
        except Exception:
            logger.error(traceback.format_exc())
            # Its episode moved past a chunk the client cannot get: end the session.
            self._release(session)
            return self._error(
                f"Step {index} of action session {session.id} ran, but its response could "
                "not be built; the session was ended, open a new one. The server log has "
                "the details.",
                "InternalServerError",
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
        return Response(
            content=content,
            media_type=MSGPACK_MEDIA_TYPE if msgpack_response else _JSON_MEDIA_TYPE,
            headers=build_visual_gen_timing_headers(server_timings),
        )
