# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The action policy router of a VisualGen server: sessions of the served policy, ``/v1/actions/*``.

* ``GET /v1/actions/metadata``: what a session observes and returns, the defaults and
  parameters it can set, and the session limits.
* ``POST /v1/actions/sessions``: opens a session (``VisualGen.open_action_session_async``)
  and answers 201 with it.
* ``POST /v1/actions/sessions/{session_id}/steps``: runs one step
  (``VisualGen.generate_async``) and answers with its action chunk, the predicted video
  when the step asked for it, the model's extras and the timings.
* ``GET /v1/actions/sessions/{session_id}``: the session.
* ``DELETE /v1/actions/sessions/{session_id}``: ends the session
  (``VisualGen.close_action_session_async``) and answers 204.

The handlers read the request bodies themselves, as JSON or msgpack, so the OpenAPI
document gets the bodies' schemas from :data:`_SESSION_BODY` and :data:`_STEP_BODY`.
A server whose model declares no action policy answers every route with 501.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request, Response
from pydantic import BaseModel

from tensorrt_llm.serve._base.routing import make_router
from tensorrt_llm.serve.api.visual_gen.actions.serving import ActionServing
from tensorrt_llm.serve.openai_protocol.common import ErrorResponse
from tensorrt_llm.serve.openai_protocol.visual_gen import (
    ActionMetadataResponse,
    ActionSession,
    ActionSessionCreateRequest,
    ActionStepRequest,
    ActionStepResponse,
)
from tensorrt_llm.serve.visual_gen_action_utils import MSGPACK_MEDIA_TYPE

__all__ = [
    "ACTION_METADATA_PATH",
    "ACTION_SESSIONS_PATH",
    "ACTION_SESSION_PATH",
    "ACTION_STEPS_PATH",
    "APP_STATE_KEY",
    "attach_router",
    "router",
]

APP_STATE_KEY = "visual_gen_serving_actions"
ACTION_METADATA_PATH = "/v1/actions/metadata"
ACTION_SESSIONS_PATH = "/v1/actions/sessions"
ACTION_SESSION_PATH = "/v1/actions/sessions/{session_id}"
ACTION_STEPS_PATH = "/v1/actions/sessions/{session_id}/steps"

router = make_router()


def _inline_schema(model: type[BaseModel]) -> dict[str, Any]:
    """A model's JSON schema with its ``$defs`` inlined, for an OpenAPI request body."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                return resolve(defs[ref.removeprefix("#/$defs/")])
            return {key: resolve(value) for key, value in node.items()}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


def _request_body(model: type[BaseModel], description: str) -> dict[str, Any]:
    schema = _inline_schema(model)
    return {
        "requestBody": {
            "description": description,
            "required": False,
            "content": {
                "application/json": {"schema": schema},
                MSGPACK_MEDIA_TYPE: {"schema": schema},
            },
        }
    }


_SESSION_BODY = _request_body(
    ActionSessionCreateRequest,
    "The session's settings, as JSON or msgpack. An empty body opens a session with the "
    "policy's defaults.",
)
_STEP_BODY = _request_body(
    ActionStepRequest,
    "The step's task, observation and parameters, as JSON or msgpack "
    "(Content-Type: application/msgpack, arrays as msgpack-numpy maps).",
)


def _errors(*codes: int) -> dict[int | str, dict[str, Any]]:
    descriptions = {
        400: "The request is not usable: the server says why.",
        404: "No open session has this id: it was never opened, was deleted, or timed out.",
        409: "Another step of the session is running.",
        422: "The body does not match the schema.",
        429: "max_sessions sessions are open.",
        500: "The server failed; the server log has the details.",
        501: "The served model is not an action policy.",
        503: "A valid request that does not fit this deployment.",
    }
    return {code: {"model": ErrorResponse, "description": descriptions[code]} for code in codes}


def _serving(raw_request: Request) -> ActionServing:
    # No app.state default: wiring bugs fail loudly.
    serving: ActionServing = raw_request.app.state.visual_gen_serving_actions
    return serving


@router.get(
    ACTION_METADATA_PATH,
    response_model=ActionMetadataResponse,
    responses=_errors(501),
    summary="The served action policy and its session limits",
)
async def action_metadata(raw_request: Request) -> Response:
    return await _serving(raw_request).metadata()


@router.post(
    ACTION_SESSIONS_PATH,
    status_code=201,
    response_model=ActionSession,
    responses=_errors(400, 422, 429, 500, 501, 503),
    openapi_extra=_SESSION_BODY,
    summary="Open an action session",
)
async def create_action_session(raw_request: Request) -> Response:
    return await _serving(raw_request).create_session(raw_request)


@router.get(
    ACTION_SESSION_PATH,
    response_model=ActionSession,
    responses=_errors(404, 501),
    summary="An open action session",
)
async def retrieve_action_session(session_id: str, raw_request: Request) -> Response:
    return await _serving(raw_request).retrieve_session(session_id)


@router.delete(
    ACTION_SESSION_PATH,
    status_code=204,
    response_class=Response,
    responses=_errors(404, 500, 501),
    summary="End an action session and free its state",
)
async def delete_action_session(session_id: str, raw_request: Request) -> Response:
    return await _serving(raw_request).delete_session(session_id)


@router.post(
    ACTION_STEPS_PATH,
    response_model=ActionStepResponse,
    responses={
        200: {"content": {MSGPACK_MEDIA_TYPE: {}}},
        **_errors(400, 404, 409, 422, 500, 501, 503),
    },
    openapi_extra=_STEP_BODY,
    summary="Run one step of an action session",
)
async def run_action_step(session_id: str, raw_request: Request) -> Response:
    return await _serving(raw_request).step(session_id, raw_request)


def attach_router(app: FastAPI) -> None:
    if not hasattr(app.state, APP_STATE_KEY):
        raise RuntimeError(
            f"app.state.{APP_STATE_KEY} (an ActionServing) must be set before attaching "
            "tensorrt_llm.serve.api.visual_gen.actions; the composition root sets it."
        )
    app.include_router(router)
