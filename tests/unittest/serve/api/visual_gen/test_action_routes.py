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
"""The action session routes of the VisualGen server, ``/v1/actions/*``.

The server is built through the real constructor with a scripted action policy
(``FakeActionPolicy``), so a request runs the production handler down to
``VisualGen.open_action_session_async``, ``generate_async`` and
``close_action_session_async``. The assertions on the fake's ``opened``, ``calls`` and
``closed`` pin what the routes hand the engine: the calls an offline session makes.
"""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
import torch
from fastapi.responses import Response
from test_common.serve.app_factory import AggConfig, isolated_serve_env
from test_common.serve.fakes_visual_gen import FAKE_POLICY_SPEC, FakeActionPolicy, GatedResult

from tensorrt_llm.llmapi.disagg_utils import ServerRole
from tensorrt_llm.serve.api.visual_gen.actions import serving
from tensorrt_llm.serve.visual_gen_action_utils import pack_msgpack, unpack_msgpack
from tensorrt_llm.serve.visual_gen_metrics import SERVER_TIMING_HEADER
from tensorrt_llm.visual_gen.output import VisualGenMetrics, VisualGenOutput
from tensorrt_llm.visual_gen.params import VisualGenParams

pytestmark = pytest.mark.cpu_only

METADATA = "/v1/actions/metadata"
SESSIONS = "/v1/actions/sessions"
MSGPACK_HEADERS = {"Content-Type": "application/msgpack", "Accept": "application/msgpack"}
TASK = "Put the red block in the bowl."
POSE = [0.4, 0.0, 0.4, 1.0, 0.0, 0.0, 0.0, 0.0]
META = {
    "policy_family": "fake",
    "cameras": ["exterior", "wrist"],
    "state_dim": 8,
    "state_layout": "[x, y, z, qw, qx, qy, qz, grip]",
    "action_horizon": 4,
    "action_dim": 3,
    "action_layout": "[x, y, z]",
    "predicted_video": True,
}
# A world-model session: predicted video only, no actions.
VIDEO_ONLY_SPEC = FAKE_POLICY_SPEC.model_copy(update={"action_horizon": None, "action_dim": None})


@pytest.fixture
def policy(tmp_path):
    """A client of a server whose model is an action policy, and that policy."""
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(
            AggConfig(role=ServerRole.VISUAL_GEN, model_name="fake-policy", visual_gen_policy=True)
        )
        yield env.client(server.app), server.generator


# The routes' wall clock in tests that freeze it: created_at and expires_at are whole
# seconds of it.
WALL_CLOCK = 1000.75


@pytest.fixture
def clock(monkeypatch):
    """The routes' idle clock, as a one-item list the test advances in seconds.

    The wall clock stands still at ``WALL_CLOCK``, so ``expires_at`` follows the idle
    clock alone.
    """
    now = [1000.0]
    monkeypatch.setattr(serving, "_monotonic", lambda: now[0])
    monkeypatch.setattr(serving, "_wall_clock", lambda: WALL_CLOCK)
    return now


def _observation(frames: int = 1) -> dict:
    view = np.zeros((frames, 4, 6, 3), dtype=np.uint8)
    return {
        "images": {"exterior": view, "wrist": view + 1},
        "state": np.tile(np.float32(POSE), (frames, 1)),
    }


def _step_body(observation=None, **parameters) -> dict:
    return {"task": TASK, "observation": observation or _observation(), "parameters": parameters}


def _open(client, **settings) -> str:
    response = client.post(SESSIONS, json={"settings": settings})
    assert response.status_code == HTTPStatus.CREATED, response.text
    return response.json()["id"]


def _step(client, session_id: str, body: dict | None = None):
    return client.post(
        f"{SESSIONS}/{session_id}/steps",
        content=pack_msgpack(body or _step_body()),
        headers=MSGPACK_HEADERS,
    )


def _error_message(response) -> str:
    body = response.json()
    assert body["object"] == "error", body
    return body["message"]


# ---------------------------------------------------------------------------
# GET /v1/actions/metadata
# ---------------------------------------------------------------------------


def test_metadata_reports_the_policy_declaration(policy):
    client, _ = policy
    response = client.get(METADATA)
    assert response.status_code == HTTPStatus.OK
    assert response.json() == {
        "object": "action.metadata",
        "model": "fake-policy",
        "meta": META,
        # The pipeline's default generation parameters and non-null extra defaults.
        "defaults": {
            "num_inference_steps": 2,
            "guidance_scale": 4.0,
            "return_video": False,
            "guidance_scale_action": 1.0,
        },
        # Every extra parameter but the observation keys and the session id.
        "parameters": {
            "return_video": {
                "type": "bool",
                "default": False,
                "description": "Also decode the predicted video into VisualGenOutput.video.",
            },
            "guidance_scale_action": {
                "type": "float",
                "default": 1.0,
                "description": "Text guidance on the actions.",
            },
        },
        "sessions": {"max_sessions": 2, "idle_timeout_s": 60.0, "open_sessions": 0},
    }


def test_a_model_that_is_not_an_action_policy_answers_501(tmp_path):
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(AggConfig(role=ServerRole.VISUAL_GEN))
        client = env.client(server.app)
        for response in (
            client.get(METADATA),
            client.post(SESSIONS, json={}),
            client.get(f"{SESSIONS}/as_0"),
            client.delete(f"{SESSIONS}/as_0"),
            _step(client, "as_0"),
        ):
            assert response.status_code == HTTPStatus.NOT_IMPLEMENTED
            assert "not an action policy" in _error_message(response)


# ---------------------------------------------------------------------------
# A session: open, steps, status, delete
# ---------------------------------------------------------------------------


def test_a_session_maps_onto_the_offline_session_calls(policy, clock):
    client, fake = policy
    response = client.post(
        SESSIONS,
        json={"settings": {"seed": 7, "num_inference_steps": 3, "guidance_scale_action": 1.5}},
    )
    assert response.status_code == HTTPStatus.CREATED, response.text
    session = response.json()
    session_id = session["id"]
    assert session_id.startswith("as_")
    # Opened at wall time 1000.75 with a 60 s idle timeout.
    assert (session.pop("created_at"), session.pop("expires_at")) == (1000, 1060)
    assert session == {
        "id": session_id,
        "object": "action.session",
        "model": "fake-policy",
        "status": "idle",
        "steps": 0,
        "idle_timeout_s": 60.0,
        "settings": {"seed": 7, "num_inference_steps": 3, "guidance_scale_action": 1.5},
        "meta": META,
    }
    # The open is VisualGen.open_action_session with the settings as params.
    ((opened_id, settings),) = fake.opened
    assert opened_id == session_id
    assert (settings.seed, settings.num_inference_steps) == (7, 3)
    assert settings.extra_params == {"guidance_scale_action": 1.5}

    observation = _observation(frames=25)
    response = _step(client, session_id, _step_body(observation, return_video=True))
    assert response.status_code == HTTPStatus.OK, response.content
    assert response.headers["content-type"] == "application/msgpack"
    # A step is VisualGen.generate with the settings, its parameters, its observation
    # and the session's id.
    prompt, params = fake.calls[-1]
    assert prompt == TASK
    assert (params.seed, params.num_inference_steps, params.guidance_scale) == (7, 3, None)
    assert set(params.extra_params) == {
        "images",
        "state",
        "session_id",
        "guidance_scale_action",
        "return_video",
    }
    assert params.extra_params["session_id"] == session_id
    assert params.extra_params["guidance_scale_action"] == 1.5
    assert params.extra_params["return_video"] is True
    for view in ("exterior", "wrist"):
        np.testing.assert_array_equal(
            params.extra_params["images"][view], observation["images"][view]
        )
    np.testing.assert_array_equal(params.extra_params["state"], observation["state"])

    out = unpack_msgpack(response.content)
    assert out["object"] == "action.step"
    assert out["id"].startswith("astep_")
    assert (out["session_id"], out["index"], out["model"]) == (session_id, 0, "fake-policy")
    assert out["action"].dtype == np.float32 and out["action"].shape == (4, 3)
    # The predicted video is one frame stack [T, H, W, 3].
    assert out["video"].shape == (2, 4, 4, 3)
    assert out["extras"] == {"commands": [{"row": row} for row in range(4)]}
    timings = out["timings"]
    assert timings["policy_ms"] == pytest.approx(250.0)
    assert timings["denoise_ms"] == pytest.approx(125.0)
    assert timings["total_ms"] >= 0.0
    assert "generation;dur=250.000000" in response.headers[SERVER_TIMING_HEADER]

    clock[0] += 10.0
    second = unpack_msgpack(_step(client, session_id).content)
    assert second["index"] == 1 and "video" not in second
    clock[0] += 5.0
    status = client.get(f"{SESSIONS}/{session_id}").json()
    assert (status["status"], status["steps"]) == ("idle", 2)
    # 5 s idle since the second step: 55 s left.
    assert status["expires_at"] == 1055
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 1

    response = client.delete(f"{SESSIONS}/{session_id}")
    assert response.status_code == HTTPStatus.NO_CONTENT and response.content == b""
    assert fake.closed == [session_id]
    for response in (
        client.get(f"{SESSIONS}/{session_id}"),
        _step(client, session_id),
        client.delete(f"{SESSIONS}/{session_id}"),
    ):
        assert response.status_code == HTTPStatus.NOT_FOUND
        assert f"Action session {session_id} not found" in _error_message(response)
    assert len(fake.calls) == 2 and fake.closed == [session_id]


def test_a_session_draws_its_seed_once_and_every_step_uses_it(policy):
    client, fake = policy
    response = client.post(SESSIONS, content=pack_msgpack({}), headers=MSGPACK_HEADERS)
    assert response.status_code == HTTPStatus.CREATED, response.text
    session = response.json()
    seed = session["settings"]["seed"]
    assert isinstance(seed, int) and fake.opened[0][1].seed == seed
    for _ in range(2):
        assert _step(client, session["id"]).status_code == HTTPStatus.OK
    assert [params.seed for _, params in fake.calls] == [seed, seed]


def test_json_step_takes_and_returns_nested_lists(policy):
    client, fake = policy
    session_id = _open(client)
    body = {
        "task": TASK,
        "observation": {
            "images": {"exterior": [[[[0, 0, 0]]]], "wrist": [[[[255, 128, 0]]]]},
            "state": [POSE],
        },
        "parameters": {"num_inference_steps": 3, "guidance_scale": 1.0},
    }
    response = client.post(f"{SESSIONS}/{session_id}/steps", json=body)
    assert response.status_code == HTTPStatus.OK, response.text
    assert response.headers["content-type"] == "application/json"

    _, params = fake.calls[-1]
    assert (params.num_inference_steps, params.guidance_scale) == (3, 1.0)
    wrist = params.extra_params["images"]["wrist"]
    assert wrist.dtype == np.uint8 and wrist.tolist() == [[[[255, 128, 0]]]]
    assert params.extra_params["state"].shape == (1, 8)
    assert response.json()["action"] == [[0.0] * 3] * 4


def test_response_options_and_msgpack_negotiation(policy):
    client, _ = policy
    session_id = _open(client)
    body = {**_step_body(return_video=True), "output_format": "list", "return_timing": False}
    response = _step(client, session_id, body)
    assert response.status_code == HTTPStatus.OK, response.content
    out = msgpack.unpackb(response.content)
    assert "timings" not in out
    assert out["action"] == [[0.0] * 3] * 4
    assert np.asarray(out["video"]).shape == (2, 4, 4, 3)

    # A JSON step that accepts msgpack gets msgpack.
    json_body = {
        "observation": {"images": {"exterior": [[[[0, 0, 0]]]], "wrist": [[[[0, 0, 0]]]]}},
    }
    response = client.post(
        f"{SESSIONS}/{session_id}/steps", json=json_body, headers={"Accept": "application/msgpack"}
    )
    assert response.status_code == HTTPStatus.OK, response.content
    assert response.headers["content-type"] == "application/msgpack"
    assert isinstance(unpack_msgpack(response.content)["action"], np.ndarray)


def test_scripted_outputs_are_encoded_for_the_wire(policy):
    client, fake = policy
    session_id = _open(client)
    fake.script(
        VisualGenOutput(
            action=torch.arange(6, dtype=torch.float64).reshape(2, 3),
            extras={"commands": [{"pose": torch.ones(2, dtype=torch.bfloat16)}]},
            metrics=VisualGenMetrics(generation=0.5),
        )
    )
    response = _step(client, session_id)
    assert response.status_code == HTTPStatus.OK, response.content
    out = unpack_msgpack(response.content)
    # Unbatched actions are one chunk, and every chunk is float32 on the wire.
    assert out["action"].dtype == np.float32 and out["action"].tolist() == [[0, 1, 2], [3, 4, 5]]
    pose = out["extras"]["commands"][0]["pose"]
    assert pose.dtype == np.float32 and pose.tolist() == [1.0, 1.0]


def test_a_session_meta_comes_from_the_pipeline_and_may_have_no_actions(policy):
    client, fake = policy
    fake.script_open(VIDEO_ONLY_SPEC)
    response = client.post(SESSIONS, json={})
    assert response.status_code == HTTPStatus.CREATED, response.text
    session = response.json()
    assert session["meta"] == {**META, "action_horizon": None, "action_dim": None}

    video = torch.zeros(1, 2, 4, 4, 3, dtype=torch.uint8)
    fake.script(VisualGenOutput(video=video, metrics=VisualGenMetrics(generation=0.1)))
    response = _step(client, session["id"], _step_body(return_video=True))
    assert response.status_code == HTTPStatus.OK, response.content
    out = unpack_msgpack(response.content)
    assert "action" not in out and out["video"].shape == (2, 4, 4, 3)

    # A session that declares actions must get them. The engine ran the step, so the
    # session is ended rather than left ahead of what its client received.
    session_id = _open(client)
    fake.script(VisualGenOutput(video=video, metrics=VisualGenMetrics()))
    response = _step(client, session_id)
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert "Step 0 of action session" in _error_message(response)
    assert "the session was ended" in _error_message(response)
    assert client.get(f"{SESSIONS}/{session_id}").status_code == HTTPStatus.NOT_FOUND
    assert session_id in fake.closed


# ---------------------------------------------------------------------------
# Session rules: the limit, the idle timeout, one step at a time
# ---------------------------------------------------------------------------


def test_opening_beyond_max_sessions_answers_429(policy):
    client, fake = policy
    first, _ = _open(client), _open(client)
    response = client.post(SESSIONS, json={})
    assert response.status_code == HTTPStatus.TOO_MANY_REQUESTS
    assert "2 action sessions are open" in _error_message(response)
    assert len(fake.opened) == 2

    assert client.delete(f"{SESSIONS}/{first}").status_code == HTTPStatus.NO_CONTENT
    _open(client)
    assert len(fake.opened) == 3


def test_an_idle_session_times_out_and_its_state_is_freed(policy, clock):
    client, fake = policy
    idle, busy = _open(client), _open(client)
    clock[0] += 50.0
    assert _step(client, busy).status_code == HTTPStatus.OK
    clock[0] += 11.0  # idle: 61 s without a step; busy: 11 s since its step
    response = client.get(f"{SESSIONS}/{idle}")
    assert response.status_code == HTTPStatus.NOT_FOUND
    assert "timed out" in _error_message(response)
    assert client.get(f"{SESSIONS}/{busy}").status_code == HTTPStatus.OK
    # The pipeline closes the expired session in the background.
    deadline = time.monotonic() + 10
    while idle not in fake.closed and time.monotonic() < deadline:
        client.get(METADATA)
    assert fake.closed == [idle]
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 1


@pytest.mark.parametrize("timeout_s", [5.0, 120.0])
def test_a_session_times_out_by_its_own_timeout(policy, clock, timeout_s):
    """The metadata's timeout is the default; an opened session's own one applies to it."""
    client, fake = policy
    fake.script_open(FAKE_POLICY_SPEC.model_copy(update={"session_idle_timeout_s": timeout_s}))
    session_id = _open(client)
    assert client.get(METADATA).json()["sessions"]["idle_timeout_s"] == 60.0
    assert client.get(f"{SESSIONS}/{session_id}").json()["idle_timeout_s"] == timeout_s
    if timeout_s < 60.0:
        clock[0] += timeout_s
        assert client.get(f"{SESSIONS}/{session_id}").status_code == HTTPStatus.NOT_FOUND
    else:
        clock[0] += 61.0
        assert client.get(f"{SESSIONS}/{session_id}").status_code == HTTPStatus.OK
        clock[0] += 59.0
        assert client.get(f"{SESSIONS}/{session_id}").status_code == HTTPStatus.NOT_FOUND
    # Its state is freed in the background.
    deadline = time.monotonic() + 10
    while session_id not in fake.closed and time.monotonic() < deadline:
        client.get(METADATA)
    assert fake.closed == [session_id]


def test_pending_opens_hold_their_places(policy):
    client, fake = policy
    gated = [GatedResult(FAKE_POLICY_SPEC), GatedResult(ValueError("no such robot"))]
    for result in gated:
        fake.script_open(result)
    with ThreadPoolExecutor(max_workers=2) as pool:
        opening = [pool.submit(client.post, SESSIONS, json={}) for _ in gated]
        for result in gated:
            assert result.started.wait(30)
        # Both places are taken while the opens run on the workers.
        response = client.post(SESSIONS, json={})
        assert response.status_code == HTTPStatus.TOO_MANY_REQUESTS
        assert len(fake.opened) == 2
        for result in gated:
            result.release()
        statuses = sorted(future.result(30).status_code for future in opening)
    assert statuses == [HTTPStatus.CREATED, HTTPStatus.BAD_REQUEST]
    # The refused open gave its place back.
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 1
    _open(client)


def test_an_open_that_changes_the_inputs_is_refused(policy):
    """A session observes what the policy declares; the server's executor enforces it."""
    client, fake = policy
    fake.script_open(ValueError("the session's settings change its inputs (camera_keys)"))
    response = client.post(SESSIONS, json={})
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert "change its inputs" in _error_message(response)
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 0
    assert fake.closed == []


def test_an_overlapping_step_answers_409_and_delete_waits_for_the_running_step(policy):
    client, fake = policy
    session_id = _open(client)
    gated = GatedResult(
        VisualGenOutput(action=torch.zeros(1, 4, 3), metrics=VisualGenMetrics(generation=0.1))
    )
    fake.script(gated)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(_step, client, session_id)
        assert gated.started.wait(30)
        assert client.get(f"{SESSIONS}/{session_id}").json()["status"] == "running"
        response = _step(client, session_id)
        assert response.status_code == HTTPStatus.CONFLICT
        assert "is running a step" in _error_message(response)

        deleting = pool.submit(client.delete, f"{SESSIONS}/{session_id}")
        deadline = time.monotonic() + 30
        while client.get(f"{SESSIONS}/{session_id}").status_code != HTTPStatus.NOT_FOUND:
            assert time.monotonic() < deadline, "the delete never took the session out"
        # Out of the table, but its state is freed only after the running step.
        assert fake.closed == []
        gated.release()
        assert running.result(30).status_code == HTTPStatus.OK
        assert deleting.result(30).status_code == HTTPStatus.NO_CONTENT
    assert fake.closed == [session_id]
    assert len(fake.calls) == 1


def test_a_deleted_session_keeps_its_place_until_its_state_is_freed(policy, monkeypatch):
    client, fake = policy
    full = threading.Event()
    room_for_one_more = serving.ActionServing._room_for_one_more

    async def checked(self, spec):
        if self._places_taken() >= spec.max_sessions:
            full.set()  # an open reached the capacity check with every place taken
        return await room_for_one_more(self, spec)

    monkeypatch.setattr(serving.ActionServing, "_room_for_one_more", checked)
    first, _ = _open(client), _open(client)
    gated = GatedResult(
        VisualGenOutput(action=torch.zeros(1, 4, 3), metrics=VisualGenMetrics(generation=0.1))
    )
    fake.script(gated)
    with ThreadPoolExecutor(max_workers=3) as pool:
        running = pool.submit(_step, client, first)
        assert gated.started.wait(30)
        deleting = pool.submit(client.delete, f"{SESSIONS}/{first}")
        deadline = time.monotonic() + 30
        while client.get(f"{SESSIONS}/{first}").status_code != HTTPStatus.NOT_FOUND:
            assert time.monotonic() < deadline, "the delete never took the session out"
        # The deleted session's episode is still on the workers: a new open waits for
        # its release instead of reaching a full pipeline.
        opening = pool.submit(client.post, SESSIONS, json={})
        assert full.wait(30), "the open never reached the capacity check"
        assert not opening.done() and len(fake.opened) == 2
        assert client.get(METADATA).json()["sessions"]["open_sessions"] == 2
        gated.release()
        assert running.result(30).status_code == HTTPStatus.OK
        assert deleting.result(30).status_code == HTTPStatus.NO_CONTENT
        response = opening.result(30)
    assert response.status_code == HTTPStatus.CREATED, response.text
    # Freed before the next one opened.
    assert fake.events.index(("close", first)) < fake.events.index(("open", response.json()["id"]))


def test_a_failed_close_keeps_the_place_until_a_retry_frees_it(policy):
    client, fake = policy
    first, _ = _open(client), _open(client)
    # The DELETE's close fails, and so does the retry the next request makes.
    for _ in range(2):
        fake.script_close(RuntimeError("worker unreachable"))
    response = client.delete(f"{SESSIONS}/{first}")
    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert "freeing its state failed: worker unreachable" in _error_message(response)
    assert "send DELETE again" in _error_message(response)
    # Its place stays taken, and the session is gone for steps.
    assert client.post(SESSIONS, json={}).status_code == HTTPStatus.TOO_MANY_REQUESTS
    assert _step(client, first).status_code == HTTPStatus.NOT_FOUND
    # A later request's retry frees it.
    deadline = time.monotonic() + 10
    while first not in fake.closed and time.monotonic() < deadline:
        client.get(METADATA)
    assert fake.closed == [first]
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 1
    _open(client)


def test_delete_retries_a_failed_close(policy):
    client, fake = policy
    session_id = _open(client)
    fake.script_close(RuntimeError("worker unreachable"))
    assert client.delete(f"{SESSIONS}/{session_id}").status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert client.delete(f"{SESSIONS}/{session_id}").status_code == HTTPStatus.NO_CONTENT
    assert fake.closed == [session_id]
    assert client.delete(f"{SESSIONS}/{session_id}").status_code == HTTPStatus.NOT_FOUND


def test_a_step_cannot_change_the_session_seed(policy):
    client, fake = policy
    session_id = _open(client, seed=7)
    response = _step(client, session_id, _step_body(seed=8))
    assert response.status_code == HTTPStatus.BAD_REQUEST, response.content
    assert "seed is fixed when it opens (7)" in _error_message(response)
    assert fake.calls == []
    # Repeating it is fine.
    assert _step(client, session_id, _step_body(seed=7)).status_code == HTTPStatus.OK
    assert fake.calls[-1][1].seed == 7


def test_msgpack_settings_are_reported_as_json(policy):
    client, fake = policy
    body = {"settings": {"seed": np.int64(5), "num_inference_steps": np.int64(4)}}
    response = client.post(SESSIONS, content=pack_msgpack(body), headers=MSGPACK_HEADERS)
    assert response.status_code == HTTPStatus.CREATED, response.text
    assert response.json()["settings"] == {"seed": 5, "num_inference_steps": 4}
    session_id = response.json()["id"]
    assert client.get(f"{SESSIONS}/{session_id}").json()["settings"]["seed"] == 5
    # A value the parameters refuse is a 400 before anything opens.
    body = {"settings": {"guidance_scale_action": np.float32(1.5)}}
    response = client.post(SESSIONS, content=pack_msgpack(body), headers=MSGPACK_HEADERS)
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert len(fake.opened) == 1


def test_openapi_documents_the_bodies_and_status_codes(policy):
    client, _ = policy
    paths = client.get("/openapi.json").json()["paths"]
    create = paths[SESSIONS]["post"]
    assert "201" in create["responses"] and "429" in create["responses"]
    body = create["requestBody"]["content"]
    assert set(body) == {"application/json", "application/msgpack"}
    assert "settings" in body["application/json"]["schema"]["properties"]
    assert "204" in paths[f"{SESSIONS}/{{session_id}}"]["delete"]["responses"]
    step = paths[f"{SESSIONS}/{{session_id}}/steps"]["post"]
    step_schema = step["requestBody"]["content"]["application/msgpack"]["schema"]
    assert {"task", "observation", "parameters"} <= set(step_schema["properties"])
    assert "$defs" not in json.dumps(step_schema)
    assert {"404", "409"} <= set(step["responses"])


# ---------------------------------------------------------------------------
# Work on the workers finishes when its request is cancelled
# ---------------------------------------------------------------------------


class _Request:
    """The parts of a Starlette request the action handlers read."""

    def __init__(self, body: dict) -> None:
        self._body = pack_msgpack(body)
        self.headers = {"content-type": "application/msgpack", "accept": "application/msgpack"}
        self.state = SimpleNamespace(server_arrival_time=0.0)

    async def body(self) -> bytes:
        return self._body


def _serving(fake) -> serving.ActionServing:
    return serving.ActionServing(
        generator=fake,
        model="fake-policy",
        clock=SimpleNamespace(now=lambda: 0.0),
        create_error_response=lambda message, err_type, status_code: Response(
            content=message, status_code=status_code
        ),
    )


async def _cancel_once_started(coro, gated: GatedResult, timeout: float = 30.0) -> None:
    """Cancel a handler while it waits on ``gated``.

    Fails instead of hanging when the handler returns before it reaches the gate, or does
    not reach it within ``timeout`` seconds; the handler is cancelled and awaited either way.
    """
    task = asyncio.ensure_future(coro)
    deadline = time.monotonic() + timeout
    while not gated.started.is_set():
        await asyncio.wait({task}, timeout=0.01)
        if task.done():
            outcome = task.exception() or task.result()
            pytest.fail(f"the handler finished before it reached the generator: {outcome!r}")
        if time.monotonic() > deadline:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            pytest.fail(f"the handler did not reach the generator within {timeout} s")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def _settle(routes: serving.ActionServing, timeout: float = 30.0) -> None:
    """Wait for the work the handlers left running; fail instead of hanging after ``timeout``."""
    left = await routes.settle(timeout)
    assert left == 0, f"{left} action session task(s) still running after {timeout} s"


def test_a_cancelled_open_is_closed_once_it_opens():
    fake = FakeActionPolicy()
    routes = _serving(fake)

    async def scenario():
        gated = GatedResult(FAKE_POLICY_SPEC)
        fake.script_open(gated)
        await _cancel_once_started(routes.create_session(_Request({})), gated)
        # The open is still running on the workers, and holds its place.
        assert routes._places_taken() == 1
        gated.release()
        await _settle(routes)

    asyncio.run(scenario())
    ((session_id, _),) = fake.opened
    # Opened for nobody, then closed, and its place given back.
    assert fake.closed == [session_id] and fake.open_sessions == set()
    assert routes._places_taken() == 0 and routes._sessions == {}


def test_a_cancelled_open_keeps_its_place_until_its_close_succeeds():
    """The close after an open nobody received fails: the next action request retries it."""
    fake = FakeActionPolicy()
    routes = _serving(fake)

    async def scenario():
        gated = GatedResult(FAKE_POLICY_SPEC)
        fake.script_open(gated)
        fake.script_close(RuntimeError("worker unreachable"))
        await _cancel_once_started(routes.create_session(_Request({})), gated)
        gated.release()
        await _settle(routes)
        ((session_id, _),) = fake.opened
        # The workers may still hold the session: its place stays taken.
        assert fake.closed == [] and session_id in routes._releasing
        assert routes._places_taken() == 1
        await routes.metadata()
        await _settle(routes)
        return session_id

    session_id = asyncio.run(scenario())
    assert fake.closed == [session_id] and routes._places_taken() == 0


def test_an_open_that_left_its_session_open_is_closed():
    """The workers refused the open but could not close the session again: the server does."""
    fake = FakeActionPolicy()
    routes = _serving(fake)
    refusal = ValueError("rank 1: no such robot; closing the session again also failed")
    setattr(refusal, "session_left_open", True)
    fake.script_open(refusal)

    async def scenario():
        response = await routes.create_session(_Request({}))
        await _settle(routes)
        return response

    response = asyncio.run(scenario())
    assert response.status_code == HTTPStatus.BAD_REQUEST
    ((session_id, _),) = fake.opened
    assert fake.closed == [session_id] and routes._places_taken() == 0


def test_settle_waits_for_the_close_of_an_open_whose_client_left():
    fake = FakeActionPolicy()
    routes = _serving(fake)

    async def scenario():
        gated = GatedResult(FAKE_POLICY_SPEC)
        fake.script_open(gated)
        await _cancel_once_started(routes.create_session(_Request({})), gated)
        settling = asyncio.ensure_future(routes.settle(30))
        # The open is still running on the workers, so settling cannot finish yet.
        done, _ = await asyncio.wait({settling}, timeout=0.05)
        assert not done
        gated.release()
        return await settling

    assert asyncio.run(scenario()) == 0
    ((session_id, _),) = fake.opened
    assert fake.closed == [session_id] and routes._places_taken() == 0


def test_settle_cancels_the_work_still_running_at_its_deadline():
    fake = FakeActionPolicy()
    routes = _serving(fake)
    gated = GatedResult(FAKE_POLICY_SPEC, gate_timeout_s=10)

    async def scenario():
        fake.script_open(gated)
        await _cancel_once_started(routes.create_session(_Request({})), gated)
        left = await routes.settle(0.05)
        gated.release()  # ends the fake's waiting thread
        return left

    assert asyncio.run(scenario()) == 1
    assert routes._background == set() and fake.closed == []


def test_shutdown_settles_action_sessions_before_the_generator(tmp_path, monkeypatch):
    with isolated_serve_env(tmp_path) as env:
        server = env.build_openai_server(
            AggConfig(role=ServerRole.VISUAL_GEN, model_name="fake-policy", visual_gen_policy=True)
        )
        order = []

        async def settle(timeout):
            order.append(("settle", timeout))
            return 0

        monkeypatch.setattr(server.app.state.visual_gen_serving_actions, "settle", settle)
        monkeypatch.setattr(server.generator, "shutdown", lambda: order.append(("shutdown", None)))

        async def run_lifespan():
            async with server.app.router.lifespan_context(server.app):
                pass

        asyncio.run(run_lifespan())
        assert order == [("settle", server.graceful_shutdown_timeout), ("shutdown", None)]


def test_a_cancelled_step_still_counts_and_holds_the_session_until_it_returns():
    fake = FakeActionPolicy()
    routes = _serving(fake)

    async def scenario():
        response = await routes.create_session(_Request({}))
        session_id = json.loads(response.body)["id"]
        gated = GatedResult(
            VisualGenOutput(action=torch.zeros(1, 4, 3), metrics=VisualGenMetrics(generation=0.1))
        )
        fake.script(gated)
        cancelled = _cancel_once_started(routes.step(session_id, _Request(_step_body())), gated)
        await cancelled
        # The step is still running for the session: the next one is refused.
        refused = await routes.step(session_id, _Request(_step_body()))
        assert refused.status_code == HTTPStatus.CONFLICT
        gated.release()
        await _settle(routes)
        answered = await routes.step(session_id, _Request(_step_body()))
        assert answered.status_code == HTTPStatus.OK
        return session_id, unpack_msgpack(answered.body)["index"]

    session_id, index = asyncio.run(scenario())
    # The cancelled step ran and counted; the next step continues after it.
    assert index == 1 and len(fake.calls) == 2
    assert routes._sessions[session_id].steps == 2


def test_a_cancelled_delete_still_frees_the_session():
    fake = FakeActionPolicy()
    routes = _serving(fake)

    async def scenario():
        response = await routes.create_session(_Request({}))
        session_id = json.loads(response.body)["id"]
        gated = GatedResult(None)
        fake.script_close(gated)
        await _cancel_once_started(routes.delete_session(session_id), gated)
        gated.release()
        await _settle(routes)
        return session_id

    session_id = asyncio.run(scenario())
    assert session_id not in routes._sessions and routes._places_taken() == 0


def test_the_log_does_not_reuse_session_ids():
    assert serving._ref("as_0123456789abcdef0123456789abcdef") == "as_012345…"


# ---------------------------------------------------------------------------
# Rejected requests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body, status, message",
    [
        (
            {"settings": {}, "ttl": 5},
            422,
            "Unknown request field 'ttl'. Send the session's parameters in 'settings'.",
        ),
        ({"settings": {"seed": "abc"}}, 422, "seed"),
        ({"settings": {"cfg_scale": 2.0}}, 400, "Unknown extra_params ['cfg_scale']"),
        ({"settings": {"session_id": "mine"}}, 400, "the server names the session"),
        ({"settings": {"images": {}}}, 400, "send it in each step's observation"),
        ({"settings": {"image_reference": "x.png"}}, 400, "not accepted by the action routes"),
    ],
    ids=["unknown-field", "bad-seed", "unknown-parameter", "session-id", "observation", "media"],
)
def test_invalid_sessions_are_rejected_before_opening(policy, body, status, message):
    client, fake = policy
    response = client.post(SESSIONS, json=body)
    assert response.status_code == status, response.content
    assert message in _error_message(response)
    assert fake.opened == []


def _without_wrist():
    observation = _observation()
    del observation["images"]["wrist"]
    return observation


@pytest.mark.parametrize(
    "body, status, message",
    [
        (
            {**_step_body(), "stream": True},
            422,
            "Unknown request field 'stream'. Send observation keys in 'observation'",
        ),
        ({**_step_body(), "observation": [1]}, 422, "observation"),
        (_step_body(seed="abc"), 422, "seed"),
        (_step_body(_without_wrist()), 400, "missing ['wrist']"),
        (
            _step_body({**_observation(), "state": np.zeros((1, 2), dtype=np.float32)}),
            400,
            "expected state rows [T, 8]",
        ),
        (_step_body(cfg_scale=2.0), 400, "Unknown extra_params ['cfg_scale']"),
        (_step_body({**_observation(), "seed": 3}, seed=4), 400, "set both in observation"),
        (_step_body(image_reference="x.png"), 400, "not accepted by the action routes"),
        (_step_body({**_observation(), "session_id": "other"}), 400, "set by the server"),
    ],
    ids=[
        "unknown-field",
        "observation-not-a-map",
        "bad-seed",
        "missing-camera",
        "bad-state",
        "unknown-parameter",
        "duplicate-key",
        "media-reference",
        "session-id",
    ],
)
def test_invalid_steps_are_rejected_before_generation(policy, body, status, message):
    client, fake = policy
    session_id = _open(client)
    response = _step(client, session_id, body)
    assert response.status_code == status, response.content
    assert message in _error_message(response)
    assert fake.calls == []
    # The session survives a rejected step.
    assert client.get(f"{SESSIONS}/{session_id}").json()["steps"] == 0


@pytest.mark.parametrize(
    "content, headers, status, message",
    [
        (b"\xc1", {"Content-Type": "application/msgpack"}, 400, "not valid msgpack"),
        (b"[1, 2]", {"Content-Type": "application/json"}, 422, "valid dictionary"),
        (b"{", {"Content-Type": "application/json"}, 400, ""),
        (
            b"--x\r\n\r\n--x--\r\n",
            {"Content-Type": "multipart/form-data; boundary=x"},
            400,
            "not multipart/form-data",
        ),
    ],
    ids=["bad-msgpack", "not-an-object", "bad-json", "multipart"],
)
def test_undecodable_bodies_are_rejected(policy, content, headers, status, message):
    client, fake = policy
    session_id = _open(client)
    for path in (SESSIONS, f"{SESSIONS}/{session_id}/steps"):
        response = client.post(path, content=content, headers=headers)
        assert response.status_code == status, (path, response.content)
        assert message in _error_message(response)
    assert len(fake.opened) == 1 and fake.calls == []


# ---------------------------------------------------------------------------
# Engine-side failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result, status",
    [
        (ValueError("Generation failed: the episode has no context"), 400),
        (MemoryError("Generation failed: out of memory"), 503),
        (RuntimeError("Generation failed: worker died"), 500),
    ],
    ids=["client", "capacity", "server"],
)
def test_engine_failures_map_to_their_status(policy, result, status):
    client, fake = policy
    session_id = _open(client)
    fake.script(result)
    response = _step(client, session_id)
    assert response.status_code == status, response.content
    # A client or capacity error says why; a server error points to the server log.
    expected = "failed on the server; the server log has" if status == 500 else str(result)
    assert expected in _error_message(response)
    # A failed step leaves the session open, and it did not count.
    status_body = client.get(f"{SESSIONS}/{session_id}").json()
    assert (status_body["status"], status_body["steps"]) == ("idle", 0)

    fake.script_open(result)
    response = client.post(SESSIONS, json={})
    assert response.status_code == status, response.content
    assert expected in _error_message(response)
    # A failed open holds no place in the session limit.
    assert client.get(METADATA).json()["sessions"]["open_sessions"] == 1
    _open(client)


# ---------------------------------------------------------------------------
# The fake itself
# ---------------------------------------------------------------------------


def test_the_gated_result_fails_when_it_is_never_released():
    released = GatedResult("done", gate_timeout_s=5.0)
    released.release()
    assert asyncio.run(released.aresult()) == "done"
    stuck = GatedResult("done", gate_timeout_s=0.01)
    with pytest.raises(TimeoutError, match="not released within 0.01 s"):
        asyncio.run(stuck.aresult())
    assert stuck.started.is_set()


def test_fake_action_policy_validates_and_replays_like_the_engine():
    fake = FakeActionPolicy()
    assert fake.action_policy_spec is FAKE_POLICY_SPEC
    with pytest.raises(ValueError, match="Unknown extra_params"):
        fake.generate_async("t", VisualGenParams(extra_params={"nope": 1}))
    with pytest.raises(ValueError, match="images"):
        fake.generate_async("t", VisualGenParams(extra_params={"images": {"exterior": 1}}))
    with pytest.raises(ValueError, match="Unknown extra_params"):
        fake.open_action_session_async("s", VisualGenParams(extra_params={"nope": 1}))
    assert fake.calls == [] and fake.opened == []

    scripted = VisualGenOutput(request_id=41)
    fake.script(scripted)
    assert fake.generate_async("first", VisualGenParams()).result() is scripted
    default = fake.generate_async("second", VisualGenParams()).result()
    assert default.action.shape == (1, 4, 3) and default.video is None
    with_video = fake.generate_async(
        "third", VisualGenParams(extra_params={"return_video": True})
    ).result()
    assert with_video.video.shape == (1, 2, 4, 4, 3)
    assert [prompt for prompt, _ in fake.calls] == ["first", "second", "third"]

    in_session = VisualGenParams(extra_params={"session_id": "s"})
    with pytest.raises(ValueError, match="no open session 's'"):
        fake.generate_async("t", in_session).result()
    assert fake.open_action_session_async("s").result() is FAKE_POLICY_SPEC
    assert fake.generate_async("t", in_session).result().action is not None
    assert fake.close_action_session_async("s").result() is None
    assert fake.open_sessions == set() and fake.closed == ["s"]
    fake.shutdown()
    assert fake.executor is None
