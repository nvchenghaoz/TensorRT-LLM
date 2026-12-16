# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from runwayml/praxis-1-oss via sgl-project/sglang PR 49872 (Apache-2.0).
"""The Praxis-1 session table: explicit open and close, a hard limit and concurrent access (CPU)."""

import threading

import pytest

from tensorrt_llm._torch.visual_gen.modeling_v2.models.praxis.policy.sessions import (
    MAX_SESSIONS,
    SessionExistsError,
    SessionTable,
    SessionTableFullError,
)

pytestmark = pytest.mark.cpu_only


def test_sessions_open_and_close_explicitly() -> None:
    assert MAX_SESSIONS == 32
    table: SessionTable[str] = SessionTable(max_sessions=2)
    assert table.max_sessions == 2
    table.open(session_id="a", episode="A")
    table.open(session_id="b", episode="B")
    assert table.get(session_id="a") == "A" and "b" in table and len(table) == 2
    assert table.get(session_id="c") is None

    # A full table refuses rather than dropping a session, and an open id is not reused.
    with pytest.raises(SessionTableFullError, match="at most 2 open sessions"):
        table.open(session_id="c", episode="C")
    assert table.close(session_id="a") == "A"
    with pytest.raises(SessionExistsError, match="'b' is already open"):
        table.open(session_id="b", episode="B2")
    table.open(session_id="c", episode="C")
    assert table.get(session_id="b") == "B" and table.get(session_id="c") == "C"

    assert table.close(session_id="a") is None
    assert "a" not in table and len(table) == 2
    with pytest.raises(ValueError, match="max_sessions"):
        SessionTable(max_sessions=0)


def test_concurrent_opens_fill_the_table_exactly() -> None:
    table: SessionTable[object] = SessionTable(max_sessions=8)
    contenders = 32
    start = threading.Barrier(contenders, timeout=60)
    # Every contender tries one id once and keeps what it opens; nothing closes.
    winners: list[str] = []
    refused: list[str] = []
    errors: list[BaseException] = []

    def contend(session_id: str) -> None:
        try:
            start.wait()
            table.open(session_id=session_id, episode=object())
        except SessionTableFullError:
            refused.append(session_id)
        except BaseException as error:  # noqa: BLE001 - reported by the main thread
            errors.append(error)
        else:
            winners.append(session_id)

    threads = [threading.Thread(target=contend, args=(f"session-{k}",)) for k in range(contenders)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads)
    assert not errors, errors
    # Eight opens won, every other one hit the limit, and the table holds exactly the winners.
    assert len(winners) == 8 and len(refused) == contenders - 8
    assert len(table) == 8 and all(session_id in table for session_id in winners)
