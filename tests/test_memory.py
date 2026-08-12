
import sqlite3

import pytest

from callmind.brain.memory import MemoryStore


@pytest.fixture
def store(tmp_path):
    db = tmp_path / "test.db"
    return MemoryStore(str(db))


def test_journal_mode_is_wal(store):
    # Concurrent calls + admin writes must not block on each other. WAL mode
    # gives readers (admin /analytics, session list) a consistent snapshot
    # while a writer (live call session) is mid-transaction.
    with sqlite3.connect(store.db_path) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"


def test_busy_timeout_set(store):
    # A long busy timeout lets a write transaction wait briefly instead of
    # immediately raising "database is locked" under modest concurrency.
    # CR-NEW-4: query the pragma through the store's connection, not a
    # fresh sqlite3.connect() — the previous version measured SQLite's
    # Python default (5000ms), not what MemoryStore actually configures.
    # CR-3-5: assert the configured value (5000), not `>= 1000` — the
    # latter is true even when the store sets nothing.
    with store._connect() as conn:
        busy_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert busy_ms == 5000, (
        f"MemoryStore must set busy_timeout=5000 explicitly; got {busy_ms}ms. "
        f"CR-3-5 regression: a weak assertion (>=1000) would let a drop "
        f"back to Python's default pass silently."
    )


def test_memory_store_configures_busy_timeout():
    # CR-NEW-4: the store's _connect must set an explicit busy_timeout
    # so the test above measures the store's contract, not Python's
    # default. Without this, a regression that drops the pragma leaves
    # the test passing accidentally.
    # CR-3-5: monkeypatch sqlite3.connect with timeout=0 to defeat
    # Python's default 5000ms so the assertion truly checks the
    # store's contract.
    import sqlite3 as real_sqlite3
    import tempfile
    import unittest.mock

    from callmind.brain.memory import MemoryStore

    real_connect = real_sqlite3.connect
    calls: list[int] = []

    def _connect_with_zero_timeout(path, *args, **kw):
        kw.setdefault("timeout", 0)
        calls.append(kw.get("timeout"))
        return real_connect(path, *args, **kw)

    with tempfile.TemporaryDirectory() as d, unittest.mock.patch.object(
        real_sqlite3, "connect", _connect_with_zero_timeout
    ):
        store = MemoryStore(f"{d}/test.db")
        with store._connect() as conn:
            busy_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert busy_ms == 5000, (
            f"MemoryStore._connect must set busy_timeout=5000 explicitly; "
            f"got {busy_ms}ms even with sqlite3.connect(timeout=0)"
        )
        assert calls and calls[0] == 0, (
            "The test must force sqlite3.connect timeout=0 to verify the "
            "store's explicit configuration, not Python's default 5000ms."
        )


def test_start_and_append(store):
    store.start_conversation("c1", business_id="b1", caller_phone="+15551111111")
    store.append_message("c1", "user", "hi")
    store.append_message("c1", "assistant", "hello there")
    store.append_message("c1", "user", "how are you?")


def test_recent_messages_excludes_other_business(store):
    store.start_conversation("c1", "b1", "+15551111111")
    store.append_message("c1", "user", "alpha")
    store.start_conversation("c2", "b2", "+15551111111")
    store.append_message("c2", "user", "beta")

    recent = store.load_recent("b1", "+15551111111", limit=10)
    contents = [c for _, c in recent]
    assert "alpha" in contents
    assert "beta" not in contents


def test_recent_messages_no_phone(store):
    assert store.load_recent("b1", None, limit=10) == []


def test_end_conversation(store):
    store.start_conversation("c1", "b1", "+15551111111")
    store.end_conversation("c1", summary="a polite greeting")
    sess = store.get_session("c1")
    assert sess is not None
    assert sess["ended_at"] is not None
    assert sess["summary"] == "a polite greeting"


def test_append_message_requires_existing_call(store):
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        store.append_message("ghost-call", "user", "hi")