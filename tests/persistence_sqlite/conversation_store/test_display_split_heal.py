"""A split display generation must still project as one message (issue #122167).

Symptom B: after a compaction tail move, the server-side display projection
(``get_messages(include_compacted=True)``, the ``GROUP BY display_order`` path
in ``_display_rows_from_conn``) hands the renderer the same assistant reply
twice. The reporter's measurement on the real function: both rowids inside the
returned list, ``display_order == own id`` on each side, only
active/compacted/display_order/display_identity differing.

This test rebuilds that measured end-state (compaction carry + a skewed stored
identity/order on the copy, as left behind by a generation that computed the
identity differently), drives one more compaction, and asserts the behavior
contract: one logical message, one projection entry. The heal lives on the
compaction write path (not the read path) so paged display reads stay bounded
in the size of the page, not the transcript.
"""

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    _encode_content,
    append_message,
    archive_and_compact,
    get_messages,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session


def _carry_and_split(db, sid, reply_text):
    ts = 1727000000.0
    create_session(db, sid, source="desktop")
    append_message(db, sid, "user", "q", timestamp=ts)
    append_message(db, sid, "assistant", reply_text, timestamp=ts + 1)
    live = get_messages_as_conversation(db, sid)
    archive_and_compact(
        db, sid, [{"role": "user", "content": "[summary]"}] + live[-2:], tail_count=2)

    def _split(conn):
        copy_id = conn.execute(
            "SELECT MAX(id) FROM messages WHERE session_id = ? AND active = 1 AND role = 'assistant'",
            (sid,)).fetchone()[0]
        # A generation that computed the identity differently leaves the copy
        # in its own display_order group: order == own id, foreign identity.
        conn.execute(
            "UPDATE messages SET display_order = id, display_identity = zeroblob(32) "
            "WHERE id = ?", (copy_id,))
        # ...while the carried original was archived (still display-visible)
        # instead of rewound — the issue's measured end-state: both rowids
        # display-visible, one logical message in two display_order groups.
        conn.execute(
            "UPDATE messages SET compacted = 1 WHERE session_id = ? AND role = 'assistant' "
            "AND active = 0 AND id <> ?", (sid, copy_id))
        return copy_id

    return db._execute_write(_split)


def _compact_again(db, sid, reply_text):
    """One more ordinary compaction; its commit re-folds any split generation.

    ``tail_count=0`` archives (not rewinds) the skewed copy, so it stays
    display-visible: the exact shape that used to project twice."""
    live = get_messages_as_conversation(db, sid)
    tail = [m for m in live if m["role"] == "assistant" and m["content"] == reply_text][-1:]
    archive_and_compact(
        db, sid, [{"role": "user", "content": "[summary 2]"}] + tail, tail_count=0)


def _reply_count(db, sid, reply_text):
    rows = get_messages(db, sid, include_compacted=True)
    return sum(1 for m in rows if m["role"] == "assistant" and m["content"] == reply_text)


class TestSplitDisplayGenerationProjectsOnce:
    def test_text_reply_projects_once(self, tmp_path):
        from pathlib import Path
        db = StoreHolder(Path(tmp_path) / "state.db")
        _carry_and_split(db, "chat", "same reply")
        assert _reply_count(db, "chat", "same reply") == 2
        _compact_again(db, "chat", "same reply")

        assert _reply_count(db, "chat", "same reply") == 1
        # The desktop pages this path (limit/offset/latest): paged reads fold too.
        for rows in (get_messages(db, "chat", include_compacted=True, latest=True, limit=10),
                     get_messages(db, "chat", include_compacted=True, limit=10, offset=0)):
            assert sum(1 for m in rows if m["role"] == "assistant"
                       and m["content"] == "same reply") == 1

    def test_empty_reply_projects_once(self, tmp_path):
        from pathlib import Path
        db = StoreHolder(Path(tmp_path) / "state.db")
        _carry_and_split(db, "chat", "")
        assert _reply_count(db, "chat", "") == 2
        _compact_again(db, "chat", "")

        assert _reply_count(db, "chat", "") == 1

    def test_heal_is_durable_not_per_read(self, tmp_path):
        """After the healing compaction, the rows share one group on disk."""
        from pathlib import Path
        db = StoreHolder(Path(tmp_path) / "state.db")
        _carry_and_split(db, "chat", "same reply")
        _compact_again(db, "chat", "same reply")
        assert _reply_count(db, "chat", "same reply") == 1

        orders = db._read_all(
            "SELECT DISTINCT display_order FROM messages WHERE session_id = ? "
            "AND role = 'assistant' AND content = ? AND (active = 1 OR compacted = 1)",
            ("chat", _encode_content("same reply")))

        assert len(orders) == 1


# --- Targeted function-level coverage for the display_identity index patch ---
# Added with the transcript_repair.py change (PR for pa-984e718213cd4b39):
# proves the NULL branches and the non-null peer recovery at function level.
from pathlib import Path

import sqlite3

from persistence.sqlite.conversation._store.transcript_repair import (
    _active_message_row,
    _rewrite_row,
    _OWNED_COLUMNS,
)
def _conn(db_path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def _insert(conn, sid, role, active, identity, ts, content):
    cur = conn.execute(
        "INSERT INTO messages (session_id, role, active, compacted, display_identity, timestamp, content) "
        "VALUES (?, ?, ?, 0, ?, ?, ?)",
        (sid, role, active, identity, ts, content),
    )
    conn.commit()
    return cur.lastrowid


def _setup(tmp_path):
    db = StoreHolder(Path(tmp_path) / "state.db")
    create_session(db, "s1", source="desktop")
    return Path(tmp_path) / "state.db"


def test_null_identity_returns_addressed_row(tmp_path):
    path = _setup(tmp_path)
    conn = _conn(path)
    rid = _insert(conn, "s1", "assistant", 0, None, 10.0, "hello")
    row = _active_message_row(conn, "s1", rid, "assistant")
    assert row["id"] == rid


def test_timestamp_clone_matches_via_is(tmp_path):
    path = _setup(tmp_path)
    conn = _conn(path)
    rid = _insert(conn, "s1", "assistant", 0, b"ident-A", 3.0, "same")
    clone = _insert(conn, "s1", "assistant", 1, b"ident-A", 3.0, "same")
    row = _active_message_row(conn, "s1", rid, "assistant")
    assert row["id"] == clone


def test_nonnull_identity_no_clone_returns_row(tmp_path):
    path = _setup(tmp_path)
    conn = _conn(path)
    rid = _insert(conn, "s1", "assistant", 0, b"ident-B", 5.0, "x")
    _insert(conn, "s1", "assistant", 1, b"ident-C", 5.0, "x")
    row = _active_message_row(conn, "s1", rid, "assistant")
    assert row["id"] == rid


def test_rewrite_row_recovers_nonnull_peers(tmp_path):
    path = _setup(tmp_path)
    conn = _conn(path)
    target = _insert(conn, "s1", "assistant", 1, b"old-id", 7.0, "before")
    p1 = _insert(conn, "s1", "assistant", 1, b"old-id", 7.0, "peer1")
    p2 = _insert(conn, "s1", "assistant", 1, b"old-id", 7.0, "peer2")
    conn.execute("UPDATE messages SET display_order = 999 WHERE id IN (?, ?)", (p1, p2))
    conn.commit()
    trow = conn.execute("SELECT * FROM messages WHERE id = ?", (target,)).fetchone()
    serialized = {c: trow[c] for c in _OWNED_COLUMNS}
    serialized["content"] = "after"
    serialized["display_metadata"] = trow["display_metadata"]
    # New identity differs from the old one, so only the old-peer query
    # (site 1, = ?) can restore the peers: the new-identity peer query
    # finds nobody. This isolates the patched path.
    serialized["display_identity"] = b"new-id"
    _rewrite_row(conn, "s1", trow, serialized)
    conn.commit()
    got = conn.execute("SELECT content FROM messages WHERE id = ?", (target,)).fetchone()
    assert got["content"] == "after"
    trow2 = conn.execute("SELECT display_identity FROM messages WHERE id = ?", (target,)).fetchone()
    assert trow2["display_identity"] == b"new-id"
    peers = conn.execute(
        "SELECT display_identity, display_order FROM messages WHERE id IN (?, ?) ORDER BY id",
        (p1, p2)).fetchall()
    assert all(r["display_identity"] == b"old-id" for r in peers)
    assert all(r["display_order"] == p1 for r in peers)
