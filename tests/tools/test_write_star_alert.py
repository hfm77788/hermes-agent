"""Regression gate for the post-write star alert and write-side purity (gov t_53ef344a, R3).

The corruption class: a model copies a redacted read view back verbatim, so literal
mask text (``***`` / ``«redacted…``) lands in source on Authorization-style lines —
``***`` is valid Python string content, so nothing errors until the file is executed
(issue-1208). R3 rev C splits the net by recoverability: a NEW redaction SENTINEL on an
Authorization line can only be a copied read view, so the write is REFUSED before it
lands (sentinel_writeback_blocker — the file stays untouched); the bare ``***`` shape
also occurs in honest prose, so it stays a post-write NOTICE and never rewrites.
The write side itself never redacts anything (that is what made read-view copies silently land).

Test class names carry the channel: a failure says which channel broke.
"""

import json
from pathlib import Path

import pytest

from tools.file_tools import patch_tool, write_file_tool
from tools.file_tools_write_guards import star_contamination_warning

_STAR_AUTH_LINE = 'cfg = {"Authorization: Bearer ***": 1}'
_SENTINEL_AUTH_LINE = 'cfg = {"Authorization: Bearer «redacted-secret»": 1}'
_REAL_AUTH_LINE = 'auth_line = "Authorization: Bearer FakeOpaque-7Kd93mPqXv2Lz84RtNw6YbH1Sg"'


_SENT = "\u00abredacted-secret\u00bb"  # read-view marker shape (escaped, P-22)


def _write(path: Path, content: str) -> dict:
    return json.loads(write_file_tool(str(path), content))


def _patch_replace(path: Path, old: str, new: str) -> dict:
    return json.loads(patch_tool(mode="replace", path=str(path), old_string=old, new_string=new))


def _warning(res: dict) -> str:
    return res.get("_warning") or ""


class TestR3StarAlertWriteFile:
    def test_new_literal_star_on_authorization_line_warns(self, tmp_path: Path):
        p = tmp_path / "client.py"
        res = _write(p, _STAR_AUTH_LINE + "\n")
        assert "error" not in res
        assert "mask text" in _warning(res), f"no star alert in result: {res!r}"
        assert "line 1" in _warning(res)
        # F05: the alert must never point the agent at a non-redacting read channel
        for banned in ("base64", "non-redacting channel ("):
            assert banned not in _warning(res), f"star alert suggests bypass route {banned!r}"

    def test_new_sentinel_on_authorization_line_is_refused(self, tmp_path: Path):
        # R3 rev C (F06): sentinel shapes cannot be written back as-is — the write is
        # refused outright and the file is never touched.
        p = tmp_path / "client.py"
        res = _write(p, _SENTINEL_AUTH_LINE + "\n")
        assert res.get("error"), f"sentinel write was not blocked: {res!r}"
        assert "write refused" in res["error"]
        assert not p.exists(), "refused write still landed bytes"

    def test_continuation_sentinel_line_is_refused(self, tmp_path: Path):
        # F07: header name and masked value on SEPARATE lines is the same corruption.
        p = tmp_path / "conf.json"
        body = '{"Authorization":\n    "' + _SENT + '"}\n'
        res = _write(p, body)
        assert res.get("error"), f"continuation-shape sentinel not blocked: {res!r}"
        assert not p.exists()

    def test_line_already_present_does_not_re_warn(self, tmp_path: Path):
        # Round-tripping a file whose mask line predates this write is noise, not news.
        p = tmp_path / "client.py"
        _write(p, _STAR_AUTH_LINE + "\n")            # first write: warns
        res = _write(p, _STAR_AUTH_LINE + "\n")      # same content again: silent
        assert "mask text" not in _warning(res)

    def test_placeholder_and_prose_stars_do_not_warn(self, tmp_path: Path):
        p = tmp_path / "readme.md"
        res = _write(p, "***bold section***\nAuthorization: Bearer $VAR\n")
        assert "mask text" not in _warning(res)

    def test_stars_without_authorization_line_do_not_warn(self, tmp_path: Path):
        p = tmp_path / "notes.txt"
        res = _write(p, "divider: ***\nsigned: «redacted-formatter»\n")
        assert "mask text" not in _warning(res)


class TestR3StarAlertPatch:
    def test_replace_mode_introducing_star_auth_line_warns(self, tmp_path: Path):
        p = tmp_path / "client.py"
        _write(p, "HEADERS = {}\n")
        res = _patch_replace(p, "HEADERS = {}", "HEADERS = {" + _STAR_AUTH_LINE[len('cfg = '):] + "}")
        assert "error" not in res
        assert "mask text" in _warning(res), f"patch channel missed the alert: {res!r}"

    def test_replace_mode_clean_edit_does_not_warn(self, tmp_path: Path):
        p = tmp_path / "client.py"
        _write(p, "HEADERS = {}\n")
        res = _patch_replace(p, "HEADERS = {}", 'HEADERS = {"Authorization: $VAR"}')
        assert "mask text" not in _warning(res)


class TestR3SentinelBlockPatchChannel:
    def test_replace_mode_sentinel_writeback_is_refused(self, tmp_path: Path):
        p = tmp_path / "client.py"
        _write(p, "HEADERS = {}\n")
        res = _patch_replace(p, "HEADERS = {}", 'HEADERS = {"Authorization: Bearer ' + _SENT + '"}')
        assert res.get("error"), f"patch channel did not refuse the sentinel: {res!r}"
        assert "write refused" in res["error"]
        assert "HEADERS = {}" in p.read_text(), "refused patch still mutated the file"


class TestR3NeverBlocksNeverRewrites:
    def test_file_lands_verbatim_despite_alert(self, tmp_path: Path):
        # The alert is a notice appended to the result — never a refusal, never a rewrite.
        p = tmp_path / "client.py"
        res = _write(p, _STAR_AUTH_LINE + "\n")
        assert "error" not in res
        assert p.read_text() == _STAR_AUTH_LINE + "\n"

    def test_write_side_never_redacts_real_credentials(self, tmp_path: Path):
        # Purity contract: whatever the read view shows, the WRITE side hands bytes to disk
        # untouched — a real-shaped credential must survive verbatim (it is the read view
        # that masks, never the write path).
        p = tmp_path / "client.py"
        _write(p, _REAL_AUTH_LINE + "\n")
        assert _REAL_AUTH_LINE in p.read_text()

    def test_patch_write_side_never_redacts(self, tmp_path: Path):
        p = tmp_path / "client.py"
        _write(p, "HEADERS = {}\n")
        _patch_replace(p, "HEADERS = {}", "HEADERS = {" + repr(_REAL_AUTH_LINE)[1:-1] + "}")
        assert _REAL_AUTH_LINE in p.read_text()


class TestR3HelperContract:
    def test_blocker_quiet_when_line_predates_the_write(self):
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        # Re-writing a file whose sentinel line ALREADY exists must not lock the file.
        assert sentinel_writeback_blocker("/any/path", _SENTINEL_AUTH_LINE, _SENTINEL_AUTH_LINE) is None

    def test_blocker_fires_on_new_sentinel_line(self):
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        assert sentinel_writeback_blocker("/any/path", "", _SENTINEL_AUTH_LINE) is not None

    def test_blocker_ignores_real_credentials_and_bare_stars(self):
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        assert sentinel_writeback_blocker("/any/path", "", _REAL_AUTH_LINE) is None
        assert sentinel_writeback_blocker("/any/path", "", _STAR_AUTH_LINE) is None

    """star_contamination_warning is a pure post-write check on (path, previous)."""

    def test_binary_file_is_skipped(self, tmp_path: Path):
        p = tmp_path / "blob.bin"
        p.write_bytes(b"\x00\x01Authorization: Bearer ***")
        assert star_contamination_warning(str(p), None) is None

    def test_missing_file_is_skipped(self, tmp_path: Path):
        assert star_contamination_warning(str(tmp_path / "gone.py"), None) is None

    def test_lowercase_authorization_gate_matches(self, tmp_path: Path):
        p = tmp_path / "conf.txt"
        p.write_text('authorization: ***\n')
        assert star_contamination_warning(str(p), "") is not None

    def test_mixed_case_authorization_gate_matches(self, tmp_path: Path):
        p = tmp_path / "conf.txt"
        p.write_text("AuThOrIzAtIon: «redacted-secret»\n")
        assert star_contamination_warning(str(p), "") is not None

    def test_preexisting_identical_line_is_quiet(self, tmp_path: Path):
        p = tmp_path / "conf.txt"
        p.write_text("authorization: ***\nsecond: ok\n")
        assert star_contamination_warning(str(p), "authorization: ***\nsecond: ok\n") is None


class TestR3RevEPrefilterRecognitionDomain:
    """D-F02 (rev E): the prefilter must never recognize LESS than the full scanner.
    Rev D hand-listed spellings and missed escaped ones the scanner decodes, silently
    skipping the judgment. The prefilter now DERIVES from the same matcher+decoder, so
    recognition parity is asserted at both levels (prefilter + end-to-end refusal)."""

    @pytest.mark.parametrize("body", [
        'cfg = {"Authorization: \\x5BREDACTED\\x5d"}',     # hex-escaped brackets
        'cfg = {"Authorization: \\u005bREDACTED\\u005d"}',   # unicode-escaped brackets
        'cfg = {"Authorization: \\u00abredacted-secret\\u00bb"}',  # unicode-escaped sentinel
        'cfg = {"Authorization: ' + chr(0xab) + 'redacted-secret' + chr(0xbb) + '}',
    ], ids=["hex-brackets", "uni-brackets", "uni-sentinel", "literal-sentinel"])
    def test_prefilter_fires_on_every_scanner_visible_spelling(self, body: str):
        from tools.file_tools_write_guards import sentinel_form_present
        assert sentinel_form_present(body), f"prefilter skipped scanner-visible form: {body!r}"

    def test_prefilter_still_skips_clean_text(self):
        from tools.file_tools_write_guards import sentinel_form_present
        assert not sentinel_form_present('x = "\\x41lower"  # an A escape, no marker\n')

    def test_escaped_bracket_sentinel_write_is_refused_end_to_end(self, tmp_path: Path):
        p = tmp_path / "client.py"
        res = _write(p, 'cfg = {"Authorization: \\x5BREDACTED\\x5d"}\n')
        assert res.get("error") and "write refused" in res["error"], (
            "escaped sentinel spelling evaded the chokepoint: " + repr(res))
        assert not p.exists(), "refused write still landed bytes"


class TestR3RevEContextDomainCounts:
    """D-F03 (rev E): previous lines are counted in the SAME auth-hit domain, so a
    sentinel MOVING from prose onto an Authorization line is a NEW hit, while an
    existing auth-context sentinel round-trips quiet and an extra copy is caught."""

    def test_sentinel_moved_from_prose_onto_auth_line_is_refused(self):
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        previous = _SENT + "\n# the marker left over from old docs\n"
        content = '"Authorization":\n    "' + _SENT + '"\n'
        assert sentinel_writeback_blocker("/any/path", previous, content) is not None

    def test_second_copy_of_existing_sentinel_line_is_refused(self):
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        previous = _SENTINEL_AUTH_LINE + "\n"
        content = _SENTINEL_AUTH_LINE + "\n" + _SENTINEL_AUTH_LINE + "\n"
        assert sentinel_writeback_blocker("/any/path", previous, content) is not None

    def test_auth_context_round_trip_stays_quiet(self):
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        # The predates-the-gate exemption must survive the domain change (no lockout).
        previous = _SENTINEL_AUTH_LINE + "\ndef main():\n    return 1\n"
        content = _SENTINEL_AUTH_LINE + "\ndef main():\n    return 2\n"
        assert sentinel_writeback_blocker("/any/path", previous, content) is None


class TestR3RevEHostSnapshotNeverBlocks:
    """D-F04 (rev E): the host snapshot read may never HANG the write path — a FIFO
    must be opted out by type before the open, with O_NONBLOCK as the race backstop."""

    def test_fifo_snapshot_returns_none_without_blocking(self, tmp_path: Path):
        import os as _os
        import time as _time
        from tools.file_tools_write_guards import _plain_text_or_none
        if not hasattr(_os, "mkfifo"):
            pytest.skip("platform without mkfifo")
        fifo = tmp_path / "pipe.fifo"
        _os.mkfifo(str(fifo))
        t0 = _time.monotonic()
        assert _plain_text_or_none(str(fifo)) is None
        assert _time.monotonic() - t0 < 2.0, "FIFO snapshot blocked the read path"
