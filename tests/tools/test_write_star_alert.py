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

    def test_prose_stars_now_trip_the_any_line_notice(self, tmp_path: Path):
        # 2026-12-11 (gov t_53ef344a 12-09 shape): the notice net is no longer header-scoped.
        # Round-2 review B-06: keep this case PURE prose — an Authorization line here would
        # fire the pre-existing header net and prove nothing about the any-line expansion.
        p = tmp_path / "readme.md"
        res = _write(p, "***bold section***\ndivider: ***\n")
        assert "error" not in res
        assert "mask text" in _warning(res), f"any-line notice missing: {res!r}"
        assert p.read_text() == "***bold section***\ndivider: ***\n"

    def test_header_star_line_also_notices(self, tmp_path: Path):
        # The header-scoped behaviour is preserved (and reported) alongside the new net.
        p = tmp_path / "auth.md"
        res = _write(p, "Authorization: Bearer ***\n")
        assert "error" not in res
        assert "mask text" in _warning(res)

    def test_clean_prose_stays_quiet(self, tmp_path: Path):
        p = tmp_path / "readme.md"
        res = _write(p, "plain prose without any mask form\n")
        assert "mask text" not in _warning(res)

    def test_mask_text_without_authorization_line_notices_but_lands(self, tmp_path: Path):
        # 2026-12-11 (12-09 shape): non-header mask text is now NOTICED (it used to be
        # silent). It is never refused — the sentinel refusal stays header-scoped on
        # purpose (prose/test fixtures may carry the marker legitimately) — and the
        # bytes land verbatim so the writer can see exactly what it wrote.
        p = tmp_path / "notes.txt"
        res = _write(p, "divider: ***\nsigned: \u00abredacted-formatter\u00bb\n")
        assert "error" not in res
        assert "mask text" in _warning(res), f"non-header mask text stayed silent: {res!r}"
        assert p.read_text() == "divider: ***\nsigned: \u00abredacted-formatter\u00bb\n"

    def test_bracketed_pem_notice_lands(self, tmp_path: Path):
        # rev I: the [REDACTED PRIVATE KEY] shape is redactor output too — newly landing it
        # on a non-header line must surface as a notice (still never a block or a rewrite).
        p = tmp_path / "keynote.md"
        res = _write(p, "stored key: [REDACTED PRIVATE KEY]\n")
        assert "error" not in res
        assert "mask text" in _warning(res), f"bracketed sentinel stayed silent: {res!r}"
        assert "[REDACTED PRIVATE KEY]" in p.read_text()

    def test_kv_test_literal_writeback_notices(self, tmp_path: Path):
        # The gov t_53ef344a 12-09 case: a display view collapsed three distinct test
        # literals into one star mask on a KV line. It must surface on write.
        p = tmp_path / "test_replay.py"
        res = _write(p, 'idempotency_key="***"\n')
        assert "error" not in res
        assert "mask text" in _warning(res), f"KV star write-back stayed silent: {res!r}"
        assert p.read_text() == 'idempotency_key="***"\n'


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
        # rev F (E-F02): the moved line must be BYTE-IDENTICAL across the two versions —
        # rev E's fixture re-indented and re-quoted the sentinel, so the texts never
        # matched even under rev-D's all-lines counting and the test could not fail the
        # old bug. Same line text, only the auth CONTEXT changes.
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        line = '"\u00abredacted-secret\u00bb",'
        previous = "# leftover docs from the old read view\n" + line + "\n"
        content = '"Authorization":\n' + line + "\n"
        assert line in (previous or "").splitlines()  # exact text already on disk...
        assert sentinel_writeback_blocker("/any/path", previous, content) is not None

    def test_migration_counterexample_discriminates_revD_counting(self):
        # rev F (E-F02): prove the counterexample actually kills the rev-D implementation
        # (test bidirectional validity): under rev-D counting (previous by ALL raw line
        # texts) this exact payload is waved through; rev-F counts hits-vs-hits and refuses.
        # rev G (F-F04) attribution note: this is a D->F HISTORICAL-DEFECT refutation —
        # the _revD_reference_newly below is INLINED and runs against the CURRENT tree's
        # private API, so its []-result is proven on the shipped code. It is NOT part of
        # an E->F behavioral differential: copying this file to a rev-E worktree turns
        # this case red with AttributeError (rev-E's _masked_auth_hits took a joined str,
        # rev-F takes a list) — a signature artifact, not behavioral evidence. Any
        # cross-tree differential must record each red's actual failure type and count
        # only AssertionError/IndexError-style outcomes as behavior. Rev H (G-F02) adds
        # the second half of that rule: a case asserting the PRIVATE RECORD SHAPE is
        # structure, not behavior, even when it fails with AssertionError — such cases
        # live in TestR3RevHStructuralRecordContract and classify as STRUCTURAL there.
        from collections import Counter
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _masked_auth_hits, sentinel_writeback_blocker)

        def _revD_reference_newly(content: str, previous: str) -> list[int]:
            lines = content.splitlines()
            prev_all = Counter((previous or "").splitlines())  # the rev-D domain bug
            seen: Counter = Counter()
            out: list[int] = []
            for n in _masked_auth_hits(lines, _SENTINEL_FORMS_RE):
                line = lines[n - 1]
                seen[line] += 1
                if seen[line] > prev_all.get(line, 0):
                    out.append(n)
            return out

        line = '"\u00abredacted-secret\u00bb",'
        previous = "# leftover docs from the old read view\n" + line + "\n"
        content = '"Authorization":\n' + line + "\n"
        assert _revD_reference_newly(content, previous) == []  # rev-D: blind, would land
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

    def test_fifo_snapshot_hard_timeout_in_subprocess(self, tmp_path: Path):
        # rev F (E-F03) / rev G (F-F03): the ONLY FIFO case. The old in-process timing
        # assert was itself the E-F03 hazard — a blocking regression hangs pytest
        # instead of failing it, so a timing assert made after the call measures nothing.
        # rev F added this subprocess case but kept the old one; keeping both means a
        # hang regression still eats the suite. The hard bound lives in the harness:
        # run the call in a child the harness kills — TimeoutExpired is the failure.
        import os as _os
        import subprocess
        import sys
        if not hasattr(_os, "mkfifo"):
            pytest.skip("platform without mkfifo")
        fifo = tmp_path / "pipe2.fifo"
        _os.mkfifo(str(fifo))
        repo_root = Path(__file__).resolve().parents[2]
        code = (
            "from tools.file_tools_write_guards import _plain_text_or_none\n"
            f"assert _plain_text_or_none({str(fifo)!r}) is None\n"
            "print('FIFO-OK')\n"
        )
        try:
            r = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root),
                               capture_output=True, text=True, timeout=15, check=False)
        except subprocess.TimeoutExpired:
            pytest.fail("_plain_text_or_none blocked on a FIFO (hard 15s bound exceeded)")
        else:
            assert r.returncode == 0 and "FIFO-OK" in r.stdout, repr(r.stderr[-400:])


class TestR3RevFLineModelParity:
    """E-F01 (rev F): escape decoding that produces NEWLINES must not fork the line-number
    space. Rev E decoded per line while keeping the list short, then re-split the joined
    text for hit counting — the re-split numbers indexed the short list, corrupting BOTH
    the refusal gate and the warning report (isolated IndexError). The fix carries one
    flattened physical-line record through decode, hit, count and reporting; the
    prefilter judges the same per-line model so recognition parity holds by construction."""

    # one RAW line; \x0a decodes to a real newline, splitting it into two physical lines
    _SPLIT = '    "Authorization":\\x0a\\u00abredacted-secret\\u00bb'

    def test_decoded_newline_sentinel_refuses_instead_of_indexerror(self, tmp_path: Path):
        p = tmp_path / "client.py"
        res = _write(p, self._SPLIT + "\n")
        # rev E raised IndexError inside the chokepoint; rev F refuses structurally.
        assert res.get("error") and "write refused" in res["error"], (
            "decoded-newline sentinel evaded or crashed the refusal gate: " + repr(res))
        assert not p.exists(), "refused write still landed bytes"

    def test_decoded_newline_star_shape_warns_with_line_number(self):
        # rev G (F-F02): the alert reports the SOURCE file line, not the within-domain
        # record position — the mask sits inside source line 1 after its decoded break,
        # so the honest number for a user facing the file is 1. The old expectation (2)
        # leaked the decoded domain's private numbering into the user report.
        import re as _re
        from tools.file_tools_write_guards import star_contamination_warning
        current = '    "Authorization":\\x0a***\n'
        msg = star_contamination_warning("/any/path", "x = 1\n", current)
        assert msg and " now contain " in msg, repr(msg)
        nums = {int(x) for x in _re.findall(r"\d+", msg.split(" now contain")[0])}
        assert nums == {1}, f"hit not reported by source line: {msg!r}"

    def test_crossline_fragment_has_prefilter_scanner_parity(self):
        # Rev E's blob search let [REDACTED\x0aPRIVATE\x0aKEY] fire the prefilter via
        # the regex's \s+ across the decoded newline while the per-line scanner could
        # never judge the fragments — a recognition-domain divergence. Both sides now
        # read the same flattened line list: fragments are invisible to BOTH, and the
        # single-line spelling stays visible to both.
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _newly_landed_mask_lines, sentinel_form_present)

        def scanner_hits(content: str) -> list[int]:
            return _newly_landed_mask_lines(content, "", _SENTINEL_FORMS_RE)

        fragment = '    "Authorization":[REDACTED\\x0aPRIVATE\\x0aKEY]\n'
        assert not sentinel_form_present(fragment), "prefilter over-fired on fragments"
        assert not scanner_hits(fragment), "scanner diverged from prefilter"
        whole = '    "Authorization": [REDACTED PRIVATE KEY]\n'
        assert sentinel_form_present(whole)
        assert scanner_hits(whole), "single-line sentinel lost by the scanner"

    def test_decoded_cr_splits_like_the_raw_line_domain(self):
        # The decode model splits with str.splitlines, the same convention the raw
        # content.splitlines() domain uses — so a decoded \x0d (lone CR) moves the auth
        # gate and the sentinel onto different lines in BOTH spellings, and the refusal
        # gate catches the continuation shape identically. Any other split convention
        # would fork the two numbering spaces again (E-F01's failure class). Rev G
        # (F-F01) keeps the splitlines convention but preserves the empty record a
        # line-final break opens — the record count equals what the landed bytes hold.
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _newly_landed_mask_lines, _line_escape_variants)
        raw_line = '    "Authorization":\\x0d\\u00abredacted-secret\\u00bb'
        decoded = _line_escape_variants(raw_line)
        assert len(decoded) == 2, f"decoded CR must split: {len(decoded)} entries"
        hits = _newly_landed_mask_lines(raw_line + "\n", "", _SENTINEL_FORMS_RE)
        assert hits, "decoded-CR continuation lost by the unified line model"

    def test_blank_record_does_not_fabricate_a_hit(self):
        # G-F02 split: the record-tuple SHAPE assertion now lives in
        # TestR3RevHStructuralRecordContract (a private-API structure contract, never
        # evidence of a behavioral differential in cross-tree runs). This case keeps the
        # BEHAVIORAL half: the F-F01 blank record must not fabricate a hit, and the
        # decoded LF + source LF pair must read as a real blank line.
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _newly_landed_mask_lines)
        hdr_break = '    "Authorization":\\x0a'
        sent_line = '    "\\u00abredacted-secret\\u00bb"'
        content = hdr_break + "\n" + sent_line + "\n"
        assert _newly_landed_mask_lines(content, "", _SENTINEL_FORMS_RE) == []


class TestR3RevGLineBoundaries:
    """F-F01/F-F02 (rev G): the flattened model must keep the EMPTY record a decoded
    line-final break opens (the source line's own newline lands right after it, so the
    bytes hold a real blank line), and every report number must be the SOURCE file line
    shared by both spelling domains. Rev F collapsed the boundary — fabricating a
    continuation hit rev-D/E never saw (reviewer's isolated counterexample: new hit [2]) —
    and merged raw/decoded positions under one bare integer, so reports could name a line
    that holds no mask in either space."""

    _HDR_BREAK = '    "Authorization":\\x0a'          # header line ending on a decoded break
    _SENT_LINE = '    "\\u00abredacted-secret\\u00bb"'  # plain sentinel line
    _IN_LINE = ('    "Authorization":\\x0a"\\u00abredacted-secret\\u00bb"'
                )  # break mid-line: continuation inside ONE source line

    # (G-F02) the record-tuple shape assertions moved to
    # TestR3RevHStructuralRecordContract; this class keeps only BEHAVIORAL cases so a
    # cross-tree differential of these names means behavior, not private-API structure.

    def test_trailing_decoded_break_does_not_fabricate_a_hit(self):
        # The reviewer's counterexample: rev-F's collapsed model pulled the sentinel
        # line directly under the suspended header (new hit at position 2). The landed
        # bytes hold header, BLANK, sentinel — no direct continuation, no refusal.
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _newly_landed_mask_lines, sentinel_writeback_blocker)
        content = self._HDR_BREAK + "\n" + self._SENT_LINE + "\n"
        assert _newly_landed_mask_lines(content, "", _SENTINEL_FORMS_RE) == []
        assert sentinel_writeback_blocker("/any/path", "", content) is None, (
            "rev-F boundary collapse: fabricated refusal from a decoded line-final break")

    def test_mixed_original_blank_lines_stay_quiet(self):
        # Original blank lines on top of the decoded break — the empty-record rule must
        # not over- or under-count when the file ALREADY has blank runs around the header.
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _newly_landed_mask_lines, sentinel_writeback_blocker)
        content = self._HDR_BREAK + "\n\n" + self._SENT_LINE + "\n"
        assert _newly_landed_mask_lines(content, "", _SENTINEL_FORMS_RE) == []
        assert sentinel_writeback_blocker("/any/path", "", content) is None

    def test_true_in_line_continuation_is_still_refused_by_source_line(self):
        # Fixing the false hit must not lose the true one: the mask sits directly under
        # the decoded break INSIDE one source line -> refusal, reported as line 1.
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _newly_landed_mask_lines)
        content = self._IN_LINE + "\n"
        assert _newly_landed_mask_lines(content, "", _SENTINEL_FORMS_RE) == [1]

    def test_in_line_refusal_end_to_end_reports_source_line(self, tmp_path: Path):
        p = tmp_path / "client.py"
        res = _write(p, self._IN_LINE + "\n")
        assert res.get("error") and "write refused" in res["error"], repr(res)
        assert "line 1 would put" in res["error"], (
            "refusal report must name the source file line: " + res["error"][:200])
        assert not p.exists()

    def test_previous_side_round_trip_quiet_and_copy_caught(self):
        # F-F01 asked for the previous-side regression: the empty-record rule applies to
        # the previous model too, so exemption math compares like with like.
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        payload = self._IN_LINE + "\n"
        assert sentinel_writeback_blocker("/any/path", payload, payload) is None, (
            "existing line-final-break payload must round-trip quiet")
        assert sentinel_writeback_blocker("/any/path", payload, payload + payload) is not None, (
            "a SECOND copy of the payload must still be refused")

    def test_report_numbers_are_source_lines_not_mixed_domains(self):
        # F-F02 collision shape: a decoded-domain hit at record position 2 (inside
        # source line 1) plus a raw-domain hit at line 3. Rev-F merged bare ints and
        # reported {2, 3} — line 2 holds no mask in the raw file. Rev-G reports {1, 3}.
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _newly_landed_mask_lines, sentinel_writeback_blocker)
        content = (self._IN_LINE + "\n"
                   '"Authorization":\n'
                   '"' + chr(0xab) + 'redacted-other' + chr(0xbb) + '"\n')
        hits = _newly_landed_mask_lines(content, "", _SENTINEL_FORMS_RE)
        assert hits == [1, 3], f"cross-domain numbering leaked: {hits}"
        msg = sentinel_writeback_blocker("/any/path", "", content)
        assert msg, "mixed-domain payload must be refused"
        shown = {int(x) for x in __import__("re").findall(r"\d+", msg.split(" would put")[0])}
        assert shown == {1, 3}, f"report must name source lines only: {msg[:200]}"


class TestR3RevHStructuralRecordContract:
    """G-F02 (rev H): the record-tuple SHAPE assertions against the private model are a
    STRUCTURE CONTRACT, not behavioral evidence. Rev F->G differential counting mixed them
    into the AssertionError->behavior bucket (F-F04/G-F02); they live here now, clearly
    named, so a cross-tree run can classify a red from THIS class as structural churn and
    never as a business differential. The behavioral counterparts stay in
    TestR3RevFLineModelParity / TestR3RevGLineBoundaries / TestR3RevHLineBoundaryEquivalence.

    Rev H model shape contract: input is the WHOLE content string (not a pre-split list);
    records are (source_line_number, physical_text); the record list is EXACTLY
    str.splitlines of the fully expanded byte stream — no per-line approximation, and no
    phantom tail record a line-final break opens when nothing follows it (rev G minted
    one; a landed 'A\\n' holds one line, and an end-of-stream empty can never hold a mask
    or continue a header, so dropping it loses no refusal).
    H-F01 (rev I): the classification RULE is written down, not implied by names.
    EVERY test in this class is a record-model STRUCTURE CONTRACT: a failure here is
    private-API structural churn and belongs in the structural bucket of any
    cross-tree differential, never the behavioral bucket. The equivalence battery and
    the source-line mapping table moved here from TestR3RevHLineBoundaryEquivalence
    because they assert the model's shape, and the G-F01 replica was split: its shape
    half lands below, its hit/refusal half stays behavioral there."""

    _HDR_BREAK = '    "Authorization":\\x0a'
    _SENT_LINE = '    "\\u00abredacted-secret\\u00bb"'

    _HDR_BREAK_CR = _HDR_BREAK[:-1] + "d"      # same header, decoded CR break spelling
    _HDR_PLAIN = _HDR_BREAK.split(chr(92))[0]    # header text without any break spelling
    _SENT_DECODED = (_SENT_LINE.replace('\\u00ab', chr(0xab)) .replace('\\u00bb', chr(0xbb)))  # decoded spelling of the sentinel line

    def test_decoded_lf_break_keeps_the_opened_blank(self):
        from tools.file_tools_write_guards import _line_escape_variants
        assert _line_escape_variants(
            self._HDR_BREAK + "\n" + self._SENT_LINE + "\n") == [
            (1, '    "Authorization":'), (1, ""), (2, '    "«redacted-secret»"')]

    def test_double_trailing_decoded_break_keeps_both_blanks(self):
        # decoded LF + decoded LF + source LF = THREE breaks in the landed stream: the
        # content line plus TWO blank records, all under source line 1.
        from tools.file_tools_write_guards import _line_escape_variants
        assert _line_escape_variants(self._HDR_BREAK + "\\x0a" + "\n") == [
            (1, '    "Authorization":'), (1, ""), (1, "")]

    def test_line_final_break_at_end_of_stream_opens_no_record(self):
        # rev H contract (intentional rev-G change): 'X\\x0d' with no following text
        # landed holds NO second line, so no phantom empty record; splitlines agrees.
        from tools.file_tools_write_guards import _line_escape_variants
        assert _line_escape_variants("A\\x0d") == [(1, "A")]

    def test_cr_plus_lf_from_separate_chunks_merges_to_one_boundary(self):
        # source CR terminator then a line whose decoded LF lands at offset 0: THAT CR
        # and LF ARE one CRLF (no blank from the merge). The decoded CR inside chunk 1 is
        # a separate boundary before it, so the stream holds A, blank, B — splitlines
        # agrees, and the merged-boundary record maps to its own source line (G-F01
        # failure family, straddling shape).
        from tools.file_tools_write_guards import _line_escape_variants
        assert _line_escape_variants("A\\x0d\r\\x0aB\n") == [
            (1, "A"), (1, ""), (2, "B")]

    _CH = {"LF": "\n", "CR": "\r", "CRLF": "\r\n", "NEL": "\x85", "LS": "\u2028",
           "PS": "\u2029", "VT": "\x0b", "FF": "\x0c", "FS": "\x1c"}
    _B = chr(92)  # backslash, assembled at runtime (P-22 display-safety)
    _ESC = {"LF": _B + "x0a", "CR": _B + "x0d", "CRLF": _B + "x0d" + _B + "x0a",
            "NEL": _B + "x85", "LS": _B + "u2028", "PS": _B + "u2029",
            "VT": _B + "x0b", "FF": _B + "x0c", "FS": _B + "x1c"}

    @staticmethod
    def _expand(line: str) -> str:
        # test-side oracle decoder: literal \\xHH / \\uXXXX -> character, same vocab the
        # payloads below use, implemented WITHOUT the production helpers on purpose.
        out, i = [], 0
        while i < len(line):
            if line[i] == "\\" and i + 1 < len(line) and line[i + 1] in "xu":
                n = 2 if line[i + 1] == "x" else 4
                try:
                    out.append(chr(int(line[i + 2:i + 2 + n], 16)))
                    i += 2 + n
                    continue
                except ValueError:
                    pass
            out.append(line[i])
            i += 1
        return "".join(out)

    def test_stream_equivalence_battery(self):
        # For every pair of decoded break kinds and every source terminator mix, the
        # model's record texts equal str.splitlines of the independently expanded stream.
        import itertools
        from tools.file_tools_write_guards import _line_escape_variants
        terminators = {"LF": "\n", "CRLF": "\r\n", "CR": "\r", "NONE": ""}
        checked = 0
        for (k1, k2), (t1n, t1) in itertools.product(
                itertools.product(self._ESC, repeat=2), terminators.items()):
            line1 = '"h":' + self._ESC[k1] + "tail"
            line2 = '"v":' + self._ESC[k2] + "tail"
            content = line1 + t1 + line2 + t1
            stream = self._expand(line1) + t1 + self._expand(line2) + t1
            got = [text for _src, text in _line_escape_variants(content)]
            assert got == stream.splitlines(), (
                f"k1={k1} k2={k2} term={t1n}: model {got!r} != split "
                f"{stream.splitlines()!r}")
            checked += 1
        assert checked == 9 * 9 * 4, f"battery truncated: {checked}"

    def test_source_line_mapping_explicit_table(self):
        # Hand-computed (source number, text) pairs for the boundary shapes that broke
        # the earlier revisions: blank opened INSIDE chunk 1 stays line 1; the line
        # after a merged CR+LF starts at chunk 2 and maps to 2; the straddling case
        # merges across the chunk join.
        from tools.file_tools_write_guards import _line_escape_variants
        hdr, sent = self._HDR_BREAK, self._SENT_LINE
        assert _line_escape_variants(hdr + "\n" + sent + "\n") == [
            (1, '    "Authorization":'), (1, ""), (2, '    "«redacted-secret»"')]
        assert _line_escape_variants('    "Authorization":\\x0d' + "\n" + sent + "\n") == [
            (1, '    "Authorization":'), (2, '    "«redacted-secret»"')]
        assert _line_escape_variants('A\r' + '\\x0aB\n' + "C\n") == [
            (1, "A"), (2, "B"), (3, "C")]
        assert _line_escape_variants('X\\x0a\\x0a\nY\n') == [
            (1, "X"), (1, ""), (1, ""), (2, "Y")]

    def test_g01_replica_record_shape_holds_no_fabricated_blank(self):
        # H-F01 split (rev I): STRUCTURAL half of the G-F01 blocker replica - decoded CR
        # then a source LF is ONE landed CRLF boundary, so the record list equals the two
        # physical lines of the landed stream exactly, no fabricated blank between them
        # (the rev G model minted one and thereby separated the real continuation).
        from tools.file_tools_write_guards import _line_escape_variants
        content = self._HDR_BREAK_CR + chr(10) + self._SENT_LINE + chr(10)
        assert [text for _src, text in _line_escape_variants(content)] == [
            self._HDR_PLAIN, self._SENT_DECODED]
        assert len(_line_escape_variants(content)) == 2

class TestR3RevHLineBoundaryEquivalence:
    """Rev H behavioral class, H-F01 split (rev I): after the split this class holds
    ONLY business assertions - hit source lines, refusal results, end-to-end no-landed
    bytes - driven through the public blocker/write channels. The record-model CONTRACT
    material (equivalence battery, source-line mapping table, blank/phantom shapes,
    the G-F01 replica shape half) lives in TestR3RevHStructuralRecordContract, so the
    documented classification rule for cross-tree differentials is:
    STRUCTURAL churn = AssertionError located in the structural class;
    BEHAVIORAL differential = AssertionError located in THIS class.
    Classify by the actual failure location first and class membership second -
    never by test-name guessing."""

    def test_decoded_cr_before_source_lf_is_one_crlf_and_refuses(self):
        # G-F01 blocker reproduction - BEHAVIORAL half only (H-F01 split, rev I): the
        # decoded-CR + source-LF header/sentinel pair must report the sentinel as a NEW
        # hit on source line 2 and the write path must refuse it. The record SHAPE half
        # (text equality, no fabricated blank) is structural and now lives in
        # TestR3RevHStructuralRecordContract.test_g01_replica_record_shape..., so any
        # red inside this class is a genuine business differential.
        from tools.file_tools_write_guards import (
            _SENTINEL_FORMS_RE, _newly_landed_mask_lines,
            sentinel_writeback_blocker)
        content = (TestR3RevHStructuralRecordContract._HDR_BREAK_CR + chr(10)
                   + TestR3RevHStructuralRecordContract._SENT_LINE + chr(10))
        hits = _newly_landed_mask_lines(content, "", _SENTINEL_FORMS_RE)
        assert hits == [2], f"CRLF continuation not refused (G-F01): {hits}"
        assert sentinel_writeback_blocker("/any/path", "", content) is not None

    def test_crlf_continuation_end_to_end_reports_source_line(self, tmp_path: Path):
        p = tmp_path / "client.py"
        content = ('    "Authorization":\\x0d\n'
                   '    "' + chr(92) + 'u00abredacted-secret' + chr(92) + 'u00bb"\n')
        res = _write(p, content)
        assert res.get("error") and "write refused" in res["error"], repr(res)
        assert "line 2 would put" in res["error"], res["error"][:220]
        assert not p.exists(), "refused CRLF-continuation write still landed bytes"

    def test_previous_side_line_final_break_payload_round_trips_quiet(self):
        # G-F03 coverage: previous side with the line-final decoded-LF blank shape (rev G
        # only exercised the in-line shape). The blank separates header from sentinel in
        # BOTH models, so there is no hit anywhere and the exemption stays quiet — and a
        # payload that DOES hit (CRLF shape) round-trips quiet too while one more copy
        # of it is caught.
        from tools.file_tools_write_guards import sentinel_writeback_blocker
        quiet = ('    "Authorization":\\x0a\n'
                 '    "' + chr(92) + 'u00abredacted-secret' + chr(92) + 'u00bb"\n')
        assert sentinel_writeback_blocker("/any/path", quiet, quiet) is None
        hit = ('    "Authorization":\\x0d\n'
               '    "' + chr(92) + 'u00abredacted-secret' + chr(92) + 'u00bb"\n')
        assert sentinel_writeback_blocker("/any/path", hit, hit) is None, (
            "existing CRLF-continuation sentinel line must stay exempt")
        assert sentinel_writeback_blocker("/any/path", hit, hit + hit) is not None, (
            "one MORE CRLF-continuation copy must be refused")


class TestR4NoticeFamilyBoundary:
    """Round-3 review C-05 advisory: the NOTICE family must match the marker shapes the
    redactor really emits, not any word that merely starts the same way — plain prose such
    as ``[REDACTEDNESS]`` must stay quiet, or every document using that word pages someone.
    """

    @pytest.mark.parametrize("text,expected", [
        ("x [REDACTED] y", True),
        ("x [REDACTED PRIVATE KEY] y", True),
        ("auth\u00abredacted-secret\u00bb", True),
        ("auth\u00abredacted:ghp_\u2026\u00bb", True),
        ("a *** b", True),
        ("x [REDACTEDNESS] y", False),
        ("x \u00abredactedX\u00bb y", False),
    ])
    def test_notice_family_boundary(self, text, expected):
        from tools.file_tools_write_guards import _STAR_MASK_FORMS_RE
        assert bool(_STAR_MASK_FORMS_RE.search(text)) is expected, text
