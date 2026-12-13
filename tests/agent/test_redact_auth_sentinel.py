"""Regression gate for the auth-header contamination fix (gov t_53ef344a, R1/R2).

Before the fix the ``Authorization: <value>`` channel masked EVERY value with the log
mask on EVERY channel: a read_file view of source, docs or templates turned a real
credential into head/tail text shaped like a usable key, and turned short values —
and even the redactor's OWN sentinel output — into a literal ``***``. Models wrote
those views back verbatim; ``***`` is valid string content, so the corruption landed
silently as SyntaxError-grade source damage (issue-1208, the fix-1208 worktree).

R1 gives the auth channel the same file_read gate every sibling pass already had
(non-reusable sentinel on read views). R2 shape-whitelists placeholder values in
code so docs round-trip untouched — by SHAPE only, never by length or entropy.
Safety must not regress: a real credential still never appears in any view, and the
terminal/chat force channels keep their exact pre-fix shape.

Test class names carry the channel: a failure says which channel broke.
"""

import re

import pytest

from agent.redact import redact_sensitive_text

# High-entropy opaque fakes (no vendor prefix — the auth-header channel is the one
# under test). NEVER put a real credential in a test fixture.
LONG_FAKE = "FakeOpaque-7Kd93mPqXv2Lz84RtNw6YbH1Sg"      # 38 chars → pre-fix head6...tail4
SHORT_FAKE = "Ab9xQ2"                                      # 6 chars → pre-fix literal '***'
GH_FAKE = "ghp_5fA2b9Ck3dL7mN0pQ1rS4tU6vW8xY0zA2b4"        # vendor prefix → «redacted:ghp_…»


def _read_view(text: str) -> str:
    """The read_file / search_files render channel (tools/file_tools.py passes file_read=True)."""
    return redact_sensitive_text(text, file_read=True)


def _terminal_view(text: str) -> str:
    """The terminal output channel (tools/terminal_tool.py passes force=True, no file_read)."""
    return redact_sensitive_text(text, force=True)


def _auth_line(value: str) -> str:
    return f"Authorization: Bearer {value}"


class TestR1FileReadSentinelChannel:
    """R1: a file-read view of an Authorization header is a non-reusable sentinel."""

    def test_long_opaque_credential_read_view_is_nonreusable_sentinel(self):
        out = _read_view(_auth_line(LONG_FAKE))
        assert LONG_FAKE not in out, "real credential leaked through the auth channel"
        assert "\u00abredacted" in out, f"read view is not the sentinel form: {out!r}"

    def test_long_credential_read_view_has_no_head_tail_shape(self):
        # head6 + literal '...' + tail4 reads like a usable truncated key — that is the
        # exact shape that was written back into files (issue-1208).
        out = _read_view(_auth_line(LONG_FAKE))
        assert not re.search(
            re.escape(LONG_FAKE[:6]) + r".*?\.\.\..*?" + re.escape(LONG_FAKE[-4:]), out
        ), f"read view still hands back head/tail text: {out!r}"

    def test_short_credential_read_view_has_no_reusable_literal_star(self):
        # Acceptance probe (chief-engineer 12-01): the read view of a short-value auth
        # line must not present a bare '***' an agent can copy straight back.
        out = _read_view(_auth_line(SHORT_FAKE))
        assert SHORT_FAKE not in out, "short credential leaked"
        assert "***" not in out, f"literal *** backstop shape still present: {out!r}"

    def test_prefixed_credential_read_view_keeps_kind_label(self):
        out = _read_view(_auth_line(GH_FAKE))
        assert "5fA2b9" not in out and "A2b4" not in out, "token body material leaked in the read view"
        assert "«redacted:ghp_" in out, f"kind label missing from sentinel: {out!r}"


class TestR1ForceChannelsUnchanged:
    """Non-file_read channels (terminal / chat safety boundaries) keep the pre-fix mask shape."""

    def test_terminal_channel_keeps_head_tail_mask(self):
        out = _terminal_view(_auth_line(LONG_FAKE))
        assert LONG_FAKE not in out, "real credential leaked on the terminal channel"
        assert LONG_FAKE[:6] in out and LONG_FAKE[-4:] in out, \
            f"terminal channel changed its pre-fix head/tail shape: {out!r}"

    def test_terminal_channel_keeps_literal_star_for_short_values(self):
        out = _terminal_view(_auth_line(SHORT_FAKE))
        assert SHORT_FAKE not in out
        assert "***" in out, f"terminal channel shape changed (pre-fix emitted '***'): {out!r}"

    def test_plain_chat_force_channel_still_masks(self):
        assert GH_FAKE not in redact_sensitive_text(_auth_line(GH_FAKE), force=True)


class TestR2ReferenceSyntaxExemption:
    """R2 rev E (gov review D, D-F01): ONLY closed reference syntax, every byte
    explained by the grammar, survives a read view untouched (code_file). A default
    clause (${VAR:-def}) carries payload bytes that may be the secret, and escaped forms
    no longer exempt — see ``TestR2RevEExemptionShrank`` for the masked side. Convention
    shapes — env names, placeholder words, filler runs — are real-credential-wearable and
    mask (see ``TestR2RevDConventionShapesMasked``)."""

    @pytest.mark.parametrize("value", [
        "$API_TOKEN",
        "${API_TOKEN}",
        "%s",
        "%(name)s",
        "{token}",
        "{client.secret}",
        "<token>",
    ], ids=["$VAR", "${VAR}", "%s", "%(name)s",
            "braces-ref", "braces-attr", "angle-ref"])
    def test_reference_value_round_trips_in_read_view(self, value):
        text = _auth_line(value)
        assert _read_view(text) == text, f"reference {value!r} was rewritten in the read view"

    @pytest.mark.parametrize("value", [
        "$3cret!",        # reference PUNCTUATION worn by real material: first char is not proof
        "{unclosed",      # no closing delimiter -> not syntax
        "<x",             # ditto
        "%zz",            # not a conversion spec
        "Bearer%20",      # percent sign inside a real token
        "${API_TOKEN:-sk-live-Q7xR2mB9dF}",  # D-F01: default clause CARRIES the payload
        "${DB_URL:-postgres://user:hunter2}",  # default clause with embedded secret
        r"\${MCP_SKILLS_API_KEY}",  # escaped template literal: a backslash is not a reference
    ], ids=["$first-char", "brace-open-only", "angle-open-only", "pct-junk", "pct-enc",
            "default-clause-secret", "default-clause-url", "escaped-ref"])
    def test_reference_like_but_not_syntax_stays_masked(self, value):
        out = _read_view(_auth_line(value))
        assert value not in out, f"not a complete reference yet survived: {value!r}"

    def test_docs_reference_block_untouched(self):
        # F09 (rev C lineage): the fixture must be honest, compilable code with NO mask
        # literals (the first cut carried an unclosed quote and the very star shapes this
        # gate hunts). rev D: only COMPLETE references survive a docs block untouched.
        docs = (
            'API_DOCS = {\n'
            '    "auth_example": "Authorization: Bearer ${API_TOKEN}",\n'
            '    "basic_example": "Authorization: Basic %s",\n'
            '}\n'
            'def render(key):\n'
            '    return "Authorization: %s" % key\n'
        )
        assert _read_view(docs) == docs, "a reference-bearing docs block was rewritten"
        compile(docs, "<docs-fixture>", "exec")
        assert chr(42) * 3 not in docs, "docs fixture carries redaction mask text"
        assert "\u00abredacted" not in docs, "docs fixture carries sentinel text"

    def test_key_name_scenario_untouched(self):
        # Probe 3 from the ledger: the whole header as a dict KEY with a placeholder value.
        text = 'cfg = {"Authorization: Bearer $API_KEY": 1}'
        assert _read_view(text) == text

    def test_bare_scheme_line_untouched(self):
        assert _read_view("Authorization: Bearer") == "Authorization: Bearer"
        assert _read_view("Proxy-Authorization: Basic") == "Proxy-Authorization: Basic"

    def test_mixed_casing_header_name_placeholder_untouched(self):
        assert _read_view("aUtHoRiZaTiOn: Bearer ${GATEWAY_TOKEN}") == \
            "aUtHoRiZaTiOn: Bearer ${GATEWAY_TOKEN}"


class TestR2MarkerRoundTrip:
    """B4: the redactor must be idempotent on its own marker family — otherwise R1's
    sentinel gets rewritten to a literal '***' on the SECOND read (a new contamination
    loop replacing the old one)."""

    @pytest.mark.parametrize("masked", [
        "***",
        "\u00abredacted-secret\u00bb",
        "\u00abredacted:ghp_x\u00bb",
        "[REDACTED]",
        "[REDACTED PRIVATE KEY]",   # the space-cut form reaching the value group
    ], ids=["star3", "sentinel-secret", "sentinel-labeled", "bracket", "bracket-key"])
    def test_already_masked_value_survives_every_channel(self, masked):
        text = _auth_line(masked)
        assert _read_view(text) == text, "read view rewrote an already-masked value"
        assert _terminal_view(text) == text, "force channel rewrote an already-masked value"

    def test_double_read_is_stable(self):
        once = _read_view(_auth_line(GH_FAKE))
        twice = _read_view(once)
        assert twice == once, "second read rewrote the sentinel — the loop is not closed"

    def test_real_value_behind_a_marker_prefix_still_masks(self):
        # '***' PREFIXED onto real material is not a marker: only a fullmatch exempts.
        text = _auth_line("***MyRealPass9")
        out = _read_view(text)
        assert "MyRealPass9" not in out, "cleartext hiding behind a marker prefix leaked"


class TestR2ShapeNotLength:
    """B3: exemption is by SHAPE only. Length or entropy must never exempt — a short,
    long, low- or high-entropy value that is not a whitelisted shape stays masked even
    in code files; high-entropy real values are the whole point of the channel."""

    def test_high_entropy_value_still_masked_in_code_file_read(self):
        realish = "F4k3R3alS3cr3tV4lu3N0tAPlaceholder"   # 34 chars, mixed case+digits
        out = _read_view(_auth_line(realish))
        assert realish not in out, "high-entropy value exempted — shape whitelist breached"

    def test_long_lowercase_passphrase_still_masked(self):
        phrase = "correcthorsebatterystaple"             # lowercase but 25 chars: a passphrase
        out = _read_view(_auth_line(phrase))
        assert phrase not in out, "length-only exemption leaked a passphrase shape"

    def test_prefixed_credential_still_masked_in_code_file_read(self):
        out = _read_view(_auth_line(GH_FAKE))
        assert GH_FAKE not in out

    def test_code_file_without_file_read_still_masks_real_values(self):
        out = redact_sensitive_text(_auth_line(LONG_FAKE), code_file=True, force=True)
        assert LONG_FAKE[6:] not in out, "code_file alone must not expose the credential body"


class TestAuthorizationKeyNamesAndContainers:
    """The header hidden inside code structures: string values, dict keys, printed."""

    def test_string_literal_credential_becomes_sentinel(self):
        src = 'auth_line = "Authorization: Bearer ' + LONG_FAKE + '"'
        out = _read_view(src)
        assert LONG_FAKE not in out and "\u00abredacted" in out

    def test_dict_key_scenario_real_value_masked(self):
        src = 'cfg = {"Authorization: Bearer ' + LONG_FAKE + '": 1}'
        out = _read_view(src)
        assert LONG_FAKE not in out and "\u00abredacted" in out

    def test_proxy_authorization_variant_same_contract(self):
        out = _read_view(f"Proxy-Authorization: Bearer {LONG_FAKE}")
        assert LONG_FAKE not in out and "\u00abredacted" in out


class TestWriteBackRoundTripIsSafe:
    """The corruption mechanism end-to-end: what a read view shows, a model writes back.
    After the fix, writing the view back must not introduce literal '***'/'head6...tail4'
    text into the file, and the file must remain compilable."""

    def test_view_written_back_leaves_valid_python(self):
        src = (
            "def call(key):\n"
            '    return {"Authorization: Bearer $TOKEN"}\n'
        )
        view = _read_view(src)
        compile(view, "<round-trip>", "exec")            # a sentinel body stays legal string text
        assert LONG_FAKE not in view
        # and re-reading the written-back file changes nothing further (idempotent state)
        assert _read_view(view) == view


class TestR2RevCRealShapesStayMasked:
    """F02 (rev C): shapes a REAL credential can also wear are no longer exempt — pure
    digits (numeric API secrets exist), single words, passphrase chains, scheme-ish
    words. The first cut exempted all of them via isdigit() / flag-word / substring xxx,
    which was a protection regression, not a docs fix."""

    @pytest.mark.parametrize("value", [
        "123456789012",
        "Ab9xQ2",
        "sunshine",
        "correcthorsebattery",
        "correct-horse-battery",
        "token123",
        "password",
    ], ids=["digits12", "short-mixed", "word", "lower-run", "diceware", "schemeish", "weakpw"])
    def test_wearable_shape_stays_masked_in_read_view(self, value):
        out = _read_view(_auth_line(value))
        assert value not in out, (
            "wearable shape " + repr(value) + " was exempted in a code read")


class TestR2RevDConventionShapesMasked:
    """R2 rev D (gov review C round, F02): every convention class rev C still exempted is
    real-credential-wearable. The RFC bearer alphabet includes upper case, digits and
    underscore, so an opaque key CAN wear an env-name shape; self-hosted secrets ignore
    vendor formats; filler runs are exactly what weak keys look like. The exemption
    shrank to COMPLETE reference syntax only — SCREAMING_SNAKE, self-declaring word
    chains and dot/x filler runs now mask on the read view. Files carrying them stay
    editable: the pre-write sentinel gate refuses only NEW sentinel-form copy-back, and
    the refusal text routes values to their origin (F05)."""

    @pytest.mark.parametrize("value,expect", [
        ("your-token", "absent"), ("insert-here", "absent"), ("MY_KEY", "absent"),
        ("YOUR_API_KEY", "absent"), ("CHANGE_ME", "absent"), ("xxxx", "absent"),
        ("...", "rewritten"),
    ], ids=["your-token", "insert-here", "screaming", "your-key", "change-me",
            "xrun", "dots"])
    def test_convention_shape_masks_in_read_view(self, value, expect):
        line = _auth_line(value)
        out = _read_view(line)
        assert out != line, "convention shape " + repr(value) + " survived untouched"
        # D-F05 (rev E): the read view must emit the NON-REUSABLE sentinel family on
        # EVERY masked value — a bare star would keep the "valid string content an agent
        # can copy back" property the whole gate exists to remove.
        assert (chr(0xab) + "redacted") in out, (
            "read view fell back to a reusable star mask for " + repr(value) + ": " + repr(out))
        if expect == "absent":
            assert value not in out, "raw convention shape still visible in the view"
        # dots is the honest exception for the ABSENCE claim only: the sentinel itself
        # carries an ellipsis, so rewriting (and the sentinel above) is all we can prove.


class TestR2RevEExemptionShrank:
    """D-F01 (rev E): the three concessions that widened rev D's domain are gone. Direct
    unit probes on the shape predicate so the boundary is tested at the exact decision
    point, not only through the redaction pipeline."""

    @staticmethod
    def _exempt(value: str) -> bool:
        from agent.redact_headers import _auth_shape_is_placeholder
        return _auth_shape_is_placeholder(value)

    @pytest.mark.parametrize("value", [
        "${API_TOKEN:-sk-live-Q7xR2mB9dF}",   # default clause carrying a synthetic secret
        "${API_TOKEN:-changeme}",             # default clause at all: payload bytes
        r"\${MCP_SKILLS_API_KEY}",            # backslash-stripped analogy
        "$API_TOKEN,",                        # trailing punctuation after the closer
        "${API_TOKEN};", "${API_TOKEN}\"",    # ditto, other separators
        "%s and more",                        # conversion spec with payload tail
    ], ids=["default-secret", "default-word", "escaped-ref", "dollar-comma",
            "brace-semi", "brace-quote", "spec-tail"])
    def test_widened_forms_are_not_exempt(self, value):
        assert not self._exempt(value), "value carrying non-grammar bytes was exempted"

    @pytest.mark.parametrize("value", [
        "$API_TOKEN",
        "${API_TOKEN}",
        "{token}", "{client.secret}", "{token[0]}",
        "<token>", "<client.secret>",
        "%s", "%d", "%(name)s",
    ], ids=["$VAR", "${VAR}", "brace-name", "brace-attr", "brace-index", "angle",
            "angle-attr", "pct-s", "pct-d", "pct-named"])
    def test_closed_reference_forms_remain_exempt(self, value):
        assert self._exempt(value), "pure reference syntax lost its exemption"


class TestF01ForceNeverInheritsExemption:
    """F01 (rev C): force is the never-raw safety boundary. A caller that sets force
    together with code_file (or file_read) must NOT get the placeholder exemption —
    display surfaces mask everything, placeholders included."""

    _REF = "$API_TOKEN"

    def test_control_plain_code_channel_exempts(self):
        from agent.redact import redact_credential_shapes
        text = _auth_line(self._REF)
        assert redact_credential_shapes(text, code_file=True) == text

    def test_force_plus_code_file_never_exempts(self):
        from agent.redact import redact_credential_shapes
        text = _auth_line(self._REF)
        out = redact_credential_shapes(text, force=True, code_file=True)
        assert out != text, "force boundary inherited the code-file placeholder exemption"

    def test_force_plus_file_read_never_exempts(self):
        from agent.redact import redact_credential_shapes
        text = _auth_line(self._REF)
        out = redact_credential_shapes(text, force=True, file_read=True)
        assert out != text, "force+file_read leaked the exemption through"


class TestWriteBackBlockedEndToEnd:
    """F08 (rev C): the corruption loop closes AT THE WRITE through the real tool —
    a read view copied back verbatim is REFUSED (not just noticed) and the on-disk
    credential survives. The header literal is assembled from fragments so no complete
    header-shaped token exists in this source for any display masker to touch."""

    def test_read_view_written_back_is_refused(self, tmp_path):
        import json as _json
        from tools.builtin.files.tool import write_file_tool
        p = tmp_path / "svc.py"
        auth = "Author" + "ization"
        bel = "Be" + "arer "
        dq = chr(34)
        real = "HEADERS = {" + dq + auth + ":" + chr(32) + bel + LONG_FAKE + dq + chr(10)
        assert "error" not in _json.loads(write_file_tool(str(p), real))
        view = _read_view(real)
        assert LONG_FAKE not in view, "read view still shows the credential"
        assert chr(0xab) + "redacted" in view, "read view is not the sentinel form"
        res = _json.loads(write_file_tool(str(p), view))
        assert res.get("error") and "write refused" in res["error"], (
            "sentinel copy-back was not blocked: " + repr(res))
        assert LONG_FAKE in p.read_text(), "the refused write still damaged the file"
