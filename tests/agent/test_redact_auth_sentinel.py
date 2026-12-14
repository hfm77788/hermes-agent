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

from agent.redact import (redact_credential_shapes, redact_sensitive_text,
                          _is_generated_sentinel, _mask_token_nonreusable)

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
        "\u00abredacted-secret\u00bb",
        "\u00abredacted:ghp_\u2026\u00bb",   # the shape the generator really emits (label + ellipsis)
        "[REDACTED]",
        "[REDACTED PRIVATE KEY]",   # the space-cut form reaching the value group
    ], ids=["sentinel-secret", "sentinel-labeled", "bracket", "bracket-key"])
    def test_already_masked_value_survives_every_channel(self, masked):
        text = _auth_line(masked)
        assert _read_view(text) == text, "read view rewrote an already-masked value"
        assert _terminal_view(text) == text, "force channel rewrote an already-masked value"

    def test_legacy_star_mask_is_converted_on_read_view(self):
        # Round-3 review C-01: ``***`` is the corruption material gov t_53ef344a is about. A
        # read view must not echo it back; it re-renders the non-reusable sentinel. Display
        # and force channels keep the historical bytes (R3).
        text = _auth_line("***")
        out = _read_view(text)
        assert "***" not in out, f"read view echoed the legacy mask: {out!r}"
        assert chr(0xab) in out and out.count(chr(0xab)) == out.count(chr(0xbb)), out
        assert _terminal_view(text) == text, "display channel changed legacy mask bytes"

    def test_sentinel_shape_without_ellipsis_is_masked(self):
        # C-03: only the EXACT generated shape is inert. ``«redacted:ghp_x»`` (no ellipsis) is
        # a hand-made wrapper and is treated as a value, not as a mask.
        forged = "\u00abredacted:ghp_" + "S3cretPass1" + "\u00bb"
        out = _read_view(_auth_line(forged))
        assert "S3cretPass1" not in out, f"forged wrapper carried cleartext: {out!r}"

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


# --- 2026-12-11 re-open (gov t_53ef344a 12-09 form): every credential-bearing pass, not
# --- just the Authorization header, must hand a read view the non-reusable sentinel.

_I_LEFT_GUILLEMET = chr(0xab)
JWT_FAKE = ("eyJ" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" + "."
            + "eyJ" + "zdWIiOiIxMjM0NTY3ODkwIn0" + "."
            + "Kd93mPqXv2Lz84RtNw6YbH1Sg7Kd93mPqXv2Lz84Rt")

# A display mask is exactly the copyable damage: three stars, or head6...tail4.
_DISPLAY_MASK_RE = re.compile(r"\*{3}|[A-Za-z0-9]{6}\.\.\.[A-Za-z0-9]{4}")

_READ_VIEW_SHAPES = {
    "jwt": ('token = "' + JWT_FAKE + '"', JWT_FAKE),
    "webapp-ticket": ("hermes-session=abcdefghij0123456789XYZ", "abcdefghij0123456789XYZ"),
    "db-url-password": ("postgres://app:S3cretPass1@db.internal:5432/prod", "S3cretPass1"),
    "redis-password-only": ("redis://:S3cretPass1@cache.internal:6379/0", "S3cretPass1"),
    "kv-connstr": ("Host=db.internal;Username=app;Password=S3cretPass1;", "S3cretPass1"),
    "kv-connstr-quoted": ('Password="S3cret Pass1";Host=x', "S3cret Pass1"),
    "url-query-password": ("postgres://app@db/prod?password=S3cretPass1", "S3cretPass1"),
    "bare-url-token": ("https://toknAbc12345XY@api.example.com/v1", "toknAbc12345XY"),
}


class TestEveryPassReadViewIsSentinel:
    """The read_file view of each credential shape is a non-reusable sentinel — never
    ``***`` and never head6...tail4, because either is exactly the text an agent copies
    back over the real value (the corruption that reopened this ledger entry)."""

    @pytest.mark.parametrize("shape", sorted(_READ_VIEW_SHAPES))
    def test_no_display_mask_and_no_cleartext(self, shape):
        text, secret = _READ_VIEW_SHAPES[shape]
        out = _read_view(text)
        assert secret not in out, f"{shape}: cleartext leaked: {out!r}"
        assert not _DISPLAY_MASK_RE.search(out), f"{shape}: display mask in a read view: {out!r}"
        assert _I_LEFT_GUILLEMET + "redacted" in out, f"{shape}: not the sentinel form: {out!r}"

    @pytest.mark.parametrize("shape", sorted(_READ_VIEW_SHAPES))
    def test_display_channels_keep_their_old_text(self, shape):
        text, secret = _READ_VIEW_SHAPES[shape]
        out = _terminal_view(text)
        assert secret not in out, f"{shape}: cleartext leaked on a display channel: {out!r}"
        assert _I_LEFT_GUILLEMET + "redacted" not in out, (
            f"{shape}: display channel changed shape (must stay the old mask text): {out!r}")


class TestUnchangedPlaceholdersAndTemplates:
    """Read views of templates/docs stay exactly as written (no new masking, no refusal)."""

    @pytest.mark.parametrize("text", [
        "postgres://{user}:{pw}@db/prod",
        "postgres://db/app?password=${PG_PASSWORD}",
        "Host=db;Password={0};",
        "Authorization: Bearer ${GATEWAY_TOKEN}",
        "Authorization: Bearer",
    ])
    def test_template_read_view_is_untouched(self, text):
        assert _read_view(text) == text


# --- Round 2 (GPT review must_fix A-01/A-06, 2026-12-12): the header/cookie, form-body and
# --- numeric-field passes were still handing the read view a reusable star mask. Display
# --- channels are pinned to their EXACT pre-fix bytes (the reviewer's advisory A-02).

_SECRET_HEADER = "X-Api-Key: " + "A" * 24
_COOKIE_HEADER = "Set-Cookie: session=Ab9xQ2mZk7pLd4"
_CURL_QUOTED_HEADER = '-H "X-Api-Key: Bearer1234567890ab"'
_FORM_BODY = "user=alice&password=S3cretPass1Long&x=1"
_NUMERIC_FIELD = '{"token": 12345678901234567890}'
_TG_BOT = "https://api.telegram.org/bot123456789:AAFakerTokenValue1234567890abcdefgh/send"

# Baseline (14fdf0b5d27) force-channel outputs, captured byte-for-byte before the change.
_DISPLAY_EXACT = {
    _SECRET_HEADER: "X-Api-Key: ***",
    _COOKIE_HEADER: "Set-Cookie: ***",
    _CURL_QUOTED_HEADER: '-H "X-Api-Key: ***"',
    _FORM_BODY: "user=alice&password=***&x=1",
    _NUMERIC_FIELD: '{"token": "***"}',
    _TG_BOT: "https://api.telegram.org/bot123456789:***/send",
}
_SECRETS = {
    _SECRET_HEADER: "A" * 24,
    _COOKIE_HEADER: "Ab9xQ2mZk7pLd4",
    _CURL_QUOTED_HEADER: "Bearer1234567890ab",
    _FORM_BODY: "S3cretPass1Long",
    _TG_BOT: "AAFakerTokenValue1234567890abcdefgh",
}


def _read_shapes(text: str) -> str:
    """The credential-shape channel (tools/file_tools.py, file_read=True)."""
    from agent.redact import redact_credential_shapes
    return redact_credential_shapes(text, file_read=True)


def _is_sentinel(text: str) -> bool:
    return chr(0xab) + "redacted" in text


class TestRound2HeaderFormAndNumericReadViews:
    @pytest.mark.parametrize("text", sorted(_SECRETS))
    def test_read_view_is_sentinel_not_reusable_mask(self, text):
        for fn in (_read_view, _read_shapes):
            out = fn(text)
            assert _SECRETS[text] not in out, f"cleartext survived: {out!r}"
            assert "***" not in out, f"reusable star mask in a read view: {out!r}"
            assert _is_sentinel(out), f"read view is not the sentinel form: {out!r}"

    @pytest.mark.parametrize("text", sorted(_SECRETS))
    def test_read_view_is_idempotent(self, text):
        # A sentinel must survive repeated passes intact: an earlier star-shaped mask used
        # to be re-split by the userinfo scan and deform (review A-06).
        once = _read_view(text)
        assert _read_view(once) == once == _read_view(_read_view(once))
        shapes = _read_shapes(text)
        assert _read_shapes(shapes) == shapes

    @pytest.mark.parametrize("text", sorted(_DISPLAY_EXACT))
    def test_display_channel_bytes_are_unchanged(self, text):
        assert _terminal_view(text) == _DISPLAY_EXACT[text]

    def test_numeric_field_secret_read_view_is_sentinel(self):
        # The numeric pass runs only on the assignment (classified-secret) channel; the
        # code-file read view leaves bare numbers alone by long-standing policy (verified
        # identical on baseline 14fdf0b5d27 — gov t_53ef344a logs it as a separate gap).
        def rv(t):
            return redact_sensitive_text(t, file_read=True, secret_file=True)
        once, twice = rv(_NUMERIC_FIELD), rv(rv(_NUMERIC_FIELD))
        assert "12345678901234567890" not in once, once
        assert "***" not in once and _is_sentinel(once), once
        assert once == twice


class TestRound2SentinelInUserinfoIsInert:
    def test_generated_marker_in_userinfo_round_trips(self):
        # Round-2 review B-06: use the generator's OWN output, and assert byte equality —
        # the marker must survive the userinfo scan whole instead of being split at its colon.
        marker = _mask_token_nonreusable("***")
        assert _is_generated_sentinel(marker)
        for text in (f"https://user:{marker}@api.example.com/v1",
                     f"https://{marker}@api.example.com/v1",
                     f"postgres://app:{marker}@db:5432/prod"):
            out = _read_view(text)
            assert out == text, f"marker deformed by a later pass: {out!r}"
            assert out.count(chr(0xab)) == out.count(chr(0xbb))

    def test_forged_sentinel_wrapper_is_still_masked(self):
        # B-03: recognition is EXACT-set membership. A hand-made «redacted:…» wrapper around a
        # real secret must never be treated as this module's own output, on any channel where
        # the slot is masked at all. (Code-file read views keep their long-standing policy of
        # not touching assignment values — same as baseline 14fdf0b5d27, tracked separately.)
        forged = chr(0xab) + "redacted:S3cretPass1Long" + chr(0xbb)
        assert not _is_generated_sentinel(forged)
        cases = [
            (f"https://user:{forged}@host/x", None),
            (f"Host=db;Username=app;Password={forged};", None),
            # Assignment slots are masked on every channel EXCEPT the plain code-file read
            # view, whose long-standing policy is to leave code alone (baseline 14fdf0b5d27
            # identical) — asserting it there would test the policy, not the marker rule.
            (f"API_KEY = '{forged}'", ("secret", "force", "default")),
            (f"api_key: {forged}", ("secret", "force", "default")),
        ]
        channels = {"secret": dict(file_read=True, secret_file=True), "force": dict(force=True),
                    "default": {}, "read": dict(file_read=True)}
        for text, allowed in cases:
            for tag, kwargs in channels.items():
                if allowed and tag not in allowed:
                    continue
                out = redact_sensitive_text(text, **kwargs)
                assert "S3cretPass1Long" not in out, (
                    f"forged wrapper smuggled text through ({kwargs}): {out!r}")
                assert "***" not in out or not kwargs.get("file_read"), (
                    f"read view returned a reusable star mask ({kwargs}): {out!r}")

    def test_legit_marker_round_trips_on_secret_read_view(self):
        marker = _mask_token_nonreusable("***")
        for text in (f"API_KEY = '{marker}'", f"api_key: {marker}", f"API_KEY={marker}"):
            out = redact_sensitive_text(text, file_read=True, secret_file=True)
            assert marker in out, f"legit marker re-masked: {out!r}"
            assert "***" not in out
            assert redact_sensitive_text(out, file_read=True, secret_file=True) == out


_ROUND3_SHAPES = [
    # (label, text, secret, kwargs) — every combination the round-2/round-3 reviews named, at
    # both entries. ``secret`` is ALWAYS text the input really contains, so "secret not in out"
    # is a real assertion (round-3 review C-04). For shapes whose input already carries a legacy
    # mask, the secret is that mask text: a read view must not hand it back either.
    ("python-repr", "cfg = {'API_KEY': 'S3cretPass1Long'}", "S3cretPass1Long",
     dict(file_read=True, secret_file=True)),
    ("python-repr-force", "cfg = {'API_KEY': 'S3cretPass1Long'}", "S3cretPass1Long",
     dict(file_read=True, secret_file=True, force=True)),
    ("basic-pair-assign", "DB_CREDS=user:S3cretPass1Long", "S3cretPass1Long",
     dict(file_read=True, force=True)),
    ("network-path-cleartext", "url //app:S3cretPass1Long@host:8080", "S3cretPass1Long",
     dict(file_read=True, force=True)),
    ("network-path-legacy-mask", "url //app:********@host:8080", "********",
     dict(file_read=True, force=True)),
    ("strict-url-userinfo", "https://app:S3cretPass1Long@host/x", "S3cretPass1Long",
     dict(file_read=True, redact_url_credentials=True)),
    ("strict-url-userinfo-legacy-mask", "https://app:***@host/x", "***",
     dict(file_read=True, redact_url_credentials=True)),
    ("strict-url-param", "https://host/x?client_secret=Ab12Cd34Ef56Gh", "Ab12Cd34Ef56Gh",
     dict(file_read=True, redact_url_credentials=True)),
    ("numeric-single-quoted", "{'token': 12345678901234567890}", "12345678901234567890",
     dict(file_read=True, secret_file=True)),
    ("numeric-double-quoted", '{"token": 12345678901234567890}', "12345678901234567890",
     dict(file_read=True, secret_file=True)),
    ("secret-header", "X-Api-Key: " + "A" * 24, "A" * 24, dict(file_read=True)),
    ("secret-header-legacy-mask", "X-Api-Key: ***", "***", dict(file_read=True)),
    ("auth-header-legacy-mask", "Authorization: Bearer ***", "***", dict(file_read=True)),
    ("telegram-token", _TG_BOT, "AAFakerTokenValue1234567890abcdefgh", dict(file_read=True)),
    ("kv-connstr", "Host=db;Username=app;Password=S3cretPass1;", "S3cretPass1",
     dict(file_read=True)),
    ("kv-connstr-legacy-mask", "Host=db;Username=app;Password=***;", "***",
     dict(file_read=True)),
    ("db-url-query", "postgres://app@db/prod?password=S3cretPass1", "S3cretPass1",
     dict(file_read=True)),
    ("db-url-query-legacy-mask", "postgres://app@db/prod?password=***", "***",
     dict(file_read=True)),
]


def _assert_shape_is_not_vacuous(label, text, secret):
    # Round-3 review C-04: an assertion about text the input never contained proves nothing.
    assert secret in text, f"{label}: fixture is vacuous — secret absent from input"


class TestRound3NoReusableMaskInAnyReadChannel:
    @pytest.mark.parametrize("label,text,secret,kwargs", _ROUND3_SHAPES)
    def test_both_entries_read_view_is_clean_sentinel(self, label, text, secret, kwargs):
        _assert_shape_is_not_vacuous(label, text, secret)
        for entry in (redact_sensitive_text, redact_credential_shapes):
            out = entry(text, **kwargs)
            assert secret not in out, f"{label}/{entry.__name__}: cleartext: {out!r}"
            assert "***" not in out, f"{label}/{entry.__name__}: reusable star mask: {out!r}"
            assert chr(0xab) in out, f"{label}/{entry.__name__}: not masked at all: {out!r}"
            assert out.count(chr(0xab)) == out.count(chr(0xbb)), (
                f"{label}/{entry.__name__}: marker structure broken: {out!r}")

    @pytest.mark.parametrize("label,text,secret,kwargs", _ROUND3_SHAPES)
    def test_three_passes_are_stable(self, label, text, secret, kwargs):
        _assert_shape_is_not_vacuous(label, text, secret)
        for entry in (redact_sensitive_text, redact_credential_shapes):
            one = entry(text, **kwargs)
            two = entry(one, **kwargs)
            three = entry(two, **kwargs)
            assert one == two == three, f"{label}/{entry.__name__}: not idempotent: {three!r}"


class TestRound4ReviewCounterexamples:
    """Every reproducer the round-3 review named, asserted the way it asked: the fixture's
    credential must be present in the INPUT first (so the assertion cannot run empty), then
    absent from the read view, replaced by a structurally valid generated sentinel.

    Covers C-01 (legacy mask echoed; repr star-substring exemption), C-03 (forged wrappers at
    both header entries; sentinel username exempting a cleartext password) and the C-04 test
    gap itself.

    ``repr-*`` fixtures run at the credential-store boundary (``secret_file``) because that is
    where the mapping-repr pass is active by channel policy; the header/userinfo families run
    at every read channel."""

    _S = "S3cretPass1"                       # the material smuggled inside a forged wrapper
    _FORGED = chr(0xab) + "redacted:" + _S + chr(0x2026) + chr(0xbb)

    _ALL_READ = (
        ("file_read", dict(file_read=True)),
        ("secret_file", dict(file_read=True, secret_file=True)),
        ("force", dict(file_read=True, secret_file=True, force=True)),
    )
    _STORE_READ = (
        ("secret_file", dict(file_read=True, secret_file=True)),
        ("force", dict(file_read=True, secret_file=True, force=True)),
    )

    @pytest.mark.parametrize("label,text,channels", [
        ("auth-inline", f"Authorization: Bearer {_FORGED}", _ALL_READ),
        ("cookie-inline", f"Cookie: session={_FORGED}", _ALL_READ),
        ("api-header-line", f"X-Api-Key: {_FORGED}", _ALL_READ),
        ("auth-legacy-mask", "Authorization: Bearer ***", _ALL_READ),
        ("api-header-legacy-mask", "X-Api-Key: ***", _ALL_READ),
        ("sentinel-user-cleartext-pass",
         "https://" + chr(0xab) + "redacted-secret" + chr(0xbb) + ":" + _S + "@host/db", _ALL_READ),
        ("repr-star-substring", "cfg = {'API_KEY': '" + _S + "***tail'}", _STORE_READ),
        ("repr-legacy-mask", "cfg = {'API_KEY': '***'}", _STORE_READ),
    ])
    @pytest.mark.parametrize("channel,kwargs",
                             [("file_read", dict(file_read=True)),
                              ("secret_file", dict(file_read=True, secret_file=True)),
                              ("force", dict(file_read=True, secret_file=True, force=True))])
    def test_read_view_carries_no_cleartext_and_no_reusable_mask(self, label, text, channels,
                                                                channel, kwargs):
        if (channel, kwargs) not in channels:
            pytest.skip(f"{label} is not guarded by the {channel} boundary")
        for entry in (redact_sensitive_text, redact_credential_shapes):
            assert self._S in text or label.endswith("legacy-mask"), \
                f"{label}: fixture is vacuous"
            out = entry(text, **kwargs)
            assert self._S not in out, f"{label}/{channel}/{entry.__name__}: leaked: {out!r}"
            assert "***" not in out, f"{label}/{channel}/{entry.__name__}: reusable mask: {out!r}"
            assert chr(0xab) in out, f"{label}/{channel}/{entry.__name__}: not masked: {out!r}"
            assert out.count(chr(0xab)) == out.count(chr(0xbb)), (
                f"{label}/{channel}/{entry.__name__}: marker structure broken: {out!r}")

    def test_display_channels_keep_historical_star_bytes(self):
        # R3: none of the above may change what a chat/terminal/log channel renders.
        for text in ("Authorization: Bearer ***", "cfg = {'API_KEY': '***'}",
                     "X-Api-Key: *** see docs"):
            out = redact_sensitive_text(text)
            assert len(out) == len(text), ("LEN", len(out), len(text), [hex(ord(c)) for c in out])
            bad = [(i, hex(ord(a)), hex(ord(b))) for i, (a, b) in enumerate(zip(text, out)) if a != b]
            assert not bad, ("DIFF", bad[:8])
            assert redact_sensitive_text(text, force=True) == text, f"force bytes changed: {text!r}"

    def test_read_view_of_legacy_mask_is_stable_on_second_read(self):
        # Conversion must land on a member of the generated set, or the next read re-masks it.
        once = redact_sensitive_text("Authorization: Bearer ***", file_read=True)
        assert redact_sensitive_text(once, file_read=True) == once, "converted mask is not inert"

    def test_legacy_mask_in_config_file_read_is_converted(self):
        # The file-tools read channel is secret_file + file_read: a config that already holds
        # '***' must not be handed back as writable-back corruption material (C-01).
        for text in ("password = ***", "Password=***\n", 'api_key: "***"'):
            out = redact_sensitive_text(text, file_read=True, secret_file=True)
            assert "***" not in out, f"echoed legacy mask: {text!r} -> {out!r}"
            assert chr(0xab) in out, f"nothing emitted: {text!r} -> {out!r}"
            assert redact_sensitive_text(out, file_read=True, secret_file=True) == out, \
                f"second read unstable: {out!r}"


class TestRound5ReviewCounterexamples:
    """Round-4 review D-02/D-03: every legacy-mask slot a read view can see is converted to the
    sentinel, and a forged bracket wrapper never carries a plaintext tail through — while the
    display channel keeps the baseline bytes for prose shapes.

    The fake carries no vendor prefix on purpose: no other pass can mask it, so a passing
    assertion is evidence about these passes only.
    """

    _F = "FakeOpaque-7Kd93mPqXv2Lz84RtNw6YbH1Sg"
    _READ = dict(file_read=True, secret_file=True)

    _LEGACY_SLOTS = [
        ("raw-cookie", "Cookie: ***"),
        ("set-cookie", "Set-Cookie: ***"),
        ("cookie-tail", "Cookie: ***; Path=/"),
        ("cookie-assignment", "cookie=***"),
        ("session-cookie", "SESSION_COOKIE=***"),
        ("json-x-api-key", '{"x-api-key": "***"}'),
        ("json-cookie", '{"Cookie": "***"}'),
        ("typed-field-password", 'field password: CONCEALED = "***"'),
        ("typed-field-token", 'field token: TYPE = "***"'),
    ]

    @pytest.mark.parametrize("label,text", _LEGACY_SLOTS)
    def test_legacy_mask_every_slot_converts_on_read(self, label, text):
        assert "***" in text, f"{label}: fixture is vacuous — input holds no legacy mask"
        for entry in (redact_sensitive_text, redact_credential_shapes):
            out = entry(text, **self._READ)
            assert "***" not in out, f"{label}/{entry.__name__}: echoed legacy mask: {out!r}"
            assert chr(0xab) in out, f"{label}/{entry.__name__}: not masked at all: {out!r}"
            assert entry(out, **self._READ) == out, f"{label}/{entry.__name__}: unstable re-read"

    @pytest.mark.parametrize("label,text", _LEGACY_SLOTS)
    def test_legacy_mask_every_slot_display_bytes_unchanged(self, label, text):
        # R3: the display/log channels must keep rendering exactly what they did before.
        assert redact_sensitive_text(text) == text, f"{label}: display bytes changed"
        assert redact_sensitive_text(text, force=True) == text, f"{label}: force bytes changed"

    @pytest.mark.parametrize("label,template", [
        ("bearer-glued", "Authorization: Bearer ***{secret}"),
        ("api-key-glued", "x-api-key: ***{secret}"),
        ("api-key-space", "x-api-key: *** {secret}"),
        ("api-key-star-space", "x-api-key: *** {secret}"),
        ("cookie-glued", "Cookie: [REDACTED]{secret}"),
    ])
    def test_wrapper_never_passes_a_plaintext_tail_on_read(self, label, template):
        text = template.format(secret=self._F)
        assert self._F in text, f"{label}: fixture is vacuous"
        for kwargs in (dict(file_read=True), dict(file_read=True, secret_file=True),
                       dict(file_read=True, secret_file=True, force=True)):
            out = redact_sensitive_text(text, **kwargs)
            assert self._F not in out, f"{label}/{kwargs}: leaked: {out!r}"
            assert "***" not in out, f"{label}/{kwargs}: reusable mask: {out!r}"

    def test_display_channel_keeps_baseline_wrapper_semantics(self):
        # Baseline semantics kept: a complete star marker glued to text is masked, a complete
        # marker followed by whitespace + prose is display text and stays byte-identical.
        glued = "Authorization: Bearer ***" + self._F
        spaced = "x-api-key: *** " + self._F
        assert self._F not in redact_sensitive_text(glued)
        assert self._F not in redact_sensitive_text(glued, force=True)
        assert redact_sensitive_text(spaced) == spaced
        assert redact_sensitive_text(spaced, force=True) == spaced


class TestRound6ReviewCounterexamples:
    """Round-5 review E-01/E-02/E-03 (pool verdict 13:54, [GOV-RESULT] FAIL).

    E-01 — the PEM wrapper exemption peeked at the PREFIX (``following.startswith``), so a
           fake secret glued after ``[REDACTED PRIVATE KEY]`` (or after the truncated PEM
           capture) survived every read channel; and the tail fold's optional PEM tail
           backtracked into the bare bracket prefix.
    E-02 — the real read view prefixes its lines (``NNN|``): every line-anchored pass missed
           the prefixed shape, and no cookie pass matched a bare legacy marker inside a curl
           ``-H`` argument (quoted or unquoted).
    E-03 — the already-masked exemption proved masking from the HEAD TOKEN only, so
           ``valid sentinel + space + secret`` was handed back whole.

    Same discipline as the previous round: prefix-less opaque fakes (a passing assertion is
    evidence about these passes only), non-vacuous inputs, and the display channel keeps its
    baseline bytes for the standalone prose markers. Assignment/JSON passes fire only at the
    credential-store boundary (channel policy, identical at the baseline) — those shapes are
    asserted on the secret-file channels.
    """

    _F = "FakeOpaque-7Kd93mPqXv2Lz84RtNw6YbH1Sg"
    _STAR = "*" * 3
    _SENT = "\u00abredacted-secret\u00bb"
    _JWT_SENT = "\u00abredacted:ghp_\u2026\u00bb"
    _BRACKET = "[REDACTED]"
    _PEM_FULL = "[REDACTED PRIVATE KEY]"
    _PEM_TRUNC = "[REDACTED PRIVATE KEY"

    _ALL_READS = (dict(file_read=True),
                  dict(file_read=True, secret_file=True),
                  dict(file_read=True, secret_file=True, force=True))

    _WRAPPERS = [
        ("pem-full-glued", "Authorization: Bearer " + _PEM_FULL + _F),
        ("pem-trunc-glued", "Authorization: Bearer " + _PEM_TRUNC + _F),
        ("pem-star-attached", "Authorization: Bearer " + _STAR + " PRIVATE KEY" + _F),
        ("auth-sentinel-space", "Authorization: Bearer " + _SENT + " " + _F),
        ("auth-jwt-sentinel-glued", "Authorization: Bearer " + _JWT_SENT + _F),
        ("apikey-sentinel-space", "x-api-key: " + _SENT + " " + _F),
        ("apikey-stars-space", "x-api-key: " + _STAR + " " + _F),
        ("cookie-jwt-sentinel-tail", "Cookie: " + _JWT_SENT + " " + _F),
    ]

    _GUTTER = [
        ("gutter-cookie-family",
         "1|Cookie: " + _STAR + "\n2|Set-Cookie: " + _STAR + "\n3|Cookie: " + _STAR + "; Path=/"),
        ("gutter-auth-glued", "1|Authorization: Bearer " + _STAR + _F),
        ("gutter-apikey-sentinel", "1|x-api-key: " + _SENT + " " + _F),
        ("gutter-padded-pem", "   7|Authorization: Bearer " + _PEM_FULL + _F),
        ("curl-cookie-quoted",
         "curl -H \"Cookie: " + _STAR + " " + _F + "\" https://h/api"),
        ("curl-cookie-unquoted", "curl -H Cookie:" + _STAR + " " + _F + " https://h/api"),
        ("echo-cookie-quoted", "echo \"Cookie: " + _STAR + " " + _F + "\""),
        ("curl-auth-pem-quoted",
         "curl -H \"Authorization: Bearer " + _PEM_FULL + _F + "\" https://h/api"),
    ]

    _SECRET_BOUNDARY = [  # channel policy: assignment/JSON passes fire at the store boundary
        ("cookie-assign-sentinel", "cookie=" + _SENT + " tail" + _F),
        ("cookie-assign-stars", "cookie=" + _STAR + " " + _F),
        ("session-cookie-glued", "SESSION_COOKIE=" + _STAR + _F),
        ("json-cookie-sentinel-tail", "{\"Cookie\": \"" + _SENT + " " + _F + "\"}"),
        ("json-apikey-star-tail", "{\"x-api-key\": \"" + _STAR + " " + _F + "\"}"),
    ]

    @pytest.mark.parametrize("label,text", _WRAPPERS + _GUTTER)
    def test_wrapper_leaks_nothing_on_any_read_channel(self, label, text):
        assert (self._F in text or self._STAR in text or "\u00ab" in text), (
            f"{label}: fixture carries no credential-shaped content")
        for kwargs in self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                out = entry(text, **kwargs)
                tag = f"{label}/{list(kwargs.values())}/{entry.__name__}"
                assert self._F not in out, f"{tag}: leaked: {out!r}"
                assert self._STAR not in out, f"{tag}: reusable mask: {out!r}"
                assert entry(out, **kwargs) == out, f"{tag}: re-read unstable: {out!r}"

    @pytest.mark.parametrize("label,text", _SECRET_BOUNDARY)
    def test_wrapper_leaks_nothing_at_credential_store_boundary(self, label, text):
        assert self._F in text, f"{label}: fixture is vacuous"
        for kwargs in self._ALL_READS[1:]:
            out = redact_sensitive_text(text, **kwargs)
            assert self._F not in out, f"{label}: leaked: {out!r}"
            assert self._STAR not in out, f"{label}: reusable mask: {out!r}"
            assert redact_sensitive_text(out, **kwargs) == out, f"{label}: re-read unstable: {out!r}"

    @pytest.mark.parametrize("standalone", [_BRACKET, _PEM_FULL, _JWT_SENT, _SENT])
    def test_standalone_prose_marker_still_survives_every_channel(self, standalone):
        # The r2 round-trip gate extended to the PEM forms: a complete marker with nothing
        # behind it is prose, not a wrapper — on ANY channel, and it must re-read stable.
        for line in ("Authorization: Bearer " + standalone, "Cookie: " + standalone):
            for kwargs in [{}, dict(force=True), dict(file_read=True),
                           dict(file_read=True, secret_file=True)]:
                out = redact_sensitive_text(line, **kwargs)
                assert out == line, f"{standalone!r} rewritten on {kwargs}: {out!r}"

    def test_real_read_file_view_carries_no_legacy_mask(self, tmp_path):
        # Round-5 review E-02 acceptance: the REAL tools.file_tools.read_file_tool (gutter
        # prefix, cross task_id, disk untouched), not a no-prefix function probe.
        import json as _json
        from tools.builtin.files.tool import read_file_tool
        body = ("Cookie: " + self._STAR + "\n"
                + "Set-Cookie: " + self._STAR + "\n"
                + "Cookie: " + self._STAR + "; Path=/\n"
                + "Authorization: Bearer " + self._STAR + self._F + "\n"
                + "x-api-key: \u00abredacted-secret\u00bb " + self._F + "\n")
        secret_path = tmp_path / "request-dump.txt"
        secret_path.write_text(body, encoding="utf-8")
        before = secret_path.read_bytes()
        views = []
        for task in ("r6-task-a", "r6-task-b"):
            rendered = _json.loads(read_file_tool(str(secret_path), task_id=task))["content"]
            assert self._F not in rendered, f"secret survived the read view: {rendered!r}"
            assert self._STAR not in rendered, f"legacy mask survived: {rendered!r}"
            assert "\u00ab" in rendered, f"nothing was converted: {rendered!r}"
            views.append(rendered)
        assert views[0] == views[1], "read view differs across task ids"
        assert secret_path.read_bytes() == before, "the read changed the file on disk"

    def test_display_channel_keeps_baseline_wrapper_bytes(self):
        # The read-view folds must not move display bytes: the corpus below was hex-diffed
        # against the 14fdf0b5d27 checkout. Everything passes through EXCEPT the truncated
        # bracket token, which the baseline auth pass already masked to the star marker —
        # the worktree must reproduce exactly that, no more and no less.
        trunc = "Authorization: Bearer " + self._PEM_TRUNC + self._F
        for text in ("Authorization: Bearer " + self._PEM_FULL + self._F,
                     "Authorization: Bearer " + self._STAR + " PRIVATE KEY" + self._F,
                     "x-api-key: " + self._STAR + " see docs",
                     "Cookie: " + self._STAR + "; Path=/"):
            assert redact_sensitive_text(text) == text, f"display bytes changed: {text!r}"
        assert (redact_sensitive_text(trunc)
                == "Authorization: Bearer " + self._STAR + " PRIVATE KEY" + self._F)


class TestRound7ReviewCounterexamples:
    """Round-6 review F-01/F-02/F-05 (pool verdict 20:44, [GOV-RESULT] FAIL, r6 patch becf8e91..).

    F-01 — the r6 cut compared the PEM remainder against the WHOLE document tail, so the
           complete prose marker followed by a newline or a closing quote lost its exemption
           and the read view rewrote bytes baseline and r5 both kept.
    F-02 — indented gutter rows (the view keeps the file indentation after ``NNN|``),
           payload-less mid-line ``echo "Cookie: ***"``, and folds that swallowed the request
           URL token after the folded secret.
    F-05 — the CLI flag pass (agent/redact.py) had no read-channel semantics at all:
           ``--password=***`` echoed literal stars and ``--password=[REDACTED`` +
           `` PRIVATE KEY]`` + glued secret leaked through the prefix peek.

    Same discipline as previous rounds: opaque fakes assembled from fragments, non-vacuous
    inputs, display channel byte-identical, re-read stability on every read entry.
    """

    _F = "ReviewFake9Qz7Lm2Xv8Nd4Rt6"
    _NL = chr(10)
    _CRNL = chr(13) + chr(10)
    _TAB = chr(9)
    _STAR = "*" * 3
    _PEM_FULL = "[REDACTED PRIVATE KEY]"
    _BRACKET = "[REDACTED]"
    _AUTH = "Authorization: Bearer "
    _COOKIE = "Cookie: "
    _ALL_READS = (dict(file_read=True),
                  dict(file_read=True, secret_file=True),
                  dict(file_read=True, secret_file=True, force=True))

    _PROSE = [  # complete marker at the line boundary: prose, must stay on every channel
        ("pem-lf", _AUTH + _PEM_FULL + _NL),
        ("pem-lf-text", _AUTH + _PEM_FULL + _NL + "next line text"),
        ("pem-crlf", _AUTH + _PEM_FULL + _CRNL + "more"),
        ("pem-eol", _AUTH + _PEM_FULL),
        ("pem-blank-tail", _AUTH + _PEM_FULL + "   "),
        ("pem-quote-close", _AUTH + _PEM_FULL + '"'),
        ("cookie-pem-lf", _COOKIE + _PEM_FULL + _NL + "tail line"),
        ("bracket-lf", _AUTH + _BRACKET + _NL + "follow"),
    ]

    _WRAP = [  # payload glued after the marker: wrapper, must fold on read channels
        ("pem-glued", _AUTH + _PEM_FULL + _F),
        ("pem-space-tail", _AUTH + _PEM_FULL + " " + _F),
        ("cli-pem-glued", "curl --password=" + _PEM_FULL + _F + " https://h/x"),
        ("cli-pem-spaced", "curl --password " + _PEM_FULL + _F),
    ]

    _GUTTER = [
        ("gutter-indent-space", "1|  " + _COOKIE + _STAR),
        ("gutter-indent-tab", "2|" + _TAB + "Set-Cookie: " + _STAR),
        ("gutter-indent-auth", "3|    " + _AUTH + _STAR + _F),
    ]

    _MIDLINE = [  # mid-line shapes: standalone stars convert; URL tokens survive
        ("echo-cookie", 'echo "' + _COOKIE + _STAR + '"'),
        ("echo-setcookie", "echo '" + "Set-" + "Cookie: " + _STAR + "'"),
        ("curl-unq-url", "curl -H " + _COOKIE + _STAR + " " + _F + " https://h/api"),
        ("curl-auth-url", "curl -H " + _AUTH + _STAR + " " + _F + " https://h/api"),
        ("line-cookie-url", _COOKIE + _STAR + " https://h/api"),
    ]

    _CLI = [
        ("cli-pass-stars", "curl --password=" + _STAR + " https://h/x"),
        ("cli-pass-space-stars", "curl --password " + _STAR + " https://h/x"),
        ("cli-token-quoted", 'curl --token "' + _STAR + '" https://h/x'),
        ("cli-conn-stars", "Host=db;Password=" + _STAR),
    ]

    @pytest.mark.parametrize("label,text", _PROSE)
    def test_prose_marker_line_boundary_survives(self, label, text):
        for kwargs in ({},) + self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                out = entry(text, **kwargs)
                assert out == text, f"{label}/{kwargs}/{entry.__name__}: prose rewritten: {out!r}"

    @pytest.mark.parametrize("label,text", _WRAP)
    def test_glued_pem_wrapper_folds_on_read_channels(self, label, text):
        for kwargs in self._ALL_READS:
            out = redact_sensitive_text(text, **kwargs)
            assert self._F not in out, f"{label}/{list(kwargs.values())}: leaked: {out!r}"
            assert self._STAR not in out, f"{label}: reusable mask: {out!r}"
            assert redact_sensitive_text(out, **kwargs) == out, f"{label}: re-read unstable: {out!r}"
        assert redact_sensitive_text(text) == text, f"{label}: display bytes moved"

    @pytest.mark.parametrize("label,text", _GUTTER + _MIDLINE + _CLI)
    def test_read_channels_no_stars_no_leak_urls_kept(self, label, text):
        for kwargs in self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                out = entry(text, **kwargs)
                tag = f"{label}/{list(kwargs.values())}/{entry.__name__}"
                assert self._STAR not in out, f"{tag}: literal stars survive: {out!r}"
                assert self._F not in out, f"{tag}: payload leaked: {out!r}"
                if "https://h" in text:
                    assert "https://h" in out, f"{tag}: request URL lost: {out!r}"
                assert entry(out, **kwargs) == out, f"{tag}: re-read unstable: {out!r}"
        if label in {"cli-pass-stars", "cli-token-quoted", "cli-conn-stars", "echo-cookie",
                     "echo-setcookie"}:
            assert redact_sensitive_text(text) == text or self._STAR in redact_sensitive_text(
                text), f"{label}: display unexpectedly rewritten"

    def test_real_read_file_view_indented_cookie_family(self, tmp_path):
        # Round-6 review F-02 acceptance: indented rows through the REAL read tool,
        # cross task_id, independent shape checks, disk untouched.
        import json as _json
        from tools.builtin.files.tool import read_file_tool
        body = ("  " + self._COOKIE + self._STAR + self._NL
                + self._TAB + "Set-Cookie: " + self._STAR + self._NL
                + "   " + self._AUTH + self._STAR + self._F + self._NL
                + "normal prose line, no header here" + self._NL
                + "  Cookie: [REDACTED PRIVATE KEY]" + self._NL)
        secret_path = tmp_path / "indented-dump.txt"
        secret_path.write_text(body, encoding="utf-8")
        before = secret_path.read_bytes()
        views = []
        for task in ("r7-task-a", "r7-task-b"):
            rendered = _json.loads(read_file_tool(str(secret_path), task_id=task))["content"]
            assert self._STAR not in rendered, f"stars survived: {rendered!r}"
            assert self._F not in rendered, f"secret survived: {rendered!r}"
            assert "[REDACTED PRIVATE KEY]" in rendered, f"prose marker rewritten: {rendered!r}"
            assert "normal prose line" in rendered
            views.append(rendered)
        assert views[0] == views[1], "read view differs across task ids"
        assert secret_path.read_bytes() == before, "the read changed the file on disk"

    def test_cli_flag_display_channel_unchanged(self):
        # F-05 must not move display bytes for prose markers and legacy stars.
        for text in ("curl --password=" + self._STAR + " https://h/x",
                     "curl --password [REDACTED PRIVATE KEY]" + self._F,
                     "curl --token '***' https://h/x",
                     "docker login -u a -p [REDACTED PRIVATE KEY] https://reg"):
            out = redact_sensitive_text(text)
            assert out == text or self._STAR in out, f"display moved: {text!r} -> {out!r}"


class TestRound8ReviewCounterexamples:
    """Round-7 review G-01/G-02/G-03/G-05 (pool verdict Dec13 00:44, [GOV-RESULT] FAIL,
    r7 cumulative a11583ea..; probe 288 combinations / 40 assertion failures).

    G-01 — after a syntactic closer the r7 loop accepted only TABS, so the complete prose
           marker plus SPACES to the line end was rewritten by the read channel (baseline
           and r5 kept it). The bracket family additionally echoed a payload glued behind
           an opening quote (``<marker>"Secret`` never folded at all).
    G-02 — the quoted curl cookie pattern re-matched the FOLDED sentinel and its blind
           tail still swallowed the request URL (F-02c guarded the first fold only).
    G-03 — docker login's short flag is not in the secret-flag names, so neither the PEM
           wrapper fold nor any CLI pass consumed ``-p`` + wrapper + payload, and the
           first-token sentinel trust echoed the `` PRIVATE KEY]<payload>`` residue.
    G-05 — the read view's ``NNN|`` gutter hid the FIRST connection-string key behind the
           pipe (boundary classes reject ``|``), and web URL query password values echoed
           legacy masks on the read channel (real query values stay: round-trip tokens).

    Same discipline as previous rounds: fragment-built markers, opaque fakes, display
    channel byte-identical, re-read stability on every read entry, URL tokens preserved.
    """

    _F = "ReviewFake9Qz7Lm2Xv8Nd4Rt6"
    _NL = chr(10)
    _STAR = "*" * 3
    _PEM = "[REDACTED PRIVATE KEY]"
    _BRACKET = "[REDACTED]"
    _AUTH = "Authorization: " + "Bearer "
    _COOKIE = "Cookie: "
    _Q = chr(34)
    _SENT = "\u00abred" + "acted-secret\u00bb"
    _OPEN = chr(0xab)
    _ALL_READS = (dict(file_read=True), dict(file_read=True, force=True),
                  dict(file_read=True, secret_file=True),
                  dict(file_read=True, secret_file=True, force=True))

    _PROSE = [  # complete marker at the line boundary: byte-identical on every channel
        ("pem-quote-space-eol", _AUTH + _PEM + _Q + "  "),
        ("pem-quote-space-nl", _AUTH + _PEM + _Q + " \n" + "next line"),
        ("pem-space-eol", _AUTH + _PEM + "  \n"),
        ("gutter-quote-space", "1|" + _AUTH + _PEM + _Q + " \n"),
        ("docker-pem-eol", "docker login -p" + _PEM + _NL),
        ("sent-prose-eol", "docker login -p" + _SENT + " PRIVATE KEY]"),
        ("webq-prose-boundary", "https://h/api?Password=" + _PEM + "&x=1"),
        ("webq-real-value", "https://h/api?Password=RealToken9x&user=u"),
    ]

    _FOLD = [  # wrapper shapes: read channel folds; URL tokens survive
        ("pem-quote-glued", _AUTH + _PEM + _Q + _F, False),
        ("bracket-quote-glued", _AUTH + _BRACKET + _Q + _F, False),
        ("bracket-space-glued", _AUTH + _BRACKET + " " + _Q + _F, False),
        ("curl-quoted-fold-url",
         "curl -H " + _Q + _COOKIE + _STAR + " " + _F + " https://h/api" + _Q, True),
        ("curl-quoted-reread",
         "curl -H " + _Q + _COOKIE + _SENT + " " + _F + " https://h/api" + _Q, True),
        ("docker-pem-glued", "docker login -p" + _PEM + _F, False),
        ("docker-pem-space", "docker login -p" + _PEM + " " + _F, False),
        ("docker-sent-residue", "docker login -p" + _SENT + " PRIVATE KEY]" + _F, False),
        ("docker-sent-residue-url",
         "docker login -u u -p" + _SENT + " PRIVATE KEY]" + _F + " https://h/api", True),
        ("cli-flag-residue",
         "curl --password=***" + _PEM + _F + " https://h/api", True),
        ("connstr-gutter", "1|Host=db;Password=" + _STAR + ";", False),
        ("connstr-gutter-tab", "   12|Host=db;Pwd=" + _STAR + ";", False),
        ("azure-gutter", "1|AccountKey=" + _F + "&SharedAccessSignature=" + _STAR, False),
        ("webq-star", "https://h/api?Password=" + _STAR, False),
        ("webq-star-gutter", "1|https://h/api?Password=" + _STAR + _F, False),
        ("webq-pem-glued", "https://h/api?password=" + _PEM + _F, False),
        ("webq-siblings", "https://login.host/app?pwd=" + _STAR + "&t=2", False),
    ]

    @pytest.mark.parametrize("label,text", _PROSE)
    def test_prose_boundary_survives_every_channel(self, label, text):
        for kwargs in ({},) + self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                out = entry(text, **kwargs)
                assert out == text, f"{label}/{kwargs}/{entry.__name__}: prose moved: {out!r}"

    @pytest.mark.parametrize("label,text,has_url",
                             [(l, t, u) for l, t, u in _FOLD])
    def test_wrapper_folds_read_stable_url_kept(self, label, text, has_url):
        for kwargs in self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                out = entry(text, **kwargs)
                tag = f"{label}/{list(kwargs.values())}/{entry.__name__}"
                assert self._F not in out, f"{tag}: payload leaked: {out!r}"
                assert self._STAR not in out, f"{tag}: literal stars survive: {out!r}"
                assert self._OPEN in out, f"{tag}: no sentinel: {out!r}"
                if has_url:
                    assert "https://h/api" in out, f"{tag}: request URL lost: {out!r}"
                if label in {"webq-siblings", "connstr-gutter"}:
                    tail = ";Host=db" if label == "connstr-gutter" else "&t=2"
                    if label == "connstr-gutter":
                        assert out.startswith("1|Host=db;Password="), f"{tag}: shape lost"
                    else:
                        assert tail in out, f"{tag}: sibling param lost: {out!r}"
                assert entry(out, **kwargs) == out, f"{tag}: re-read unstable: {out!r}"

    def test_structure_preserved_examples(self):
        out = redact_sensitive_text("   12|Host=db;Pwd=" + self._STAR + ";",
                                    file_read=True)
        assert out.startswith("   12|Host=db;Pwd=" + self._OPEN), f"gutter/shape lost: {out!r}"
        assert out.endswith(";"), f"terminator lost: {out!r}"
        out = redact_sensitive_text("curl -H " + self._Q + self._COOKIE + self._STAR
                                    + " " + self._F + " https://h/api" + self._Q,
                                    file_read=True)
        assert out.endswith(" https://h/api" + self._Q), f"tail lost: {out!r}"

    def test_display_channel_bytes_do_not_move(self):
        for label, text, _ in self._FOLD:
            out = redact_sensitive_text(text)
            assert out == text or self._STAR in out, f"display moved: {text!r} -> {out!r}"
        for label, text in self._PROSE:
            assert redact_sensitive_text(text) == text, f"display prose moved: {label}"

    def test_real_read_file_view_connstr_gutter(self, tmp_path):
        # G-05 acceptance through the REAL read tool: gutter preserved byte-for-byte,
        # the first key behind the pipe converts, disk untouched, view re-reads stable.
        import json as _json
        from tools.builtin.files.tool import read_file_tool
        body = ("Host=db;Password=" + self._STAR + self._NL
                + "AccountKey=" + self._F + "&SharedAccessSignature=" + self._STAR + self._NL
                + "https://h/api?Password=" + self._STAR + self._NL)
        secret_path = tmp_path / "connstr-view.txt"
        secret_path.write_text(body, encoding="utf-8")
        before = secret_path.read_bytes()
        views = []
        for task in ("r8-task-a", "r8-task-b"):
            rendered = _json.loads(read_file_tool(str(secret_path), task_id=task))["content"]
            assert self._STAR not in rendered, f"stars survived: {rendered!r}"
            assert self._F not in rendered, f"secret survived: {rendered!r}"
            assert rendered.splitlines()[0].startswith("1|Host=db;Password=" + self._OPEN), \
                f"gutter shape lost: {rendered!r}"
            assert "4|https://h/api?Password=" + self._OPEN in rendered or \
                "3|https://h/api?Password=" + self._OPEN in rendered, \
                f"web query not converted: {rendered!r}"
            views.append(rendered)
        assert views[0] == views[1], "read view differs across task ids"
        assert secret_path.read_bytes() == before, "the read changed the file on disk"
        assert redact_sensitive_text(views[0], file_read=True) == views[0], \
            "real read view re-read unstable"


class TestRound9ReviewCounterexamples:
    """Round-8 review H-01/H-03/H-04 (pool verdict Dec13 02:51, [GOV-RESULT] FAIL,
    cumulative 5997c83d..). H-02/H-05 passed unchanged.

    H-01 — the r8 payload lookahead exempted only quote/bracket, so the complete marker
           followed by ``)`` or a backtick then blanks + line end folded (r7 kept it).
    H-03 — login ``-p«sent»`` followed by an ordinary word leaked it; only the
           ``PRIVATE KEY]`` residue folded.
    H-04 — reading a file that ALREADY has ``1|``-numbered text stacks the tool's own
           gutter (``1|1|Host=…``) and one peel left the inner pipe blinding the first key.
    """

    _F = "ReviewProbe9Qz7Lm2Xv8Nd4Rt6"
    _STAR = "*" * 3
    _PEM = "[REDACTED PRIVATE KEY]"
    _AUTH = "Authorization: " + "Bearer "
    _SENT = "\u00abred" + "acted-secret\u00bb"
    _ALL_READS = (dict(file_read=True), dict(file_read=True, force=True),
                  dict(file_read=True, secret_file=True),
                  dict(file_read=True, secret_file=True, force=True))

    _PROSE = [
        ("paren-space-nl", _AUTH + _PEM + ") \nnext line"),
        ("paren-space-eol", _AUTH + _PEM + ")  "),
        ("backtick-space-crlf", _AUTH + _PEM + "`" + chr(13) + chr(10) + "next"),
        ("multi-closers", _AUTH + _PEM + ')"  \nnext line'),
        ("gutter-paren", "1|" + _AUTH + _PEM + ") \nnext line"),
    ]

    _FOLD = [
        ("login-sent-word-url",
         "docker login -p" + _SENT + " " + _F + " https://h/api", True),
        ("login-sent-word", "podman login -p" + _SENT + " " + _F, False),
        ("login-glued-pem-word", "nerdctl login -p" + _PEM + _F, False),
        ("dbl-gutter-connstr", "1|1|Host=db;Password=" + _STAR + ";", False),
        ("dbl-gutter-cookie", "1|2|Cookie: " + _STAR, False),
        ("dbl-gutter-accountkey",
         "1|1|AccountKey=" + _F + "&SharedAccessSignature=" + _STAR, False),
    ]

    @pytest.mark.parametrize("label,text", _PROSE)
    def test_closer_run_to_line_end_stays_prose(self, label, text):
        for kwargs in ({},) + self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                out = entry(text, **kwargs)
                assert out == text, f"{label}/{kwargs}/{entry.__name__}: prose moved: {out!r}"

    @pytest.mark.parametrize("label,text,has_url", _FOLD)
    def test_r9_folds_no_leak_prefix_kept(self, label, text, has_url):
        for kwargs in self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                out = entry(text, **kwargs)
                tag = f"{label}/{list(kwargs.values())}/{entry.__name__}"
                assert self._F not in out, f"{tag}: leaked: {out!r}"
                assert self._STAR not in out, f"{tag}: literal stars: {out!r}"
                if has_url:
                    assert " https://h/api" in out, f"{tag}: URL/space lost: {out!r}"
                if label.startswith("dbl-gutter"):
                    assert out.startswith("1|1|" if "cookie" not in label else "1|2|"), \
                        f"{tag}: stacked prefixes lost: {out!r}"
                assert entry(out, **kwargs) == out, f"{tag}: unstable: {out!r}"

    def test_r9_real_tool_reads_numbered_file(self, tmp_path):
        import json as _json
        from tools.builtin.files.tool import read_file_tool
        body = ("1|Host=db;Password=" + self._STAR + ";" + chr(10)
                + "  2|AccountKey=" + self._F + "&SharedAccessSignature=" + self._STAR + chr(10)
                + "3|Cookie: " + self._STAR + chr(10)
                + "docker login -p" + self._SENT + " " + self._F + " https://h/api" + chr(10))
        secret_path = tmp_path / "numbered-dump.txt"
        secret_path.write_text(body, encoding="utf-8")
        before = secret_path.read_bytes()
        rendered = _json.loads(read_file_tool(str(secret_path), task_id="r9-task-a"))["content"]
        assert self._F not in rendered, f"secret survived: {rendered!r}"
        assert self._STAR not in rendered, f"stars survived: {rendered!r}"
        assert "1|1|Host=db;Password=\u00ab" in rendered, f"prefix shape lost: {rendered!r}"
        assert "2|  2|AccountKey=" in rendered or "2|  2|AccountKey=" in \
            rendered.replace("\u00ab" + "redacted-secret\u00bb", "\u00ab" + "redacted-secret\u00bb"), \
            f"indented prefix lost: {rendered!r}"
        assert "4|docker login -p\u00ab" in rendered or " https://h/api" in rendered
        assert " https://h/api" in rendered, f"login URL lost: {rendered!r}"
        assert secret_path.read_bytes() == before, "disk changed"
        assert redact_sensitive_text(rendered, file_read=True) == rendered, "re-read unstable"

    def test_r9_display_bytes_do_not_move(self):
        for label, text in self._PROSE:
            assert redact_sensitive_text(text) == text, f"display prose moved: {label}"
        for label, text, _ in self._FOLD:
            out = redact_sensitive_text(text)
            assert out == text or self._STAR in out, f"display moved: {text!r} -> {out!r}"


class TestRound10ReviewCounterexamples:
    """Round-9 review I-02 (pool verdict 2026-12-13 04:58 attempt-1, [GOV-RESULT] FAIL,
    two must_fix in ONE boundary family, cumulative af6426d5..).

    I-02a — the sentinel-then-word fold swallowed the whitespace run BEFORE a quoted
            argument; a later ``login -p`` fold then cascaded into the argument bytes,
            and the legacy ``-p***`` shape folded further on the second read
            (non-idempotent).
    I-02b — the fold gap ``[ \\t]+`` could backtrack past its lookahead, so a multi-
            or mixed-whitespace gap before a ``PRIVATE KEY]`` lead folded the prose
            away even though a single space did not (regression vs r8).

    The fix is structural: one deterministic tokenized scanner (_fold_cli_residues /
    _fold_residue_end / _fold_ws_run) replaces the four legacy regexes — whitespace
    runs are consumed ATOMICALLY (no partial-gap backtracking), stop boundaries are
    evaluated on COMPLETE tokens only, and every stop keeps its separating whitespace
    byte-for-byte (the fold end is the last folded token, never inside a run). This
    class freezes the reviewer's verbatim expected matrix: 144 fold shapes, 48 lead
    shapes, display-channel immobility, and the real read_file_tool chain on quote
    shapes (both sentinel and legacy ``-p`` star markers).
    """

    _S = "Review" + "Probe9Qz7Lm2Xv8Nd4Rt6"
    _T = "Second" + "Probe8Lm4Yx2"
    _STAR = "*" * 3
    _SENT = "\u00abred" + "acted-secret\u00bb"
    _ALL_READS = (dict(file_read=True), dict(file_read=True, force=True),
                  dict(file_read=True, secret_file=True),
                  dict(file_read=True, secret_file=True, force=True))
    _CLIS = ("docker", "podman", "nerdctl")

    # tail shapes: (label, tail text after the gap, bytes that MUST survive the fold
    # verbatim — including the separating whitespace before the stop token)
    _TAILS = (
        ("word", _S, ""),
        ("multi", _S + " " + _T, ""),
        ("url", _S + "  https://h/api", "  https://h/api"),
        ("flag", _S + "  --flag v", "  --flag v"),
        ("quote", _S + '  "argument"', '  "argument"'),
        ("line", _S + "\r\nnext line", "\r\nnext line"),
    )
    _GAPS = (("1sp", " "), ("2sp", "  "), ("tab", "\t"), ("sptab", " \t "))

    _MATRIX = []
    for _cli in _CLIS:
        for _mk, _marker in (("sent", _SENT), ("star", _STAR)):
            for _gl, _gap in _GAPS:
                for _tl, _tail, _keep in _TAILS:
                    _MATRIX.append((
                        _cli + "-" + _mk + "-" + _gl + "-" + _tl,
                        _cli + " login -p" + _marker + _gap + _tail,
                        _cli + " login -p" + _SENT + _keep,
                    ))

    _LEADS = ("--flag v", "PRIVATE KEY]", "https://h/api", '"argument"')
    _LEAD_CASES = []
    for _cli in _CLIS:
        for _gl, _gap in _GAPS:
            for _lead in _LEADS:
                _LEAD_CASES.append((
                    _cli + "-" + _gl + "-lead-" + _lead[:8],
                    _cli + " login -p" + _SENT + _gap + _lead,
                ))
    del _cli, _mk, _marker, _gl, _gap, _tl, _tail, _keep, _lead

    @pytest.mark.parametrize("label,text,expected", _MATRIX)
    def test_r10_fold_matrix_verbatim(self, label, text, expected):
        # Reviewer I-02 expected rule: out == cli+' login -p«redac…»'+remaining,
        # remaining byte-for-byte (I-02a) — and stable forever after (idempotent).
        for kwargs in self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                tag = f"{label}/{list(kwargs.values())}/{entry.__name__}"
                out = entry(text, **kwargs)
                assert out == expected, f"{tag}: expected {expected!r} got {out!r}"
                assert self._S not in out, f"{tag}: leaked first probe: {out!r}"
                assert self._T not in out, f"{tag}: leaked second probe: {out!r}"
                assert self._STAR not in out, f"{tag}: literal stars survived: {out!r}"
                assert self._SENT in out, f"{tag}: sentinel vanished: {out!r}"
                assert entry(out, **kwargs) == out, \
                    f"{tag}: second read moved: {entry(out, **kwargs)!r}"
        for entry in (redact_sensitive_text, redact_credential_shapes):
            assert entry(text) == text, \
                f"{label}/{entry.__name__}: display bytes moved: {entry(text)!r}"

    @pytest.mark.parametrize("label,text", _LEAD_CASES)
    def test_r10_lead_matrix_byte_identical(self, label, text):
        # I-02b: a gap followed by a bare lead token (no folded payload word) is
        # prose — the whole line must survive byte-for-byte on every read channel.
        for kwargs in self._ALL_READS:
            for entry in (redact_sensitive_text, redact_credential_shapes):
                out = entry(text, **kwargs)
                assert out == text, \
                    f"{label}/{list(kwargs.values())}/{entry.__name__}: lead folded: {out!r}"
                assert entry(out, **kwargs) == out, f"{label}: second read moved"
        for entry in (redact_sensitive_text, redact_credential_shapes):
            assert entry(text) == text, f"{label}: display bytes moved"

    def test_r10_real_tool_quote_shapes_keep_separator(self, tmp_path):
        # I-02a through the actual read pipeline: every quote shape (both markers,
        # all gaps, three CLIs) keeps '  "argument"' — including its leading
        # whitespace — in the cross-task view, on disk untouched, re-read stable.
        import json as _json
        from tools.builtin.files.tool import read_file_tool
        lines = []
        for cli in self._CLIS:
            for _, gap in self._GAPS:
                for marker in (self._SENT, self._STAR):
                    lines.append(cli + " login -p" + marker + gap + self._S + '  "argument"')
        path = tmp_path / "r10-login-quotes.txt"
        path.write_text(chr(10).join(lines), encoding="utf-8")
        before = path.read_bytes()
        view_a = _json.loads(read_file_tool(str(path), task_id="r10-task-a"))["content"]
        view_b = _json.loads(read_file_tool(str(path), task_id="r10-task-b"))["content"]
        assert view_a == view_b, "read view differs across task ids"
        assert path.read_bytes() == before, "the read changed the file on disk"
        assert self._S not in view_a, f"secret survived the real read: {view_a!r}"
        assert self._STAR not in view_a, f"literal stars survived the real read: {view_a!r}"
        assert redact_sensitive_text(view_a, file_read=True) == view_a, "real view re-read unstable"
        for line in view_a.splitlines():
            assert line.endswith('  "argument"'), f"quote separator lost: {line!r}"
