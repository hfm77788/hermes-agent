"""Credential-bearing HTTP header masking for agent.redact.

API-key style headers (``x-api-key``…) and Cookie / Set-Cookie headers in raw header lines,
curl ``-H`` arguments, mid-line log text and JSON-serialized request dumps. The Authorization
header pass stays in agent/redact.py (its regex carries a scheme word); this module renders
one of its matches (``redact_auth_header_value``).
"""

import re

# A header value that only names where the credential lives (a shell or env reference, a
# template expression, a docs placeholder) holds no secret bytes. Masking it corrupts the
# command or config the agent reads back and then copies (#96529, #133402, #141960). A full
# match keeps it fail-closed: ``${X}opaque…`` still masks. A bare ``$NAME`` counts only in
# env-var case, because a ``$``-led mixed-case run in a log line is a value (``$opaqueValue…``).
# ``${…}`` holds a name path only, never a ``:-default``. An expression body (``$(…)``,
# ``{{ … }}``, ``<…>``) can embed the key itself, so it must carry no literal-looking run; a
# name arm needs no such check (``${SERVICE1_API_KEY}``). A trailing run of closers (a JS
# template's backtick, the enclosing literal's ``)``/``}``) carries no secret.
_NAME_PATH = r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*"
# ``$(…)`` counts only for a read-only operation that fetches a stored secret by name or path,
# never for the tool alone: ``$(vault login ab-cd-ef)`` / ``$(gh auth login --with-token …)`` /
# ``$(security add-generic-password -w …)`` and ``$(printf …)`` take the value as an argument.
# The operation's arguments name a path or item only (``$HOME``/``${DIR}`` may spell it): a
# redirect, pipe, separator or nested substitution (``$(cat <<<ab-cd-ef)``) can feed it a
# literal, and a ``key=value`` data argument (``vault read auth/token/lookup token=…``) is one,
# so those mask. Only ``$NAME`` / ``${NAME}`` expand there: ``${X:-ab-cd-ef}`` carries a default.
_SECRET_READ_OPERATIONS = (
    "cat", "printenv", "op read", "op item get", "pass show", "gopass show",
    "gcloud secrets versions access", "gcloud auth print-access-token",
    "gcloud auth print-identity-token", "gcloud auth application-default print-access-token",
    "gh auth token", "vault kv get", "vault read", "vault print token",
    "security find-generic-password", "security find-internet-password", "secret-tool lookup",
)
_SECRET_READER = "(?:{})(?![\\w.-])".format(
    "|".join(re.escape(op).replace("\\ ", "[ \\t]+") for op in _SECRET_READ_OPERATIONS))
_READER_ARG_CHAR = r"(?:[^()<>|&;$`=\s]|\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*+))"
# An argument is a ``-option[=value]`` or a bare word with no ``=``; possessive, so no backtracking.
_READER_ARGS = (rf"(?:[ \t]+(?:-{_READER_ARG_CHAR}*+(?:={_READER_ARG_CHAR}*+)?|(?!-){_READER_ARG_CHAR}++)){{0,24}}"
                r"[ \t]*")
# A template expression is a reference only when its body is a variable path (Helm's
# ``.Values.key``, ``secrets['KEY']``, filters ``| b64enc``); a bare quoted literal
# ``{{ 'ab-cd-ef' }}`` is the value. A quoted key only counts as a lookup on a name.
_TEMPLATE_PATH = rf"\.?{_NAME_PATH}(?:\[\s*(?:'[\w.-]+'|\"[\w.-]+\"|\d+)\s*\])*"
_TEMPLATE_BODY = rf"\s*{_TEMPLATE_PATH}(?:\s*\|\s*{_NAME_PATH})*\s*"
_REFERENCE_VALUE_RE = re.compile(
    rf"(?:(?P<name>\\?\$\{{(?:env:)?{_NAME_PATH}\}}"  # ${VAR}, ${env:VAR}, ${opts.key}, n8n ${$env.KEY}
    r"|\$[A-Z_][A-Z0-9_]*|\$env:[A-Za-z_]\w*"  # $API_KEY, PowerShell $env:KEY
    r"|\{[A-Za-z_][\w.]*\}|%(?:\([A-Za-z_]\w*\))?s|%[A-Z_][A-Z0-9_]*%"  # f-string {token}, %s, %API_KEY%
    r"|(?:\$env|process\.env|import\.meta\.env)\.[A-Za-z_]\w*)"
    rf"|\$\({_SECRET_READER}{_READER_ARGS}\)"  # $(cat key.txt), $(op read op://…)
    rf"|\{{\{{(?:{_TEMPLATE_BODY}\}}\}}|\.?(?:{_NAME_PATH})?)|<[A-Za-z][\w.-]*>"  # {{ secrets.KEY }}, <token>
    r")[`)\]},;]*"
)
_ALNUM_RUN_RE = re.compile(r"[A-Za-z0-9]{8,}")


def _is_reference(m: "re.Match[str] | None") -> bool:
    """A 16+ alnum run, or an 8+ one with a digit, in an expression body is literal key
    material (``$(printf …)``, ``{{ "…" }}``); variable names split at ``_`` and ``.``."""
    return m is not None and (m.group("name") is not None or not any(
        len(run) >= 16 or not run.isalpha() for run in _ALNUM_RUN_RE.findall(m.group(0))))


def is_reference_value(value: str) -> bool:
    """True when a header value is a reference or placeholder, not a literal credential."""
    return _is_reference(_REFERENCE_VALUE_RE.fullmatch(value.strip().strip("\"'")))


def _reference_at(text: str, pos: int) -> bool:
    """A reference starts at ``pos`` and ends at a word boundary: the inline pass's value
    class stops inside ``$(cat key.txt)`` and ``<token>`` before the reference does."""
    m = _REFERENCE_VALUE_RE.match(text, pos)
    return m is not None and _is_reference(m) and (m.end() == len(text) or text[m.end()] in " \t\r\n\"'")


# Authorization / Proxy-Authorization, any scheme or bare credential; header
# name and scheme word preserved. The credential class excludes quotes: pulling
# a closing quote into the mask turns value corruption into SYNTAX corruption
# (unterminated quote → shell EOF / SyntaxError). A scheme word with no token after it
# (``"authorization: bearer "``, ``(Authorization: Basic)``) is not a credential: the optional
# scheme group backs off and would otherwise mask the scheme word itself (#142574).
# The scheme may open a JS template literal (`` `Bearer ${KEY}` ``), or the backtick
# would become the masked "credential" and take the scheme word with it (#133402). A
# regex whitespace class right after the colon is this pattern's own source, not a header.
_AUTH_SCHEME_WORD = r"(?:bearer|basic|bot|token|digest|negotiate|ntlm|oauth)(?=[`)\],.;:!?]*(?:[\s\"']|$))"
_AUTH_HEADER_RE = re.compile(
    rf"((?:Proxy-)?Authorization:\s*)(?!\\s[*+?])(`?[A-Za-z][\w.+-]*\s+)?(?!{_AUTH_SCHEME_WORD})([^\s\"']+)",
    re.IGNORECASE)

# Gate for _AUTH_HEADER_RE: the header-name substring in ANY casing. A mixed-case
# name (aUtHoRiZaTiOn) contains neither the all-lower nor the all-upper run, so
# plain substring checks would never reach the IGNORECASE regex (issue #108807).
_AUTH_GATE_RE = re.compile(r"uthorization", re.IGNORECASE)


def redact_authorization_headers(text: str, mask) -> str:
    """Mask Authorization credentials with ``mask``; references and placeholders stay."""
    if not _AUTH_GATE_RE.search(text):  # cheapest gate over every casing
        return text

    def sub(m: re.Match) -> str:
        # The value class stops at a space, so ``$(gh auth token)`` is judged on the whole text.
        if is_reference_value(m.group(3)) or (m.group(3).startswith("$(") and _reference_at(text, m.start(3))):
            return m.group(0)
        return m.group(1) + (m.group(2) or "") + mask(m.group(3))

    return _AUTH_HEADER_RE.sub(sub, text)


# API-key style headers (single opaque value, no scheme word): non-vendor-prefix
# values would otherwise leak when a curl command is echoed into tool output.
SECRET_HEADER_NAME_LIST = ("x-api-key", "x-goog-api-key", "api-key", "apikey", "x-api-token", "x-auth-token", "x-access-token")
_SECRET_HEADER_NAMES = rf"(?:{'|'.join(SECRET_HEADER_NAME_LIST)})"
_SECRET_HEADER_LINE_RE = re.compile(
    rf"(^[ \t]*(?:[<>][ \t]+)?{_SECRET_HEADER_NAMES}[ \t]*:[ \t]*)([^\r\n]+)",
    re.IGNORECASE | re.MULTILINE,
)
_SECRET_HEADER_INLINE_RE = re.compile(
    # ``$`` and ``&``/``;``/``|`` stay in the value (``x-api-key: &opaque…`` / ``a|opaque…`` in a
    # log is one credential) unless whitespace, end of text or another separator follows
    # (``&& ls``, ``; next``, ``||true``). A leading ``<``/``(`` is part of a log value
    # (``<opaque>``); later ``<>()`` are redirections/grouping and end the value.
    rf"({_SECRET_HEADER_NAMES}[ \t]*:[ \t]*)"
    rf"((?:[<(&;|]+(?![\s;&|<>()]|$))?(?:[^\s\"';&|<>()`\\]|[;&|](?![\s;&|<>()]|$))+)",
    re.IGNORECASE,
)
_SECRET_HEADER_DOUBLE_QUOTED_RE = re.compile(
    rf'((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)'
    rf'|--header(?:(?:[ \t]|\\\r?\n)+|=))")'
    rf'({_SECRET_HEADER_NAMES}:[ \t]*)'
    r'((?:\\\r?\n|\\.|[^"\\\r\n])+)(")',
    re.IGNORECASE,
)
_SECRET_HEADER_SINGLE_QUOTED_RE = re.compile(
    rf"((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
    rf"|--header(?:(?:[ \t]|\\\r?\n)+|=))')"
    rf"({_SECRET_HEADER_NAMES}:[ \t]*)([^'\r\n]+)(')",
    re.IGNORECASE,
)
_SECRET_HEADER_UNQUOTED_CURL_RE = re.compile(
    rf"((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
    rf"|--header(?:(?:[ \t]|\\\r?\n)+|=)){_SECRET_HEADER_NAMES}:)"
    r"((?:\\[^\r\n]|[^ \t\r\n;&|<>()$`\\])+)",
    re.IGNORECASE | re.MULTILINE,
)

# Same secret headers serialized in JSON form (``"x-api-key": "<value>"``). The
# bare-header regex above cannot match this shape — the closing quote sits
# between the name and the colon — and ``_JSON_FIELD_RE``'s key list omits the
# hyphenated header names, so opaque custom/local-backend keys (no vendor prefix
# for ``_PREFIX_RE`` to catch) leak verbatim from serialized request dumps. This
# mirrors the JSON-field redaction shape, so it is applied under the same
# ``code_file`` gate.
_SECRET_HEADER_JSON_RE = re.compile(
    # ``(?:\\.|[^"\\])`` consumes JSON string contents escape-aware, so a value
    # containing an escaped quote (``"ab\"cd"``) is masked whole rather than
    # truncated at the embedded quote (which would leave the tail in cleartext).
    rf'("{_SECRET_HEADER_NAMES}"\s*:\s*")((?:\\[^\r\n]|[^"\\\r\n])+)(")',
    re.IGNORECASE,
)

# Fail closed for a recognized JSON header whose string value is truncated at
# a line boundary. The primary regex above handles all valid JSON strings; this
# fallback is deliberately line-bounded and its alternatives are disjoint so
# malformed diagnostic output cannot trigger unbounded backtracking.
_SECRET_HEADER_JSON_UNTERMINATED_RE = re.compile(
    rf'("{_SECRET_HEADER_NAMES}"\s*:\s*")((?:\\[^\r\n]|[^"\\\r\n])*(?:\\)?)(?=\r?\n|\Z)',
    re.IGNORECASE | re.MULTILINE,
)

# Cookie: / Set-Cookie: headers carry session, auth and CSRF tokens and were
# previously unhandled. The full cookie payload is masked while the header name
# is preserved. A ``name=value`` pair is required so plain prose ("the cookie:
# …") is left untouched.
# Restrict raw Cookie matching to an actual header line. A bounded cookie-name
# class avoids repeatedly scanning whole suffixes for '=' on malformed input.
_COOKIE_HEADER_LINE_RE = re.compile(
    r"(^[ \t]*(?:[<>][ \t]+)?(?:Set-)?Cookie:[ \t]*)"
    r"([!#$%&'*+\-.^_`|~0-9A-Za-z]+=[^\r\n]*"
    r"|\*{3}(?=[ \t]*(?:;|\r?$))|\[REDACTED\][^\r\n]*)",
    re.IGNORECASE | re.MULTILINE,
)
# Round-4 review D-02: a bare legacy marker (``Cookie: ***``) matched no cookie regex — the
# pair alternation needs ``name=value`` — so the read view echoed it verbatim. The marker
# alternatives above let the shared entry convert it; the display channel still renders the
# historical bytes because ``_already_masked_value`` treats a complete star mask as inert.

# Shell commands commonly embed a header in a quoted ``-H`` argument. Separate
# delimiter-specific patterns cannot scan across another candidate opener, so
# repeated malformed fragments remain linear rather than quadratic.
_COOKIE_HEADER_DOUBLE_QUOTED_RE = re.compile(
    r'((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)'
    r'|--header(?:(?:[ \t]|\\\r?\n)+|=))")'
    r'((?:Set-)?Cookie:[ \t]*)'
    r'([!#$%&\'*+\-.^_`|~0-9A-Za-z]+=(?:\\\r?\n|\\.|[^"\\\r\n])*)(")',
    re.IGNORECASE,
)
_COOKIE_HEADER_SINGLE_QUOTED_RE = re.compile(
    r"((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
    r"|--header(?:(?:[ \t]|\\\r?\n)+|=))')"
    r"((?:Set-)?Cookie:[ \t]*)([!#$%&'*+\-.^_`|~0-9A-Za-z]+=[^'\r\n]*)(')",
    re.IGNORECASE,
)

# An unquoted ``-H Cookie:name=value`` argument cannot contain whitespace, so
# its token boundary is unambiguous and needs no open-ended delimiter search.
_COOKIE_HEADER_UNQUOTED_CURL_RE = re.compile(
    r"((?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
    r"|--header(?:(?:[ \t]|\\\r?\n)+|=))"
    r"(?:Set-)?Cookie:[ \t]*)"
    r"([!#$%&'*+\-.^_`|~0-9A-Za-z]+="
    r"(?:\\[^\r\n]|[^ \t\r\n;&|<>()$`\\])*)",
    re.IGNORECASE | re.MULTILINE,
)

# The on-disk request/response dump sink serializes headers as JSON, so cookies
# also appear as ``"Cookie": "<name=value…>"`` — the bare regex above cannot see
# that shape. A ``name=value`` pair is required so non-header ``"Cookie"`` values
# are left untouched. JSON-shaped, so applied under the ``code_file`` gate.
_COOKIE_HEADER_JSON_RE = re.compile(
    # Escape-aware single-group value match (see _SECRET_HEADER_JSON_RE): the
    # whole JSON string value of a "Cookie"/"Set-Cookie" key is masked. A single
    # unambiguous group (no internal "=" split) avoids superlinear backtracking
    # on malformed/unterminated JSON. A JSON key literally named Cookie is a
    # strong-enough header signal that the "name=value" requirement is dropped.
    r'("(?:Set-)?Cookie"\s*:\s*")((?:\\[^\r\n]|[^"\\\r\n])*)(")',
    re.IGNORECASE,
)

_COOKIE_HEADER_JSON_UNTERMINATED_RE = re.compile(
    r'("(?:Set-)?Cookie"\s*:\s*")((?:\\[^\r\n]|[^"\\\r\n])*(?:\\)?)(?=\r?\n|\Z)',
    re.IGNORECASE | re.MULTILINE,
)

# A Cookie/Set-Cookie header in the middle of a line (log records, prose dumps) that the
# line/curl/JSON passes above did not see. Every ``name=value`` pair is masked, not only
# the first; ``Set-Cookie:`` also masks a bare 16+ char token (``Set-Cookie: header`` is prose).
# An apostrophe is a cookie-octet (``sid=pre'opaque``) unless it closes a shell word.
_COOKIE_PAIR = r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+=(?:\"[^\"\r\n]*\"|(?:[^\s;\\\"'`]|'(?![\s'\"`;&|<>()]|$))*)"
_COOKIE_HEADER_INLINE_RE = re.compile(
    rf"(\b(?P<set>Set-)?Cookie:[ \t]*)"
    rf"(?:{_COOKIE_PAIR}(?:;[ \t]*{_COOKIE_PAIR})*|(?(set)[^\s\\\"';&|<>()$`*=]{{16,}}+(?![^\s;])|(?!)))",
    re.IGNORECASE,
)


# Round-3 review C-03: "this value is already a mask" must never be a character-class or
# prefix test. A header value is treated as inert only when its HEAD token is (a) a complete
# sentinel this module's generator can emit, (b) the legacy three-star mask, or (c) the
# literal ``[REDACTED]`` prose marker. ``«redacted:`` + secret + ``…»`` is a secret.
_MASKED_VALUE_RE = re.compile(r"(?:\*{3}(?:\s|$)|\[REDACTED\](?:\s|$))")
_HEAD_TOKEN_RE = re.compile(r"^(?P<head>\S+)(?:\s|$)")


def _is_inert_mask_token(token: str) -> bool:
    """Exact membership in the sentinel set the generator itself can produce."""
    from agent.redact import _is_generated_sentinel
    return bool(token) and _is_generated_sentinel(token)


def _already_masked_value(value: str, read_channel: bool = False) -> bool:
    """True when a captured header value begins with text that is already a mask.

    The baseline shape is kept for display/log callers (``_MASKED_VALUE_RE``). A read view
    additionally accepts a complete generated sentinel — and refuses the stars, which are
    reusable corruption material that the caller must convert instead (gov t_53ef344a).
    """
    if not value:
        return False
    if value == "[REDACTED]":
        # Round-4 review D-03: EXACT prose marker only. A prefix test let forgeries through
        # ("[REDACTED" + secret, and a secret glued/attached after the closing bracket): the
        # same counterexamples were masked at the baseline and in round 3. The truncated
        # ``[REDACTED`` capture keeps its full-boundary check in ``_already_masked_auth_value``,
        # and the display channel still accepts marker + whitespace + prose through
        # ``_MASKED_VALUE_RE`` (baseline bytes), never a bracket prefix without the space.
        return True
    head = _HEAD_TOKEN_RE.match(value)
    if head and _is_inert_mask_token(head.group("head")):
        # Round-5 review E-03: a read view is only inert when the WHOLE value is the marker.
        # A generated sentinel followed by more text (``marker + secret``) is a wrapper, not
        # proof of masking, and must convert. Display/log keep the historical head-token
        # exemption so baseline bytes for ``marker prose`` do not move.
        return not read_channel or head.end() == len(value)
    return (not read_channel) and bool(_MASKED_VALUE_RE.match(value))


def _redact_inline_secret_header(m: re.Match, marker: str = "***") -> str:
    """Mask an inline header token without stealing an empty curl header's URL.

    ``marker`` is the channel's mask text (gov t_53ef344a re-open): the file-read channel
    passes the read-view sentinel; display/log callers keep the historical ``***``."""
    before = m.string[max(0, m.start() - 32):m.start()]
    if re.search(r"(?:-H|--header)(?:[ \t]*|=)[\"']?$", before, re.IGNORECASE):
        # The curl exemption exists so ``-H "Cookie: $TOKEN"`` / an empty header keep their
        # bytes. A read view still has to convert a legacy marker sitting there: it is
        # reusable corruption material wherever it is copied to (round-5 review E-02).
        if marker != "***" and re.fullmatch(r"\*{3,}|\[REDACTED\]", m.group(2)):
            return m.group(1) + marker
        return m.group(0)
    if is_reference_value(m.group(2)) or _reference_at(m.string, m.start(2)):
        return m.group(0)
    return m.group(1) + marker


def _redact_header_line_value(m: re.Match, marker: str = "***") -> str:
    """Mask a header line unless it is the continued argument of curl -H."""
    line_start = m.string.rfind("\n", 0, m.start()) + 1
    if line_start:
        previous_start = m.string.rfind("\n", 0, line_start - 1) + 1
        previous = m.string[previous_start:line_start - 1].rstrip("\r")
        if previous.rstrip().endswith("\\") and re.search(
            r"(?:^|[ \t])(?:-H|--header)(?:[ \t]+|=).*\\[ \t]*$",
            previous,
            re.IGNORECASE,
        ):
            return m.group(0)
    # An earlier pass already masked the value: what follows the marker is prose, and
    # re-masking it would make the redactor non-idempotent (``x-api-key: *** see docs``).
    if _already_masked_value(m.group(2), marker != "***"):
        return m.group(0)
    # A Cookie line's ``name=value`` list never fullmatches a reference.
    if is_reference_value(m.group(2)):
        return m.group(0)
    return m.group(1) + marker


def _mask_quoted_header_value(m: re.Match, marker: str = "***") -> str:
    if is_reference_value(m.group(3)):
        return m.group(0)
    return m.group(1) + m.group(2) + marker + m.group(4)


def _mask_unquoted_curl_header_value(m: re.Match, marker: str = "***") -> str:
    if is_reference_value(m.group(2)):
        return m.group(0)
    return m.group(1) + marker


# Round-4 review D-03: a read view must not hand back a plaintext suffix after a legacy
# marker inside a secret-header value. The display channel keeps the historical bytes —
# baseline parity — so this rule runs only when the channel marker is not the display star
# form. It consumes from the first complete legacy marker to the end of that line.
# A legacy marker in any shape this codebase has ever emitted in a header value: the bare
# star run (display channel, prose, half-masked leftovers), the bracket marker, and this
# module's own generated sentinels. The PEM forms are ORDERED, never one optional group:
# an optional tail backtracks into the bare ``[REDACTED`` prefix and then reads the words
# ``PRIVATE KEY]`` as the fold's payload — which rewrote the standalone prose marker
# (round-2 round-trip gate, round-5 review E-01). The bare branch therefore refuses
# ``PRIVATE KEY`` explicitly; reaching it only happens when the full/truncated PEM branches
# were blocked by their own payload lookahead (a complete marker at line end = pass through).
# The sentinel branch is what makes ``Bearer <sentinel> payload`` (round-5 review E-03 on the
# Authorization line) collapse as one wrapper — the auth pass only captures the first token,
# so without the tail pass the payload after a syntactically valid sentinel would still be
# handed back. A forged ``«redacted:`` + secret + ``…»`` wrapper is folded too (masked,
# never echoed), same C-01 rule as everywhere else.
_LEGACY_MARKER_FORM = (r"(?:\*{3,}|\[REDACTED\]|\[REDACTED(?:[ \t]+PRIVATE[ \t]+KEY)\]"
                       r"|\[REDACTED[ \t]+PRIVATE[ \t]+KEY"
                       r"|\[REDACTED(?![ \t]+PRIVATE[ \t]+KEY)|«redacted[^»]*»)")
# A fold fires only on a REAL payload after the marker. The truncated bracket branches leave
# a closing ``]`` behind, and the standalone prose markers (``[REDACTED]``, ``[REDACTED
# PRIVATE KEY]`` at line end or before a quote closer) must stay byte-identical on every
# channel — the r2 round-trip gate. So: optional blanks, an optional single ``]``, optional
# blanks, then at least one payload character that is not whitespace or a shell quote.
# Round-8 review H-01: the fold must share the PEM prose test BEFORE treating a closer as
# payload — ``[REDACTED PRIVATE KEY]) \n`` / backtick+CRLF are the complete marker closing
# the line through legal closers (the ``_PEM_MARK_LINE_END_RE`` set), and the r8 payload
# class (which only exempted quote/bracket) folded them. A closer run that reaches the line
# end is prose and never fires a fold; a glued payload after a closer still folds.
_LEGACY_MARKER_PAYLOAD = (r"(?=[ \t]*(?:\][ \t]*)?"
                          r"(?!(?:[\"\'`,)\]}][ \t]*)*(?:\r?\n|\r|$))"
                          r"(?:[\"'][ \t]*)?[^\s'\"\]\r\n])")
# A fold's tail stops at a scheme-URL token: after a curl header the request URL is the
# command argument, not wrapper payload (round-6 review F-02c: the blind tail swallowed
# ``https://h/api`` when a secret sat between the marker and the URL).
# The stop test runs BEFORE the blanks of the candidate token: the fold must leave the
# separating space in place (a glued sentinel+URL re-forms one token and a later pass
# then swallows the whole request URL).
_SCHEME_STOP = r"(?:(?![ \t]*(?:https?|ftp|wss?)://)[^\r\n])*"
_LEGACY_MARKER_TAIL_RE = re.compile(
    rf"(^[ \t]*(?:[<>][ \t]+)?(?:proxy-authorization|authorization|{_SECRET_HEADER_NAMES}"
    rf"|(?:Set-)?Cookie)[ \t]*:[ \t]*[^\r\n]*?)"
    rf"{_LEGACY_MARKER_FORM}{_LEGACY_MARKER_PAYLOAD}{_SCHEME_STOP}",
    re.IGNORECASE | re.MULTILINE,
)


# A read view numbers its lines (``   12|Authorization: …``). The line-anchored header passes
# cannot see a header name behind that prefix, so the prefixed line escaped every rule that
# the unprefixed line satisfies (round-5 review E-02). The prefix is peeled per line, the
# existing passes run on the body, and the prefix is put back byte-for-byte.
# ``curl -H "Cookie: ***"`` / ``-H Cookie:***``: every cookie curl form needs a
# ``name=value`` pair, so a bare legacy marker inside the argument matched none of them and a
# read view handed it back (round-5 review E-02). Quoted and unquoted arguments are separate
# patterns (a conditional on an optional-quote group can never be false — an empty match
# still counts as participation). Read channel only; the display bytes stay.
_CURL_HEADER_ARG = (r"(?:^|[ \t])(?:-H(?:(?:[ \t]|\\\r?\n)*|=)"
                    r"|--header(?:(?:[ \t]|\\\r?\n)+|=))")
_COOKIE_MARKER_CURL_QUOTED_RE = re.compile(
    r"(" + _CURL_HEADER_ARG + r"[\'\"](?:Set-)?Cookie:[ \t]*)"
    + _LEGACY_MARKER_FORM
    # Round-7 review G-02: the fold's tail stops at every scheme-URL token, exactly like
    # the inline fold above — ``curl -H "Cookie: *** Secret https://h/api"`` keeps the
    # request URL for the replayer (F-02c covered the first pass; a re-read of folded
    # output hits this one, and it swallowed the URL).
    + r"(?:(?![ \t]*(?:https?|ftp|wss?)://)[^\'\"\r\n])*([\'\"])",
    re.IGNORECASE,
)
_COOKIE_MARKER_CURL_UNQUOTED_RE = re.compile(
    r"(" + _CURL_HEADER_ARG + r"(?:Set-)?Cookie:[ \t]*)"
    + _LEGACY_MARKER_FORM +
    # A corrupt unquoted arg may carry the payload after a space (``-H Cookie:*** S``); the
    # shell word boundary is not a safety boundary here. A scheme-URL token stays: that is
    # the request argument every real curl line has after the header.
    r"(?:[^\s\'\"\r\n]|(?![ \t]*(?:https?|ftp|wss?)://)[ \t]+[^\s\'\"\r\n]+)*",
    re.IGNORECASE,
)
_VIEW_LINE_SPLIT_RE = re.compile(r"[ \t]*\d{1,7}\|(?=.)")
_VIEW_LINE_BODY_RE = re.compile(
    # Round-6 review F-02a: the read view keeps the file line's indentation after the
    # ``NNN|`` prefix (``1|  Cookie: ***``). Every line pass below tolerates leading
    # blanks inside its capture group 1, so the classifier must accept them too or
    # indented cookie/auth rows skip conversion and hand back the literal stars.
    rf"^[ \t]*(?:[<>][ \t]+)?(?:proxy-authorization|authorization|{_SECRET_HEADER_NAMES}"
    rf"|(?:Set-)?Cookie)[ \t]*:",
    re.IGNORECASE,
)


def _redact_view_prefixed_lines(text: str, marker: str) -> str:
    """Run the line-anchored header passes through a read view's ``NNN|`` prefix.

    Read channel only (``marker`` is the sentinel): display/log bytes never enter here, so
    the baseline parity of the display channel is structurally guaranteed.
    """
    if "|" not in text:
        return text
    lines = text.split("\n")
    changed = False
    for index, line in enumerate(lines):
        # Round-8 review H-04 (same family): a file that ALREADY carries line numbers gets
        # the read tool's own prefix stacked on top; peel consecutive legal gutters
        # (bounded), restore every prefix byte in place.
        pos = 0
        for _ in range(4):
            split = _VIEW_LINE_SPLIT_RE.match(line, pos)
            if split is None:
                break
            pos = split.end()
        if pos == 0:
            continue
        body = line[pos:]
        if _VIEW_LINE_BODY_RE.match(body) is None:
            continue
        body = _LEGACY_MARKER_TAIL_RE.sub(lambda m: m.group(1) + marker, body)
        body = _SECRET_HEADER_LINE_RE.sub(lambda m: _redact_header_line_value(m, marker), body)
        body = _COOKIE_HEADER_LINE_RE.sub(lambda m: _redact_header_line_value(m, marker), body)
        if body != line[pos:]:
            lines[index] = line[:pos] + body
            changed = True
    return "\n".join(lines) if changed else text


# Round-5 review E-01/E-02 family: a marker wrapper sitting MID-LINE (curl -H "…", an echo
# string, a log record) escapes the line-anchored fold above — the auth pass masks only the
# truncated ``[REDACTED`` token and leaves ``PRIVATE KEY]payload`` standing after the
# sentinel. The inline fold keeps the shell quote that closes the argument (its tail never
# crosses one), skips a scheme-URL token right after the marker, and requires a non-blank
# payload after the marker, so a clean sentinel re-reads byte-stable. The colon must follow
# the name before any quote: JSON ``"Authorization": "…"`` shapes stay with the assignment
# passes behind the credential-store gate.
_INLINE_LEGACY_MARKER_TAIL_RE = re.compile(
    rf"(?<![\w-])((?:(?:proxy-)?authorization|(?:Set-)?cookie|{_SECRET_HEADER_NAMES})"
    rf"[ \t]*:[ \t]*[^=\r\n]{{0,30}}?){_LEGACY_MARKER_FORM}"
    # Round-6 review F-02c: the scheme stop guards EVERY token of the tail, not only the
    # first: ``curl -H "Cookie: *** Secret https://h/api"`` folds Secret, keeps the URL.
    rf"{_LEGACY_MARKER_PAYLOAD}"
    # Round-7 review G-01 family: the fold consumed from the marker but its tail class
    # refused the quote an opening payload quote starts with, so ``[REDACTED]"Secret``
    # only ever lost the marker. With the payload lookahead proved past one optional
    # opener, the tail skips that same opener and folds the payload itself; a quote that
    # closes the line (prose ``]\"  \n``) never reaches here because the lookahead fails.
    rf"(?:\][ \t]*)?(?:[\"'][ \t]*)?"
    rf"(?![ \t]*(?:https?|ftp|wss?)://)"
    rf"(?:(?![ \t]*(?:https?|ftp|wss?)://)[^'\"\r\n])*",
    re.IGNORECASE,
)

# Round-6 review F-02b: a standalone legacy star mask with NO payload sitting MID-LINE
# (``echo "Cookie: ***"``) escaped every fold above (the tail rules require a payload,
# the line rules require a line start) while the read view must never hand back literal
# stars (the r4 D-02 invariant). Convert the marker in place and keep the surrounding
# shell syntax. Bracket forms are NOT in this rule: ``Cookie: [REDACTED]`` prose stays.
_INLINE_STANDALONE_STARS_RE = re.compile(
    rf"(?<![\\w-])((?:(?:proxy-)?authorization|(?:Set-)?cookie|{_SECRET_HEADER_NAMES})"
    rf"[ \t]*:[ \t]*[^=\r\n]{{0,30}}?)\*{{3,}}(?![*\w])"
    rf"(?=[ \t]*(?:[\"'`),\]}};]|\r?$))",
    re.IGNORECASE | re.MULTILINE,
)


def collapse_legacy_marker_tails(text: str, marker: str) -> str:
    """Read-channel wrapper hardening (round-4 review D-03): collapse a complete legacy
    marker plus a plaintext tail on a secret-header line into one sentinel.

    Runs BEFORE the per-shape header passes so a pass that rewrites the marker first
    cannot leave the tail behind. ``marker`` is the display ``***`` for display/log
    channels, where the historical bytes stay unchanged (baseline parity)."""
    if marker == "***":
        return text
    text = _LEGACY_MARKER_TAIL_RE.sub(lambda m: m.group(1) + marker, text)
    # Round-5 review E-01/E-02 family: the line-anchored pass above cannot see a header
    # that sits mid-line — inside a curl ``-H "…`` argument, an echo string, or a log
    # record. The auth pass captures the truncated ``[REDACTED`` token and masks only it,
    # leaving ``PRIVATE KEY]payload`` behind as prose. The inline fold stops at shell
    # quotes so a curl argument keeps its syntax, and never eats a scheme-URL token.
    text = _INLINE_LEGACY_MARKER_TAIL_RE.sub(lambda m: m.group(1) + marker, text)
    # Round-6 review F-02b: standalone legacy stars mid-line (``echo "Cookie: ***"``)
    # carry no payload for either fold above, yet a read view may never keep literal
    # stars (r4 D-02 invariant). Convert in place; bracket-form prose stays untouched.
    return _INLINE_STANDALONE_STARS_RE.sub(lambda m: m.group(1) + marker, text)


def redact_header_credentials(text: str, marker: str = "***") -> str:
    """Mask secret-header and cookie-header values in raw, curl and inline forms; the JSON
    forms run with the assignment passes in agent/redact.py. ``marker`` is this channel's mask
    text: ``***`` for display/log views, the read-view sentinel under ``file_read`` so a copied
    view cannot be written back as a reusable star mask (gov t_53ef344a re-open)."""
    if marker != "***":
        # Read channel only, FIRST pass: the marker + plaintext tail collapses to one sentinel
        # before the per-shape passes rewrite the marker itself. Display/log bytes untouched.
        text = collapse_legacy_marker_tails(text, marker)
        text = _COOKIE_MARKER_CURL_QUOTED_RE.sub(
            lambda m: m.group(1) + marker + m.group(2), text)
        text = _COOKIE_MARKER_CURL_UNQUOTED_RE.sub(lambda m: m.group(1) + marker, text)
        text = _redact_view_prefixed_lines(text, marker)
    text = _SECRET_HEADER_LINE_RE.sub(
        lambda m: _redact_header_line_value(m, marker),
        text,
    )
    for pattern in (
        _SECRET_HEADER_DOUBLE_QUOTED_RE,
        _SECRET_HEADER_SINGLE_QUOTED_RE,
    ):
        text = pattern.sub(lambda m: _mask_quoted_header_value(m, marker), text)
    text = _SECRET_HEADER_UNQUOTED_CURL_RE.sub(
        lambda m: _mask_unquoted_curl_header_value(m, marker), text)
    text = _SECRET_HEADER_INLINE_RE.sub(lambda m: _redact_inline_secret_header(m, marker), text)

    # Cookie: / Set-Cookie: header values (session/auth/CSRF tokens), whole payload masked.
    # Not gated on ``code_file``: terminal output from ``curl -i`` is scrubbed with
    # code_file=True, and a raw ``Cookie: name=value`` line is a credential wherever it
    # appears, like the secret headers above. The JSON-fixture exemption lives in the
    # assignment passes. IGNORECASE is the filter, so ``CoOkie:`` cannot slip past.
    text = _COOKIE_HEADER_LINE_RE.sub(lambda m: _redact_header_line_value(m, marker), text)
    for pattern in (_COOKIE_HEADER_DOUBLE_QUOTED_RE, _COOKIE_HEADER_SINGLE_QUOTED_RE):
        text = pattern.sub(lambda m: m.group(1) + m.group(2) + marker + m.group(4), text)
    text = _COOKIE_HEADER_UNQUOTED_CURL_RE.sub(lambda m: m.group(1) + marker, text)
    text = _COOKIE_HEADER_INLINE_RE.sub(lambda m: m.group(1) + marker, text)
    return text


# Cookie credentials are bearer credentials, but ``cookie`` stays out of the shared
# secret-keyword set (``cookie_policy: strict``, ``cookies enabled`` are prose). The
# assignment form needs a key that IS ``cookie`` or ends in ``_cookie``; ``mycookiejar=1``,
# ``cookie_policy=x`` and URL query params (``?cookie=``) never match.
_COOKIE_ASSIGN_RE = re.compile(
    r"(?<![\w?&])((?:[A-Za-z0-9]+_)*+cookie\s*=(?!=)\s*)"
    # A joined ``"…"`` piece holds no JSON punctuation, so a JSON string's closing quote never
    # starts one. A bare value ends at its own boundary: quotes, ``,``, whitespace, and a ``;`` /
    # ``&`` that is not followed by another cookie pair / value character.
    r"(?:(?P<q>[\"'])(?P<quoted>(?:(?!(?P=q))[^\\\r\n]|\\.)*)(?P=q)"
    r"(?P<tail>(?:\\.|'[^'\r\n]*+'|\"[^\"\s\\,:{}\[\]]*+\"|[^\s\"'\\;&|<>(),]++)*+)"
    r"|(?P<bare>(?:[^\s\"'`\\;,&|<>()]|&(?![&\s]|$)|;(?=[!#$%'*+\-.^_|~0-9A-Za-z]+=))+))",
    re.IGNORECASE,
)


def cookie_value_is_credential(value: str, *, qualified: bool = False,
                               read_view: bool = False) -> bool:
    """A bare ``cookie`` key is weak, so the value shape decides as it does for ``token=``:
    a ``name=value`` pair is a cookie payload; ``getCookie()``, ``None``, ``$(cat jar)`` and
    ``chocolate`` are code or prose, while an opaque token is masked. A qualified
    ``SESSION_COOKIE`` is as strong as ``SESSION_TOKEN`` and masks any literal value.

    ``read_view`` (round-4 review D-02) forbids treating a legacy ``***`` as inert there:
    the shared gate re-renders it as the sentinel so a read view never hands back reusable
    corruption material; the display channel keeps its historical bytes."""
    from agent.redact import _is_generated_sentinel, _should_redact_assignment
    if _is_generated_sentinel(value):
        return False
    key = "session_token" if qualified else "cookie"
    return (("=" in value and not value.startswith("$"))
            or _should_redact_assignment(key, value, check_keyword=False, read_view=read_view))


def json_header_value_is_credential(key: str, value: str, read_view: bool = False) -> bool:
    """Gate for a JSON ``"<header>": "<value>"`` field: cookie fields follow the cookie value
    shape; an API-key header masks every value but a whole ``${API_KEY}`` / env-lookup
    placeholder (no path exemption: ``/abc…`` is a valid key shape).

    ``read_view`` (round-4 review D-02): the legacy ``***`` mask is inert on the display
    channel only — a read view converts it to the non-reusable sentinel like every sibling
    pass, so the global "no reusable mask in a read view" invariant holds here too."""
    from agent.redact import _ENV_LOOKUP_VALUE_RE, _SHELL_VAR_REF
    if "cookie" in key.lower():
        return cookie_value_is_credential(value, read_view=read_view)
    # An earlier pass's marker keeps its vendor label (``«redacted:ghp_…»``), as main's field pass does.
    from agent.redact import _is_generated_sentinel
    if value == "***":
        return read_view
    return not (_is_generated_sentinel(value) or _ENV_LOOKUP_VALUE_RE.match(value)
                or re.fullmatch(_SHELL_VAR_REF, value))


def _redact_cookie_assignment(m: "re.Match[str]", mask, read_view: bool = False) -> str:
    """Mask a ``cookie=`` value; a lone quoted value keeps its quotes, and a shell word joining
    quoted and bare parts (``'sid='\\''opaque'``) is masked as one word."""
    joined = m.group("q") is None or m.group("tail")
    value = m.group(0)[len(m.group(1)):] if joined else m.group("quoted")
    if not cookie_value_is_credential(value, qualified="_" in m.group(1), read_view=read_view):
        return m.group(0)
    q = "" if joined else m.group("q")
    return f"{m.group(1)}{q}{mask(value)}{q}"


# Round-5 review E-3 (assignment form): the bare/quoted value classes stop at whitespace, so a
# line like ``cookie=«sentinel» payload`` passed the whole tail through — an inert value proving
# the REST of the line masked. Read channel only (the caller gates on read_view); a scheme-URL
# token after the marker stays (the request argument of a real curl/config line), and the folded
# form re-reads stable. ``*_cookie=`` shares the shape; ``cookie_policy=`` never matches.
_COOKIE_ASSIGN_TAIL_RE = re.compile(
    rf"(?<![\w?&])((?:[A-Za-z0-9]+_)*+cookie\s*=(?!=)\s*)[\"']?"
    rf"(?:{_LEGACY_MARKER_FORM}){_LEGACY_MARKER_PAYLOAD}"
    # Round-6 review F-02c applies here too: stop at every URL token of the tail.
    rf"(?![ \t]*(?:https?|ftp|wss?)://){_SCHEME_STOP}",
    re.IGNORECASE,
)


def redact_cookie_assignments(text: str, mask, read_view: bool = False) -> str:
    """``cookie=`` / ``*_COOKIE=`` assignment values (an ``=`` gated assignment pass in
    agent/redact.py)."""
    if read_view:
        text = _COOKIE_ASSIGN_TAIL_RE.sub(lambda m: m.group(1) + mask(""), text)
    return _COOKIE_ASSIGN_RE.sub(lambda m: _redact_cookie_assignment(m, mask, read_view), text)


# Mirrors the _AUTH_SCHEME_WORD alternatives in agent/redact.py on purpose: a bare scheme
# word standing as the whole value (``Authorization: Bearer``) names the auth scheme, it is
# not a credential, and masking it would rewrite every ``Bearer``-only doc line into dead
# mask text (gov t_53ef344a).
_AUTH_SCHEME_WORDS = frozenset({"bearer", "basic", "bot", "token", "digest",
                                   "negotiate", "ntlm", "oauth"})

# R2 exemption, REV E (gov review D round, D-F01). Rev D shrank the exemption to COMPLETE
# reference syntax but kept three concessions that still widen the domain past what the
# syntax can PROVE: a `${VAR:-def}` default clause CARRIES payload bytes (a real secret can
# sit in `def` — the D round confirmed a synthetic secret in a default branch was exempted),
# punctuation tolerated after the closing delimiter is unexplained payload, and pre-stripping
# a leading backslash lets a value that is not itself reference syntax claim the exemption by
# analogy. The structural guarantee holds ONLY for bytes that are pure sigil/delimiter plus a
# name, so the exemption is now every-byte-explained-by-syntax: a whole-string fullmatch of
# one of the four closed reference patterns, no default clause, no trailing tolerance, no
# backslash pre-strip. Anything else — including `${VAR:-secret}` and `\${VAR}` doc forms —
# masks on the code-file read channel (the safe side; the pre-write sentinel gate keeps those
# files editable via targeted patches and the F05 refusal text routes values to their origin).
_REF_DOLLAR_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}|\$[A-Za-z_][A-Za-z0-9_]*")
_REF_BRACE_RE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*(?:[.\-][A-Za-z_][A-Za-z0-9_]*)*(?:\[\d+\])?\}")
_REF_ANGLE_RE = re.compile(r"<[A-Za-z_][A-Za-z0-9_]*(?:[ .:\-][A-Za-z_][A-Za-z0-9_]*)*>")
_REF_PERCENT_RE = re.compile(r"%\([A-Za-z_][A-Za-z0-9_]*\)[sd]|%[sd]")


def _auth_shape_is_placeholder(value: str) -> bool:
    """True only when EVERY byte of the value is closed reference/interpolation syntax
    (rev E, D-F01).

    Strict fullmatch, nothing else: a default clause (``${VAR:-def}``) carries payload
    bytes that may BE the secret, punctuation tolerated after the closing delimiter is
    payload the syntax never explains, and a pre-stripped backslash (``\\${VAR}``) lets a
    non-reference value borrow the guarantee by analogy. The reference NAMES themselves are
    what the structural argument proves credential-free — anything beyond them masks."""
    probe = value.strip()
    if not probe:
        return False
    return any(regex.fullmatch(probe) for regex in
               (_REF_DOLLAR_RE, _REF_BRACE_RE, _REF_ANGLE_RE, _REF_PERCENT_RE))


# The complete PEM prose marker stays inert when what follows it is only blanks, optional
# syntactic closers, and then a line end or the end of the text — anything glued is a
# wrapper payload. Shared with the CLI flag path in agent/redact.py (round-6 F-01/F-05).
_PEM_MARK_LINE_END_RE = re.compile(
    r" PRIVATE KEY][ \t]*(?:[\"\'`,)\]}][ \t]*)*(?:\r?\n|\r|$)")


def _already_masked_auth_value(value: str, following: str, read_channel: bool = False) -> bool:
    """True when the captured value IS a mask an earlier pass emitted (three stars, a
    sentinel, ``[REDACTED]`` — including ``[REDACTED`` cut at its space by the value class
    with the remainder in ``following``). The redactor must be idempotent on its own
    output: re-masking a sentinel down to literal mask text is what turned a second read
    into new corruption material (gov t_53ef344a B4).

    Round-3 review C-01/C-03: recognition goes through ``_already_masked_value``, so a
    forged ``«redacted:`` + secret + ``…»`` wrapper is masked, and a read view converts the
    legacy stars rather than passing them back as reusable text."""
    if _already_masked_value(value, read_channel):
        return True
    if value != "[REDACTED" or not following.startswith(" PRIVATE KEY]"):
        return False
    # Round-5 review E-01 / round-6 review F-01: the baseline peeked at the prefix. On a
    # read view the captured remainder must END THE MARKER AT THE LINE BOUNDARY —
    # `` PRIVATE KEY]`` glued to a payload is a secret wearing the prose marker and masks,
    # while the complete marker followed by a newline, end of text, or a syntactic closer
    # is prose the round-trip gate keeps. Comparing against the WHOLE document remainder
    # (r6 first cut) made ``marker\nnext line`` a wrapper and rewrote prose that
    # baseline and r5 both preserved.
    return (not read_channel) or _PEM_MARK_LINE_END_RE.match(following) is not None


def redact_auth_header_value(m: "re.Match[str]", mask, exempt_placeholders: bool,
                             read_channel: bool = False) -> str:
    """Render one Authorization header match from agent/redact.py.

    ``mask`` is the channel's mask function: the file_read channel passes the non-reusable
    sentinel so a read view never hands back head/tail text shaped like a usable key that
    an agent writes straight back into the file (R1 — parity with every sibling pass that
    already gates on file_read). Values that ARE an earlier mask round-trip untouched on
    every channel (idempotence).

    ``exempt_placeholders`` (the code-file read channel, and ONLY that channel — force
    boundaries never set it, see agent/redact.py F01) skips values whose shape CANNOT be
    real secret material (rev C rules in ``_auth_shape_is_placeholder``) plus bare scheme
    words, so docs, templates and format strings survive a read-then-write round trip.
    """
    value = m.group(3)
    if not value:
        return m.group(0)
    if _already_masked_auth_value(value, m.string[m.end(3):], read_channel):
        return m.group(0)
    if exempt_placeholders and (
            _auth_shape_is_placeholder(value) or value.lower() in _AUTH_SCHEME_WORDS):
        return m.group(0)
    return m.group(1) + (m.group(2) or "") + mask(value)
