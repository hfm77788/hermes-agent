"""Credential-bearing HTTP header masking for agent.redact.

API-key style headers (``x-api-key``…) and Cookie / Set-Cookie headers in raw header lines,
curl ``-H`` arguments, mid-line log text and JSON-serialized request dumps. The Authorization
header pass stays in agent/redact.py (its regex carries a scheme word); this module renders
one of its matches (``redact_auth_header_value``).
"""

import re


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
    r"([!#$%&'*+\-.^_`|~0-9A-Za-z]+=[^\r\n]*)",
    re.IGNORECASE | re.MULTILINE,
)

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


_MASKED_VALUE_RE = re.compile(r"(?:\*{3}|«redacted(?::[^»\s]*|-secret)»|\[REDACTED\])(?:\s|$)")


def _redact_inline_secret_header(m: re.Match) -> str:
    """Mask an inline header token without stealing an empty curl header's URL."""
    before = m.string[max(0, m.start() - 32):m.start()]
    if re.search(r"(?:-H|--header)(?:[ \t]*|=)[\"']?$", before, re.IGNORECASE):
        return m.group(0)
    return m.group(1) + "***"


def _redact_header_line_value(m: re.Match) -> str:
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
    if _MASKED_VALUE_RE.match(m.group(2)):
        return m.group(0)
    return m.group(1) + "***"


def redact_header_credentials(text: str) -> str:
    """Mask secret-header and cookie-header values in raw, curl and inline forms; the JSON
    forms run with the assignment passes in agent/redact.py."""
    text = _SECRET_HEADER_LINE_RE.sub(
        _redact_header_line_value,
        text,
    )
    for pattern in (
        _SECRET_HEADER_DOUBLE_QUOTED_RE,
        _SECRET_HEADER_SINGLE_QUOTED_RE,
    ):
        text = pattern.sub(
            lambda m: m.group(1) + m.group(2) + "***" + m.group(4),
            text,
        )
    text = _SECRET_HEADER_UNQUOTED_CURL_RE.sub(
        lambda m: m.group(1) + "***",
        text,
    )
    text = _SECRET_HEADER_INLINE_RE.sub(_redact_inline_secret_header, text)

    # Cookie: / Set-Cookie: header values (session/auth/CSRF tokens), whole payload masked.
    # Not gated on ``code_file``: terminal output from ``curl -i`` is scrubbed with
    # code_file=True, and a raw ``Cookie: name=value`` line is a credential wherever it
    # appears, like the secret headers above. The JSON-fixture exemption lives in the
    # assignment passes. IGNORECASE is the filter, so ``CoOkie:`` cannot slip past.
    text = _COOKIE_HEADER_LINE_RE.sub(_redact_header_line_value, text)
    for pattern in (_COOKIE_HEADER_DOUBLE_QUOTED_RE, _COOKIE_HEADER_SINGLE_QUOTED_RE):
        text = pattern.sub(lambda m: m.group(1) + m.group(2) + "***" + m.group(4), text)
    text = _COOKIE_HEADER_UNQUOTED_CURL_RE.sub(lambda m: m.group(1) + "***", text)
    text = _COOKIE_HEADER_INLINE_RE.sub(lambda m: m.group(1) + "***", text)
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


def cookie_value_is_credential(value: str, *, qualified: bool = False) -> bool:
    """A bare ``cookie`` key is weak, so the value shape decides as it does for ``token=``:
    a ``name=value`` pair is a cookie payload; ``getCookie()``, ``None``, ``$(cat jar)`` and
    ``chocolate`` are code or prose, while an opaque token is masked. A qualified
    ``SESSION_COOKIE`` is as strong as ``SESSION_TOKEN`` and masks any literal value."""
    from agent.redact import _should_redact_assignment
    if value.startswith("«redacted"):
        return False
    key = "session_token" if qualified else "cookie"
    return ("=" in value and not value.startswith("$")) or _should_redact_assignment(key, value, check_keyword=False)


def json_header_value_is_credential(key: str, value: str) -> bool:
    """Gate for a JSON ``"<header>": "<value>"`` field: cookie fields follow the cookie value
    shape; an API-key header masks every value but a whole ``${API_KEY}`` / env-lookup
    placeholder (no path exemption: ``/abc…`` is a valid key shape)."""
    from agent.redact import _ENV_LOOKUP_VALUE_RE, _SHELL_VAR_REF
    if "cookie" in key.lower():
        return cookie_value_is_credential(value)
    # An earlier pass's marker keeps its vendor label (``«redacted:ghp_…»``), as main's field pass does.
    return not (value == "***" or value.startswith("«redacted") or _ENV_LOOKUP_VALUE_RE.match(value)
                or re.fullmatch(_SHELL_VAR_REF, value))


def _redact_cookie_assignment(m: "re.Match[str]", mask) -> str:
    """Mask a ``cookie=`` value; a lone quoted value keeps its quotes, and a shell word joining
    quoted and bare parts (``'sid='\\''opaque'``) is masked as one word."""
    joined = m.group("q") is None or m.group("tail")
    value = m.group(0)[len(m.group(1)):] if joined else m.group("quoted")
    if not cookie_value_is_credential(value, qualified="_" in m.group(1)):
        return m.group(0)
    q = "" if joined else m.group("q")
    return f"{m.group(1)}{q}{mask(value)}{q}"


def redact_cookie_assignments(text: str, mask) -> str:
    """``cookie=`` / ``*_COOKIE=`` assignment values (an ``=`` gated assignment pass in
    agent/redact.py)."""
    return _COOKIE_ASSIGN_RE.sub(lambda m: _redact_cookie_assignment(m, mask), text)


# Mirrors the _AUTH_SCHEME_WORD alternatives in agent/redact.py on purpose: a bare scheme
# word standing as the whole value (``Authorization: Bearer``) names the auth scheme, it is
# not a credential, and masking it would rewrite every ``Bearer``-only doc line into dead
# mask text (gov t_53ef344a).
_AUTH_SCHEME_WORDS = frozenset({"bearer", "basic", "bot", "token", "digest",
                                   "negotiate", "ntlm", "oauth"})

# R2 exemption, REV C (gov review B round, F02). The first cut exempted by shape classes
# that a REAL credential can also wear — pure digits (numeric API secrets exist), any
# unquoted word the flag-placeholder regex accepted (``[a-z]{1,8}`` matches plausible weak
# passwords), and anything merely CONTAINING xxx/... (a long random key can). Those are
# protection regressions, so the exemption is now only for shapes that CANNOT credibly be
# secret material on the wire:
#   * reference syntax as the FIRST character: ``$VAR`` ``${VAR}`` ``{token}`` ``<token>``
#     ``%s`` ``%(name)s`` — none of ``$ < { %`` appears in the first position of a base64,
#     hex, JWT or vendor-key alphabet, so a real value never starts there;
#   * SCREAMING_SNAKE names (upper letters/digits with at least one underscore) — env-name
#     convention; a real high-entropy key mixes case or carries symbols outside the class;
#   * word chains where EVERY segment self-declares placeholder identity (``your-token``,
#     ``insert-here``, ``change-me``) — passphrases like ``correct-horse-battery`` fail
#     because their words are not placeholder vocabulary;
#   * runs of x/X or dots used as docs fillers (``xxxx``, ``...``) only as the WHOLE value;
#   * the redaction sentinel family stays via _already_masked_auth_value, not here.
_SCREAMING_SNAKE_RE = re.compile(r"[A-Z][A-Z0-9]*_[A-Z0-9_]+")
_FILLER_RUN_RE = re.compile(r"(?:[Xx]{3,}|\.{3,})")
# Segments a placeholder can be built from; a value whose every segment is here and whose
# at least one segment is STRONG is declaring itself a placeholder, not hiding a secret.
_STRONG_SEGMENT_WORDS = frozenset({
    "your", "my", "our", "sample", "example", "fake", "dummy", "placeholder",
    "change", "changeme", "insert", "here", "redacted", "todo", "fixme",
})
_SEGMENT_WORDS = _STRONG_SEGMENT_WORDS | frozenset({
    "token", "key", "keys", "api", "apikey", "secret", "value", "auth", "bearer",
    "basic", "account", "creds", "credentials", "client", "user", "admin", "org",
    "id", "name", "access", "refresh",
})
# A single word that declares placeholder identity outright; no real weak-password form
# ("password", "admin", "test") belongs here — those must stay masked.
_SELF_DECLARING_WORDS = frozenset({
    "placeholder", "changeme", "change_me", "sample", "example", "fake", "dummy",
    "todo", "fixme", "redacted", "yourtoken", "your_token", "yourkey", "your_api_key",
})


def _auth_shape_is_placeholder(value: str) -> bool:
    """True only for values that CANNOT credibly be real secret material (rev C, F02).

    Shape-based by necessity (the redactor sees no registry), but every accepted shape is
    a shape real credential alphabets do not produce in that position: leading reference
    punctuation, SCREAMING_SNAKE env names, self-declaring word chains, whole-value x/dot
    fillers. Pure digits, short lowercase words and substring ``xxx`` — all shapes a real
    credential can wear — are NO LONGER exempt."""
    probe = value[1:] if value[:2] == "\\$" else value
    probe = probe.strip().strip(")]},;:'\"")
    if not probe:
        return False
    if probe[0] in "$<{%":
        return True
    if _SCREAMING_SNAKE_RE.fullmatch(probe) or _FILLER_RUN_RE.fullmatch(probe):
        return True
    low = probe.lower()
    if low in _SELF_DECLARING_WORDS:
        return True
    segments = re.split(r"[-_.]", probe)
    return (len(segments) >= 2
            and all(seg.lower() in _SEGMENT_WORDS for seg in segments)
            and any(seg.lower() in _STRONG_SEGMENT_WORDS for seg in segments))


def _already_masked_auth_value(value: str, following: str) -> bool:
    """True when the captured value IS a mask an earlier pass emitted (three stars, a
    sentinel, ``[REDACTED]`` — including ``[REDACTED`` cut at its space by the value class
    with the remainder in ``following``). The redactor must be idempotent on its own
    output: re-masking a sentinel down to literal mask text is what turned a second read
    into new corruption material (gov t_53ef344a B4)."""
    if _MASKED_VALUE_RE.match(f"{value}\n"):
        return True
    return value == "[REDACTED" and following.startswith(" PRIVATE KEY]")


def redact_auth_header_value(m: "re.Match[str]", mask, exempt_placeholders: bool) -> str:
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
    if _already_masked_auth_value(value, m.string[m.end(3):]):
        return m.group(0)
    if exempt_placeholders and (
            _auth_shape_is_placeholder(value) or value.lower() in _AUTH_SCHEME_WORDS):
        return m.group(0)
    return m.group(1) + (m.group(2) or "") + mask(value)
