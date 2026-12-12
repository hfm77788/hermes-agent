"""Write-side safety guards for write_file / patch.

Every guard returns ``None`` when the write may proceed, else an error string
the tool returns verbatim.
Guards, in the order the tools apply them: ``_check_sensitive_path`` (hard
deny), ``_check_binary_document_write``, ``_check_protected_instruction_write``
(ALWAYS ask), ``_check_approval_required_write`` (normal gate),
``_check_cross_profile_path`` (sandbox-mirror lost-work), ``_is_internal_file_tool_content``.
``_stale_overwrite_blocker`` (write_file only, under the per-path lock) refuses a
whole-file overwrite of content this task never saw or that changed since.
"""

import bisect
import fnmatch
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

from agent.file_safety import deny_key, get_nt_namespace_error, is_pseudo_filesystem_write_path
from hermes_constants import get_hermes_home, named_profile_home
from tools import file_state
from tools.binary_extensions import (
    has_binary_extension,
    has_opaque_document_extension,
    is_pdf_path,
    is_sqlite_sidecar,
)
from terminal_backends.workspace_paths import (
    _expand_tilde, _resolve_path_for_task, _ssh_path_escapes_home, _terminal_env_type_for_task)
from tools.file_tools_read_tracking import _has_full_write_baseline, _is_own_blind_patch, _read_mtime_drifted
import itertools

# Prefixes matched after realpath. macOS: /private/var mirrors /var — block the
# sensitive subtrees only; a blanket "/private/var/" refuses every temp-file
# write because $TMPDIR, /tmp and /var/folders all realpath there.
_SENSITIVE_PATH_PREFIXES = (
    "/etc/", "/boot/", "/usr/lib/systemd/",
    "/private/etc/",
    "/private/var/db/", "/private/var/root/")
_SENSITIVE_EXACT_PATHS = {"/var/run/docker.sock", "/run/docker.sock"}

def _get_hermes_config_resolved() -> str | None:
    """Resolved absolute path of the Hermes config file for the ACTIVE profile.

    Resolved per call, never memoised: a multiplexed gateway serves many profiles
    in one process, and a memo would let a later profile rewrite its own
    ``config.yaml`` (#107327). ``None`` when the home cannot be resolved: no
    unrelated home is ever substituted."""
    try:
        return str((get_hermes_home() / "config.yaml").resolve())
    except Exception:
        return None


def _get_real_hermes_home() -> str | None:
    """Realpath of the authoritative Hermes home for the ACTIVE profile.

    Resolved per call so it tracks the per-turn ``HERMES_HOME`` scope (#107327).
    ``None`` fails closed at the consumer: the ``~/.hermes`` exemption is skipped,
    so the gate runs. Consumers exempting a whole TREE want ``_hermes_exempt_homes()``:
    under a named profile this home is ``<root>/profiles/<name>`` and the root is
    exempt too."""
    try:
        return os.path.realpath(str(get_hermes_home()))
    except Exception:
        return None


def _hermes_exempt_homes() -> tuple[str, ...]:
    """Realpaths of the Hermes home tree(s) the protected-instruction gate must stay out of:
    the ACTIVE profile's home, plus the Hermes ROOT when that home is a named profile
    (``<root>/profiles/<name>``). Exempting only the profile dir left the root's DIRECT files
    (LEDGER.md / MEMORY.md / USER.md ...) to the ``.hermes`` component rule, which
    gated them like a project-local ``<repo>/.hermes/config.yaml`` — fail-closed headless
    (#110630). They are the agent's own store, governed by their own guards, exactly like
    ``~/.hermes`` under the default profile. The root is added only when the shape really is a
    named profile (``named_profile_home``), so a coincidental ``profiles/`` dir elsewhere never
    exempts its parent; the home comes from the ACTIVE scope, never ``HERMES_HOME`` alone.
    The exemption only skips the ``.hermes`` component rule: instruction files (SOUL.md,
    AGENTS.md, ...) and ``extra_patterns`` are still gated inside these homes (#92146)."""
    home = _get_real_hermes_home()
    if not home:
        return ()
    try:
        profile_home = named_profile_home(home)
    except Exception:
        profile_home = None
    if profile_home is None:
        return (home,)
    root = os.path.realpath(str(Path(str(profile_home)).parent.parent))
    return (home, root) if root and root != home else (home,)


def _resolved_or_raw(filepath: str, task_id: str) -> str:
    """Task-resolved path string, falling back to the raw input on resolution failure."""
    try:
        return str(_resolve_path_for_task(filepath, task_id))
    except (OSError, ValueError):
        return filepath


def _writes_host_filesystem(task_id: str) -> bool:
    """Whether this task's writes land on THIS host's disk: only then may a guard stat the target.
    A hosted path names the tenant's sandbox and an SSH/container path the backend's filesystem;
    probing the same string here would judge an unrelated host file."""
    from terminal_backends.hosted_scope import hosted_scope
    return hosted_scope() is None and _terminal_env_type_for_task(task_id) == "local"


def _same_existing_file(path: str, other: str) -> bool:
    """Whether *path* names the existing file *other*: on a case-insensitive filesystem
    ``Config.YAML`` is ``config.yaml`` even though the strings differ."""
    try:
        return os.path.samefile(path, other)
    except (OSError, ValueError):
        return False


def _check_sensitive_path(filepath: str, task_id: str = "default") -> str | None:
    """Return an error message if the path targets a sensitive system location."""
    # NT/device-namespace guard on the RAW string, BEFORE the task-base join:
    # on POSIX a leading "\??\" reads as a relative segment and gets anchored
    # under the base dir, hiding the prefix from the resolved-path checks,
    # while the same string relayed to a Windows host (remote backend, desktop
    # bridge) triggers the NTLM-leak vector. See agent/file_safety.py.
    nt_err = get_nt_namespace_error(filepath, verb="Write")
    if nt_err:
        return nt_err
    try:
        expanded = _expand_tilde(filepath, task_id)
    except ValueError as exc:  # a hosted ``~`` the sandbox gives no meaning to
        return f"Refusing to write to {filepath}: {exc}"
    candidates = (_resolved_or_raw(filepath, task_id), os.path.normpath(expanded))
    if _ssh_path_escapes_home(candidates[0]) and _terminal_env_type_for_task(task_id) == "ssh":
        return (
            f"Refusing to write to {filepath}: it climbs above the SSH home and the remote "
            "home could not be detected, so its target cannot be checked. Pass an absolute path.")
    if any(is_pseudo_filesystem_write_path(c) for c in candidates):
        return (f"Refusing to write to device or kernel pseudo-filesystem path: {filepath}\n"
                "Use the terminal tool if you need to write to a device or kernel file.")
    keys = [deny_key(c) for c in candidates]
    if any(k.startswith(_SENSITIVE_PATH_PREFIXES) or k in _SENSITIVE_EXACT_PATHS for k in keys):
        return (
            f"Refusing to write to sensitive system path: {filepath}\n"
            "Use the terminal tool with sudo if you need to modify system files.")
    # approvals.mode and other security settings live in config.yaml; a
    # prompt-injected agent could silently disable exec approval by editing it.
    hermes_config = _get_hermes_config_resolved()
    if hermes_config and (deny_key(hermes_config) in keys or (
            _writes_host_filesystem(task_id) and _same_existing_file(candidates[0], hermes_config))):
        return (
            f"Refusing to write to Hermes config file: {filepath}\n"
            "Agent cannot modify security-sensitive configuration with file tools. "
            # The CLI is the sanctioned route (a change to the approval policy through it asks
            # first), not editing this same file, and the profile's path differs per platform
            # (%LOCALAPPDATA%\hermes on Windows), so none is named here (#150443).
            "Change a setting with 'hermes config set <key> <value>' and read it back with "
            "'hermes config get <key>'; 'hermes config path' prints where the file is.")
    # A hosted path names the tenant's sandbox, and its skills are not this host's: resolving it
    # against this profile's locked skills would stat host paths and name host skills.
    from tools.context import host_feature_enabled
    if not host_feature_enabled("skills"):
        return None
    from tools.skill_lock import path_refusal
    if reason := path_refusal(candidates):
        return f"Refusing to write to {filepath}: {reason}"
    return None


# ── Protected agent-instruction files (always-ask approval gate) ─────────
# Files that steer FUTURE agent behavior are a prompt-injection persistence
# vector (AGENTS.md / CLAUDE.md / SOUL.md / .cursorrules / project .hermes tree).
# Writes ALWAYS require human approval — even under --yolo — and fail closed
# without a human channel. Basenames match in ANY directory, case-insensitively.
# Ported from: RooCodeInc/Roo-Code RooProtectedController (Apache-2.0). Companion: the terminal-tool vector
# is covered separately (#58631); this gate covers the write_file/patch vector. Symlink lesson from #41351:
# always realpath before matching. Scope decision (documented): basenames match in ANY directory, because
# project-context instruction files are loaded from cwd trees — an AGENTS.md anywhere the agent might later
# run from is a live target. Basenames match case-insensitively so case-variant spellings on
# case-insensitive filesystems (macOS/Windows) cannot slip past; on case-sensitive filesystems most loaders
# probe common case variants too, so the stricter behavior is kept uniform.
_PROTECTED_INSTRUCTION_BASENAMES = frozenset({
    "agents.md", "claude.md", "soul.md", ".cursorrules"})


def _name_key(name: str) -> str:
    """``name`` as APFS compares it: NFC, then full Unicode case folding. ``.lower()`` keeps ``ſ`` and
    ``ß``, which APFS folds to ``s``/``ss``, so ``AGENTſ.md`` opens ``AGENTS.md`` (CERT/CC VU#604762)."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


def _protected_instruction_config() -> tuple[bool, list[str]]:
    """Return ``(enabled, extra_patterns)`` from ``security.protected_instruction_files`` /
    ``security.protected_instruction_extra_patterns`` (fnmatch on basename). Config read
    failures keep the gate ON — fail-safe for a security boundary."""
    try:
        from hermes_cli.config import load_config, cfg_get
        cfg = load_config()
        enabled = cfg_get(cfg, "security", "protected_instruction_files", default=True)
        extra = cfg_get(cfg, "security", "protected_instruction_extra_patterns", default=[])
    except Exception:
        return True, []
    if not isinstance(enabled, bool):
        enabled = True
    if not isinstance(extra, list):
        extra = []
    return enabled, [str(p) for p in extra if p]


def _protected_instruction_reason(filepath: str, task_id: str = "default",
                                  *, enabled: bool | None = None,
                                  extra_patterns: list[str] | None = None) -> str | None:
    """Return a short label when ``filepath`` targets a protected instruction file, else ``None``.
    Matches BOTH the normalized input and its realpath so no symlink direction escapes.

    Matching runs on BOTH the normalized input path and its realpath so neither a symlink pointing AT a
    protected file (#41351) nor a protected name that is itself a symlink escapes the gate. ``..`` traversal
    is neutralized by normpath/realpath before the basename compare.
    """
    if enabled is None or extra_patterns is None:
        enabled, extra_patterns = _protected_instruction_config()
    if not enabled:
        return None

    from terminal_backends.hosted_scope import hosted_scope, sandbox_lexical_path
    hosted = hosted_scope() is not None
    try:
        normalized = os.path.normpath(_expand_tilde(filepath, task_id))
    except ValueError:
        if not hosted:
            raise
        normalized = os.path.normpath(filepath)  # a hosted ``~`` with no sandbox meaning: judged as written
    try:
        anchored = str(_resolve_path_for_task(filepath, task_id))
        lexical = sandbox_lexical_path(anchored)  # a hosted agent's sandbox path: never resolved here
        resolved = lexical if lexical is not None else os.path.realpath(anchored)
    except (OSError, ValueError, RuntimeError):
        resolved = normalized if hosted else os.path.realpath(normalized)

    # Basenames and operator patterns gate EVERYWHERE, the Hermes home included:
    # the live SOUL.md / AGENTS.md and cron ``scripts/`` there steer the agent and
    # no other file-tool guard covers them (#92146).
    for candidate in (normalized, resolved):
        base = os.path.basename(candidate)
        # Folded keys only ADD matches: the lowercase pair stays, since a glob's ``?`` or ``[ß]`` matches the
        # one-char ``ß`` but not its folded ``ss``.
        keys = (base.lower(), _name_key(base))
        if keys[1] in _PROTECTED_INSTRUCTION_BASENAMES or any(
                fnmatch.fnmatch(key, norm(pattern)) for pattern in extra_patterns
                for key, norm in zip(keys, (str.lower, _name_key))):
            return base

    # The ``.hermes`` component rule below targets PROJECT-LOCAL config, and the home
    # itself is usually named ``.hermes``; without this every state/cache/session write
    # there would prompt. ``_hermes_exempt_homes`` also covers the ROOT when the active
    # home is a named profile (#110630).
    for real_home in _hermes_exempt_homes():
        if resolved == real_home or resolved.startswith(real_home + os.sep):
            return None

    for candidate in (normalized, resolved):
        # Project-local .hermes config dirs (<repo>/.hermes/config.yaml) steer
        # behavior too. Only the IMMEDIATE parent counts — matching any ancestor
        # would gate every write inside a checkout living under ~/.hermes.
        parts = candidate.replace("\\", "/").rstrip("/").split("/")
        if len(parts) >= 2 and deny_key(parts[-2]) == ".hermes":
            return candidate
    return None


_APPROVAL_UNAVAILABLE = "requires approval but the approval subsystem is unavailable."
_NO_HUMAN = "requires approval but no interactive user or gateway is present to approve it."


def _request_protected_instruction_approval(reasons: list[str], task_id: str = "default") -> str | None:
    """Ask the human to approve a write to protected instruction file(s); ``None`` when approved.

    Deliberately NOT routed through ``_run_approval_gate`` (honors --yolo and
    allowlists): this gate is one-operation approval EVERY time, no persisted
    scope, fail-closed without a human channel.
    """
    targets = ", ".join(dict.fromkeys(reasons))
    description = (
        f"Write to protected agent-instruction file(s): {targets}. "
        "These files steer future agent behavior; approval is always "
        "required (not bypassed by auto-approve).")
    display = f"<write to {targets}>"
    blocked = (
        f"BLOCKED: write to protected agent-instruction file(s) ({targets}) "
        "{why} The user has NOT consented to this write. Do NOT retry it or "
        "attempt the same edit via another path (terminal, execute_code, "
        "etc.).")
    timed_out = blocked.format(why="approval prompt timed out without a user response. Silence is not consent.")
    denied = blocked.format(why="was denied by the user.")

    try:
        import approval.gate as _approval
        from approval.context import _fire_approval_hook, get_current_session_key
        from approval.gateway_wait import _await_gateway_decision
        from approval.prompt import prompt_dangerous_approval
    except Exception:
        return blocked.format(why=_APPROVAL_UNAVAILABLE)

    # Gateway surface: block on the button round-trip when a notify callback
    # is registered for this session, or a background child's lease carries one
    # past its parent turn (#133514). One-operation only — no scope buttons.
    session_key = get_current_session_key()
    notify_cb = _approval._gateway_notify_cb(session_key)

    if notify_cb is not None:
        approval_data = {
            "command": display,
            "pattern_key": "protected_instruction_file",
            "pattern_keys": ["protected_instruction_file"],
            "description": description,
            "allow_permanent": False,
            "allow_session": False}
        decision = _await_gateway_decision(session_key, notify_cb, approval_data, surface="gateway")
        if decision.get("notify_failed"):
            return blocked.format(why="requires approval but the approval request could not be delivered.")
        if decision.get("cancelled"):
            return blocked.format(why=f"approval was withdrawn before the user answered ({decision['cancelled']}).")
        choice, timed = decision.get("choice"), not decision.get("resolved")
    else:
        # CLI surface: per-thread approval callback (prompt_toolkit panel).
        try:
            from tools.terminal_tool import _get_approval_callback
            callback = _get_approval_callback()
        except Exception:
            callback = None
        if callback is None:
            # No human channel (script, cron, background thread): fail closed —
            # auto-approving here would recreate the persistence vector.
            return blocked.format(why=_NO_HUMAN)
        # -q (every kanban worker), cron and unattended platforms can have a callback registered that nobody
        # answers: fail closed now, and never auto-approve, whatever approvals.<context>_mode says.
        from approval.context import _no_user_can_answer
        if _no_user_can_answer():
            return blocked.format(why=_NO_HUMAN)
        # Same observer payload as the gateway branch (#131876), fired like the
        # dangerous-command CLI prompt in approval/gate.py.
        hook_kwargs = dict(command=display, description=description, pattern_key="protected_instruction_file",
                           pattern_keys=["protected_instruction_file"], session_key=session_key, surface="cli")
        _fire_approval_hook("pre_approval_request", **hook_kwargs)
        choice = prompt_dangerous_approval(
            display, description, allow_permanent=False, allow_session=False, approval_callback=callback)
        _fire_approval_hook("post_approval_response", **hook_kwargs, choice=choice)
        if choice == "cancelled":
            return blocked.format(why="approval prompt could not be delivered or was not answered "
                                      f"({getattr(choice, 'cause', 'no answer')}).")
        timed = choice == "timeout"
    # Any tapped scope is a one-operation grant; nothing is persisted.
    if not timed and choice in {"once", "session", "always"}:
        return None
    return timed_out if timed else denied


def _check_protected_instruction_write(paths: list[str], task_id: str = "default") -> str | None:
    """Gate a write/patch touching protected instruction files. ONE protected file gates
    the ENTIRE multi-file patch (one prompt, all-or-nothing)."""
    enabled, extra = _protected_instruction_config()
    if not enabled:
        return None
    reasons = [r for r in (_protected_instruction_reason(p, task_id, enabled=enabled, extra_patterns=extra)
                           for p in paths) if r]
    if not reasons:
        return None
    return _request_protected_instruction_approval(reasons, task_id)


# Approval key -> (prompt noun, why it is gated). One key per class so an approve-always for one
# class never authorizes the other.
_APPROVAL_WRITE_CLASSES = {
    "ssh_config_write": ("SSH client config file(s)",
                         "The SSH config can carry ProxyCommand / Match exec directives that run commands"),
    "shell_rc_write": ("shell startup file(s)", "Shell startup files run their commands in every new login shell"),
}


def _check_approval_required_write(paths: list[str], task_id: str = "default") -> str | None:
    """Gate a write/patch touching an approval-required path (``~/.ssh/config`` can steer
    execution via ``ProxyCommand``; shell rc files run at login). Routine gate: once/session/always,
    honors --yolo, fail-closed without an interactive/gateway channel. Each class is gated under
    its own key, so a batch spanning both classes must pass both gates."""
    try:
        from agent.file_safety import get_write_denied_error, write_approval_key
    except Exception:
        return None

    # Resolve against the task's cwd, not the process's: a gateway-hosted turn runs in a
    # process whose cwd is not the session workspace, so a relative path would miss the gate.
    by_key: dict[str, list[str]] = {}
    for p in paths:
        resolved = _resolved_or_raw(p, task_id)
        if denied := get_write_denied_error(resolved):
            return denied  # ~/.bashrc -> ~/.ssh/authorized_keys: refuse before prompting
        if key := write_approval_key(resolved):
            by_key.setdefault(key, []).append(p)

    for pattern_key, targets in by_key.items():
        noun, why_gated = _APPROVAL_WRITE_CLASSES[pattern_key]
        display_targets = ", ".join(dict.fromkeys(targets))
        description = f"Write to {noun}: {display_targets}. {why_gated}, so writes require your approval."
        blocked = (
            f"BLOCKED: write to {noun} ({display_targets}) "
            "{why} Do NOT retry it via another path (terminal, execute_code) "
            "without the user's explicit consent.")

        try:
            import approval.gate as _approval
        except Exception:
            return blocked.format(why=_APPROVAL_UNAVAILABLE)

        result = _approval._run_approval_gate(
            pattern_key=pattern_key,
            description=description,
            display_target=f"<write to {display_targets}>",
            cron_deny_message=blocked.format(why="requires approval but this cron session denies it."),
            single_query_deny_message=blocked.format(
                why="requires approval but single-query (-q) sessions run "
                    "without a user present to approve it. To allow flagged "
                    "actions in single-query mode, set approvals.single_query_mode: "
                    "approve in config.yaml."),
            # The gate's clause: an unattended platform (named) or a turn Hermes started itself.
            unattended_deny_message=blocked.format(
                why=f"requires approval but {_approval._unattended_clause()}. To allow "
                    "flagged actions when no user is present, set "
                    "approvals.unattended_mode: approve in config.yaml."),
            autoapprove_log_prefix=pattern_key,
            fail_closed_when_no_human=True,
            no_human_block_message=blocked.format(why=_NO_HUMAN))
        if not result.get("approved"):
            return result.get("message") or blocked.format(why="was denied.")
    return None


def _get_container_mirror_prefix_for_task(task_id: str = "default") -> str | None:
    """Return the container-side Hermes mirror prefix for persistent Docker file tools."""
    try:
        from tools.terminal_tool import (
            _cached_env_on_backend, _env_lock, _get_env_config, _planned_backends,
            _resolve_container_task_id)
        container_key = _resolve_container_task_id(task_id)
        backends = _planned_backends(task_id)
        with _env_lock:
            env = (_cached_env_on_backend(container_key, backends)
                   or _cached_env_on_backend(task_id, backends))
        if env is not None:
            persistent_docker = (env.__class__.__name__ == "DockerEnvironment"
                                 and bool(getattr(env, "_persistent", False)))
            return "/root/.hermes" if persistent_docker else None
        config = _get_env_config()
    except Exception:
        return None
    if config.get("env_type") == "docker" and config.get("container_persistent", True):
        return "/root/.hermes"
    return None


def _check_cross_profile_path(filepath: str, task_id: str = "default") -> str | None:
    """Soft-guard: warn when ``filepath`` lands on a host-side or Docker sandbox MIRROR of
    Hermes state (a write the host never reads). Not profile isolation — that guard was
    removed; ``cross_profile=True`` keeps bypassing this one for replay compat. Fails open."""
    try:
        from agent.file_safety import get_container_mirror_warning, get_sandbox_mirror_warning
    except Exception:
        return None
    resolved = _resolved_or_raw(filepath, task_id)
    warning = get_sandbox_mirror_warning(resolved)
    if warning is not None:
        return warning
    return get_container_mirror_warning(resolved, mirror_prefix=_get_container_mirror_prefix_for_task(task_id))


def _target_regular_file_state(filepath: str, task_id: str = "default") -> str:
    """Is a REGULAR file at *filepath* present where the write will execute
    (the task's backend, not the controller's disk — #122662)?

    Returns ``"exists"``, ``"absent"`` or ``"unavailable"``. Host-backed envs
    keep ``Path.is_file`` semantics; anything not proven absent is
    ``"unavailable"`` and callers must fail closed.
    """
    from tools.file_tools import _file_ops_uses_host_paths, _get_file_ops
    try:
        resolved = str(_resolve_path_for_task(filepath, task_id))
    except Exception:
        resolved = None
    try:
        file_ops = _get_file_ops(task_id)
    except Exception:
        return "unavailable"
    if _file_ops_uses_host_paths(file_ops):
        # Host writes land on the resolved path, else today's HOST
        # ``_expand_tilde`` fallback — probe exactly that string.
        probe = _expand_tilde(filepath, task_id) if resolved is None else resolved
        try:
            return "exists" if Path(probe).is_file() else "absent"
        except OSError:
            return "absent"
    try:
        # Backend writes land on ``_expand_path(_resolved or path)``: the
        # backend's own home for a tilde fallback, never the host's.
        _size, status = file_ops._probe_regular_file(file_ops._expand_path(resolved or filepath))
    except Exception:
        return "unavailable"
    if status in ("ok", "bad_size"):
        # bad_size: ``[ -f ]`` succeeded, only ``wc`` was unparseable.
        return "exists"
    if status in ("missing", "not_regular"):
        # not_regular: no REGULAR file at the path (dir/FIFO/dangling link) —
        # the same answer Path.is_file gives on the host.
        return "absent"
    return "unavailable"


def _check_binary_document_write(filepath: str, task_id: str = "default") -> str | None:
    """Reject text-tool writes that would corrupt a binary document (read_file showed
    EXTRACTED text, so the model may write it back). Opaque document formats and
    SQLite sidecars (-wal/-shm/-journal) are always rejected; .pdf and every other
    BINARY_EXTENSIONS suffix only when OVERWRITING an existing file (raw PDF syntax
    is text-authorable and text fixtures named ``*.db`` exist). "Existing" is asked
    of the filesystem the write will hit — the task's backend, via
    ``_target_regular_file_state`` — never the controller's disk alone (#122662).

    ``read_file`` auto-extracts .docx/.xlsx/.pptx (and PDF, via anydoc) to readable text, so the model
    plausibly believes it holds the file's contents and tries to write the edited text back with
    write_file/patch. A plain-text write can never produce a valid OOXML/OLE/ODF container, so that write
    silently destroys the document (port of nearai/ironclaw#7109).
    """
    ext = os.path.splitext(filepath)[1].lower()
    if has_opaque_document_extension(filepath):
        return (
            f"Refusing to write plain text to binary document '{filepath}' ({ext}). "
            "A text write cannot produce a valid document container and would "
            "corrupt the file (read_file showed you EXTRACTED text, not the real "
            "bytes). Use the microsoft-office skill or a library like "
            "python-docx/openpyxl/python-pptx via the terminal to create or edit "
            "this document.")
    # A -wal/-shm/-journal path is never a legitimate text target, even when
    # no sidecar exists yet: a checkpointed db has none on disk, and a garbage
    # WAL dropped next to a live database is picked up on the next open.
    if is_sqlite_sidecar(filepath):
        return (
            f"Refusing to write plain text to binary SQLite sidecar '{filepath}' ({ext}). "
            "A -wal/-shm/-journal file holds raw database pages that SQLite "
            "reads on the next open; text there corrupts the database. Use the "
            "sqlite3 CLI or a SQLite library via the terminal to modify the "
            "database instead.")
    # Overwriting an existing binary (PDF, image, archive, SQLite db, ...)
    # with text destroys it — the model only ever saw extracted or mojibake
    # text. Creating a NEW file with such an extension stays allowed: raw PDF
    # syntax is text-authorable and text fixtures named ``*.db`` exist.
    pdf = is_pdf_path(filepath)
    if pdf or has_binary_extension(filepath):
        state = _target_regular_file_state(filepath, task_id)
        if state == "exists":
            if pdf:
                return (
                    f"Refusing to overwrite existing PDF '{filepath}' with plain text. "
                    "read_file showed you EXTRACTED text, not the real bytes — writing "
                    "text back would destroy the document. Use the pdf skill or a PDF "
                    "library via the terminal to modify it. (Creating a NEW .pdf file "
                    "is allowed.)")
            return (
                f"Refusing to overwrite existing binary file '{filepath}' ({ext}) "
                "with plain text — read_file showed you extracted or mojibake "
                "text, not the real bytes, and writing text back would destroy "
                "the file. Use a binary-aware tool via the terminal to modify it "
                "(for SQLite databases, the sqlite3 CLI or a SQLite library). "
                "(Creating a NEW file with this extension is allowed.)")
        if state == "unavailable":
            # Fail closed: absence not proven on the filesystem the write would
            # hit, so proceeding could destroy a binary the guard never saw.
            return (
                f"Refusing to write to '{filepath}': could not establish whether "
                "the target file already exists where this write would execute "
                "(the terminal environment may be starting, unreachable, or was "
                "removed). The file was NOT modified — retry once the environment "
                "is reachable.")
    return None


# ── Internal display text must never be persisted as file content ────────
_READ_DEDUP_STATUS_MESSAGE = (
    "File unchanged since last read. The content from "
    "the earlier read_file result in this conversation is "
    "still current — refer to that instead of re-reading.")


def _stale_overwrite_blocker(filepath: str, resolved: str | None, task_id: str) -> str | None:
    """Reason write_file must NOT replace the existing file, else ``None``.

    Refuses BEFORE any disk mutation (the pre-#65604 warning arrived after the
    clobber): a sibling/external/partial-read staleness finding, or an existing
    file with no full-content baseline for this task (never read in full, read
    redacted, only patched without one). Net-new files, files this task fully read
    (in one page or by paging contiguously to the last line), wrote, or patched
    from such a baseline, unresolvable paths and the file-state kill switch all
    let the write proceed.
    """
    if file_state.guard_disabled():
        return None
    stale = file_state.check_stale(task_id, resolved) if resolved else None
    if stale:
        return stale
    if _read_mtime_drifted(filepath, task_id):
        return (
            f"{filepath} was modified since you last read it (external edit or "
            "concurrent agent). Re-read the file before writing.")
    from terminal_backends.hosted_scope import hosted_scope
    if not resolved or hosted_scope() is not None or _has_full_write_baseline(resolved, task_id):
        # A hosted agent's path names its sandbox, where no host baseline can exist (as for any
        # remote backend, whose files the host-side existence check below never finds).
        return None
    try:
        exists = Path(resolved).exists()
    except OSError:
        return None
    if not exists:
        return None
    if _is_own_blind_patch(resolved, task_id):
        return (
            "Your patch changed this file without a full view of its current content. Read the current file "
            "in full before a whole-file overwrite, or continue with targeted patches.")
    return (
        f"{resolved} exists but this task has not seen its full current content "
        "(never read, patched without a prior full read, or only a redacted/partial view). Read the "
        "file — every page of it, if it needs offset/limit — or use patch for a "
        "targeted edit; a stale conversation copy must not overwrite the current "
        "disk content.")


def _stale_write_refusal(filepath: str, reason: str, resolved: str | None = None) -> dict:
    """Model-facing refusal payload for write_file; ``stale_write_blocked`` lets
    callers tell it apart from I/O errors."""
    result = {
        "error": (
            f"Refusing to overwrite {filepath}: {reason} "
            "The file was NOT modified. Reload the current contents with read_file "
            "(every page, for a file that needs offset/limit), merge the requested "
            "change, then call write_file again. For small edits, prefer patch so "
            "existing unrelated changes are preserved."),
        "stale_write_blocked": True,
        "path": filepath,
    }
    if resolved:
        result["resolved_path"] = resolved
    return result


def _is_internal_file_status_text(content: str) -> bool:
    """True when content is the read_file dedup status message, verbatim or lightly framed
    (contains the full message and is <=2x its length — a real file quoting it would be longer)."""
    if not isinstance(content, str):
        return False
    stripped = content.strip()
    return bool(stripped) and _READ_DEDUP_STATUS_MESSAGE in stripped and (
        len(stripped) <= 2 * len(_READ_DEDUP_STATUS_MESSAGE))


def _looks_like_read_file_line_numbered_content(content: str) -> bool:
    """True for content dominated by read_file's ``LINE_NUM|CONTENT`` display (>=60% of
    non-empty lines are consecutive numbered lines; a lone ``1|value`` is allowed)."""
    if not isinstance(content, str):
        return False
    lines = [line for line in content.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    numbered: list[int] = []
    for line in lines:
        prefix, sep, _rest = line.lstrip().partition("|")
        if sep and prefix.isdigit():
            numbered.append(int(prefix))
    if len(numbered) < 2 or len(numbered) / len(lines) < 0.6:
        return False
    consecutive_pairs = sum(1 for prev, current in itertools.pairwise(numbered) if current == prev + 1)
    return consecutive_pairs >= len(numbered) - 1


def _is_internal_file_tool_content(content: str) -> bool:
    """Return True when content is file-tool display text, not intended file bytes."""
    return _is_internal_file_status_text(content) or _looks_like_read_file_line_numbered_content(content)

# ---------------------------------------------------------------------------
# Sentinel write-back block + post-write star alert (gov t_53ef344a R3, rev C)
# ---------------------------------------------------------------------------

# Literal shapes the redactor emits. Rev C splits them by RECOVERABILITY: the
# non-reusable sentinel family («redacted…», [REDACTED…]) can ONLY be redactor output — a
# line wearing it is by construction a copied read view, so introducing one NEW such line
# onto an Authorization-style line destroys real secret material and gets BLOCKED before
# the write (F06). Bare ``***`` also appears in honest prose and hand-written docs, so it
# stays a post-write NOTICE, never a block (F07 false-positive face).
# NOTICE family (rev I, gov t_53ef344a re-open): every redactor output an agent may paste
# back — the star mask, the «redacted…» sentinel and the [REDACTED…] PEM form. Bare ``***``
# also appears in honest prose, and the sentinel/bracket forms legitimately appear in docs
# and test fixtures, so this family is a post-write NOTICE on ANY line; only the
# Authorization-line shapes in ``_SENTINEL_FORMS_RE`` are BLOCKED.
_STAR_MASK_FORMS_RE = re.compile(
    r"\*{3}|«redacted(?=[-:])|\[REDACTED(?![A-Za-z0-9])")
_SENTINEL_FORMS_RE = re.compile(
    "\u00abredacted[^\u00bb\\s]*\u00bb|\\[REDACTED(?:\\s+PRIVATE\\s+KEY)?\\]")

# Multi-line Authorization shape (F07): the header name ends the line and the value sits
# on a following continuation line, e.g. ``"Authorization":\n    "«redacted-secret»"``.
_HEADER_SUSPENDED_RE = re.compile(r"[:=]\s*[\"']?\s*$")

_MAX_ALERT_LINES = 5
_MAX_SNAPSHOT_BYTES = 1_000_000


def sentinel_form_present(text: str) -> bool:
    """Prefilter for the write chokepoint, DERIVED from the scanner's own matcher
    (rev E, D-F02): True whenever ``_SENTINEL_FORMS_RE`` matches one of the physical
    lines the scanner itself would judge — the lines as written, or after the same
    ``_line_escape_variants`` decode ``_mask_scan_variants`` applies. Rev D spelled the
    marker vocabularies by hand and under-recognized: escaped spellings like
    ``\\x5BREDACTED\\x5d`` decoded to a sentinel for the full scanner yet returned
    False here, silently skipping the whole judgment — exactly the under-inclusive case
    this prefilter must never be. Rev F (E-F01) searches the SAME per-line model instead
    of a joined blob: the blob search let ``[REDACTED\\nPRIVATE\\nKEY]``-style
    across-newline ``\\s+`` matches fire the prefilter while the per-line scanner could
    never judge those fragments — recognition parity now holds by construction, both
    directions. Over-inclusion stays harmless (this only decides WHETHER to run
    ``sentinel_writeback_blocker``); parity kills the divergence, not the safety margin."""
    c_lines = text.splitlines()
    if any(_SENTINEL_FORMS_RE.search(line) for line in c_lines):
        return True
    if "\\u" in text or "\\x" in text:
        return any(_SENTINEL_FORMS_RE.search(expanded)
                   for _src, expanded in _line_escape_variants(text))
    return False


def _plain_text_or_none(path: str, max_bytes: int = _MAX_SNAPSHOT_BYTES) -> str | None:
    """Current text content of a HOST path; None when absent, not a regular file, too
    large or not UTF-8 text.

    F04 (rev E, D-F04): the type check happens BEFORE the open can block. A FIFO would
    hang a plain O_RDONLY open until some writer appeared, so an lstat first opts non-regular
    paths out without ever opening, and the open itself carries O_NONBLOCK so an
    lstat→open swap to a FIFO/device cannot hang either. The size bound is still enforced by
    the READ, not by a stat that raced ahead of it: ``fstat`` the SAME fd (no stat→open swap
    window for regular files), then read at most ``max_bytes + 1`` bytes — a file past the
    cap opts out without ever being fully read. The file-tool callers read through the
    file_ops backend instead; this direct helper stays for the pure-contract surface and
    must fail soft exactly the same way: it may never make the write itself fail.
    """
    import stat as _stat
    flags = (os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_NONBLOCK", 0))
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    fd = None
    try:
        if not _stat.S_ISREG(os.lstat(path).st_mode):
            # FIFO, socket, device, directory, symlink — never open it blind: opening a
            # FIFO for reading BLOCKS on a writer that may never come (D round proved it).
            return None
        fd = os.open(path, flags | nofollow)
        st = os.fstat(fd)
        if not _stat.S_ISREG(st.st_mode):
            return None
        raw = b""
        while len(raw) <= max_bytes:
            chunk = os.read(fd, min(65536, max_bytes + 1 - len(raw)))
            if not chunk:
                break
            raw += chunk
        if len(raw) > max_bytes:
            return None
    except OSError:
        return None
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


_HEX_ESCAPE_RE = re.compile(r"\\x([0-9a-fA-F]{2})")
_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")

# Every physical line break str.splitlines honors, captured so a rewrite can rebuild a
# stream WITHOUT forking the boundary convention. \r\n is one alternative so a CR at the
# end of one chunk plus the LF of the next merges into a SINGLE break (rev H, G-F01)
# while a decoded LF beside the source LF stays TWO breaks (the real blank rev G kept).
_LINE_BREAK_RE = re.compile(r"(\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029])")


def _split_lines_with_terminators(text: str) -> list[tuple[str, str]]:
    """[(line_text, terminator), ...] covering EVERY character of text; the boundary
    set is EXACTLY str.splitlines (terminator '' only on an unterminated final line).
    The texts alone equal ``text.splitlines()`` — the equivalence rev H tests assert
    per adversarial payload (G-F01: the record model must BE the landed-bytes split,
    not a per-line approximation of it)."""
    if not text:
        return []
    parts = _LINE_BREAK_RE.split(text)
    pairs: list[tuple[str, str]] = []
    for i in range(0, len(parts) - 1, 2):
        pairs.append((parts[i], parts[i + 1]))
    if parts[-1]:
        pairs.append((parts[-1], ""))
    return pairs


def _decode_escape_line(text: str) -> str:
    """Expand literal \\xHH / \\uXXXX in ONE physical line; undecodable or non-matching
    escapes keep the original characters (never fabricate a hit from broken text)."""
    if "\\u" not in text and "\\x" not in text:
        return text
    try:
        dec = _HEX_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
        dec = _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), dec)
    except ValueError:
        return text
    return dec


def _line_escape_variants(content: str) -> list[tuple[int, str]]:
    """Decode literal \\uXXXX / \\xHH sequences and return the PHYSICAL-LINE records of
    the fully expanded stream as (source_line_number, physical_text) pairs (rev F,
    E-F01; rev G, F-F01/F-F02; rev H, G-F01).

    A sentinel written as ``\\u00abredacted\\u00bb`` in a payload is the SAME shape on
    disk once string escapes expand, so both spellings must be scanned. Rev E kept the
    input list length fixed even when a decoded ``\\x0a`` produced a real newline; the
    caller then indexed a re-split of the joined text with numbers from this short list —
    two numbering spaces disagreed, miscounting and raising IndexError at the chokepoint.

    Rev F flattened but split each decoded line in ISOLATION, dropping the EMPTY record
    a decoded line-final break opens next to the source line's own newline (F-F01): the
    bytes hold a real blank line between header and next source line; collapsing it
    pulled that line under a suspended Authorization header and FABRICATED a refusal.
    Rev G patched that per line: append "" whenever a decoded line ends on a break. That
    is STILL wrong for a decoded CR (G-F01 blocker): ``...\\x0d`` plus the source LF is
    ONE CRLF break in the landed bytes, yet the per-line rule minted a second, empty
    record between the suspended header and its real continuation line — the empty reset
    the continuation chain and a polluted write passed (reviewer's isolated reproduction:
    truth records 2, model records 3, hits [] where the bytes warrant [2]).

    Rev H therefore stops approximating per line: each source physical line keeps its OWN
    terminator, its escapes expand, the chunks are joined back into the stream the write
    lands, and the stream is split ONCE with the same boundary rules (``_LINE_BREAK_RE``
    merges a straddling CR+LF into one break by construction). Each record maps to the
    source line holding its START offset, so reports name real file lines (F-F02): a
    decoded LF + source LF still yields the blank record rev G needed, while decoded CR +
    source LF now yields exactly the single CRLF boundary the bytes hold."""
    chunks: list[tuple[int, str]] = [
        (number, _decode_escape_line(text) + term)
        for number, (text, term) in enumerate(_split_lines_with_terminators(content), 1)
    ]
    if not chunks:
        return []
    ends: list[int] = []
    pos = 0
    for _number, chunk in chunks:
        pos += len(chunk)
        ends.append(pos)
    stream = "".join(chunk for _number, chunk in chunks)
    out: list[tuple[int, str]] = []
    cursor = 0
    for text, term in _split_lines_with_terminators(stream):
        idx = bisect.bisect_right(ends, cursor)
        if idx >= len(chunks):
            idx = len(chunks) - 1
        out.append((chunks[idx][0], text))
        cursor += len(text) + len(term)
    return out


def _mask_scan_variants(content: str, previous: str | None):
    """(content_model, previous_model) pairs for every spelling the masks can wear:
    as written, and with escape sequences expanded. A model is the shared
    (source_line_number, physical_text) record list (rev G, F-F02); both sides of each
    pair are expanded in the same space so counts compare apples to apples."""
    c_lines = content.splitlines()
    p_lines = (previous or "").splitlines()
    variants = [([(n, t) for n, t in enumerate(c_lines, 1)],
                 [(n, t) for n, t in enumerate(p_lines, 1)])]
    if "\\u" in content or "\\x" in content or "\\u" in (previous or "") or "\\x" in (previous or ""):
        variants.append((_line_escape_variants(content),
                         _line_escape_variants(previous or "")))
    return variants


def _newly_landed_mask_lines(content: str, previous: str | None,
                            forms_re, *, scope: str = "auth") -> list[int]:
    """Source line numbers whose mask form this write would NEWLY introduce, compared
    in the SAME domain on both sides (rev E, D-F03) and reported in ONE numbering space
    (rev G, F-F02: the source line, mapped back from within-domain record positions).

    ``scope`` selects the net: ``"auth"`` keeps the original header-context scanner
    (a mask form only counts on an Authorization-style line); ``"anywhere"`` counts a
    mask form on ANY line — the 2026-12-09 corruption shape copied a display mask into
    a KV/test line that never mentioned a header, and the header-scoped scanner was
    blind exactly where the damage landed (gov t_53ef344a).

    A set cannot tell "the existing polluted line stayed" (quiet: the file predates this
    gate and round-trips must not lock it) from "one MORE copy landed" (must be caught) —
    Counter ranks fix that, but rev D still counted ALL previous lines while counting only
    auth-context hits in the new content, so a sentinel line that merely MOVED from prose
    under an Authorization header compared 1-to-1 and passed (the D round reproduced it).
    Counting hits against hits closes that: same text in a new auth context is a NEW hit.
    Rev F merged the two spelling domains under the within-domain integer, so a decoded
    position (file lines after expansion differ from it) could collide with — or masquerade
    as — a raw line number in the report; keying by source line fixes both."""
    new: dict[int, str] = {}
    hit = _masked_auth_hits if scope == "auth" else _masked_lines_anywhere
    for c_model, p_model in _mask_scan_variants(content, previous):
        c_texts = [text for _src, text in c_model]
        p_texts = [text for _src, text in p_model]
        prev_counts = Counter(p_texts[n - 1] for n in
                              hit(p_texts, forms_re))
        seen: Counter = Counter()
        for n in hit(c_texts, forms_re):
            src, line = c_model[n - 1]
            seen[line] += 1
            if seen[line] > prev_counts.get(line, 0):
                new.setdefault(src, line)
    return sorted(new)


def _masked_lines_anywhere(lines: list[str], forms_re) -> list[int]:
    """1-based positions of every line carrying a mask form, with NO header-context gate.

    Counterpart of ``_masked_auth_hits`` for the generalised net: a copied read view can
    land its mask on a config assignment, a test literal or a dict value, none of which
    mention Authorization — the 2026-12-09 shape that the header-scoped scanner missed."""
    return [number for number, line in enumerate(lines, 1) if forms_re.search(line)]


def _masked_auth_hits(lines: list[str], forms_re) -> list[int]:
    """1-based positions in the CALLER's structured physical-line list where a mask form
    sits on an Authorization-style line.

    Rev F (E-F01) takes the line list directly instead of a joined string it re-splits:
    the re-split could invent MORE logical lines than the caller's list held (escape
    decoding produces real newlines), so the returned numbers indexed the wrong — or a
    nonexistent — entry. Both the refusal gate and the warning path count through this
    one function, so a single consistent record keeps their reports honest too.

    Covers the continuation shape (F07): a masked line also counts when it sits directly
    under a line whose Authorization header ends SUSPENDED (name present, value on the
    next line) — the header-name-only line itself never holds the mask, so no window is
    opened for prose emphasis stars."""
    from agent.redact import _AUTH_GATE_RE  # single source for the header-name gate

    hits: list[int] = []
    previous_gated_suspended = False
    for number, line in enumerate(lines, 1):
        gated = bool(_AUTH_GATE_RE.search(line))
        if (gated or previous_gated_suspended) and forms_re.search(line):
            hits.append(number)
        previous_gated_suspended = gated and bool(_HEADER_SUSPENDED_RE.search(line))
    return hits


def sentinel_writeback_blocker(resolved_path: str, previous: str | None,
                               content: str) -> str | None:
    """Refuse a write that would NEWLY land redaction sentinels on Authorization lines.

    The corruption story (issue-1208): the model copies a redacted read view back
    verbatim, turning real credentials into dead marker text no later read can restore.
    R3 rev D stops that AT the write, judging the FINAL content the write lands — the
    caller in ``ShellFileOperations.write_file`` runs this on the exact bytes about to be
    written, so a patch assembled from several fragments, a local replacement that MOVES a
    sentinel onto an auth line, and an escaped ``\\u00ab`` spelling are all the same object
    here (rev C judged raw payload fragments and missed those, F06). A sentinel line whose
    exact text and occurrence count already sit on disk stays quiet (files that predate the
    gate must round-trip), but every ADDITIONAL copy this write introduces is refused.
    The refusal stays header-scoped on purpose: a sentinel can legitimately appear in
    prose or a test fixture, so ANY-line refusal would lock ordinary writes; the
    any-line net for this shape is the star notice below (warn, never block). The
    2026-12-09 corruption shape (a KV/test line) is therefore caught as a NOTICE at
    minimum, and refused when the line is an auth header.

    The message must not suggest any channel that bypasses read-view redaction to
    recover the secret (F05) — recovery routes are the file's own history or the
    credential's origin."""
    if not content:
        return None
    hits = _newly_landed_mask_lines(content, previous, _SENTINEL_FORMS_RE)
    if not hits:
        return None
    shown = ", ".join(str(n) for n in hits[:_MAX_ALERT_LINES])
    more = f" (+{len(hits) - _MAX_ALERT_LINES} more)" if len(hits) > _MAX_ALERT_LINES else ""
    return (
        f"{resolved_path}: write refused — line{'' if len(hits) == 1 else 's'} {shown}{more} "
        "would put redaction sentinels (the marker the read view emits in place of a real "
        "credential) into this file. Those markers are display text, not "
        "file content: writing them back replaces real secrets with dead text no read of "
        "this file can recover. The file was NOT modified. To change this file without "
        "destroying its secrets, use a targeted patch (old_string/new_string) that leaves "
        "the auth lines out of the payload; if the true values are genuinely needed, take "
        "them from the file's version history, the credential store, or their owner — "
        "never by trying to route around the read-view redaction."
    )


def star_contamination_warning(resolved_path: str, previous: str | None,
                               current: str | None = None) -> str | None:
    """One-line notice when THIS write introduced literal mask text (three stars or a
    redaction sentinel) on ANY line.

    Detection net for the BARE-STAR shape: sentinel shapes are refused pre-write by
    ``sentinel_writeback_blocker``, but ``***`` also occurs in honest docs and emphasis,
    so it warns instead of blocking — notice only, never a rewrite (R3). Lines that
    already carried the mask before the write stay quiet (deliberate doc fixtures
    round-trip silently). The net used to be header-scoped; the 2026-12-09 shape copied
    a display mask into a KV/test line that never mentioned Authorization, so the scope
    is now every line (gov t_53ef344a) — prose stars trip the notice, which is the price
    of not being blind where the damage lands. Rev C reports up to _MAX_ALERT_LINES
    matching lines in one note (F07: not just the first), covers the continuation shape,
    and (F05) points recovery at version
    control / the credential store / the owner — never at a non-redacting read channel."""
    if current is None:
        # A hosted caller passes current=None to OPT OUT (its ``_ops_text`` backend read
        # found nothing): the host path is not the write target there, so the host
        # fallback below would stat/read this host's tree for a sandbox path — a
        # relative one even anchors on the host process cwd. Never touch the host in
        # a hosted scope; outside one the fallback keeps today's local behavior.
        from terminal_backends.hosted_scope import hosted_scope
        if hosted_scope() is not None:
            return None
        current = _plain_text_or_none(resolved_path)
    if current is None:
        return None
    hits = _newly_landed_mask_lines(current, previous, _STAR_MASK_FORMS_RE, scope="anywhere")
    if not hits:
        return None
    shown = ", ".join(str(n) for n in hits[:_MAX_ALERT_LINES])
    more = f" (+{len(hits) - _MAX_ALERT_LINES} more)" if len(hits) > _MAX_ALERT_LINES else ""
    return (
        f"{resolved_path} line{'' if len(hits) == 1 else 's'} {shown}{more} now contain "
        "literal mask text (three stars or a sentinel) - a "
        "redacted read view was probably written back verbatim. The write succeeded and "
        "was NOT modified; the real values cannot be recovered from this file. If the "
        "mask was unintended, restore them from the file's version history, the "
        "credential store, or its owner - do not try to fetch them through a "
        "non-redacting channel."
    )
