"""Optional remote executor for ``browser_exec``: the TRANSPORT seam only.

``browser_exec`` keeps owning everything except *where the Python runs*: the schema, the guards, the
backend/provider routing, the CDP supervisor, target tracking, redaction, screenshots, limits,
errors and the session lifecycle all stay in the core. A plugin that serves a browser off this host
registers an executor for its provider's NAME here; ``tools/browser_use_cli`` resolves that name
from the session record the session layer published (never from URL text, an env var or an LLM
flag) and, when a remote executor answers, hands it the approved code instead of starting the local
harness subprocess.

The default answer is ``LocalHarnessExecutor``: no remote transport, today's local path. An
``ExecRequest`` deliberately carries no host env, paths or credentials, so the local transport
cannot be expressed through it — the local executor only marks "the core path".
"""

from __future__ import annotations

import hashlib
import threading
from typing import Any, Callable, NamedTuple, Optional, Protocol, runtime_checkable

# The provider name of every session this host runs itself. Never a remote executor's name.
LOCAL_PROVIDER = "local"


def compute_code_sha256(code: str) -> str:
    """The sha256 hex digest of ``code`` EXACTLY as it is sent (any preamble the core prepended is
    part of the string, so it is covered by the digest).

    A transport can assert the code it received against it: same digest, same code, byte for byte.
    """
    return hashlib.sha256((code or "").encode("utf-8")).hexdigest()


class SessionRef(NamedTuple):
    """Identity of the browser session a call runs against, as the session layer recorded it."""

    key: str                  # the session cache key the route resolved (``_backend_cache_key``)
    provider: str             # "local" | "browser-use" | "instabox" | …
    provider_session_id: str  # the provider's own session id ("" when it has none)
    generation: int           # the profile's live CDP-endpoint publish count this call routed under
    features: frozenset[str]  # the record's truthy features: local / real_profile / lightpanda / sandbox / …
    home_key: str             # hermes_home_key() of the profile that resolved the session


class ExecRequest(NamedTuple):
    """One run to transport: the code as approved, the session, and the limits — nothing else.

    No env, no host paths, no credentials: an executor resolves its own host-side environment and
    CDP endpoint from the session identity in ``session_ref``."""

    code: str                 # exactly what the local harness receives on stdin (preamble included)
    session_ref: SessionRef
    timeout_s: int            # already clamped to the tool's bounds
    run_id: str               # uuid4 per call: the executor's dedupe / idempotency key
    workspace_id: str         # logical workspace name, never a host path
    activate: str             # the browser_use_shot.ACTIVATE_* mode the route chose
    prelude_applied: bool     # _OWN_TAB_PREAMBLE was prepended (named session on a shared browser)
    code_sha256: str = ""     # sha256 hex of ``code`` as sent (``compute_code_sha256``); the core fills it


class ExecResult(NamedTuple):
    """What a run produced; the CORE materializes it into the tool result."""

    stdout: str
    stderr: str
    exit_code: int
    created_targets: tuple[str, ...] = ()
    current_target: Optional[str] = None
    workspace: Optional[str] = None        # logical workspace identifier reported to the model
    screenshot_path: Optional[str] = None  # a path already delivered to this host, or None
    outcome_unknown: bool = False          # transport lost after send: NEVER re-run locally
    artifacts: tuple[dict, ...] = ()       # artifact REFS the executor materialized (never their bytes)


class CancelToken:
    """Cancellation flag the core hands an executor for its run.

    ``execute`` polls it (``cancelled`` / ``wait``); the core sets it once it stops waiting for the
    run, so no remote run outlives the ``browser_exec`` call that started it."""

    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def cancelled(self) -> bool:
        """True once the core gave up waiting for this run."""
        return self._event.is_set()

    def cancel(self) -> None:
        """Stop waiting for the run (idempotent)."""
        self._event.set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until cancelled (``timeout`` seconds at most); True when it was cancelled."""
        return self._event.wait(timeout)


@runtime_checkable
class BrowserCodeExecutor(Protocol):
    """Transport for one provider's ``browser_exec`` runs.

    Nothing is asked of ``BrowserProvider``: its own contract stays session create/close, and the
    core keeps the schema, the guards, the materialization and the session lifecycle."""

    def execute(self, request: ExecRequest, *, cancel: CancelToken) -> ExecResult: ...

    def cancel(self, run_id: str) -> Any:
        """Ask the other host to stop ``run_id`` (idempotent); return its status."""

    def release(self, session_ref: SessionRef, generation: int) -> None:
        """The session is over: release whatever the executor holds for it."""


class LocalHarnessExecutor:
    """This host's own harness path — the default answer, i.e. no remote transport.

    It is a MARKER, not a transport: ``tools/browser_use_cli`` checks ``is_local_executor`` and runs
    today's path untouched, because the subprocess, the daemon ownership and the cleanup need the
    host env and paths that ``ExecRequest`` deliberately omits. ``execute`` therefore never runs,
    and ``cancel``/``release`` are no-ops: the local harness daemon belongs to the session
    lifecycle's own teardown."""

    name = LOCAL_PROVIDER

    def execute(self, request: ExecRequest, *, cancel: CancelToken) -> ExecResult:
        raise RuntimeError(
            "browser_exec's local harness path runs in the core, not through the executor seam; "
            "call browser_exec to run code on this host."
        )

    def cancel(self, run_id: str) -> None:
        """No remote run to cancel."""

    def release(self, session_ref: SessionRef, generation: int) -> None:
        """Nothing remote to release: local daemons are stopped by the session lifecycle."""


_LOCAL = LocalHarnessExecutor()

_executors: dict[str, Callable[[SessionRef], Any]] = {}
_executors_lock = threading.Lock()


def is_local_executor(executor: Any) -> bool:
    """True when ``executor`` means the local core path (no remote transport)."""
    return executor is None or isinstance(executor, LocalHarnessExecutor)


def register_browser_executor(provider: str, factory: Callable[[SessionRef], Any]) -> None:
    """Register ``factory`` (``SessionRef -> BrowserCodeExecutor``) for the provider NAME ``provider``.

    A plugin calls this at load time; registering the same provider again replaces its factory
    (reloads re-register). ``LOCAL_PROVIDER`` is refused: that name means this host's own path."""
    name = (provider or "").strip().lower()
    if not name:
        raise ValueError("register_browser_executor needs a provider name")
    if name == LOCAL_PROVIDER:
        raise ValueError(f"{LOCAL_PROVIDER!r} is this host's own harness path; a remote executor "
                         "registers under its provider's name")
    if not callable(factory):
        raise TypeError("register_browser_executor needs a factory callable (SessionRef -> executor)")
    with _executors_lock:
        _executors[name] = factory


def unregister_browser_executor(provider: str) -> None:
    """Drop ``provider``'s registered factory (plugin unload, test isolation)."""
    with _executors_lock:
        _executors.pop((provider or "").strip().lower(), None)


def get_executor(session_ref: SessionRef) -> Any:
    """The executor for ``session_ref``'s provider, else ``LocalHarnessExecutor``.

    Selection is by the provider the session layer recorded — never by a CDP URL, an env var or a
    flag the model passed. The factory is called per lookup and its answer is used as-is."""
    name = str(getattr(session_ref, "provider", "") or "").strip().lower()
    if not name or name == LOCAL_PROVIDER:
        return _LOCAL
    with _executors_lock:
        factory = _executors.get(name)
    return _LOCAL if factory is None else factory(session_ref)
