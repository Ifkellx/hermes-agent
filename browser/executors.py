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

The registry is **scoped by profile** (``hermes_home_key()``): one process may serve several
profiles, and a plugin loading in profile A registers a factory that reads A's settings, tokens and
paths — it must never answer for profile B's session. ``register_browser_executor`` returns an
``ExecutorRegistration`` handle whose ``unregister()`` drops exactly that registration (a reload's
new registration survives an older handle's teardown), and the optional ``closer`` a plugin passes
runs when the registration is removed, so the connections and threads behind it are freed with it.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from typing import Any, Callable, NamedTuple, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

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


def profile_home_key() -> str:
    """This process's profile key (``hermes_home_key()``), or ``""`` when it cannot be resolved.

    The key is what scopes a registration: the same profile string the session layer records on a
    ``SessionRef.home_key``, so registration and lookup agree on which profile they belong to.
    """
    try:
        from hermes_constants import hermes_home_key
        return str(hermes_home_key() or "")
    except Exception as exc:  # health: allow BLE001 -- an unresolvable home must not break a lookup
        logger.debug("browser.executors: profile key unavailable: %s", exc)
        return str(os.environ.get("HERMES_HOME") or "")


def _registration_scope(home_key: Optional[str]) -> str:
    """The scope a ``register_*``/``unregister_*`` call acts on: ``home_key``, else this profile."""
    raw = str(home_key or "").strip()
    return raw or profile_home_key()


def _lookup_scope(session_ref: Any) -> str:
    """The scope a lookup acts on.

    A ``SessionRef`` that names a real profile (a path key, as ``hermes_home_key`` always produces)
    is matched in THAT profile only: a profile never borrows another profile's executor, however the
    registration was left behind (a reload, a plugin disabled in one profile, a stale test). A ref
    that names no profile — or a placeholder that is not a profile key — is answered by this
    process's own profile.
    """
    home = str(getattr(session_ref, "home_key", "") or "").strip()
    if home and ("/" in home or (os.sep in home) or ("\\" in home)):
        return home
    return profile_home_key()


class ExecutorRegistration:
    """One profile's registration of a remote executor for a provider name.

    The handle ``register_browser_executor`` returns: ``unregister()`` removes THAT registration and
    runs the ``closer`` the plugin gave it (the factory's own teardown: leases released, heartbeat
    threads stopped, keep-alive sockets closed). It never removes a newer registration a reload put
    in the same slot, so an unload racing a reload cannot leave the profile with no executor.
    """

    __slots__ = ("closer", "factory", "home_key", "provider")

    def __init__(self, provider: str, home_key: str, factory: Callable[[SessionRef], Any],
                 closer: Optional[Callable[[], Any]] = None):
        self.provider = provider
        self.home_key = home_key
        self.factory = factory
        self.closer = closer

    def unregister(self) -> bool:
        """Drop this registration (idempotent); True when it was still the registered one."""
        return unregister_browser_executor(self.provider, home_key=self.home_key, factory=self.factory)

    def __repr__(self) -> str:  # never the factory's repr: it can hold a token getter
        return (f"<ExecutorRegistration provider={self.provider!r} profile={self.home_key!r} "
                f"closer={'yes' if self.closer is not None else 'no'}>")


_executors: dict[tuple[str, str], ExecutorRegistration] = {}
_executors_lock = threading.Lock()


def is_local_executor(executor: Any) -> bool:
    """True when ``executor`` means the local core path (no remote transport)."""
    return executor is None or isinstance(executor, LocalHarnessExecutor)


def register_browser_executor(provider: str, factory: Callable[[SessionRef], Any], *,
                              home_key: Optional[str] = None,
                              closer: Optional[Callable[[], Any]] = None) -> ExecutorRegistration:
    """Register ``factory`` (``SessionRef -> BrowserCodeExecutor``) for the provider NAME ``provider``.

    A plugin calls this at load time, inside its own profile: ``home_key`` defaults to this process's
    profile (``profile_home_key()``), and only that profile's sessions can resolve the executor.
    Registering the same provider again in the same profile replaces its factory (reloads
    re-register) and returns a handle for the new one; ``closer`` (optional) is what frees the
    resources behind the registration when it is removed. ``LOCAL_PROVIDER`` is refused: that name
    means this host's own path.
    """
    name = (provider or "").strip().lower()
    if not name:
        raise ValueError("register_browser_executor needs a provider name")
    if name == LOCAL_PROVIDER:
        raise ValueError(f"{LOCAL_PROVIDER!r} is this host's own harness path; a remote executor "
                         "registers under its provider's name")
    if not callable(factory):
        raise TypeError("register_browser_executor needs a factory callable (SessionRef -> executor)")
    if closer is not None and not callable(closer):
        raise TypeError("register_browser_executor closer must be callable")
    scope = _registration_scope(home_key)
    registration = ExecutorRegistration(name, scope, factory, closer)
    with _executors_lock:
        _executors[(scope, name)] = registration
    return registration


def unregister_browser_executor(provider: str, *, home_key: Optional[str] = None,
                                factory: Optional[Callable[[SessionRef], Any]] = None) -> bool:
    """Drop ``provider``'s registered factory for this profile (plugin unload, teardown, test isolation).

    ``factory`` narrows it to one registration: a teardown that races a reload removes nothing when
    the slot already holds the reload's factory. Removing a registration runs its ``closer``
    (best effort: teardown must never raise). True when a registration was removed.
    """
    name = (provider or "").strip().lower()
    if not name:
        return False
    scope = _registration_scope(home_key)
    with _executors_lock:
        registration = _executors.get((scope, name))
        if registration is None:
            return False
        if factory is not None and registration.factory is not factory:
            return False
        _executors.pop((scope, name), None)
    if registration.closer is not None:
        try:
            registration.closer()
        except Exception as exc:  # health: allow BLE001 -- teardown boundary: one failure must not stop the rest
            logger.warning("browser.executors: closer for %s (%s) failed: %s", name, scope, exc)
    return True


def get_executor(session_ref: SessionRef) -> Any:
    """The executor for ``session_ref``'s provider IN ITS PROFILE, else ``LocalHarnessExecutor``.

    Selection is by the provider the session layer recorded, in the profile that recorded it —
    never by a CDP URL, an env var or a flag the model passed. A registration left behind by another
    profile/plugin load is invisible: the answer is the local path, the safe way round. The factory
    is called per lookup and its answer is used as-is.
    """
    registration = executor_registration(session_ref)
    return _LOCAL if registration is None else registration.factory(session_ref)


def executor_registration(session_ref: SessionRef) -> Optional[ExecutorRegistration]:
    """The registration that serves ``session_ref``, or ``None`` when it is this host's own path.

    The registration OBJECT is the identity of a registration: a plugin reload installs a new one and
    the old one stops answering, so a caller that captured it can tell an in-flight run's registration
    was replaced (or dropped) while the run was away.
    """
    name = str(getattr(session_ref, "provider", "") or "").strip().lower()
    if not name or name == LOCAL_PROVIDER:
        return None
    with _executors_lock:
        return _executors.get((_lookup_scope(session_ref), name))


def registered_executors(home_key: Optional[str] = None) -> dict[str, Callable[[SessionRef], Any]]:
    """``{provider: factory}`` for one profile (default: this one) — diagnostics and tests only."""
    scope = _registration_scope(home_key)
    with _executors_lock:
        return {name: reg.factory for (key, name), reg in _executors.items() if key == scope}

