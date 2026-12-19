"""``browser_exec``: drive a real browser through the Browser Use CLI engine (browser-harness,
https://browser-use.com), Hermes' only core browser tool.

The harness speaks CDP to whatever ``browser.session`` resolved for the call: an operator
``BU_CDP_*`` endpoint, a ``/browser connect`` override, a cloud provider's session, or a local browser
(real profile, Lightpanda, or the packaged Chromium started by ``browser.launcher``).

The code itself runs on the local harness CLI unless the session's PROVIDER has a remote executor
registered (``browser.executors``): the seam is the transport only, so the schema, the guards, the
routing, the supervisor, the result and the session lifecycle stay here either way.
"""

import contextlib
import contextvars
import functools
import importlib
import importlib.util
import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional

from agent.redact import redact_sensitive_text
from agent.periodic_scheduler import schedule
from hermes_cli.process_identity import (
    own_process_groups, register_child, release_process_group_once_empty, spawn_env, spawned_by_this_process)
from hermes_constants import get_hermes_home, hermes_home_key
from pm.environments import site_import_paths
from tools.browser_harness_dirs import (
    daemon_env, daemon_identity, harness_current_target, harness_pid_file, namespace_harness_dirs)
from browser.lightpanda import merge_sane_path
from browser import session_lifecycle
from browser.executors import (
    CancelToken, ExecRequest, ExecResult, SessionRef, compute_code_sha256, executor_registration,
    get_executor, is_local_executor)
from browser.session import REAL_PROFILE_SUFFIX, register_real_profile_session, session_ref
from browser.session_lifecycle import record_session_created_targets
from tools.browser_use_shot import ACTIVATE_NEVER, CREATED_TARGETS_ENV, harness_command
from utils import is_truthy_value

logger = logging.getLogger(__name__)

_BROWSER_USE_PROVIDER = "browser-use"
# The one credential the harness itself reads (BU_AUTOSPAWN of a Browser Use cloud browser).
_HARNESS_PASSTHROUGH_KEYS: tuple[str, ...] = ("BROWSER_USE_API_KEY",)

# Cloud daemon names become the BU_NAME env var
_SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

# Set on the env dict by the CDP resolvers when the resolved browser is EXCLUSIVE to this named session
# (per-name provider / named BU cloud / Lightpanda). Popped before the subprocess launches — never exported.
_PRIVATE_BROWSER_SENTINEL = "_HERMES_BU_PRIVATE_BROWSER"
# Internal route provenance: this exec resolved to a browser on the Bot Desktop display and must use
# the same human-control lease fence as the built-in browser tools. Popped before launching the CLI.
_BOT_DESKTOP_BROWSER_SENTINEL = "_HERMES_BU_BOT_DESKTOP_BROWSER"
# The note when the consented real profile could not load (the route fell back). Popped before launch.
_REAL_PROFILE_FALLBACK_SENTINEL = "_HERMES_BU_REAL_PROFILE_FALLBACK"
# local=True whose real profile could not load: run on the local sidecar browser. Popped before launch.
_LOCAL_FALLBACK_SENTINEL = "_HERMES_BU_LOCAL_FALLBACK"
# The session key the real-profile route registered its browser under. Popped before launch.
_REAL_PROFILE_KEY_SENTINEL = "_HERMES_BU_REAL_PROFILE_KEY"
# Where new/hidden tabs may be brought to the front: a browser_use_shot.ACTIVATE_* mode. Popped before launch.
_CLOUD_BROWSER_SENTINEL = "_HERMES_BU_CLOUD_BROWSER"

# Prepended to the model's code for named sessions on SHARED browsers (a /browser connect CDP override): the
# harness daemon attaches to the first existing page at startup, so two fresh named daemons can land on the
# SAME tab. Steering each onto a tab it created prevents clobbering. Runs once per daemon (marker keyed by
# BU_NAME + daemon pid).
_OWN_TAB_PREAMBLE = """\
# hermes: pin this named session to its own tab (once per daemon process)
def _hermes_ensure_own_tab():
    import os as _os, tempfile as _tf
    _name = _os.environ.get("BU_NAME", "default")
    try:
        # Key the marker by the daemon's pid so a daemon restart (which
        # re-attaches to the first shared page) re-pins automatically,
        # while agent-driven tab switches mid-session are left alone.
        from browser_harness import _ipc as _bipc
        _dpid = _bipc.pid_path(_name).read_text().strip() or "0"
    except Exception:
        _dpid = "0"
    _uid = _os.getuid() if hasattr(_os, "getuid") else 0
    _marker = _os.path.join(
        _tf.gettempdir(), "hermes-bu-owntab-%s-%s-%s" % (_uid, _name, _dpid)
    )
    if _os.path.exists(_marker):
        return
    try:
        # Force a fresh target: new_tab() would REUSE a blank current tab,
        # which is exactly the tab a sibling daemon may also hold.
        _tid = cdp("Target.createTarget", url="about:blank").get("targetId")
        if _tid:
            switch_tab(_tid)
    except Exception:
        pass  # best-effort: worst case is pre-fix behavior
    try:
        # Shared temp root + predictable name: never truncate through a planted symlink.
        _os.close(_os.open(_marker, _os.O_WRONLY | _os.O_CREAT | getattr(_os, "O_NOFOLLOW", 0), 0o600))
    except OSError:
        pass
_hermes_ensure_own_tab()
del _hermes_ensure_own_tab
"""

_DEFAULT_TIMEOUT_S = 300
_MIN_TIMEOUT_S = 5
_MAX_TIMEOUT_S = 1800
_STDERR_CAP_CHARS = 4000

_TASK_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")  # filesystem-safe task ids
# Screenshot paths printed by capture_screenshot(): POSIX or Windows drive-letter absolute.
_IMAGE_PATH_RE = re.compile(r"((?:[A-Za-z]:[\\/]|/)[^\s\"']+?\.(?:png|jpe?g|webp))", re.IGNORECASE)
# http(s) URL literals in exec code, checked against the browser URL policy
_URL_RE = re.compile(r"https?://[^\s'\"\\)]+", re.IGNORECASE)


def _quiet(fn: Callable[[], Any], default: Any, log_prefix: str = "") -> Any:
    """``fn()``, or ``default`` on any exception (debug-logged when ``log_prefix`` is set)."""
    try:
        return fn()
    except Exception as e:
        if log_prefix:
            logger.debug("%s: %s", log_prefix, e)
    return default


def _lazy_call(module: str, name: str, default: Any, log_prefix: str) -> Any:
    """Call ``module.name()`` resolved at call time (tests stub the module / patch the
    attribute); on any failure log ``log_prefix`` and return ``default``."""
    return _quiet(lambda: getattr(importlib.import_module(module), name)(), default, log_prefix)


def _real_profile_consented() -> bool:
    return _lazy_call("browser.session_cloud", "use_real_profile", False, "real-profile consent lookup failed")


def _set_cdp_env(env: dict, cdp: str) -> None:
    """Export a CDP endpoint under the BU_CDP_* contract (http(s) → URL, else WS)."""
    env["BU_CDP_URL" if cdp.startswith(("http://", "https://")) else "BU_CDP_WS"] = cdp


def _has_cdp_env(env: dict) -> bool:
    return bool(env.get("BU_CDP_WS") or env.get("BU_CDP_URL"))


def _export_session_cdp(env: dict, get_session_info: Callable[[str], Any], cache_key: str,
                        fail_msg: Callable[[Exception], str], no_cdp_msg: str) -> Optional[str]:
    """Export the CDP endpoint from ``get_session_info(cache_key)``; error string on failure / no CDP."""
    try:
        cdp = str((get_session_info(cache_key) or {}).get("cdp_url") or "")
    except Exception as e:
        return fail_msg(e)
    if not cdp:
        return no_cdp_msg
    _set_cdp_env(env, cdp)
    return None


class _CodeUrlVerdict(NamedTuple):
    """What one pass over a code blob's URL literals decided (see ``_code_url_verdict``)."""

    blocked: Optional[str]
    local_sidecar: bool


def _code_url_verdict(code: str) -> _CodeUrlVerdict:
    """One pass over the code's URL literals: the blocking error, if any, and whether the call must run on
    the hybrid LOCAL sidecar. Each URL's routing predicate is evaluated ONCE and feeds both answers: it
    resolves DNS unmemoised, so a rebinding host evaluated twice could relax the private-address floor and
    still route to the cloud provider."""
    from tools.browser_url_policy import evaluate_url_safety, hybrid_routes_locally
    local_sidecar = False
    for url in _URL_RE.findall(code or ""):
        routes_local = hybrid_routes_locally(url)
        local_sidecar = local_sidecar or routes_local
        err = evaluate_url_safety(url, auto_local=routes_local)
        if err:
            return _CodeUrlVerdict(err.get("error", "Blocked: unsafe URL"), local_sidecar)
    return _CodeUrlVerdict(None, local_sidecar)


def _harness_credentials() -> dict:
    """The harness's own credential from the active profile's secret scope, never ``os.environ``: under
    multiplex that holds the LAUNCH profile's key, and a served profile's browser runs on its own (or none)."""
    from agent.secret_scope import current_secret_scope, get_secret, serves_routed_profile
    routed = serves_routed_profile()
    scope = (current_secret_scope() or {}) if routed else {}
    values = {key: (scope.get(key) if routed else get_secret(key)) for key in _HARNESS_PASSTHROUGH_KEYS}
    return {key: value for key, value in values.items() if value is not None}


def _base_subprocess_env() -> dict:
    from browser.session import build_browser_env
    env = build_browser_env()
    env.update(_harness_credentials())
    # The harness runs on Hermes's own interpreter, but a bundled Desktop install boots that
    # interpreter with no venv to activate, and the harness's daemon re-runs sys.executable.
    # Point PYTHONPATH at the harness's site dir plus its .pth entries (e.g. _hermes_hpkg.pth
    # for cdp_use.hpkg), replacing whatever the agent process inherited, so both the CLI and
    # its daemon import the same packages.
    env.pop("PYTHONHOME", None)
    site_dir = _harness_site_dir()
    if site_dir:
        env["PYTHONPATH"] = _harness_pythonpath(site_dir)
    else:
        env.pop("PYTHONPATH", None)
    # Profile workers can inherit a version-manager-only PATH; the CLI's shell helpers need /usr/bin.
    env["PATH"] = merge_sane_path(env.get("PATH", ""))
    env.setdefault("ANONYMIZED_TELEMETRY", "false")
    # The harness reuses any live daemon of a BU_NAME in its runtime dir, and that dir is per OS user:
    # every profile (served, CLI, cron) gets its own, or one drives another's attached browser (#149829).
    namespace_harness_dirs(env, hermes_home_key())
    # A daemon the CLI starts inherits this tag; _own_harness_daemon owns only one that names us.
    env.update(spawn_env("browser-harness-daemon"))
    return env


def _read_browser_cfg() -> dict:
    """Return the ``browser:`` config section, or {} on any failure."""
    try:
        from browser.session_cloud import browser_section
        return browser_section()
    except Exception as e:
        logger.debug("Could not read browser config section: %s", e)
        return {}


def _use_gateway(browser_cfg: dict) -> bool:
    """True when the browser section selects the Nous Tool Gateway — by the current ``hermes tools``
    picker row (``cloud_provider: nous``) or the pre-picker ``use_gateway: true`` flag. Reading only
    the legacy flag missed every picker-configured gateway, and the direct-API branch it fell into
    holds no credentials in managed mode (#108310)."""
    if is_truthy_value(browser_cfg.get("use_gateway"), default=False):
        return True
    try:
        from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER
    except Exception:  # pragma: no cover — helper ships with the package
        return False
    return str(browser_cfg.get("cloud_provider") or "").strip().lower() == NOUS_MANAGED_PROVIDER


def is_legacy_browser_use_cloud_config(browser_cfg: dict) -> bool:
    """True for pre-CLI direct-API Browser Use cloud configs: no cloud_provider (or ``browser-use``), not the
    Nous gateway, and BROWSER_USE_API_KEY set; the CLI then reaches Browser Use cloud natively."""
    if not isinstance(browser_cfg, dict):
        return False
    provider = str(browser_cfg.get("cloud_provider") or "").strip().lower()
    if provider not in {"browser-use", ""} or _use_gateway(browser_cfg):
        return False
    return _browser_use_api_key_set()


def _browser_use_api_key_set() -> bool:
    """BROWSER_USE_API_KEY for the served profile: the only credential Hermes autospawns BU cloud with.
    Profile-scoped so a multiplexed secondary never inherits the default's cloud mode."""
    from agent.secret_scope import get_secret
    return bool(get_secret("BROWSER_USE_API_KEY", ""))


def _harness_site_dir() -> Optional[str]:
    """The site dir Hermes's interpreter imports ``browser_harness`` from, or None."""
    spec = importlib.util.find_spec("browser_harness")
    if spec is None or not spec.origin:
        return None
    return str(Path(spec.origin).resolve().parent.parent)


def _harness_pythonpath(site_dir: str) -> str:
    """``site_dir`` plus plain-path entries from its ``.pth`` files (e.g. ``_hermes_hpkg.pth``
    for bundled ``cdp_use.hpkg``), since Python does not process ``.pth`` files on ``PYTHONPATH``."""
    paths: list[str] = []
    for entry in (part for part in site_dir.split(os.pathsep) if part):
        paths.append(entry)
        site_path = Path(entry)
        if site_path.is_dir():
            with contextlib.suppress(OSError, ValueError):
                paths.extend(site_import_paths(site_path)[1:])
    return os.pathsep.join(dict.fromkeys(paths))


def _find_cli() -> Optional[list[str]]:
    """The Browser Use CLI's engine (browser-harness) is a core dependency of Hermes's own venv,
    so every install, the Desktop bundle included, runs it on the current interpreter."""
    if _harness_site_dir() is None:
        return None
    return [sys.executable, "-m", "browser_harness.run"]


def browser_exec_available() -> bool:
    """check_fn: browser-harness is importable (a core dependency). Never launches or opens sockets."""
    return _find_cli() is not None


def _workspace_id(task_id: Optional[str]) -> str:
    """Logical workspace name (the same sanitized task id ``_workspace_dir`` keys the local dir by):
    what a remote executor receives, since host paths never leave this machine."""
    return _TASK_ID_SAFE_RE.sub("_", str(task_id or "default"))[:80] or "default"


def _workspace_dir(task_id: Optional[str], *, create: bool = True) -> Optional[str]:
    """Stable per-task scratch dir that persists across browser_exec calls.

    ``create=False`` names it without making it: a remote run keeps its workspace on the OTHER host
    (the executor snapshots its own copy), so a remote call must not leave a local scratch dir
    behind — the name is only what the tool result reports as ``workspace``.
    """
    if os.environ.get("BH_AGENT_WORKSPACE"):
        return os.environ["BH_AGENT_WORKSPACE"]
    try:
        path = Path(get_hermes_home()) / "cache" / "browser-use" / "workspace" / _workspace_id(task_id)
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return str(path)
    except Exception as e:
        logger.debug("browser_exec workspace unavailable: %s", e)
        return None


def _find_screenshot(stdout: str, since: float) -> Optional[str]:
    """Last screenshot path printed during this exec that exists and was written after
    the exec started, or None."""
    for path in reversed(_IMAGE_PATH_RE.findall(stdout or "")):
        try:
            if os.path.isfile(path) and os.path.getmtime(path) >= since - 1:
                return path
        except OSError:
            continue
    return None


def _delivered_screenshot(path: Optional[str]) -> Optional[str]:
    """``path`` when THIS host really has the file a remote executor reported, else None.

    ``ExecResult.screenshot_path`` is a path the executor already delivered here; a path with no file
    behind it is not a screenshot. Reporting one would hand the model, and the transcript's image
    attachment (``agent.terminal_image.tool_image_path``), a file that does not exist — the local
    path never does that, because ``_find_screenshot`` only answers for a file this host can open.
    """
    try:
        return str(path) if path and os.path.isfile(str(path)) else None
    except (OSError, TypeError, ValueError):
        return None


def _native_screenshot_result(result: dict[str, Any], path: str) -> Optional[dict[str, Any]]:
    """Build a multimodal tool result attaching path for vision models"""
    try:
        from tools.vision_tools import (_EMBED_MAX_DIMENSION,
                                        _resize_image_for_vision, _should_use_native_vision_fast_path)
        from tools.vision_tools_history_budget import resolve_embed_target_bytes
        if not _should_use_native_vision_fast_path():
            return None
        # History-reuse cap: this data URL bakes into the tool result and is re-sent every later turn —
        # same policy as the vision_analyze native embed.
        data_url = _resize_image_for_vision(Path(path), mime_type="image/png",
                                            max_base64_bytes=resolve_embed_target_bytes(),
                                            max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True)
        text = json.dumps(result, ensure_ascii=False)
        attached = text + "\n\nThe screenshot from this call is attached — inspect it with your native vision."
        return {"_multimodal": True, "text_summary": text, "meta": {"screenshot_path": path, "native_vision": True},
                "content": [{"type": "text", "text": attached}, {"type": "image_url", "image_url": {"url": data_url}}]}
    except Exception as e:
        logger.debug("Native screenshot attach failed (falling back to text): %s", e)
        return None


def _served_profile_tag() -> str:
    """``""`` outside a served-profile scope (every legacy key stays byte-identical); under a
    multiplexed turn, the routed profile's home key — one profile's browser must never be handed
    to another that happens to use the same session name or task id (#110032)."""
    from hermes_constants import get_hermes_home_override, hermes_home_key
    return "" if get_hermes_home_override() is None else hermes_home_key()


def _backend_cache_key(task_id: Optional[str], session_name: str = "", sidecar: bool = False) -> str:
    """Session-cache key for a backend browser: named sessions get their own; served profiles get their own.
    ``sidecar`` appends the hybrid ``::local`` suffix, which makes ``_get_session_info`` build local Chromium
    even when a cloud provider is configured."""
    key = f"bu-named-{session_name}" if session_name else (task_id or "browser-exec-default")
    tag = _served_profile_tag()
    key = f"{key}@{tag}" if tag else key
    return f"{key}::local" if sidecar else key


def _sidecar_daemon_name(name: str) -> str:
    """BU_NAME of the harness daemon serving the hybrid local sidecar. The daemon reads BU_CDP_* once at
    spawn and outlives the call, so sharing the cloud route's daemon would relay a private URL to the
    cloud browser it is already attached to. User session names cannot start with ``_``."""
    return f"_local_{name or 'default'}"[:64]


def _export_real_profile_note(env: dict, key: str) -> None:
    """The session layer decides real profile vs fresh browser once per key; carry its note (if it fell
    back) so the result reports the browser this call actually drives."""
    from browser.session import real_profile_note
    note = real_profile_note(key)
    if note:
        env.setdefault(_REAL_PROFILE_FALLBACK_SENTINEL, note)


def _mark_local_browser(env: dict, session: dict, key: str) -> None:
    """Flags for a LOCAL session browser: it runs on the Bot Desktop display (lease fence), and unless a
    persistent profile / the real-profile browser is shared by every key, it is exclusive to this key (no
    own-tab preamble: nothing to share a tab with)."""
    features = session.get("features") or {}
    env[_BOT_DESKTOP_BROWSER_SENTINEL] = "lightpanda" if features.get("lightpanda") else "local"
    if not session.get("shared_profile") and not features.get("real_profile"):
        env[_PRIVATE_BROWSER_SENTINEL] = "1"
    _export_real_profile_note(env, key)


def _resolve_local_cdp(env: dict, task_id: Optional[str], session_name: str = "",
                       sidecar: bool = False) -> Optional[str]:
    """Local browser for this cache key through the session layer: the consented real profile, Lightpanda
    (``browser.engine: lightpanda``), or the packaged Chromium. Never the harness's own discovery of the
    user's installed Chrome (chrome://inspect toggle + Allow popup per run, blocked on Chrome >=136)."""
    from browser.lightpanda import using_lightpanda_engine
    from browser.session import get_session_info
    key = _backend_cache_key(task_id, session_name, sidecar)
    session: dict = {}

    def _session_info(cache_key: str) -> dict:
        session.update(get_session_info(cache_key) or {})
        return session

    if _quiet(using_lightpanda_engine, False):
        fail = lambda e: (f"Lightpanda could not be started: {e} Set browser.engine to auto "
                          "to use local Chrome, or switch backends via `hermes tools` → Browser Automation.")
    else:
        fail = lambda e: (f"The local browser could not be started: {e} "
                          "Run `hermes tools` → Browser Automation to (re)install Chromium, or switch backends.")
    err = _export_session_cdp(env, _session_info, key, fail, "The local browser session returned no CDP endpoint.")
    if err is None:
        _mark_local_browser(env, session, key)
    return err


def _resolve_backend_cdp(env: dict, task_id: Optional[str], session_name: str = "",
                         force_local_sidecar: bool = False) -> Optional[str]:
    """Point the harness at the configured backend's CDP endpoint; error string on failure.

    Precedence: (1) ``BU_CDP_WS``/``BU_CDP_URL`` already in env (operator override); (2) ``BROWSER_CDP_URL``
    env / ``browser.cdp_url`` (``/browser connect``); (3) a cloud provider via ``browser_session.get_session_info``
    (per-key cache, expiry, reaper, atexit; a provider failure falls back to a local browser);
    (4) the local engine — ``browser.engine: lightpanda`` or Hermes' packaged Chromium via the launcher
    (never the harness's own discovery of the user's installed Chrome); (5) BU direct-API configs WITH
    ``BROWSER_USE_API_KEY`` → None (checked before (3)): the CLI reaches BU cloud natively (BU_AUTOSPAWN); a
    keyless ``browser-use`` provider (managed-gateway autodetect, or a selection missing its key) takes (3).
    ``session_name`` (BU_NAME) keys the session cache so each name gets its OWN browser — what makes named
    sessions concurrent-safe.

    ``force_local_sidecar`` skips step (3): the call runs on the local engine under the ``::local`` cache
    key (hybrid routing; see ``browser_url_policy.hybrid_routes_locally``). It sits BELOW the two operator overrides, and the
    sidecar verdict never fires while a CDP override is set."""
    if _has_cdp_env(env):
        return None
    from browser.session import get_session_info
    from browser.session_cdp import get_cdp_override
    from browser.session_cloud import get_cloud_provider
    override = _quiet(get_cdp_override, "")
    if override:
        _set_cdp_env(env, override)
        return None
    if force_local_sidecar:
        return _resolve_local_cdp(env, task_id, session_name, sidecar=True)
    provider = _quiet(get_cloud_provider, None, "Cloud provider lookup failed")
    if provider is None:
        return _resolve_local_cdp(env, task_id, session_name)

    # Browser Use direct-API configs: the CLI talks to BU cloud natively (BU_AUTOSPAWN) — the
    # legacy provider would create a second, redundant session. Nous-gateway configs (cloud_provider: nous
    # from the picker, or the pre-picker use_gateway: true) DO resolve through the provider: the gateway
    # provisions the browser server-side and returns its CDP URL. Without BROWSER_USE_API_KEY the CLI cannot
    # autospawn, and the provider is either the managed gateway (autodetect on a never-configured install) or
    # a selection missing its key; both go through the session path (gateway CDP, or the session layer's
    # local-Chromium fallback) instead of leaving the harness to hunt for an installed Chrome.
    provider_key = str(getattr(provider, "name", "") or "").strip().lower()
    if provider_key == _BROWSER_USE_PROVIDER and not _use_gateway(_read_browser_cfg()) and _browser_use_api_key_set():
        env[_PRIVATE_BROWSER_SENTINEL] = "1"  # named BU cloud browsers are exclusive to their daemon
        # Only intent: the harness attaches to a local Chrome already listening instead of autospawning, so
        # the live daemon's own report decides.
        from tools.browser_use_shot import ACTIVATE_IF_CLOUD
        env[_CLOUD_BROWSER_SENTINEL] = ACTIVATE_IF_CLOUD
        return None

    provider_name = type(provider).__name__
    session: dict = {}

    def _session_info(key: str) -> dict:
        session.update(get_session_info(key) or {})
        return session

    key = _backend_cache_key(task_id, session_name)
    err = _export_session_cdp(
        env, _session_info, key,
        lambda e: (f"Cloud browser provider {provider_name} failed to provide a session: {e}. "
                   "Fix the provider configuration or switch backends via `hermes tools` → Browser Automation."),
        f"Cloud browser provider {provider_name} returned no CDP endpoint, so browser_exec "
        "cannot drive it. Pick a CDP-capable provider via `hermes tools` → Browser Automation.",
    )
    if session.get("fallback_from_cloud"):
        # The provider failed (rate limit, quota, outage) and the session layer fell back to a LOCAL
        # browser for this key; it already carries its CDP URL.
        logger.warning("browser_exec: %s failed (%s); using local Chromium for this session",
                       provider_name, session.get("fallback_reason"))
        if err is None:
            _mark_local_browser(env, session, key)
        return err
    if err is None:
        from tools.browser_use_shot import ACTIVATE_ALWAYS
        env[_CLOUD_BROWSER_SENTINEL] = ACTIVATE_ALWAYS  # the provider's own session: the harness connects only there
    # A provider browser keyed bu-named-<name> is exclusive to this session — the
    # own-tab preamble would just leak a blank tab into it.
    if err is None and session_name:
        env[_PRIVATE_BROWSER_SENTINEL] = "1"
    return err


def _resolve_real_profile_cdp(env: dict, force_local: bool, cache_key: str = "") -> Optional[str]:
    """Point the harness at the user's real-profile copy-browser (a SNAPSHOT of their default Chromium
    profile, hermes_cli.browser_connect) when consented. Two ways in: the effective backend is already local
    (no provider, CDP override, or legacy BU cloud config) → silent upgrade; or ``force_local`` (consent-gated
    ``local`` arg) → the user's browser even under a cloud backend. Operator overrides (BU_CDP_* env,
    /browser connect, ``browser.cdp_url``) own the session either way. A launch error is returned;
    ``_route_backend`` then falls back to the normal backend and reports it, never silently."""
    if not _real_profile_consented() or _has_cdp_env(env):
        return None
    from browser.session_cdp import get_cdp_override_raw
    from browser.session_cloud import get_cloud_provider
    from browser.session_real_profile import real_profile_cdp
    if _quiet(get_cdp_override_raw, ""):
        return None
    # Only auto-upgrade genuinely-local attaches; any cloud path (provider, provider lookup failure, or
    # legacy BU cloud config) stays on its backend unless the model passes local=true.
    cloud = (_quiet(get_cloud_provider, object()) is not None
             or is_legacy_browser_use_cloud_config(_read_browser_cfg()))
    if not force_local and cloud:
        return None
    cdp, err = real_profile_cdp()
    if cdp and not err:
        _set_cdp_env(env, cdp)
        env[_BOT_DESKTOP_BROWSER_SENTINEL] = "local"  # the user's real Chromium, whatever browser.engine says
        if cache_key:  # a session record, so teardown and the janitor close this route's tabs
            rp_key = f"{cache_key}{REAL_PROFILE_SUFFIX}" if cloud else cache_key
            session_lifecycle.start_cleanup_thread()
            session_lifecycle.update_session_activity(rp_key)
            register_real_profile_session(rp_key, cdp)
            env[_REAL_PROFILE_KEY_SENTINEL] = rp_key
    return err or None


def _attach_vault_supervisor(env: dict, task_id: Optional[str]) -> None:
    """Attach the per-task CDP supervisor to the browser this exec drives so ``browser_vault`` fill has
    a secret-capable WebSocket (never argv) into the SAME browser. Only CDP-routed backends expose an
    endpoint; BU direct-cloud (BU_AUTOSPAWN) does not, and the vault tools report ``supervisor_required``.
    A provider whose browser runs on another host publishes a REAL CDP endpoint too (the router URL
    under the session prefix), so its remote runs get the same supervisor — vault fill, dialogs and
    ``browser_cdp`` work there; only a provider's own non-CDP scheme is skipped (``is_cdp_endpoint``)."""
    cdp = env.get("BU_CDP_WS") or env.get("BU_CDP_URL")
    if not cdp:
        return
    try:
        from browser.session_cdp import get_dialog_policy_config, is_cdp_endpoint, resolve_cdp_override
        if not is_cdp_endpoint(cdp):
            logger.debug("browser_exec: endpoint scheme %r is not CDP; no supervisor attached",
                         str(cdp).split("://", 1)[0])
            return
        from browser.supervisor import SUPERVISOR_REGISTRY
        policy, timeout_s = get_dialog_policy_config()
        SUPERVISOR_REGISTRY.get_or_start(task_id=task_id or "default", cdp_url=resolve_cdp_override(cdp),
                                         dialog_policy=policy, dialog_timeout_s=timeout_s)
    except Exception as exc:
        logger.debug("browser_exec: CDP supervisor attach failed (non-fatal): %s", exc)


def _record_driven_tab(env: dict, task_id: Optional[str], target: Optional[str] = None) -> None:
    """Tell the task's vault supervisor which tab this exec's daemon drives, so a later
    ``browser_vault`` fill lands in that tab rather than the first one on the origin. The local
    harness reports that tab over its IPC socket; a remote executor reports it in its ``ExecResult``."""
    if not (env.get("BU_CDP_WS") or env.get("BU_CDP_URL")):
        return
    from browser.supervisor import SUPERVISOR_REGISTRY
    supervisor = SUPERVISOR_REGISTRY.get(task_id or "default")
    if supervisor is not None:
        supervisor.set_driven_target(target or harness_current_target(env))


def _record_call_targets(session_cache_key: str, targets, env: dict) -> None:
    """Attribute the page targets this call created to its session: the local harness writes them to
    ``targets_log``, a remote executor returns them in its ``ExecResult``."""
    if targets:
        record_session_created_targets(
            session_cache_key, targets, cdp_url=env.get("BU_CDP_WS") or env.get("BU_CDP_URL") or "",
        )


def _create_targets_log() -> Optional[str]:
    try:
        with tempfile.NamedTemporaryFile(prefix="hermes-bu-tabs-", suffix=".log", delete=False) as fh:
            return fh.name
    except OSError:
        return None


def _consume_created_targets(log_path: Optional[str]) -> list[str]:
    if not log_path:
        return []
    try:
        raw = Path(log_path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        raw = ""
    finally:
        with contextlib.suppress(OSError):
            os.unlink(log_path)
    return list(dict.fromkeys(line.strip() for line in raw.splitlines() if line.strip()))


def _route_backend(env: dict, session: str, task_id: Optional[str], local: bool,
                   force_local_sidecar: bool = False, real_profile: bool = True) -> Optional[str]:
    """Resolve where the harness connects; returns an error string or None. Real-profile consent runs
    BEFORE provider resolution so a hit short-circuits the cloud path via the BU_CDP_* env contract. Named
    sessions compose with the backend: BU_NAME namespaces the harness daemon (IPC socket, log, pid) and on
    provider backends additionally keys its own cloud browser.

    ``force_local_sidecar`` (a call carrying a private URL) declines the cloud provider for the hybrid local
    sidecar; unlike ``local`` (the consent-gated real-profile browser) it never touches the user's profile."""
    # ``real_profile=False``: this route already fell back, so it stays on its fresh browser instead
    # of swapping browsers mid-task once the profile frees up.
    rp_err = (_resolve_real_profile_cdp(env, force_local=local, cache_key=_backend_cache_key(task_id, session))
              if real_profile else None)
    # local=True is only served by the real-profile route; consent off must not pretend.
    if local and not _has_cdp_env(env) and not _real_profile_consented():
        return ("local=true was requested but browser.use_real_profile is off. Enable it in config.yaml "
                "(browser.use_real_profile: true) or the desktop Settings → Browser section, then retry.")
    # local=True promised the user's own machine: a profile that can't load runs on a fresh LOCAL browser
    # (the sidecar, which never loads the profile), never the cloud one. Without ``local`` the session
    # layer makes the one real-profile-or-fresh decision and reports it (_resolve_local_cdp).
    if local and not _has_cdp_env(env) and (rp_err or not real_profile):
        if rp_err:
            from browser.session_real_profile import real_profile_fallback_note
            env[_REAL_PROFILE_FALLBACK_SENTINEL] = real_profile_fallback_note(rp_err)
        env[_LOCAL_FALLBACK_SENTINEL] = "1"
        force_local_sidecar = True
    return _resolve_backend_cdp(env, task_id, session_name=session,
                                force_local_sidecar=force_local_sidecar)


def _group_popen_kwargs() -> dict:
    """Popen kwargs starting the CLI in its own process group (a new session on POSIX) so a
    timeout can take down every process that inherited the capture pipes, not just the CLI
    child. Windows also hides the console window."""
    def _flags() -> dict:
        if sys.platform != "win32":
            return {}
        from hermes_cli._subprocess_compat import windows_hide_flags
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        return {"creationflags": windows_hide_flags() | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                "startupinfo": si}
    # detached-spawn: ok — awaited CLI; a timeout kills its whole group (_run_cli_killing_process_group)
    return _quiet(_flags, {}, "Windows hide-flags unavailable") if os.name == "nt" else {"start_new_session": True}


def _clamp_timeout(timeout_s: Any) -> int:
    try:
        return max(_MIN_TIMEOUT_S, min(int(timeout_s), _MAX_TIMEOUT_S))
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT_S


# After a whole-group SIGKILL, every pipe holder is dead, so the drain below is normally
# instant; the deadline only guards against a process outside the group still holding a pipe.
_POST_KILL_DRAIN_S = 10.0


def _kill_cli_process_group(proc) -> None:
    """SIGKILL the CLI's whole process group (POSIX; ``start_new_session`` made pgid == pid) or,
    on Windows, its process tree via ``taskkill /T /F`` — the only group-wide kill it offers."""
    if os.name == "nt":
        from hermes_cli._subprocess_compat import windows_hide_flags
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
                           check=False, creationflags=windows_hide_flags())
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)  # windows-footgun: ok — POSIX only, the nt branch returned above


def _run_cli_killing_process_group(cmd, code, env, timeout):
    """Run the CLI in its own process group and kill the whole group on timeout.

    ``subprocess.run`` only kills the direct child on ``TimeoutExpired``; a grandchild that
    inherited the stdout/stderr pipes (browser_harness daemon / Chrome helper) is orphaned
    still holding them, and on Windows ``run()``'s unbounded post-kill ``communicate()`` then
    blocks on pipe EOF forever — so the tool call, plus its activity heartbeat, wedges (#106244).
    """
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", env=env, **_group_popen_kwargs(),
    )
    try:
        stdout, stderr = proc.communicate(input=code, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_cli_process_group(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=_POST_KILL_DRAIN_S)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


# How often a running browser_exec re-checks for the daemon its first call starts.
_OWN_DURING_CALL_S = 0.5
# Harness daemons this process drove: each latches BU_CDP_* at start and outlives every call, so a backend
# swap (/browser connect|disconnect) leaves later calls in the old browser until these are stopped.
_driven_daemons: dict[tuple[str, ...], str] = {}  # daemon identity -> home
_driven_daemons_lock = threading.Lock()
_live_generation = functools.partial(_lazy_call, "browser.session_cdp", "live_cdp_generation", 0,
                                     "live CDP generation lookup failed")  # this profile's publish count
# Route cache key -> whether its last browser_exec ran on the hybrid local sidecar.
_exec_route_is_sidecar: dict[str, bool] = {}
# Route cache key -> the note from its real-profile fallback; that route stays on the fallback browser.
_real_profile_fallback: dict[str, str] = {}
_real_profile_note_delivered: set = set()


def stop_harness_daemons(home_key: Optional[str] = None) -> None:
    """Stop every harness daemon this process drove (only ``home_key``'s when given), through the
    harness's own identity-checked ``--reload``; the next browser_exec respawns one on the endpoint
    it resolves then."""
    with _driven_daemons_lock:
        daemons = sorted(key for key, home in _driven_daemons.items() if home_key in (None, home))
        for key in daemons:
            _driven_daemons.pop(key, None)
    _reload_daemons(daemons)


def named_harness_daemons(name: str, home_key: Optional[str] = None) -> list[tuple[str, ...]]:
    """Driven harness daemons whose BU_NAME is ``name`` (only ``home_key``'s when given)."""
    with _driven_daemons_lock:
        return [d for d, home in _driven_daemons.items() if d and d[-1] == name and home_key in (None, "", home)]


def forget_driven_daemons(daemons) -> list[tuple[str, ...]]:
    """Untrack these driven harness daemons; returns the ones that were still tracked."""
    with _driven_daemons_lock:
        return [d for d in daemons if _driven_daemons.pop(d, None) is not None]


def stop_driven_daemons(daemons) -> None:
    """Forget and ``--reload``-stop these driven harness daemons."""
    forget_driven_daemons(daemons)
    _reload_daemons(daemons)


def _published_daemon_pid(env: dict) -> Optional[int]:
    """The pid the harness published for the daemon ``env`` drives (``harness_pid_file``: JSON
    ``{"pid", "started"}`` or a bare pid), or None when there is none."""
    try:
        raw = harness_pid_file(env).read_text(encoding="utf-8-sig").strip()
        return int(json.loads(raw)["pid"]) if raw.startswith("{") else int(raw.split()[0])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return None


def _own_harness_daemon_until_owned(env: dict) -> Optional[bool]:
    """Periodic check while browser_exec runs: own the daemon as soon as it publishes its pid, then
    stop (False). It also stops once the daemon can never be ours (Windows, a managed worker, a daemon
    another Hermes started), instead of re-checking every tick for the whole call."""
    return None if _own_harness_daemon(env) is None else False


def _reload_daemons(daemons) -> None:  # each ``daemon_identity`` daemon, with its own dirs
    cmd = _find_cli() if daemons else None
    if not cmd:
        return
    env = _base_subprocess_env()
    for daemon in daemons:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            _run_cli_killing_process_group([*cmd, "--reload"], "", daemon_env(env, daemon), 15)
        with _owned_daemon_groups_lock:
            pgid = _owned_daemon_groups.pop(daemon, None)
        if pgid is not None:
            release_process_group_once_empty(pgid)  # a daemon --reload failed to stop stays covered


# Daemon identity (``daemon_identity``: its dirs + BU_NAME) -> process group of the harness daemon this
# process owns. The harness starts its daemon with start_new_session so it outlives each CLI call (that
# is how a session persists across browser_exec calls), which also means it outlives a SIGKILLed or
# OOM-killed Hermes forever (#121095). Its group goes to this process's owner-death supervisor, so it
# dies with us however we die.
_owned_daemon_groups: dict[tuple[str, ...], int] = {}
_owned_daemon_groups_lock = threading.Lock()


def _own_harness_daemon(env: dict) -> Optional[bool]:
    """Hand the daemon behind ``env``'s BU_NAME to the owner-death supervisor.

    The harness publishes its daemon pid in its runtime dir (``harness_pid_file``: JSON
    ``{"pid", "started"}`` or a bare pid). The daemon is accepted only while it is this user's live
    ``browser_harness.daemon`` leading its own session and its spawn tag names this process, so a
    stale or planted pid file, or a daemon another Hermes started, never reaches the supervisor.
    Runs after every browser_exec (and while a long one runs, until the daemon is owned): a pid
    already owned for this daemon costs one file read.

    Returns True once the daemon is owned, False when it can never be (Windows, a managed worker, a
    daemon another Hermes started), None when there is nothing to own yet."""
    if os.name != "posix":
        return False  # Windows: the harness daemon is outside this process's job; nothing to register.
    from agent.runtime_session_store import is_worker_process
    if is_worker_process():
        # A managed per-turn worker never owns it, so a killed worker does not take the browser the
        # next turn's worker drives along (its clean exit still runs the atexit browser cleanup).
        return False
    import psutil

    daemon = daemon_identity(env)
    pid = _published_daemon_pid(env)
    if pid is None:
        logger.debug("browser_exec: no harness daemon pid published for %s", daemon[-1])
        return None
    try:
        with _owned_daemon_groups_lock:
            if _owned_daemon_groups.get(daemon) == pid:
                return True
        proc = psutil.Process(pid)
        argv = proc.cmdline()
        if (os.getsid(pid) != pid or proc.uids().real != os.getuid()  # windows-footgun: ok — posix-only, returned above
                or argv[argv.index("-m") + 1] != "browser_harness.daemon"):
            return None
        if not spawned_by_this_process(pid):
            return False  # another Hermes on the same BU_NAME started it: that Hermes owns it
    except (OSError, ValueError, IndexError, psutil.Error) as exc:
        logger.debug("browser_exec: no harness daemon to supervise for %s: %s", daemon[-1], exc)
        return None
    with _owned_daemon_groups_lock:
        replaced = _owned_daemon_groups.get(daemon)
        _owned_daemon_groups[daemon] = pid
    own_process_groups([pid])
    register_child(pid, "browser-harness-daemon")
    if replaced is not None:
        release_process_group_once_empty(replaced, timeout=0)  # the daemon it replaced; a survivor stays covered
    return True


def _route_exec(env: dict, session: str, task_id: Optional[str], local: bool, local_sidecar: bool,
                route_key: str) -> tuple[Optional[str], bool]:
    """``_route_backend`` for one browser_exec call; returns ``(error, runs on the local sidecar)``.
    A real-profile fallback is remembered per route: the route keeps its fresh browser and the note
    waits until a result carries it (``_take_real_profile_note``)."""
    route_err = _route_backend(env, session, task_id, local, force_local_sidecar=local_sidecar,
                               real_profile=route_key not in _real_profile_fallback)
    note = env.pop(_REAL_PROFILE_FALLBACK_SENTINEL, None)
    if note:
        _real_profile_fallback.setdefault(route_key, note)
    return route_err, local_sidecar or bool(env.pop(_LOCAL_FALLBACK_SENTINEL, None))


def _route_exec_current(env: dict, session: str, task_id: Optional[str], local: bool,
                        local_sidecar: bool, route_key: str) -> tuple[dict, Optional[str], bool, int]:
    """``_route_exec`` on a copy of ``env`` -> ``(routed env, error, sidecar, generation)``, re-routed (at
    most 3 tries) when /browser connect published meanwhile; ``_reload_if_republished`` covers dispatch."""
    for _attempt in range(3):
        routed = dict(env)
        generation = _live_generation()
        route_err, sidecar = _route_exec(routed, session, task_id, local, local_sidecar, route_key)
        if route_err or _live_generation() == generation:
            break
    return routed, route_err, sidecar, generation


def _reload_if_republished(env: dict, generation: int) -> None:
    """Stop this call's daemon if the profile published a new endpoint while it spawned on the old one."""
    if _live_generation() == generation:
        return
    stop_driven_daemons([daemon_identity(env)])


def _take_real_profile_note(route_key: str) -> dict:
    """The fallback note for the first result this route returns after falling back, then nothing."""
    if route_key not in _real_profile_fallback or route_key in _real_profile_note_delivered:
        return {}
    _real_profile_note_delivered.add(route_key)
    return {"real_profile_unavailable": _real_profile_fallback[route_key]}


def _no_code_error(code: str) -> Optional[str]:
    if not code or not code.strip():
        return ("No code provided. Pass Python that uses the pre-imported helpers, e.g. "
                "new_tab(\"https://example.com\") then print(page_info()).")
    return None


# Features on a session record that pin the call to a browser THIS host dials (or launched itself): no
# executor is selected for one of those, however a registration is left whose provider name matches.
_LOCAL_ROUTE_FEATURES = frozenset({"local", "real_profile", "cdp_override", "lightpanda", "sandbox"})


def _explicit_local_route(ref: SessionRef, local_sidecar: bool) -> str:
    """Why this call must stay on the local/CDP route (``""`` when a remote executor may take it).

    An explicit CDP endpoint owns the session: ``BU_CDP_URL``/``BU_CDP_WS`` the operator exported, a
    ``/browser connect`` publish, ``BROWSER_CDP_URL`` or ``browser.cdp_url``. The route resolver
    short-circuits on those WITHOUT touching the session cache, so the record still cached under this
    key names the provider that served the session before the override — and an executor registered
    for that name (or one left behind by an earlier plugin load or another profile) would take the
    call away from the endpoint the user explicitly chose. The same goes for a record whose own
    features say the browser is this host's, and for the hybrid local sidecar a private URL routes to.
    """
    if local_sidecar:
        return "this call routes to the local sidecar"
    if set(getattr(ref, "features", frozenset()) or ()) & _LOCAL_ROUTE_FEATURES:
        return "the session record routes locally"
    if os.environ.get("BU_CDP_URL") or os.environ.get("BU_CDP_WS"):
        return "BU_CDP_URL/BU_CDP_WS is set"
    if _lazy_call("browser.session_cdp", "get_cdp_override_raw", "", "CDP override lookup failed"):
        return "a CDP override is configured"
    return ""


def _remote_call(session_cache_key: str, *, code: str, timeout_s: int, task_id: Optional[str],
                 activate: str, prelude_applied: bool,
                 local_sidecar: bool = False) -> Optional[tuple[Any, ExecRequest, Any]]:
    """``(executor, request, registration)`` when a REMOTE executor serves this call, else ``None``.

    The seam opens at the TRANSPORT only, after the session layer resolved the provider: the answer is
    the recorded provider's name (``browser.executors.get_executor``), never URL text, an env var or a
    flag the model passed. A local answer is not an executor at all — the core's own path runs byte
    for byte — and a lookup that fails stays local, the safe way round: the code runs exactly where it
    would have without any executor. An explicit endpoint (``_explicit_local_route``) only ever KEEPS
    the local path; it can never select anything. The registration is carried so a run that comes back
    after its registration was replaced or dropped is reported stale instead of as a real result.
    """
    try:
        ref = session_ref(session_cache_key)
        if why_local := _explicit_local_route(ref, local_sidecar):
            logger.debug("browser_exec: %s stays on the local path: %s", session_cache_key, why_local)
            return None
        registration = executor_registration(ref)
        executor = get_executor(ref)
    except Exception as exc:  # health: allow BLE001 -- a broken registration must never reroute a run
        logger.warning("browser_exec: executor lookup failed for %s: %s", session_cache_key, exc)
        return None
    if is_local_executor(executor):
        return None
    return (executor, _exec_request(code, ref, timeout_s=timeout_s, task_id=task_id, activate=activate,
                                    prelude_applied=prelude_applied), registration)


def _exec_request(code: str, session_ref: SessionRef, *, timeout_s: int, task_id: Optional[str],
                  activate: str, prelude_applied: bool) -> ExecRequest:
    """What a remote executor gets: the code, the session identity and the limits — no host env, no
    PYTHONPATH, no profile paths (those stay with the local harness child). ``code_sha256`` digests the
    FINAL ``code`` (any preamble already prepended), so it pins exactly the bytes that travel."""
    return ExecRequest(code=code, session_ref=session_ref, timeout_s=timeout_s,
                       run_id=uuid.uuid4().hex, workspace_id=_workspace_id(task_id),
                       activate=activate, prelude_applied=prelude_applied,
                       code_sha256=compute_code_sha256(code))


def _live_generation_of(home_key: Optional[str]) -> int:
    """``live_cdp_generation`` of ``home_key``'s profile (this one when None), resolved at call time so
    a stubbed module is honoured; 0 when the lookup fails."""
    return _quiet(lambda: importlib.import_module("browser.session_cdp").live_cdp_generation(home_key),
                  0, "live CDP generation lookup failed")


def _stale_generation_error() -> str:
    """The result of a remote run the profile's new CDP endpoint overtook: it ran against the endpoint
    the profile has left, so its output is discarded and NOTHING is re-run — not there, not here."""
    return tool_error(
        "The browser endpoint for this session was republished while the remote run was in flight, so "
        "the result is stale and was discarded (stale_generation). The code was NOT re-run: call "
        "browser_exec again so it routes to the profile's current browser.",
        code="stale_generation",
    )


def _outcome_unknown_error(detail: str) -> str:
    """The result when a run was sent but its outcome is not known: it may ALREADY have run there."""
    return tool_error(
        f"The remote browser executor lost the outcome of this browser_exec call ({detail}). It may "
        "already have run, so it was NOT retried locally: check the page and the workspace before "
        "deciding whether to run it again.", outcome_unknown=True)


def _refused_before_send_error(exc: BaseException) -> str:
    """The result when the executor failed BEFORE the run reached the other host.

    The workspace could not be transferred exactly, the lease or the credentials were refused, the
    request never left this host: the code did not run there, so nothing is cancelled and nothing is
    reported as ``outcome_unknown`` — the executor's own reason reaches the model so it can be fixed.
    """
    detail = str(exc).strip() or type(exc).__name__
    return tool_error(
        f"The remote browser executor refused this browser_exec call and the code was NOT run: {detail}. "
        "Fix what it names (the workspace, the executor or its credentials) and call browser_exec again.",
        code="executor_refused",
    )


def _stale_registration_error() -> str:
    """The result of a remote run whose registration was replaced or removed while it was in flight.

    A plugin reload installs a new registration and closes the old one (its lease, its sockets): the
    output that came back belongs to the registration this profile no longer has, so it is discarded
    and NOTHING is re-run — not there, not here.
    """
    return tool_error(
        "The registration that served this remote browser_exec call was replaced or removed while the "
        "run was in flight, so its output is stale and was discarded (stale_registration). The code was "
        "NOT re-run: call browser_exec again so it routes through the profile's current executor.",
        code="stale_registration",
    )


def _dispatch_remote(executor: Any, request: ExecRequest, cancel: CancelToken,
                     session_cache_key: str, env: dict, task_id: Optional[str],
                     registration: Any = None) -> dict[str, Any]:
    """Run this call's code on the REMOTE executor: the local CLI subprocess is never started.

    The core still materializes the result (``_materialize_result``) and still owns the supervisor
    and target tracking. A transport loss after the request left this host is outcome-unknown: the
    script may already have executed over there, so it is cancelled, reported as such, and NEVER
    retried locally. A failure the executor raises BEFORE sending the run (``run_submit is False``:
    no lease, an untransferable workspace, a refused request) is an ordinary error — nothing ran.
    A result that arrives after the profile moved on — a republished CDP endpoint, or a registration
    replaced/removed by a plugin reload — is stale and is discarded, never re-run.
    """
    try:
        result = executor.execute(request, cancel=cancel)
    except Exception as exc:  # health: allow BLE001 -- transport loss: outcome unknown, never rerun local
        if getattr(exc, "run_submit", None) is False:
            logger.warning("browser_exec: remote executor refused the run before sending it: %s", exc)
            return {"error_result": _refused_before_send_error(exc)}
        logger.warning("browser_exec: remote executor %s lost the run: %s",
                       request.session_ref.provider, exc)
        return {"error_result": _abandon_remote_run(executor, request, cancel, str(exc))}
    if result.outcome_unknown:
        return {"error_result": _abandon_remote_run(executor, request, cancel,
                                                    "the executor reported the outcome as unknown")}
    if _live_generation_of(request.session_ref.home_key) != request.session_ref.generation:
        # /browser connect published a new endpoint while the run was in flight: this output came
        # from the endpoint the profile has left, so it is discarded — never re-run, here or there.
        logger.warning("browser_exec: remote result for %s discarded (stale_generation)",
                       request.session_ref.key)
        return {"error_result": _stale_generation_error()}
    if registration is not None and _quiet(
            lambda: executor_registration(request.session_ref), None,
            "executor registration lookup failed") is not registration:
        logger.warning("browser_exec: remote result for %s discarded (stale_registration)",
                       request.session_ref.key)
        return {"error_result": _stale_registration_error()}
    _record_call_targets(session_cache_key, result.created_targets, env)
    if result.current_target:
        _record_driven_tab(env, task_id, result.current_target)
    return {"exec": result}


def _abandon_remote_run(executor: Any, request: ExecRequest, cancel: CancelToken, detail: str) -> str:
    """Give up on a sent run: cancel it on the other host and report the outcome as unknown."""
    cancel.cancel()
    _quiet(lambda: executor.cancel(request.run_id), None, "browser_exec: executor cancel failed")
    return _outcome_unknown_error(detail)


def _dispatch_local(cmd: list[str], code: str, env: dict, timeout: int, *,
                    session_cache_key: str, task_id: Optional[str]) -> ExecResult:
    """Run this call's code on the LOCAL harness CLI — today's dispatch, unchanged: register the
    daemon this call drives, start its ownership poll, pipe the code into the CLI in its own process
    group and clean up after it. Supervisor attach, the created-targets log, the ownership poll and
    the ``finally`` are local-only: a remote executor owns no local process or temp file."""
    with _driven_daemons_lock:
        _driven_daemons[daemon_identity(env)] = hermes_home_key()
    targets_log = _create_targets_log()
    if targets_log:
        env[CREATED_TARGETS_ENV] = targets_log
    # The first call starts the daemon and may run long (navigation, user code): own it as soon as
    # it publishes its pid, so a Hermes killed mid-call takes it along (the call's end owns it too).
    owning = schedule(lambda: _own_harness_daemon_until_owned(env), _OWN_DURING_CALL_S)
    try:
        proc = _run_cli_killing_process_group(cmd, code, env, timeout)
    finally:
        env.pop(CREATED_TARGETS_ENV, None)
        owning.cancel(wait=5)  # an in-flight check finishes before the post-call one runs
        _record_call_targets(session_cache_key, _consume_created_targets(targets_log), env)
        _record_driven_tab(env, task_id)  # only a call that ran: the supervisor is this call's browser's
    return ExecResult(stdout=proc.stdout, stderr=proc.stderr or "", exit_code=proc.returncode)


def _artifact_lines(artifacts) -> list[str]:
    """Each artifact the executor materialized as ONE compact ``name (size, mime)`` line: the model
    gets the references it needs to name a file, never the bytes (no base64 in the tool text)."""
    lines: list[str] = []
    for artifact in artifacts or ():
        if isinstance(artifact, dict):
            name = str(artifact.get("name") or artifact.get("artifact_id") or "artifact")
            size, mime = artifact.get("size"), str(artifact.get("mime") or "")
        else:
            name, size, mime = str(artifact), None, ""
        parts = [f"{size} B" if isinstance(size, int) else "", mime]
        detail = ", ".join(part for part in parts if part)
        lines.append(f"{name} ({detail})" if detail else name)
    return lines


def _materialize_result(result: ExecResult, *, started: float, workspace: Optional[str],
                        session: str, route_key: str, remote: bool = False) -> Any:
    """The tool result for one run's output — the same for the local harness and a remote executor:
    browser_vault fill registers injected values with this forced model-egress boundary (so stdout is
    redacted, and raw stdout is kept only for screenshot-path detection), stderr is capped, and a
    screenshot written during the call attaches natively for vision models. Artifact refs an executor
    materialized are listed as one compact line each; with none the reply is byte-identical.

    A REMOTE run's screenshot is only ever the path the executor delivered here
    (``ExecResult.screenshot_path``): scanning stdout for a path in THIS host's tmp dir would be a
    local-harness assumption — the sandbox's own ``capture_screenshot()`` names a file over there, and a
    same-named file on this host is somebody else's. ``remote=True`` skips that scan.
    """
    reply: dict[str, Any] = {
        "success": result.exit_code == 0,
        "exit_code": result.exit_code,
        "output": redact_sensitive_text(result.stdout, force=True),
    }
    reported_workspace = result.workspace or workspace
    if reported_workspace:
        reply["workspace"] = reported_workspace
    if session:
        reply["session"] = session
    artifacts = _artifact_lines(getattr(result, "artifacts", ()))
    if artifacts:
        reply["artifacts"] = artifacts
    reply.update(_take_real_profile_note(route_key))
    stderr = redact_sensitive_text((result.stderr or "").strip(), force=True)
    if len(stderr) > _STDERR_CAP_CHARS:
        stderr = stderr[:_STDERR_CAP_CHARS] + "\n… (stderr truncated)"
    if stderr:
        reply["stderr"] = stderr
    screenshot = _delivered_screenshot(result.screenshot_path)
    if screenshot is None and not remote:
        screenshot = _find_screenshot(result.stdout, started)
    if screenshot:
        reply["screenshot_path"] = screenshot
        native = _native_screenshot_result(reply, screenshot)
        if native is not None:
            return native
    return tool_result(reply)


def browser_exec(code: str, session: str = "", timeout_s: int = _DEFAULT_TIMEOUT_S,
                 task_id: Optional[str] = None, local: bool = False):
    """Run Python code through the browser-use CLI, and return its output"""
    from tools.context import hosted_tool_refusal
    from tools.registry import tool_error, tool_result
    # A direct (non-dispatch) entry meets the same allowlist, before any setup.
    if refusal := hosted_tool_refusal("browser_exec") or _no_code_error(code):
        return tool_error(refusal)

    # The verdict is carried into the route, never re-derived: the predicate resolves DNS, so a second
    # evaluation could relax the floor and still pick the cloud for a rebinding host.
    verdict = _code_url_verdict(code)
    if verdict.blocked:
        return tool_error(verdict.blocked)
    # One endpoint per call: any private URL sends the whole call to the local sidecar. A call with no URL
    # literal stays on the route the previous call took.
    route_key = _backend_cache_key(task_id, session)
    local_sidecar = verdict.local_sidecar if _URL_RE.search(code) else _exec_route_is_sidecar.get(route_key, False)

    # Resolved, never required yet: a remote executor owns the run, so this host needs no harness CLI,
    # no harness dir and no daemon for it (the check happens once the route picked the path).
    cmd = _find_cli()

    env = _base_subprocess_env()
    if session:
        if not _SESSION_RE.match(session):
            return tool_error(f"Invalid session name {session!r}: use 1-64 letters, digits, "
                              "dashes, or underscores (e.g. 'r7k2').")
        env["BU_NAME"] = session
    env, route_err, local_sidecar, generation = _route_exec_current(
        env, session, task_id, bool(local), local_sidecar, route_key)
    if route_err:
        return tool_error(route_err)
    if local_sidecar:
        env["BU_NAME"] = _sidecar_daemon_name(session)
    _exec_route_is_sidecar[route_key] = local_sidecar
    local_engine = env.pop(_BOT_DESKTOP_BROWSER_SENTINEL, None)
    bot_desktop_browser = bool(local_engine)
    _exec_local_engine.set(local_engine)  # only local browsers carry the sentinel

    # SHARED browser (/browser connect CDP override): pin each named session to its own tab (see
    # _OWN_TAB_PREAMBLE). Private per-name browsers skip this — nothing to collide with.
    private_browser = env.pop(_PRIVATE_BROWSER_SENTINEL, None)  # always pop: never exported to the CLI
    if session and not private_browser:
        code = _OWN_TAB_PREAMBLE + code
    # Every backend: capture_screenshot() falls back to jpeg instead of hanging on a png a hidden tab never
    # renders; only on a cloud browser does it (and new_tab) bring the tab to the front (tools/browser_use_shot.py).
    activate = env.pop(_CLOUD_BROWSER_SENTINEL, None) or ACTIVATE_NEVER
    session_cache_key = (env.pop(_REAL_PROFILE_KEY_SENTINEL, None)
                         or _backend_cache_key(task_id, session, sidecar=local_sidecar))

    timeout = _clamp_timeout(timeout_s)
    started = time.time()
    cancel = CancelToken()
    # The executor seam opens here, AFTER the route resolved the provider: a remote executor
    # registered for this session's provider takes the code and no local CLI is started.
    remote = _remote_call(session_cache_key, code=code, timeout_s=timeout, task_id=task_id,
                          activate=activate, prelude_applied=bool(session and not private_browser),
                          local_sidecar=local_sidecar)

    if remote is not None:
        # Remote: this host starts nothing. The workspace name is reported as it always was, but no
        # local scratch dir is made, no harness CLI is required (cmd stays None) and no daemon is owned.
        workspace = _workspace_dir(task_id, create=False)
        local_cmd: list[str] = []
    else:
        if not cmd:
            return tool_error("browser-harness is missing from Hermes's Python environment. "
                              "Run `hermes update` to re-sync it.")
        local_cmd = harness_command(cmd, activate=activate)
        workspace = _workspace_dir(task_id)
        if workspace:
            env["BH_AGENT_WORKSPACE"] = workspace

        # BU_AUTOSPAWN makes the CLI start a Browser Use cloud browser when no local
        # Chrome/CDP endpoint is reachable (their API key authenticates it)
        if "BU_AUTOSPAWN" not in env and is_legacy_browser_use_cloud_config(_read_browser_cfg()):
            env["BU_AUTOSPAWN"] = "1"

    def dispatch() -> dict[str, Any]:
        _attach_vault_supervisor(env, task_id)
        if remote is not None:
            executor, request, registration = remote
            return _dispatch_remote(executor, request, cancel, session_cache_key, env, task_id,
                                    registration=registration)
        try:
            return {"exec": _dispatch_local(local_cmd, code, env, timeout,
                                            session_cache_key=session_cache_key, task_id=task_id)}
        except subprocess.TimeoutExpired:
            return {"error_result": tool_error(
                f"browser-use exec timed out after {timeout}s. The daemon may still be working; retry "
                f"with a larger timeout_s (max {_MAX_TIMEOUT_S}), or split the work into several calls that "
                "append to workspace files — anything already written to the workspace is preserved."
            )}
        except OSError as e:
            return {"error_result": tool_error(f"Failed to launch browser-use CLI: {e}")}

    if bot_desktop_browser:
        from browser.session import run_fenced
        dispatched = run_fenced({"features": {"local": True}}, dispatch)
    else:
        dispatched = dispatch()
    if remote is None:  # local ownership/reload: nothing local was spawned for a remote run
        _reload_if_republished(env, generation)
        _own_harness_daemon(env)
    if "exec" not in dispatched:
        if "error_result" in dispatched:
            return dispatched["error_result"]
        return tool_result(dispatched)  # the Bot Desktop lease fence's own refusal
    return _materialize_result(dispatched["exec"], started=started, workspace=workspace, session=session,
                               route_key=route_key, remote=remote is not None)


_HEADER_BASE = (
    "Drive a real browser for JS pages, logins, forms and clicks (Browser Use CLI). `code` runs as full "
    "Python (stdlib available); print(...) any data you need back. Start `code` with a one-line "
    "comment describing the step for the user in plain language, max 60 chars "
    "(e.g. `# Searching Amazon for paper towels`) — the UI shows it as the step label.\n\n"
    "STATE: the browser session and workspace persist across calls; Python variables do NOT (fresh "
    "interpreter each call). The workspace dir is $BH_AGENT_WORKSPACE (also `workspace` in every result); "
    "functions defined in agent_helpers.py there are auto-imported into every call. For multi-item tasks "
    "('all N products / every entry'), append each batch to a JSON/CSV file in the workspace, then read it "
    "back and aggregate in code — dedupe/count/sort with Python, not in your head — and verify the "
    "collected count against what was asked before answering.\n\n"
    "Batch each sub-procedure (navigate, wait, extract, act) into one call, but for long extractions "
    "prefer several medium calls that append to workspace files over "
    "one giant call, so progress survives timeouts."
)

_HEADER_VISION = (
    " Screenshots are attached to your context automatically: when the exec output contains a "
    "capture_screenshot() path, the image arrives with this tool's result and you inspect it directly "
    "with your own vision — never send browser screenshots to a separate vision tool."
)

_TEXT_FIRST = (
    "page_info() for state, js() for reading/extracting DOM text, fill_input(selector, text) for inputs, and "
    "js(\"document.querySelector('…').click()\") for clicks."
)

# The non-native header states a transport fact (screenshots do not ride back inside THIS
# tool's results: routing is not ``native`` — e.g. an explicit ``auxiliary.vision`` pin — or
# the route rejects tool-result media), never a verdict on the model's own vision: models
# quote "your model cannot view images" against themselves and skip user images (#131568).
# tools.schemas.get_tool_definitions() appends the vision_analyze pointer after
# SCREENSHOTS_DETACHED when the session actually has that tool.
SCREENSHOTS_DETACHED = " Screenshots are not attached to this tool's results."

_HEADER_TEXT_ONLY = SCREENSHOTS_DETACHED + " Work text-first: " + _TEXT_FIRST

# Lightpanda: no graphical renderer, and one CDP connection holds one page — a second
# Target.createTarget fails with TargetAlreadyLoaded (drop the new_tab() sentence once
# lightpanda-io/browser#1962 lands).
_HEADER_LIGHTPANDA = (
    " The local engine is Lightpanda (no graphical renderer, one page per session): capture_screenshot() "
    "is unavailable, so work text-first: " + _TEXT_FIRST + " Navigate with new_tab(url) exactly once, then "
    "goto_url(url) for every later navigation — a second new_tab() fails with TargetAlreadyLoaded."
)

# Pinned quick-reference for the CLI's pre-imported helpers, replacing the live
# ``browser-use skill`` fetch (uncontrolled third-party text in every schema: version
# drift, supply-chain exposure, byte-unstable prompt). A/B benchmarked ~equal.
_HELPERS_DIGEST = (
    "\n\nHELPERS (pre-imported): new_tab(url) opens/navigates (use for the FIRST navigation), goto_url(url) "
    "navigates the current tab, wait_for_load() after navigation, page_info() summarizes the current page "
    "state, js(expr) evaluates a JS expression and returns its value (js('document.title'); wrap function "
    "bodies as js('(() => {...})()') — a bare '() => {...}' returns the function itself, uncalled), "
    "fill_input(selector, text) types into inputs, click_at_xy(x, y) clicks viewport coordinates, "
    "capture_screenshot() saves and prints a screenshot path, cdp('Domain.method', **kwargs) is raw CDP — "
    "cdp('Accessibility.getFullAXTree')['nodes'] lists every element's role/name/backendDOMNodeId (filter "
    "in Python before printing; it is thousands of nodes), then cdp('DOM.getBoxModel', backendNodeId=n) "
    "gives click coordinates. ensure_real_tab() recovers from a stale/internal tab. Login walls: never guess "
    "credentials; see the vault note below if present, otherwise stop and ask the user."
)


def _description_header() -> str:
    """Header tailored to whether screenshots ride back natively in this tool's results."""
    if _lazy_call("browser.lightpanda", "lightpanda_engine_status", (False, ""),
                  "lightpanda engine status unavailable")[0]:  # no screenshots, whatever the model sees
        return _HEADER_BASE + _HEADER_LIGHTPANDA
    if _lazy_call("tools.vision_tools", "_should_use_native_vision_fast_path", False, ""):
        return _HEADER_BASE + _HEADER_VISION
    return _HEADER_BASE + _HEADER_TEXT_ONLY


def _dynamic_schema_overrides() -> dict:
    overrides: dict = {"description": _description_header() + _HELPERS_DIGEST}
    # ``local`` exists ONLY when the user consented to real-profile browsing — everyone
    # else's schema carries zero extra surface. The caller memoizes on config.yaml mtime,
    # so toggling consent applies next session, not mid-chat.
    if _real_profile_consented():
        props = dict(BROWSER_EXEC_SCHEMA["parameters"]["properties"])
        props["local"] = {
            "type": "boolean", "default": False,
            "description": ("Drive the user's own local browser (a Hermes-managed copy of their real "
                            "default-Chromium profile, logins/cookies included) instead of the configured "
                            "cloud browser backend. Use when the user asks to act as themselves — their "
                            "accounts, their sessions. No-op when the backend is already local."),
        }
        overrides["parameters"] = {**BROWSER_EXEC_SCHEMA["parameters"], "properties": props}
    return overrides


BROWSER_EXEC_SCHEMA: dict[str, Any] = {
    "name": "browser_exec",
    # Static fallback description, used only when the managed CLI is unavailable
    "description": (_HEADER_BASE + _HELPERS_DIGEST
                    + "\n\n(The browser-use CLI is not installed yet. Install it with `hermes tools` (Browser Automation → Browser Use).)"),
    "parameters": {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python using the pre-imported browser helpers."},
            "session": {"type": "string", "description": "Named isolated browser session — its own daemon and (on cloud backends) own browser, so concurrent tasks don't share tabs. Reuse the same name on every related call; omit for the shared default session."},
            "timeout_s": {"type": "integer", "default": _DEFAULT_TIMEOUT_S,
                          "description": "Max seconds to wait for the code to finish.", "maximum": _MAX_TIMEOUT_S},
        },
        "required": ["code"],
    },
}


# browser_exec is additionally gated at tool-definition time — sessions whose toolsets
# lack ``terminal`` never see it (tools.schemas._compute_tool_definitions). check_fn only
# answers "is browser-harness importable"; surface policy lives with the session.
from tools.registry import registry, tool_error, tool_result


# The LOCAL browser this context's browser_exec call ran on ("local" Chromium or "lightpanda", from its session),
# else None: a configured cloud provider did not serve a hybrid ::local sidecar, cloud-fallback or real-profile
# call, and browser.engine read afterwards may name another engine than the session's, so neither labels it.
_exec_local_engine: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("browser_exec_local_engine",
                                                                                   default=None)


def _handle_browser_exec(args: dict, **kw):
    """Registry handler; each call counts against the backend that served it (shared metrics, opt-in)."""
    from hermes_cli.observability.shared_metrics_loop import record_browser_call
    from browser.session_cloud import browser_backend_name
    token = _exec_local_engine.set(None)
    try:
        return record_browser_call(lambda: browser_exec(
            code=args.get("code", ""), session=args.get("session", "") or "",
            timeout_s=args.get("timeout_s", _DEFAULT_TIMEOUT_S), task_id=kw.get("task_id"),
            local=bool(args.get("local", False)),
        ), lambda: browser_backend_name(local_engine=_exec_local_engine.get()))
    finally:
        _exec_local_engine.reset(token)


registry.register(
    name="browser_exec",
    toolset="browser-use",
    schema=BROWSER_EXEC_SCHEMA,
    handler=_handle_browser_exec,
    check_fn=browser_exec_available,
    dynamic_schema_overrides=_dynamic_schema_overrides,
    emoji="🌐",
    compat_args=("local",),  # advertised only when a local browser is on offer
)
