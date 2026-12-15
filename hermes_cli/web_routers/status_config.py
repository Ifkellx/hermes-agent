"""Worker-backed, profile-local memoization for two display fields of /api/status.

Never retain a GatewayConfig, credentials, live health, or a request's auth state.
The ordinary loaders still own parsing, merging, validation and plugin semantics.
"""

import asyncio
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from time import monotonic
from weakref import WeakValueDictionary

from starlette.concurrency import run_in_threadpool

from hermes_cli.config import get_config_path, get_env_path
from hermes_cli.config_backend import config_cache_version_or_none, supports_file_tooling

# Environment-only and plugin changes do not necessarily touch a config file.
_TTL = 10.0
_guard = Lock()
_flights = WeakValueDictionary()
_entries = OrderedDict()


async def read_display_field(reader, profile_dir: Path | None):
    """Queue followers outside AnyIO's worker pool during a cold fill.

    Each caller revalidates in its own worker context. The synchronous gate
    below also covers calls arriving from separate event loops.
    """
    key = (asyncio.get_running_loop(), profile_dir, reader)
    with _guard:
        gate = _flights.setdefault(key, asyncio.Lock())
    async with gate:
        return await run_in_threadpool(reader)


def _signature(path: Path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _version(path: Path, platforms: bool):
    if not platforms:
        return config_cache_version_or_none(path)
    from gateway.platforms._shared import gate_config_version
    return (gate_config_version(path.parent), _signature(get_env_path()),
            _signature(path.parent / "gateway.json"))


def _read(loader, *, platforms: bool):
    path = get_config_path()
    if not supports_file_tooling():
        return loader()
    key = (path, platforms, loader)
    with _guard:
        flight = _flights.setdefault(key, Lock())
    # Recheck after waiting: a concurrent config save may have invalidated the winner.
    # No cross-profile lock is held during filesystem I/O or gateway discovery.
    with flight:
        try:
            version = _version(path, platforms)
        except OSError:
            return loader()
        with _guard:
            cached = _entries.get(key)
            if cached and cached[0] == version and monotonic() - cached[1] < _TTL:
                _entries.move_to_end(key)
                return cached[2]
        value = frozenset(loader()) if platforms else loader()
        try:
            if version != _version(path, platforms):
                return value
        except OSError:
            return value
        with _guard:
            _entries[key] = version, monotonic(), value
            _entries.move_to_end(key)
            if len(_entries) > 128:
                _entries.popitem(last=False)
        return value


def schema_versions() -> tuple[int, int]:
    from hermes_cli.config import check_config_version
    return _read(check_config_version, platforms=False)


def configured_names() -> set[str]:
    from hermes_cli.web_server_gateway import _load_configured_gateway_platforms
    return set(_read(_load_configured_gateway_platforms, platforms=True))
