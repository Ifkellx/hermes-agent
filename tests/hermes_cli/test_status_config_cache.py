"""Only immutable configuration-derived display fields may survive a status poll."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import time

import pytest

from agent.runtime_scope import bind_profile_scope
from hermes_cli import config, web_server_gateway
from hermes_cli.web_routers import status_config as cache


def test_poll_burst_shares_work_but_not_platform_sets(tmp_path, monkeypatch):
    calls = []
    barrier = Barrier(8)

    def stamp():
        calls.append("stamp")
        time.sleep(0.02)
        return 42, 64

    def names():
        calls.append("names")
        time.sleep(0.02)
        return {"telegram"}

    monkeypatch.setattr(config, "check_config_version", stamp)
    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", names)

    def poll(_):
        with bind_profile_scope(tmp_path, hydrate_secrets=False):
            barrier.wait(timeout=10)
            assert cache.schema_versions() == (42, 64)
            return cache.configured_names()

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(poll, range(8)))
    assert calls == ["stamp", "names"]
    results[0].clear()
    assert results[1:] == [{"telegram"}] * 7


def test_profile_switch_and_unstamped_edit(tmp_path, monkeypatch):
    first, second = tmp_path / "a", tmp_path / "b"
    for home in (first, second):
        home.mkdir()
        (home / "config.yaml").write_text("_config_version: 12\n")

    def names():
        return {config.get_config_path().parent.name}

    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", names)
    for home in (first, second, first):
        with bind_profile_scope(home, hydrate_secrets=False):
            assert cache.configured_names() == {home.name}
            assert cache.schema_versions()[0] == 12
            (home / "config.yaml").write_text("other: true\n")
            assert cache.schema_versions()[0] == 0
            (home / "config.yaml").write_text("_config_version: 12\n")


@pytest.mark.parametrize("filename", ["config.yaml", ".env", "gateway.json"])
def test_platform_sources_and_ttl(tmp_path, monkeypatch, filename):
    calls = []
    now = 0

    def names():
        calls.append(None)
        return {str(len(calls))}

    monkeypatch.setattr(cache, "monotonic", lambda: now)
    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", names)
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        assert cache.configured_names() == {"1"}
        assert cache.configured_names() == {"1"}
        (tmp_path / filename).write_text("")
        assert cache.configured_names() == {"2"}
        now += cache._TTL
        assert cache.configured_names() == {"3"}


def test_failure_and_racing_edit_not_retained(tmp_path, monkeypatch):
    calls = []

    def names():
        calls.append(None)
        if len(calls) == 1:
            raise RuntimeError("discovery unavailable")
        if len(calls) == 2:
            (tmp_path / "gateway.json").write_text("{}")
            return {"stale"}
        return {"fresh"}

    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", names)
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        with pytest.raises(RuntimeError):
            cache.configured_names()
        assert cache.configured_names() == {"stale"}
        assert cache.configured_names() == {"fresh"}


def test_non_file_backend_bypasses_cache(monkeypatch):
    stamps = iter([(1, 64), (2, 64)])
    monkeypatch.setattr(cache, "supports_file_tooling", lambda: False)
    monkeypatch.setattr(config, "check_config_version", lambda: next(stamps))
    assert cache.schema_versions() == (1, 64)
    assert cache.schema_versions() == (2, 64)


@pytest.mark.asyncio
async def test_runtime_remains_live_and_discovery_is_lazy(tmp_path, monkeypatch):
    from gateway.status import GatewayLiveness
    from hermes_cli.web_routers import status

    runtime = {"gateway_state": "running", "platforms": {}}
    monkeypatch.setattr(status, "read_runtime_status", lambda: runtime)
    monkeypatch.setattr(status, "resolve_gateway_liveness",
                        lambda **kw: GatewayLiveness(True, None, "health"))
    calls = []

    def names():
        calls.append(None)
        return {"telegram"}

    monkeypatch.setattr(web_server_gateway, "_load_configured_gateway_platforms", names)
    with bind_profile_scope(tmp_path, hydrate_secrets=False):
        for adapters in ({}, {"work:discord": {"state": "connected"}}):
            runtime["platforms"] = adapters
            result = await status._resolve_gateway_status(None, None)
            assert result["gateway_platforms"] == adapters
        assert not calls
        for state in ("connected", "fatal"):
            runtime["platforms"] = {"telegram": {"state": state}, "other": {"state": "ok"}}
            result = await status._resolve_gateway_status(None, None)
            assert result["gateway_platforms"] == {"telegram": {"state": state}}
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_followers_wait_outside_worker_pool(monkeypatch, tmp_path):
    import asyncio

    admitted = []
    entered = asyncio.Event()
    release = asyncio.Event()

    async def worker(reader):
        admitted.append(reader)
        entered.set()
        await release.wait()
        return "done"

    monkeypatch.setattr(cache, "run_in_threadpool", worker)
    first = asyncio.create_task(cache.read_display_field(cache.schema_versions, tmp_path))
    await asyncio.wait_for(entered.wait(), timeout=2)
    followers = [asyncio.create_task(cache.read_display_field(cache.schema_versions, tmp_path))
                 for _ in range(8)]
    entered.clear()
    other = asyncio.create_task(cache.read_display_field(cache.schema_versions, tmp_path / "b"))
    await asyncio.wait_for(entered.wait(), timeout=2)
    assert len(admitted) == 2  # one per profile, not one per waiter
    followers.pop().cancel()
    release.set()
    assert await asyncio.gather(first, other, *followers) == ["done"] * 9
