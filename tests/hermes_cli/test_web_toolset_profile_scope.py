"""The dashboard's toolset routes validate the toolset name against the TARGET profile's toolsets, the same
list ``GET /api/tools/toolsets?profile=`` shows: a plugin toolset installed only in a secondary profile
(spotify, homeassistant, ...) is configurable there and still unknown for the dashboard's own profile.
Real plugin directories, real loader, real config files under a temp home.
"""

from __future__ import annotations

import hermes_yaml as yaml
import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

TOOLSET_PLUGIN = '''
def register(ctx):
    ctx.register_tool(
        name="work_ping", toolset="worktools",
        schema={"name": "work_ping", "description": "ping", "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kw: "pong")
'''


@pytest.fixture
def homes(tmp_path, monkeypatch):
    from hermes_cli import plugins as plugins_mod

    root = tmp_path / "hermes_home"
    work = root / "profiles" / "work"
    plugin_dir = work / "plugins" / "worktools"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(yaml.safe_dump({"name": "worktools", "version": "1.0"}), encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(TOOLSET_PLUGIN, encoding="utf-8")
    (work / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["worktools"]}}), encoding="utf-8")
    (root / "config.yaml").write_text(yaml.safe_dump({"model": {"default": "gpt-5"}}), encoding="utf-8")
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    from agent import secret_scope
    from tui_gateway import launch_profile_policy as lpp
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(lpp, "_snapshot", None)
    plugins_mod._reset_plugin_managers_for_tests()
    yield root, work
    plugins_mod._reset_plugin_managers_for_tests()


@pytest.fixture
def client(homes):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def _config(home) -> str:
    return (home / "config.yaml").read_text(encoding="utf-8")


def test_a_toolset_installed_only_in_the_target_profile_can_be_enabled_there(client, homes):
    root, work = homes
    listed = client.get("/api/tools/toolsets?profile=work").json()
    assert "worktools" in {row["name"] for row in listed}

    resp = client.put("/api/tools/toolsets/worktools?profile=work", json={"enabled": True})
    assert resp.status_code == 200, resp.text
    cli_toolsets = (yaml.safe_load(_config(work)).get("platform_toolsets") or {}).get("cli") or []
    assert "worktools" in cli_toolsets

    # The dashboard's own profile does not have the plugin: still unknown there, config untouched.
    before = _config(root)
    resp = client.put("/api/tools/toolsets/worktools", json={"enabled": True})
    assert resp.status_code == 400
    assert "Unknown toolset" in resp.text
    assert _config(root) == before


@pytest.mark.parametrize(("method", "path", "body", "scoped_answer"), [
    ("get", "/api/tools/toolsets/worktools/config", None, None),
    ("put", "/api/tools/toolsets/worktools/env", {"env": {}}, None),
    ("put", "/api/tools/toolsets/worktools/provider", {"provider": "x"}, "no configurable category"),
    ("post", "/api/tools/toolsets/worktools/post-setup", {"key": "nope"}, "Unknown post-setup key"),
])
def test_every_toolset_route_resolves_the_name_in_the_target_profile(client, method, path, body, scoped_answer):
    kwargs = {"json": body} if body is not None else {}
    resp = client.request(method.upper(), f"{path}?profile=work", **kwargs)
    assert "Unknown toolset" not in resp.text
    if scoped_answer is None:
        assert resp.status_code == 200, resp.text
    else:
        assert resp.status_code == 400 and scoped_answer in resp.text

    resp = client.request(method.upper(), path, **kwargs)
    assert resp.status_code == 400 and "Unknown toolset" in resp.text


def test_an_unset_stt_provider_reports_what_autodetect_runs_in_that_profile(client, homes, monkeypatch):
    """Unset stt.provider is autodetect: the picker must name what a transcription would actually run
    for THIS profile, not assume Local Whisper: here nothing can run, and the profile's own Groq key
    never counts (an unset provider never bills a paid API)."""
    _root, work = homes
    (work / ".env").write_text("GROQ_API_KEY=gsk-work\n", encoding="utf-8")
    for key in ("GROQ_API_KEY", "OPENAI_API_KEY", "VOICE_TOOLS_OPENAI_KEY", "MISTRAL_API_KEY", "XAI_API_KEY",
                "ELEVENLABS_API_KEY", "DEEPINFRA_API_KEY", "HERMES_LOCAL_STT_COMMAND"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    from speech.transcription import transcriber
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", False)
    monkeypatch.setattr(transcriber, "_has_local_command", lambda: False)
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)

    assert client.get("/api/tools/toolsets/stt/config?profile=work").json()["stt_auto_provider"] == "none"
    assert client.get("/api/tools/toolsets/stt/config").json()["stt_auto_provider"] == "none"


def test_the_stt_pick_reports_the_keys_it_owns_and_what_it_wrote(client, homes):
    """The page saves stt.provider only through the pick, so the route names the keys a pick writes
    (from the writer itself) and answers each pick with exactly what it wrote."""
    _root, work = homes
    keys = client.get("/api/tools/toolsets/stt/config?profile=work").json()["selection_keys"]
    assert keys == ["stt.provider"]

    answer = client.put("/api/tools/toolsets/stt/provider?profile=work", json={"provider": "Groq"}).json()
    assert answer["written"] == {"stt.provider": "groq"}
    assert "provider: groq" in _config(work)


def test_stt_rows_tell_an_unentitled_nous_plan_from_signed_out_and_offer_xai_its_key(client, homes, monkeypatch):
    """Signing in cannot fix a plan without the feature, so the managed row says which; the xAI row
    carries XAI_API_KEY, the credential the runtime accepts beside its OAuth sign-in."""
    from hermes_cli.nous_account import NousPortalAccountInfo
    import hermes_cli.nous_subscription as subscription

    monkeypatch.delenv("XAI_API_KEY", raising=False)

    def rows_for(source: str) -> dict:
        account = NousPortalAccountInfo(logged_in=True, source=source, fresh=True, paid_service_access=False)
        monkeypatch.setattr(subscription, "get_nous_portal_account_info", lambda **_: account)
        return {row["name"]: row for row in client.get("/api/tools/toolsets/stt/config").json()["providers"]}

    rows = rows_for("account")
    assert rows["Nous Subscription"]["status"] == "needs_auth"
    assert rows["Nous Subscription"]["auth_detail"] == "not_entitled"
    assert [env["key"] for env in rows["xAI"]["alt_env_vars"]] == ["XAI_API_KEY"]
    assert rows["xAI"]["env_vars"] == []
    # A failed lookup (refused token, outage) proves nothing about the plan: sign-in stays.
    assert rows_for("error")["Nous Subscription"]["auth_detail"] == "signed_out"


def test_plugin_stt_readiness_runs_in_the_target_profiles_secret_scope(client, homes, monkeypatch):
    """The documented plugin contract: is_available() reads credentials with get_secret, and the
    picker calls it inside the target profile's scope, so a key in one profile's .env counts there only."""
    from agent import transcription_registry
    from agent.secret_scope import get_secret
    from agent.transcription_provider import TranscriptionProvider

    class ScopedASR(TranscriptionProvider):
        @property
        def name(self):
            return "scoped-asr"

        def is_available(self):
            return bool(get_secret("SCOPED_ASR_KEY"))

        def transcribe(self, file_path, **kwargs):
            return {"success": True, "transcript": "", "provider": self.name}

    _root, work = homes
    monkeypatch.delenv("SCOPED_ASR_KEY", raising=False)
    (work / ".env").write_text("SCOPED_ASR_KEY=work-only\n", encoding="utf-8")
    transcription_registry._reset_for_tests()
    transcription_registry.register_provider(ScopedASR())
    try:
        def status(query: str) -> str:
            rows = client.get(f"/api/tools/toolsets/stt/config{query}").json()["providers"]
            return next(row["status"] for row in rows if row.get("stt_provider") == "scoped-asr")

        assert status("?profile=work") == "ready"
        assert status("") == "needs_setup"
    finally:
        transcription_registry._reset_for_tests()



def test_stt_reads_one_fresh_account_per_panel_and_keeps_profiles_separate(client, homes, monkeypatch):
    from hermes_cli import nous_subscription
    from hermes_cli.nous_account import NousPortalAccountInfo
    from hermes_constants import get_hermes_home

    root, work = homes
    from speech.transcription import transcriber

    monkeypatch.setattr(transcriber, "_detect_local_backend", lambda: "local")
    monkeypatch.setattr(transcriber, "_nous_stt_ready", lambda: False)
    calls = []
    (work / "config.yaml").write_text("stt: {provider: nous}\n", encoding="utf-8")
    monkeypatch.setattr(nous_subscription, "is_managed_tool_gateway_ready", lambda _vendor: True)

    def account(*, force_fresh=False):
        home = get_hermes_home()
        calls.append((home, force_fresh))
        if home == root:
            raise TimeoutError("offline fixture")
        return NousPortalAccountInfo(logged_in=True, source="account", fresh=True, paid_service_access=True)

    monkeypatch.setattr(nous_subscription, "get_nous_portal_account_info", account)
    for profile, expected in (("work", "nous"), ("default", "local"), ("work", "nous")):
        resp = client.get("/api/tools/toolsets/stt/config", params={"profile": profile})
        assert resp.status_code == 200, resp.text
        active = [("nous" if p["managed_nous_feature"] == "stt" else p["stt_provider"])
                  for p in resp.json()["providers"] if p["is_active"]]
        assert active == [expected]
        managed = next(p for p in resp.json()["providers"] if p["managed_nous_feature"] == "stt")
        assert managed["status"] == ("ready" if profile == "work" else "needs_auth")
    assert calls == [(work, True), (root, True), (work, True)]


def test_slow_stt_account_lookup_does_not_block_concurrent_config_write(client, homes, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from hermes_cli import nous_subscription

    root, work = homes
    (work / "config.yaml").write_text("stt: {provider: local}\n", encoding="utf-8")
    listening = Event()
    release = Event()
    calls = []

    def account(*, force_fresh=False):
        calls.append(force_fresh)
        listening.set()
        assert release.wait(15)
        raise TimeoutError("offline fixture")

    monkeypatch.setattr(nous_subscription, "get_nous_portal_account_info", account)
    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(client.get, "/api/tools/toolsets/stt/config?profile=work")
        try:
            assert listening.wait(10)
            update = pool.submit(client.put, "/api/config?profile=work",
                                 json={"config": {"stt": {"provider": "groq"}}})
            result = update.result(timeout=10)
            assert result.status_code == 200, result.text
            assert not slow.done()
        finally:
            release.set()
        panel = slow.result(timeout=10)
    assert panel.status_code == 200, panel.text
    active = [p["stt_provider"] for p in panel.json()["providers"] if p["is_active"]]
    assert active == ["groq"]
    assert calls == [True]
    assert "groq" not in _config(root)


@pytest.mark.parametrize("runtime", ["local", "nous", "none", "disabled"])
def test_automatic_stt_active_row_matches_runtime_not_fresh_advisory(client, homes, monkeypatch, runtime):
    from hermes_cli import nous_subscription
    from hermes_cli.nous_account import NousPortalAccountInfo
    from speech.transcription import transcriber

    _root, work = homes
    disabled = runtime == "disabled"
    (work / "config.yaml").write_text(f"stt: {{enabled: {str(not disabled).lower()}}}\n", encoding="utf-8")
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    monkeypatch.setattr(transcriber, "_nous_stt_ready", lambda: runtime == "nous")
    monkeypatch.setattr(transcriber, "_detect_local_backend", lambda: "local" if runtime == "local" else None)
    monkeypatch.setattr(transcriber, "_local_stt_installable", lambda: False)
    # A fresh paid response can differ from the runtime's passive credentials or local SDK.
    monkeypatch.setattr(nous_subscription, "is_managed_tool_gateway_ready", lambda _vendor: True)
    monkeypatch.setattr(nous_subscription, "get_nous_portal_account_info", lambda **_: NousPortalAccountInfo(
        logged_in=True, source="account", fresh=True, paid_service_access=True))
    resp = client.get("/api/tools/toolsets/stt/config?profile=work")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["stt_auto_provider"] == runtime
    expected = {"local": "Local Whisper", "nous": "Nous Subscription"}.get(runtime)
    assert body["active_provider"] == expected
    assert [row["name"] for row in body["providers"] if row["is_active"]] == ([expected] if expected else [])
