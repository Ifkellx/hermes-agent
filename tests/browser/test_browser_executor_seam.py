"""Contract tests for the optional remote-executor seam of ``browser_exec``.

The seam is the TRANSPORT only. ``browser.executors`` keeps a registry of provider name → factory;
``tools.browser_use_cli.browser_exec`` asks it AFTER the session layer resolved the provider, and
when the answer is the local core path it runs today's path untouched. Everything else — the public
schema, the guards, the routing, the CDP supervisor, target tracking, redaction, screenshots,
errors and the session lifecycle — has to stay the core's, for a local run and a remote one alike.
"""

import base64
import hashlib
import json
import os
import stat
import subprocess
import sys
import time

import pytest

import tools.browser_use_cli as bu_cli
from browser import executors, session as bs, session_cloud as bs_cloud, session_cdp as bs_cdp
from browser import session_lifecycle as lifecycle


class _Provider:
    """A cloud provider that names itself, as a plugin one does."""

    name = "instabox"

    def __init__(self):
        self.created = []
        self.closed = []

    def create_session(self, cache_key):
        self.created.append(cache_key)
        return {"session_name": "bb_1", "bb_session_id": "bb-1",
                "cdp_url": f"wss://provider.example/cdp/{cache_key}", "features": {}}

    def close_session(self, session_id):
        self.closed.append(session_id)


class FakeExecutor:
    """A remote executor that records what it was asked and answers with ``result`` or raises.

    ``during`` runs inside ``execute`` — the other host doing something while the run is in flight."""

    def __init__(self, result=None, error=None, during=None):
        self.result = result if result is not None else executors.ExecResult("", "", 0)
        self.error = error
        self.during = during
        self.requests = []
        self.tokens = []
        self.cancel_calls = []
        self.releases = []

    def execute(self, request, *, cancel):
        self.requests.append(request)
        self.tokens.append(cancel)
        if self.during is not None:
            self.during()
        if self.error is not None:
            raise self.error
        return self.result

    def cancel(self, run_id):
        self.cancel_calls.append(run_id)
        return "cancelled"

    def release(self, session_ref, generation):
        self.releases.append((session_ref, generation))


def _fake_cli(tmp_path, body):
    """An executable fake browser-use CLI; it echoes its stdin in the tests that inspect the code."""
    script = tmp_path / "browser-use"
    script.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return str(script)


@pytest.fixture(autouse=True)
def _isolated_route_state(monkeypatch):
    """browser_exec keeps route/daemon/session state in module globals: start each test from empty."""
    monkeypatch.setattr(bu_cli, "_exec_route_is_sidecar", {})
    monkeypatch.setattr(bu_cli, "_driven_daemons", {})
    monkeypatch.setattr(bu_cli, "_real_profile_fallback", {})
    monkeypatch.setattr(bu_cli, "_real_profile_note_delivered", set())
    monkeypatch.setattr(bu_cli, "_find_cli", lambda: [sys.executable])
    monkeypatch.setattr(bs_cdp, "_live_overrides", {})
    monkeypatch.setattr(bs_cdp, "_live_generations", {})
    bs._active_sessions.clear()
    yield
    bs._active_sessions.clear()


@pytest.fixture(autouse=True)
def _fake_supervisor(monkeypatch):
    """The vault supervisor is the core's: record the attach and the driven tab instead of opening a
    CDP WebSocket against a fake endpoint (15 s start timeout)."""
    from browser import supervisor as browser_supervisor

    attached, driven = [], []

    class _Supervisor:
        def set_driven_target(self, target):
            driven.append(target)

    class _Registry:
        def get_or_start(self, task_id, cdp_url, **kw):
            attached.append((task_id, cdp_url))

        def get(self, task_id):
            return _Supervisor()

        def stop(self, task_id):
            pass

        def stop_all(self):
            pass

    monkeypatch.setattr(browser_supervisor, "SUPERVISOR_REGISTRY", _Registry())
    return attached, driven


@pytest.fixture
def provider_backend(monkeypatch):
    """A configured ``instabox`` provider whose sessions the REAL session layer publishes, so the
    provider name on the record is stamped by ``_create_cloud_session_or_fallback`` as in production."""
    provider = _Provider()
    monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: "")
    monkeypatch.setattr(bs_cdp, "resolve_cdp_override", lambda url: url)
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", lambda: {"browser": {}})
    monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: provider)
    monkeypatch.setattr(bs, "_create_chromium_session", lambda key: bs._session_record(
        "h", f"ws://127.0.0.1:47000/devtools/browser/{key}", {"local": True}))
    return provider


@pytest.fixture
def register_executor():
    """Register a test executor for a provider name; the registry is emptied again afterwards."""
    registered = []

    def register(provider, **kw):
        fake = FakeExecutor(**kw)
        executors.register_browser_executor(provider, lambda ref: fake)
        registered.append(provider)
        return fake

    yield register
    for name in registered:
        executors.unregister_browser_executor(name)


def _ref(provider, key="k", features=frozenset(), home_key="h"):
    return executors.SessionRef(key=key, provider=provider, provider_session_id="bb-1", generation=0,
                               features=features, home_key=home_key)


# ── Public surface ─────────────────────────────────────────────────────────────────────────────────

class TestPublicSurface:
    def test_schema_and_overrides_keep_their_public_shape(self, monkeypatch):
        """The seam is invisible to the model: same tool name, same parameters, no new property."""
        monkeypatch.setattr(bu_cli, "_description_header", lambda: "header")
        params = bu_cli.BROWSER_EXEC_SCHEMA["parameters"]
        assert bu_cli.BROWSER_EXEC_SCHEMA["name"] == "browser_exec"
        assert set(params["properties"]) == {"code", "session", "timeout_s"}
        assert params["required"] == ["code"]

        monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: False)
        assert bu_cli._dynamic_schema_overrides() == {"description": "header" + bu_cli._HELPERS_DIGEST}

        monkeypatch.setattr(bu_cli, "_real_profile_consented", lambda: True)
        consented = bu_cli._dynamic_schema_overrides()
        assert set(consented["parameters"]["properties"]) == {"code", "session", "timeout_s", "local"}
        assert "local" not in params["properties"]  # the module's own schema stays untouched

    def test_local_executor_is_the_default_and_never_runs_code(self):
        """No registration → the core's own path; the marker's execute() is not a transport."""
        executor = executors.get_executor(_ref("instabox"))
        assert isinstance(executor, executors.LocalHarnessExecutor)
        assert executors.is_local_executor(executor) and executors.is_local_executor(None)
        with pytest.raises(RuntimeError):
            executor.execute(None, cancel=executors.CancelToken())

    def test_registration_selects_by_provider_name_only(self, register_executor):
        fake = register_executor("instabox")
        assert executors.get_executor(_ref("instabox")) is fake
        assert executors.get_executor(_ref("INSTABOX ")) is fake  # the name is normalized
        for other in ("browser-use", "browserbase", "local", "", "ws://instabox/cdp/1"):
            assert isinstance(executors.get_executor(_ref(other)), executors.LocalHarnessExecutor), other
        # a URL/key/feature on the ref is never what selects an executor
        assert isinstance(executors.get_executor(_ref("local", key="instabox")),
                          executors.LocalHarnessExecutor)
        with pytest.raises(ValueError):
            executors.register_browser_executor("local", lambda ref: fake)
        with pytest.raises(ValueError):
            executors.register_browser_executor("  ", lambda ref: fake)
        with pytest.raises(TypeError):
            executors.register_browser_executor("other", object())

    def test_exec_request_fields_carry_no_host_env_or_paths(self):
        assert executors.ExecRequest._fields == ("code", "session_ref", "timeout_s", "run_id",
                                                 "workspace_id", "activate", "prelude_applied",
                                                 "code_sha256")
        assert executors.SessionRef._fields == ("key", "provider", "provider_session_id",
                                                "generation", "features", "home_key")
        assert "outcome_unknown" in executors.ExecResult._fields
        assert "artifacts" in executors.ExecResult._fields

    def test_the_new_fields_keep_their_defaults(self):
        """A request/result built the pre-phase-3 way still constructs, and empty means "nothing"."""
        ref = _ref("instabox")
        bare = executors.ExecRequest(code="print(1)", session_ref=ref, timeout_s=5, run_id="r",
                                     workspace_id="w", activate="never", prelude_applied=False)
        assert bare.code_sha256 == ""
        assert executors.ExecResult("", "", 0).artifacts == ()
        assert executors.compute_code_sha256("") == hashlib.sha256(b"").hexdigest()
        assert executors.compute_code_sha256("print(1)") == hashlib.sha256(b"print(1)").hexdigest()

    def test_cancel_token_reports_and_waits_for_cancellation(self):
        token = executors.CancelToken()
        assert token.cancelled is False and token.wait(0.01) is False
        token.cancel()
        assert token.cancelled is True and token.wait(0) is True
        token.cancel()  # idempotent
        assert token.cancelled is True


# ── Session identity ──────────────────────────────────────────────────────────────────────────────

class TestSessionRef:
    def test_session_record_carries_provider_session_id_features_and_generation(self, provider_backend):
        info = bs.get_session_info("t-gen")

        assert info["provider"] == "instabox"
        ref = bs.session_ref("t-gen")
        assert (ref.key, ref.provider, ref.provider_session_id) == ("t-gen", "instabox", "bb-1")
        assert ref.features == frozenset() and ref.generation == 0

        bs_cdp.set_live_cdp_override("http://127.0.0.1:9222")  # /browser connect publishes
        assert bs.session_ref("t-gen").generation == ref.generation + 1

    def test_local_and_unrecorded_sessions_are_the_local_provider(self, provider_backend):
        local = bs._session_record("h", "ws://127.0.0.1:47000/devtools/browser/k", {"local": True})
        assert local["provider"] == "local"
        assert bs.session_ref_for("k", local).features == frozenset({"local"})
        assert bs.session_ref_for("k", {"features": {"local": True}}).provider == "local"
        assert bs.session_ref("never-resolved").provider == "local"

    def test_session_provider_reads_the_record_without_resolving(self, provider_backend):
        """A reader, never a resolver: it answers from the record alone (no session created, nothing
        dialled), and never from URL text — a remote provider publishes a real endpoint too."""
        assert bs.session_provider("never-resolved") == ""
        bs.get_session_info("t-prov")
        assert bs.session_provider("t-prov") == "instabox"
        bs._active_sessions["k-local"] = bs._session_record("h", "ws://127.0.0.1:1/x", {"local": True})
        assert bs.session_provider("k-local") == "local"


# ── Local path is unchanged ───────────────────────────────────────────────────────────────────────

class TestLocalPathUnchanged:
    def test_no_executor_runs_the_local_cli_and_reports_its_output(self, tmp_path, monkeypatch):
        cli = _fake_cli(tmp_path, 'code=$(cat)\necho "got:$code"\n')
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [cli])
        monkeypatch.setattr(bu_cli, "_read_browser_cfg", dict)
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: None)
        monkeypatch.setattr(bs, "get_session_info", lambda key: {
            "cdp_url": f"ws://127.0.0.1:47000/devtools/browser/{key}", "features": {"local": True}})

        result = json.loads(bu_cli.browser_exec('print("hi")'))

        assert result["success"] is True and result["exit_code"] == 0
        assert 'got:print("hi")' in result["output"]

    def test_local_provider_session_still_uses_the_cli(self, tmp_path, monkeypatch, register_executor):
        """A session whose recorded provider is ``local`` is driven by the harness CLI even when
        another provider has an executor registered."""
        fake = register_executor("instabox")
        cli = _fake_cli(tmp_path, 'cat > /dev/null\necho "local ran"\n')
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [cli])
        monkeypatch.setattr(bu_cli, "_read_browser_cfg", dict)
        monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: "")
        monkeypatch.setattr(bs_cloud, "get_cloud_provider", lambda: None)
        monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective",
                            lambda: {"browser": {}})
        monkeypatch.setattr(bs, "_create_chromium_session", lambda key: bs._session_record(
            "h", f"ws://127.0.0.1:47000/devtools/browser/{key}", {"local": True}))

        result = json.loads(bu_cli.browser_exec("print(1)", session="r7k2"))

        assert fake.requests == []
        assert result["output"].strip() == "local ran" and result["session"] == "r7k2"
        assert len(bu_cli._driven_daemons) == 1  # the local harness daemon was tracked

    def test_private_url_sidecar_stays_local_even_for_a_provider_with_an_executor(
            self, tmp_path, monkeypatch, provider_backend, register_executor):
        """A private URL sends the whole call to the hybrid local sidecar: its session record is a
        LOCAL one, so no executor is selected however the cloud provider is named."""
        fake = register_executor("instabox")
        cli = _fake_cli(tmp_path, 'cat > /dev/null\nprintf "%s" "${BU_NAME:-default}"\n')
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [cli])
        monkeypatch.setattr(bs_cdp, "get_cdp_override_raw", lambda: "")
        monkeypatch.setattr(bs_cloud, "auto_local_for_private_urls", lambda: True)

        result = json.loads(bu_cli.browser_exec('new_tab("http://192.168.0.1:9120/login")', task_id="t"))

        assert fake.requests == []
        assert result["success"] is True and result["output"] == "_local_default"


# ── Guards run before the transport ──────────────────────────────────────────────────────────────

class TestGuardsBeforeTheExecutor:
    def test_empty_code_is_refused_before_any_executor(self, provider_backend, register_executor):
        fake = register_executor("instabox")
        assert "No code provided" in json.loads(bu_cli.browser_exec("   "))["error"]
        assert fake.requests == []

    def test_hosted_scope_refusal_comes_first(self, monkeypatch, provider_backend, register_executor):
        fake = register_executor("instabox")
        monkeypatch.setattr("tools.context.hosted_tool_refusal",
                            lambda name: f"{name} is not available to a hosted agent: sandbox only")
        assert "hosted agent" in json.loads(bu_cli.browser_exec("print(1)"))["error"]
        assert fake.requests == []

    def test_blocked_url_is_refused_before_any_executor(self, provider_backend, register_executor):
        fake = register_executor("instabox")
        result = json.loads(bu_cli.browser_exec(
            'new_tab("http://169.254.169.254/latest/meta-data/")', task_id="t-blocked"))
        assert "cloud metadata" in result["error"]
        assert fake.requests == []


# ── Remote transport ─────────────────────────────────────────────────────────────────────────────

class TestRemoteTransport:
    def test_provider_session_runs_on_its_executor_and_never_locally(
            self, monkeypatch, provider_backend, register_executor, _fake_supervisor):
        attached, driven = _fake_supervisor
        fake = register_executor("instabox", result=executors.ExecResult(
            stdout="remote says hi\n", stderr="", exit_code=0,
            created_targets=("tab-2",), current_target="tab-2"))
        local_runs = []
        monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", lambda *a, **k: local_runs.append(a))
        recorded = []
        monkeypatch.setattr(bu_cli, "record_session_created_targets",
                            lambda key, targets, **kw: recorded.append((key, tuple(targets), kw)))

        result = json.loads(bu_cli.browser_exec("print('hi')", task_id="t-remote", timeout_s=30))

        assert result["success"] is True and result["exit_code"] == 0
        assert result["output"] == "remote says hi\n" and result["workspace"].endswith("t-remote")
        assert local_runs == [] and bu_cli._driven_daemons == {}
        request = fake.requests[0]
        assert (request.code, request.timeout_s, request.workspace_id) == ("print('hi')", 30, "t-remote")
        assert request.session_ref.provider == "instabox"
        assert request.session_ref.provider_session_id == "bb-1"
        assert request.run_id and request.prelude_applied is False
        assert recorded == [("t-remote", ("tab-2",),
                             {"cdp_url": "wss://provider.example/cdp/t-remote"})]
        assert driven == ["tab-2"]
        assert ("t-remote", "wss://provider.example/cdp/t-remote") in attached

    def test_result_is_materialized_by_the_core_like_a_local_run(self, provider_backend,
                                                                 register_executor):
        """Redaction, the stderr cap and the exit_code/success shape all come from the core."""
        from agent import redact

        secret = "vault-filled-password-112693"
        fake = register_executor("instabox", result=executors.ExecResult(
            stdout=f"stdout={secret}\n", stderr="boom " * 2000, exit_code=3))
        redact.register_vault_redaction_value(secret)
        try:
            result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-mat"))
        finally:
            redact.clear_vault_redaction_values()

        assert len(fake.requests) == 1
        assert result["success"] is False and result["exit_code"] == 3
        assert secret not in json.dumps(result) and "«redacted-vault-secret»" in result["output"]
        assert result["stderr"].endswith("… (stderr truncated)") and len(result["stderr"]) < 4200
        assert "boom" in result["stderr"]

    def test_a_screenshot_the_executor_delivered_attaches_as_usual(self, tmp_path, monkeypatch,
                                                                    provider_backend, register_executor):
        shot = tmp_path / "shot.png"
        shot.write_bytes(b"\x89PNG fake")
        register_executor("instabox", result=executors.ExecResult(
            stdout="", stderr="", exit_code=0, screenshot_path=str(shot)))
        monkeypatch.setattr("tools.vision_tools._should_use_native_vision_fast_path", lambda: False)

        result = json.loads(bu_cli.browser_exec("print(capture_screenshot())", task_id="t-shot"))

        assert result["screenshot_path"] == str(shot)

    def test_transport_loss_is_outcome_unknown_and_never_reruns_locally(
            self, monkeypatch, provider_backend, register_executor):
        fake = register_executor("instabox", error=RuntimeError("connection reset by peer"))
        local_runs = []
        monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", lambda *a, **k: local_runs.append(a))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-loss"))

        assert result["outcome_unknown"] is True
        assert "connection reset by peer" in result["error"] and "NOT retried locally" in result["error"]
        assert local_runs == [] and bu_cli._driven_daemons == {}
        assert len(fake.requests) == 1  # sent once, never re-sent
        assert fake.cancel_calls == [fake.requests[0].run_id]
        assert fake.tokens[0].cancelled is True

    def test_unknown_outcome_reported_by_the_executor_is_never_rerun_either(
            self, monkeypatch, provider_backend, register_executor):
        fake = register_executor("instabox", result=executors.ExecResult(
            stdout="half", stderr="", exit_code=0, outcome_unknown=True))
        local_runs = []
        monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", lambda *a, **k: local_runs.append(a))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-unknown"))

        assert result["outcome_unknown"] is True and local_runs == []
        assert fake.cancel_calls == [fake.requests[0].run_id]
        assert fake.tokens[0].cancelled is True

    def test_other_providers_keep_the_local_path(self, tmp_path, monkeypatch, provider_backend,
                                                 register_executor):
        """An executor registered for one provider never serves another provider's session."""
        fake = register_executor("instabox")
        provider_backend.name = "browserbase"
        cli = _fake_cli(tmp_path, 'cat > /dev/null\necho "local ran"\n')
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [cli])

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-other"))

        assert fake.requests == []
        assert result["output"].strip() == "local ran"


# ── Session lifecycle ────────────────────────────────────────────────────────────────────────────

class TestExecutorLifecycle:
    def test_teardown_releases_the_session_once(self, provider_backend, register_executor):
        fake = register_executor("instabox")
        bs.get_session_info("t-rel")

        lifecycle.cleanup_single_session("t-rel")

        assert len(fake.releases) == 1
        ref, generation = fake.releases[0]
        assert (ref.key, ref.provider, generation) == ("t-rel", "instabox", ref.generation)
        assert bu_cli._driven_daemons == {}

    def test_cleanup_all_and_the_exit_sweep_release_remote_sessions(self, monkeypatch, provider_backend,
                                                                   register_executor):
        fake = register_executor("instabox")
        monkeypatch.setattr(bs, "_cleanup_done", False)
        monkeypatch.setattr(lifecycle, "reap_orphaned_browser_sessions", lambda: 0)
        bs.get_session_info("t-all")

        lifecycle.cleanup_all_browsers()
        lifecycle.emergency_cleanup_all_sessions()
        lifecycle.emergency_cleanup_all_sessions()  # idempotent

        assert [ref.key for ref, _ in fake.releases] == ["t-all"]

    def test_local_sessions_release_nothing_remote(self, provider_backend, register_executor):
        fake = register_executor("instabox")
        monkeypatch_local = bs._session_record("h", "ws://127.0.0.1:47000/devtools/browser/t-l", {"local": True})
        bs._active_sessions["t-l"] = monkeypatch_local

        lifecycle.cleanup_single_session("t-l")

        assert fake.releases == []
        assert not bs._active_sessions.get("t-l")


# ── The code digest that travels ─────────────────────────────────────────────────────────────────

class TestCodeDigest:
    def test_code_sha256_pins_the_code_as_it_is_sent(self, provider_backend, register_executor):
        fake = register_executor("instabox")

        result = json.loads(bu_cli.browser_exec("print('hi')", task_id="t-sha"))

        assert result["success"] is True
        request = fake.requests[0]
        assert (request.code, request.prelude_applied) == ("print('hi')", False)
        assert request.code_sha256 == hashlib.sha256(request.code.encode("utf-8")).hexdigest()

    def test_code_sha256_covers_the_preamble_the_core_prepends(self, monkeypatch, provider_backend,
                                                               register_executor):
        """The digest is of the FINAL code: the own-tab preamble the core prepends for a named session
        on a shared browser is inside it, so the executor can assert exactly what it received."""
        fake = register_executor("instabox")
        shared = "ws://127.0.0.1:47000/devtools/browser/shared"
        monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: shared)
        monkeypatch.setattr(bs_cloud, "auto_local_for_private_urls", lambda: False)
        bs._active_sessions[bu_cli._backend_cache_key("t-pre", "r7k2")] = bs._session_record(
            "bb", shared, {}, provider="instabox")

        result = json.loads(bu_cli.browser_exec("print(1)", session="r7k2", task_id="t-pre"))

        assert result["success"] is True
        request = fake.requests[0]
        assert request.prelude_applied is True and request.code == bu_cli._OWN_TAB_PREAMBLE + "print(1)"
        assert request.code_sha256 == hashlib.sha256(request.code.encode("utf-8")).hexdigest()
        assert request.code_sha256 != hashlib.sha256(b"print(1)").hexdigest()


# ── A republished endpoint discards a remote result ──────────────────────────────────────────────

class TestStaleGeneration:
    def test_generation_change_during_a_remote_run_discards_the_result(self, monkeypatch, provider_backend,
                                                                       register_executor):
        """/browser connect published a new endpoint while the run was in flight: the output came from
        the browser the profile has left, so it is dropped with ``stale_generation`` — and NOTHING is
        re-run, neither on the other host nor locally."""
        local_runs, recorded = [], []
        monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", lambda *a, **k: local_runs.append(a))
        monkeypatch.setattr(bu_cli, "record_session_created_targets",
                            lambda *a, **k: recorded.append(a))
        fake = register_executor("instabox", result=executors.ExecResult(
            stdout="stale output\n", stderr="", exit_code=0,
            created_targets=("tab-9",), current_target="tab-9"), during=lambda: bs_cdp.set_live_cdp_override(
                "http://127.0.0.1:9222"))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-stale"))

        request = fake.requests[0]
        assert bs_cdp.live_cdp_generation(request.session_ref.home_key) == request.session_ref.generation + 1
        assert result.get("code") == "stale_generation" and "stale_generation" in result["error"]
        assert "output" not in result and "stale output" not in json.dumps(result)
        assert recorded == [] and local_runs == [] and bu_cli._driven_daemons == {}
        assert len(fake.requests) == 1  # sent once: never re-run, there or here

    def test_an_unchanged_generation_keeps_the_result(self, provider_backend, register_executor):
        """The guard only fires on a republish: the ordinary remote run keeps its output."""
        register_executor("instabox", result=executors.ExecResult(
            stdout="fresh output\n", stderr="", exit_code=0))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-fresh"))

        assert result["success"] is True and result["output"] == "fresh output\n"
        assert "stale_generation" not in json.dumps(result)


# ── Artifact refs are materialized, never their bytes ────────────────────────────────────────────

class TestArtifactRefs:
    def test_artifacts_are_listed_in_the_tool_result(self, provider_backend, register_executor):
        register_executor("instabox", result=executors.ExecResult(
            stdout="wrote 2 files\n", stderr="", exit_code=0, artifacts=(
                {"artifact_id": "art_1", "name": "rows.csv", "kind": "file", "mime": "text/csv",
                 "size": 1234, "sha256": "ab" * 32},
                {"artifact_id": "art_2", "name": "shot.png", "kind": "file", "mime": "image/png",
                 "size": 4096, "sha256": "cd" * 32})))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-art"))

        assert result["artifacts"] == ["rows.csv (1234 B, text/csv)", "shot.png (4096 B, image/png)"]
        assert "rows.csv" in json.dumps(result) and "shot.png" in json.dumps(result)
        assert result["output"] == "wrote 2 files\n"  # the stdout stays the stdout
        assert "content_b64" not in json.dumps(result)

    def test_without_artifacts_the_result_text_is_unchanged(self, provider_backend, register_executor):
        """No artifact refs → no artifact field, and the reply is exactly the pre-phase-3 shape."""
        register_executor("instabox", result=executors.ExecResult(
            stdout="remote says hi\n", stderr="", exit_code=0))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-noart"))

        assert "artifacts" not in result
        assert set(result) == {"success", "exit_code", "output", "workspace"}
        assert result["output"] == "remote says hi\n"


# ── A screenshot the executor delivered is the local path's screenshot, byte for byte ─────────────

_PNG_1X1 = base64.b64decode(  # a real (70 B) 1x1 PNG: the multimodal envelope encodes actual bytes
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


class TestScreenshotParity:
    def _shot(self, tmp_path):
        shot = tmp_path / "shot.png"
        shot.write_bytes(_PNG_1X1)
        return str(shot)

    def test_a_delivered_screenshot_attaches_natively_like_a_local_run(self, tmp_path, monkeypatch,
                                                                     provider_backend, register_executor):
        """``ExecResult.screenshot_path`` (a file the plugin already downloaded here) reaches
        ``_native_screenshot_result`` and produces the multimodal envelope a local run produces:
        the reply JSON with its ``screenshot_path``, the image part, and the model-egress summary."""
        shot = self._shot(tmp_path)
        register_executor("instabox", result=executors.ExecResult(
            stdout="remote says hi\n", stderr="", exit_code=0, screenshot_path=shot))
        monkeypatch.setattr("tools.vision_tools._should_use_native_vision_fast_path", lambda: True)

        result = bu_cli.browser_exec("print(capture_screenshot())", task_id="t-shot-native")

        assert isinstance(result, dict) and result["_multimodal"] is True
        assert [part["type"] for part in result["content"]] == ["text", "image_url"]
        assert result["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert result["meta"] == {"screenshot_path": shot, "native_vision": True}
        assert shot in result["text_summary"]
        reply = json.loads(result["text_summary"])
        assert (reply["screenshot_path"], reply["output"], reply["success"]) == (shot, "remote says hi\n", True)

    def test_a_delivered_path_with_no_file_here_falls_back_to_text(self, tmp_path, monkeypatch,
                                                                   provider_backend, register_executor):
        """The executor named a path this host does not have: not a screenshot. The run still
        succeeds, nothing raises, and the reply is the plain text one — no ``screenshot_path`` a
        later image attachment (``agent.terminal_image.tool_image_path``) would chase."""
        missing = str(tmp_path / "gone.png")
        register_executor("instabox", result=executors.ExecResult(
            stdout="remote says hi\n", stderr="", exit_code=0, screenshot_path=missing))
        monkeypatch.setattr("tools.vision_tools._should_use_native_vision_fast_path", lambda: True)

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-shot-missing"))

        assert result["success"] is True and result["output"] == "remote says hi\n"
        assert "screenshot_path" not in result and "meta" not in result
        assert set(result) == {"success", "exit_code", "output", "workspace"}


# ── Target tracking: the executor's own report, never the local harness's ─────────────────────────

class TestTargetTrackingParity:
    def test_the_executors_targets_are_tracked_without_asking_a_local_daemon(
            self, monkeypatch, provider_backend, register_executor, _fake_supervisor):
        """created_targets/current_target of a remote run are recorded exactly as a local run's are
        (``record_session_created_targets`` + ``set_driven_target``) — and the local harness's IPC
        probe is never consulted, because this run started no local daemon. Neither id is echoed in
        the tool result, which is what the local path does too."""
        attached, driven = _fake_supervisor
        local_probes, recorded = [], []
        monkeypatch.setattr(bu_cli, "harness_current_target",
                            lambda env: local_probes.append(env.get("BU_NAME")) or "LOCAL-TAB")
        monkeypatch.setattr(bu_cli, "record_session_created_targets",
                            lambda key, targets, **kw: recorded.append((key, tuple(targets), kw)))
        register_executor("instabox", result=executors.ExecResult(
            stdout="opened two tabs\n", stderr="", exit_code=0,
            created_targets=("T-A", "T-B"), current_target="T-B"))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-tabs"))

        assert local_probes == [] and driven == ["T-B"]
        assert set(attached) == {("t-tabs", "wss://provider.example/cdp/t-tabs")}  # the CDP browser it drove
        assert recorded == [("t-tabs", ("T-A", "T-B"), {"cdp_url": "wss://provider.example/cdp/t-tabs"})]
        assert "T-A" not in json.dumps(result) and "T-B" not in json.dumps(result)
        assert set(result) == {"success", "exit_code", "output", "workspace"}


# ── A provider's own non-CDP scheme is not a CDP endpoint ─────────────────────────────────────────

class TestProviderOwnEndpointScheme:
    def test_no_supervisor_is_attached_to_a_non_cdp_scheme(
            self, monkeypatch, provider_backend, register_executor, _fake_supervisor):
        """A provider that publishes its OWN scheme (no CDP socket hangs off it) gets no supervisor:
        the core spends no discovery probe and no connect attempt on it, and the vault tools keep
        their own ``supervisor_required`` refusal. A real endpoint is a different story — see
        ``TestRemoteSessionRealEndpoint``."""
        attached, driven = _fake_supervisor
        probes = []
        monkeypatch.setattr(bs_cdp, "resolve_cdp_override", lambda url: probes.append(url) or url)
        fake = register_executor("instabox", result=executors.ExecResult(stdout="remote ran\n", stderr="",
                                                                        exit_code=0))
        bs._active_sessions[bu_cli._backend_cache_key("t-exec")] = bs._session_record(
            "bb", "pipe://instabox-1", {}, provider="instabox")

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-exec"))

        assert len(fake.requests) == 1 and result["output"] == "remote ran\n"
        assert list(attached) == [] and driven == [] and probes == []
        assert bs_cdp.is_cdp_endpoint("pipe://instabox-1") is False
        for real in ("ws://127.0.0.1:9222/devtools/browser/x", "wss://gw.example/cdp/1", "http://127.0.0.1:9222",
                     "127.0.0.1:9222"):
            assert bs_cdp.is_cdp_endpoint(real) is True, real
        for other in ("", "   ", "unix:///tmp/cdp.sock", "pipe://hermes"):
            assert bs_cdp.is_cdp_endpoint(other) is False, other


# ── A remote session publishes a REAL CDP endpoint: supervisor, vault and dialogs attach ──────────

class TestRemoteSessionRealEndpoint:
    """The remote executor changes WHERE the Python runs, never the browser: the session publishes
    this host's router URL under its session prefix, so every CDP-side feature attaches to the same
    browser the executor drives."""

    def test_the_published_endpoint_is_a_real_router_url_not_a_scheme(
            self, monkeypatch, provider_backend, register_executor):
        register_executor("instabox")
        probes = []
        monkeypatch.setattr(bs_cdp, "resolve_cdp_override", lambda url: probes.append(url) or url)
        provider_backend.create_session = lambda key: {
            "session_name": "bb_1", "bb_session_id": "bb-1",
            "cdp_url": f"http://127.0.0.1:9224/{key}", "features": {"remote_executor": True}}

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-real-ep"))

        assert result["success"] is True
        record = bs._active_sessions["t-real-ep"]
        assert record["cdp_url"] == "http://127.0.0.1:9224/t-real-ep"
        assert record["provider"] == "instabox"
        assert bs_cdp.is_cdp_endpoint(record["cdp_url"]) is True
        assert "http://127.0.0.1:9224/t-real-ep" in probes  # resolved like any provider endpoint
        assert not record["cdp_url"].startswith("executor://")

    def test_the_supervisor_attaches_and_the_driven_tab_is_recorded(
            self, monkeypatch, provider_backend, register_executor, _fake_supervisor):
        attached, driven = _fake_supervisor
        probes = []

        def resolve(url):
            probes.append(url)
            return url if url.startswith("ws") else f"ws://127.0.0.1:9224/{url.rsplit('/', 1)[-1]}/devtools/browser/x"

        monkeypatch.setattr(bs_cdp, "resolve_cdp_override", resolve)
        provider_backend.create_session = lambda key: {
            "session_name": "bb_1", "bb_session_id": "bb-1",
            "cdp_url": f"http://127.0.0.1:9224/{key}", "features": {"remote_executor": True}}
        fake = register_executor("instabox", result=executors.ExecResult(
            stdout="remote ran\n", stderr="", exit_code=0,
            created_targets=("T-1",), current_target="T-1"))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-real-sup"))

        # the route stayed remote: an http endpoint never diverts the call to the local path
        assert len(fake.requests) == 1 and result["output"] == "remote ran\n"
        assert bu_cli._driven_daemons == {}
        assert ("t-real-sup", "ws://127.0.0.1:9224/t-real-sup/devtools/browser/x") in attached
        assert driven == ["T-1"]

    def test_vault_ensure_supervisor_attaches_for_a_real_session_endpoint(self, monkeypatch, _fake_supervisor):
        """``browser_vault._ensure_supervisor`` used to fail closed on a non-CDP scheme. A remote
        session's real endpoint is dialable, so the on-demand attach succeeds and a fill has its
        secret-capable WebSocket."""
        from tools import browser_vault_tool

        started, sentinel = [], object()

        class _Registry:
            def get(self, task_id):
                return None  # nothing attached yet: the vault attaches on demand

            def get_or_start(self, task_id, cdp_url, **kw):
                started.append((task_id, cdp_url))
                return sentinel

            def stop(self, task_id):
                pass

        monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY", _Registry())
        monkeypatch.setattr(bs_cdp, "resolve_cdp_override",
                            lambda url: f"ws://127.0.0.1:9224/{url.rsplit('/', 1)[-1]}/devtools/browser/x")
        bs._active_sessions["t-vault-on"] = bs._session_record(
            "bb", "http://127.0.0.1:9224/t-vault-on", {"remote_executor": True}, provider="instabox")

        assert browser_vault_tool._ensure_supervisor("t-vault-on") is sentinel
        assert started == [("t-vault-on", "ws://127.0.0.1:9224/t-vault-on/devtools/browser/x")]

        # and a provider's own non-CDP scheme is still refused, with no attach attempt at all
        started.clear()
        bs._active_sessions["t-vault-pipe"] = bs._session_record("bb", "pipe://t-vault-pipe", {},
                                                                 provider="instabox")
        assert browser_vault_tool._ensure_supervisor("t-vault-pipe") is None
        assert started == []

    def test_browser_dialog_answers_through_the_supervisor_of_a_remote_run(
            self, monkeypatch, provider_backend, register_executor):
        from tools import browser_dialog_tool

        answers = []

        class _Sup:
            def set_driven_target(self, target):
                pass

            def respond_to_dialog(self, **kw):
                answers.append(kw)
                return {"ok": True, "dialog": {"type": "alert", "message": "hi"}}

        class _Registry:
            def get_or_start(self, task_id, cdp_url, **kw):
                return _Sup()

            def get(self, task_id):
                return _Sup()

            def stop(self, task_id):
                pass

        monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY", _Registry())
        monkeypatch.setattr(browser_dialog_tool, "SUPERVISOR_REGISTRY", _Registry())
        register_executor("instabox", result=executors.ExecResult(stdout="remote ran\n", stderr="",
                                                                 exit_code=0))

        bu_cli.browser_exec("print(1)", task_id="t-dialog")

        out = json.loads(browser_dialog_tool.browser_dialog(action="accept", task_id="t-dialog"))
        assert out["success"] is True and out["dialog"] == {"type": "alert", "message": "hi"}
        assert answers[0]["action"] == "accept"
        # and the dialog tool (gated exactly like browser_cdp) is offered: a provider serves it
        monkeypatch.setattr(bu_cli, "browser_exec_available", lambda: True)
        monkeypatch.setattr(bs_cdp, "get_cdp_override_raw", lambda: "")
        assert browser_dialog_tool._browser_dialog_check() is True


# ── The registry belongs to one profile and can be taken back ─────────────────────────────────────

_PROFILE_A = "/home/a/.hermes"
_PROFILE_B = "/home/b/.hermes"


class TestProfileScopedRegistry:
    """One process serves several profiles: a registration answers ONLY in the profile that made it,
    and a plugin unload/reload has a handle to take exactly its own registration back."""

    def test_a_registration_answers_only_in_the_profile_that_made_it(self):
        made = executors.register_browser_executor("instabox", lambda ref: "A", home_key=_PROFILE_A)
        try:
            assert executors.get_executor(_ref("instabox", home_key=_PROFILE_A)) == "A"
            assert isinstance(executors.get_executor(_ref("instabox", home_key=_PROFILE_B)),
                              executors.LocalHarnessExecutor)
            assert executors.registered_executors(_PROFILE_A) == {"instabox": made.factory}
            assert executors.registered_executors(_PROFILE_B) == {}
        finally:
            made.unregister()

    def test_an_unkeyed_registration_lives_in_this_processes_profile(self):
        made = executors.register_browser_executor("instabox", lambda ref: "here")
        try:
            assert made.home_key == executors.profile_home_key() and made.home_key
            # a ref that names no real profile key (a placeholder, or none at all) is answered here
            assert executors.get_executor(_ref("instabox")) == "here"
            assert executors.get_executor(_ref("instabox", home_key="")) == "here"
        finally:
            made.unregister()

    def test_unregistering_one_profile_runs_its_closer_and_leaves_the_other(self):
        closed = []
        first = executors.register_browser_executor("instabox", lambda ref: "A", home_key=_PROFILE_A,
                                                    closer=lambda: closed.append("a"))
        second = executors.register_browser_executor("instabox", lambda ref: "B", home_key=_PROFILE_B,
                                                     closer=lambda: closed.append("b"))
        try:
            assert first.unregister() is True
            assert closed == ["a"]                  # the closer freed what the registration held
            assert isinstance(executors.get_executor(_ref("instabox", home_key=_PROFILE_A)),
                              executors.LocalHarnessExecutor)
            assert executors.get_executor(_ref("instabox", home_key=_PROFILE_B)) == "B"
            assert first.unregister() is False and closed == ["a"]   # idempotent, never twice
        finally:
            second.unregister()

    def test_a_stale_handle_never_removes_the_factory_a_reload_installed(self):
        """A teardown racing a reload removes nothing: the reload's factory keeps serving the profile."""
        stale = executors.register_browser_executor("instabox", lambda ref: "old", home_key=_PROFILE_A)
        fresh = executors.register_browser_executor("instabox", lambda ref: "new", home_key=_PROFILE_A)
        try:
            assert executors.get_executor(_ref("instabox", home_key=_PROFILE_A)) == "new"
            assert executors.registered_executors(_PROFILE_A) == {"instabox": fresh.factory}
            assert stale.unregister() is False
            assert executors.get_executor(_ref("instabox", home_key=_PROFILE_A)) == "new"
            assert fresh.unregister() is True
            assert isinstance(executors.get_executor(_ref("instabox", home_key=_PROFILE_A)),
                              executors.LocalHarnessExecutor)
        finally:
            executors.unregister_browser_executor("instabox", home_key=_PROFILE_A)

    def test_a_closer_that_raises_never_leaves_the_registration_behind(self):
        def boom():
            raise RuntimeError("closer exploded")

        made = executors.register_browser_executor("instabox", lambda ref: "A", home_key=_PROFILE_A,
                                                  closer=boom)

        assert made.unregister() is True
        assert isinstance(executors.get_executor(_ref("instabox", home_key=_PROFILE_A)),
                          executors.LocalHarnessExecutor)

    def test_the_registration_object_is_the_identity_of_a_registration(self):
        made = executors.register_browser_executor("instabox", lambda ref: "A", home_key=_PROFILE_A)
        try:
            assert executors.executor_registration(_ref("instabox", home_key=_PROFILE_A)) is made
            assert executors.executor_registration(_ref("instabox", home_key=_PROFILE_B)) is None
            assert executors.executor_registration(_ref("local", home_key=_PROFILE_A)) is None
            assert "closer=no" in repr(made)
            with pytest.raises(TypeError):
                executors.register_browser_executor("instabox", lambda ref: "A", home_key=_PROFILE_A,
                                                    closer="not callable")
            executors.unregister_browser_executor("instabox", home_key=_PROFILE_A)
            assert executors.executor_registration(_ref("instabox", home_key=_PROFILE_A)) is None
        finally:
            executors.unregister_browser_executor("instabox", home_key=_PROFILE_A)


# ── An explicit endpoint owns the session, a stale registration never takes it away ───────────────

class TestExplicitLocalRoute:
    def test_a_cdp_override_wins_over_a_session_cached_for_a_remote_provider(
            self, tmp_path, monkeypatch, provider_backend, register_executor):
        """``/browser connect`` / ``browser.cdp_url`` publish an endpoint; the route resolver then
        short-circuits WITHOUT touching the session cache, so the record cached under this key still
        names the provider that served it before. The executor registered for that name must not take
        the call away from the endpoint the user chose."""
        fake = register_executor("instabox")
        cli = _fake_cli(tmp_path, 'cat > /dev/null\necho "local ran"\n')
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [cli])
        bs.get_session_info("t-override")          # a provider session already cached for this key
        assert bs.session_ref("t-override").provider == "instabox"
        shared = "ws://127.0.0.1:9222/devtools/browser/shared"
        monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: shared)
        monkeypatch.setattr(bs_cdp, "get_cdp_override_raw", lambda: shared)

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-override"))

        assert fake.requests == [] and fake.tokens == []
        assert result["output"].strip() == "local ran"
        assert bu_cli._driven_daemons  # the local harness daemon served it

    def test_an_operator_bu_cdp_url_env_pins_the_call_locally(
            self, tmp_path, monkeypatch, provider_backend, register_executor):
        fake = register_executor("instabox")
        cli = _fake_cli(tmp_path, 'cat > /dev/null\necho "env override ran"\n')
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [cli])
        bs.get_session_info("t-env")
        monkeypatch.setenv("BU_CDP_URL", "ws://127.0.0.1:9222/devtools/browser/env")

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-env"))

        assert fake.requests == [] and result["output"].strip() == "env override ran"

    def test_a_registration_left_by_another_profile_never_takes_this_profiles_call(
            self, tmp_path, monkeypatch, provider_backend):
        """A registration cached for another profile (a reload, a disabled plugin, a stale process)
        is invisible here: the call runs on this host's harness exactly as it would with none."""
        foreign = executors.register_browser_executor("instabox", lambda ref: FakeExecutor(),
                                                      home_key=_PROFILE_B)
        cli = _fake_cli(tmp_path, 'cat > /dev/null\necho "local ran"\n')
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: [cli])

        try:
            result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-foreign"))

            assert result["output"].strip() == "local ran"
            assert isinstance(executors.get_executor(bs.session_ref("t-foreign")),
                              executors.LocalHarnessExecutor)
        finally:
            foreign.unregister()

    def test_a_record_that_routes_locally_is_never_handed_to_an_executor(self):
        """A record whose features say the browser is this host's (local, real profile, CDP override,
        lightpanda, sandbox) is refused even if a provider name somehow matches a registration."""
        for feature in ("local", "real_profile", "cdp_override", "lightpanda", "sandbox"):
            ref = _ref("instabox", features=frozenset({feature}))
            assert bu_cli._explicit_local_route(ref, False), feature
        assert bu_cli._explicit_local_route(_ref("instabox"), True)      # local sidecar
        assert bu_cli._explicit_local_route(_ref("instabox"), False) == ""  # plain provider session


# ── A remote run starts nothing on this host ──────────────────────────────────────────────────────

class TestRemoteNeedsNoLocalHarness:
    def test_a_remote_run_needs_no_cli_no_daemon_and_no_local_scratch_dir(
            self, tmp_path, monkeypatch, provider_backend, register_executor):
        """The remote path owns the run: no harness CLI, no subprocess, no daemon to adopt or stop,
        and no local scratch directory — only the workspace NAME travels to the other host."""
        fake = register_executor("instabox", result=executors.ExecResult(
            stdout="remote ran\n", stderr="", exit_code=0))
        home = tmp_path / "no-hermes-home"
        spoiled = []
        monkeypatch.delenv("BH_AGENT_WORKSPACE", raising=False)
        monkeypatch.setattr(bu_cli, "get_hermes_home", lambda: home)
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: None)   # this host has no harness CLI
        for name in ("_own_harness_daemon", "_own_harness_daemon_until_owned", "stop_driven_daemons",
                     "harness_command", "_run_cli_killing_process_group", "_create_targets_log"):
            monkeypatch.setattr(bu_cli, name,
                                lambda *a, _n=name, **k: spoiled.append(_n))
        monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spoiled.append("subprocess.Popen"))
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: spoiled.append("subprocess.run"))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-no-harness"))

        assert result["success"] is True and result["output"] == "remote ran\n"
        assert len(fake.requests) == 1 and len(fake.tokens) == 1
        assert spoiled == []                      # nothing local was spawned, adopted or stopped
        assert not home.exists()                  # no local workspace/daemon dir was made
        assert bu_cli._driven_daemons == {}
        assert result["workspace"].endswith("t-no-harness")

    def test_a_local_call_still_needs_the_harness_cli(self, provider_backend, monkeypatch):
        """The CLI check moved after the route decision, so the LOCAL path still refuses without it."""
        monkeypatch.setattr(bu_cli, "_find_cli", lambda: None)

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-no-cli"))

        assert "browser-harness is missing" in result["error"]

    def test_a_remote_run_never_attaches_a_screenshot_found_in_this_hosts_tmp(
            self, tmp_path, monkeypatch, provider_backend, register_executor):
        """The sandbox's own ``capture_screenshot()`` names a file over THERE. A same-named file written
        on THIS host during the call is not that screenshot: a remote run's image is only ever the path
        the executor delivered (``ExecResult.screenshot_path``)."""
        mirror = tmp_path / "shot.png"
        mirror.write_bytes(_PNG_1X1)
        written = time.time() + 5
        os.utime(mirror, (written, written))          # looks like it appeared during the call
        register_executor("instabox", result=executors.ExecResult(
            stdout=f"screenshot saved to {mirror}\n", stderr="", exit_code=0))
        monkeypatch.setattr("tools.vision_tools._should_use_native_vision_fast_path", lambda: True)

        result = json.loads(bu_cli.browser_exec("print(capture_screenshot())", task_id="t-tmp-shot"))

        assert result["output"] == f"screenshot saved to {mirror}\n"
        assert "screenshot_path" not in result and "meta" not in result


# ── A refusal before the send is not an unknown outcome ──────────────────────────────────────────

class _RefusedBeforeSend(RuntimeError):
    """The shape the plugin's ExecutorError has when it refused BEFORE ``POST /v1/runs``."""

    run_submit = False
    code = "workspace_incomplete"


class TestRefusalBeforeSend:
    def test_a_run_the_executor_never_sent_is_an_ordinary_error_not_outcome_unknown(
            self, monkeypatch, provider_backend, register_executor):
        """An untransferable workspace (or a refused lease) fails the call before anything was sent:
        the model gets the reason, NOT an "it may already have run" and not a cancel."""
        fake = register_executor("instabox", error=_RefusedBeforeSend(
            "1 file(s) of the agent workspace cannot be transferred (huge.bin (too_large)): nothing was run"))
        local_runs = []
        monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", lambda *a, **k: local_runs.append(a))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-refused"))

        assert result["code"] == "executor_refused"
        assert "huge.bin" in result["error"] and "NOT run" in result["error"]
        assert "outcome_unknown" not in json.dumps(result)
        assert local_runs == [] and bu_cli._driven_daemons == {}
        assert len(fake.requests) == 1                 # sent once, never re-sent
        assert fake.cancel_calls == []                 # nothing was sent, so nothing to cancel
        assert fake.tokens[0].cancelled is False

    def test_a_failure_without_that_marker_is_still_outcome_unknown(
            self, monkeypatch, provider_backend, register_executor):
        """A plain transport error keeps its meaning: the run may have gone out, so it is unknown."""
        fake = register_executor("instabox", error=RuntimeError("connection reset by peer"))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-loss2"))

        assert result["outcome_unknown"] is True
        assert fake.cancel_calls == [fake.requests[0].run_id]


# ── A republished registration discards a result that arrives late ────────────────────────────────

class TestStaleRegistration:
    def test_a_result_that_arrives_after_a_reload_replaced_the_registration_is_discarded(
            self, monkeypatch, provider_backend):
        local_runs, recorded = [], []
        monkeypatch.setattr(bu_cli, "_run_cli_killing_process_group", lambda *a, **k: local_runs.append(a))
        monkeypatch.setattr(bu_cli, "record_session_created_targets", lambda *a, **k: recorded.append(a))

        def reload_registration():
            executors.register_browser_executor("instabox", lambda ref: FakeExecutor())

        first = FakeExecutor(result=executors.ExecResult(
            stdout="output from the old registration\n", stderr="", exit_code=0,
            created_targets=("tab-old",), current_target="tab-old"), during=reload_registration)
        executors.register_browser_executor("instabox", lambda ref: first)
        try:
            result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-reg"))
        finally:
            executors.unregister_browser_executor("instabox")

        assert result["code"] == "stale_registration"
        assert "old registration" not in json.dumps(result)
        assert recorded == [] and local_runs == [] and bu_cli._driven_daemons == {}
        assert len(first.requests) == 1                # sent once: never re-run, there or here

    def test_an_unchanged_registration_keeps_its_result(self, provider_backend, register_executor):
        register_executor("instabox", result=executors.ExecResult(
            stdout="fresh output\n", stderr="", exit_code=0))

        result = json.loads(bu_cli.browser_exec("print(1)", task_id="t-reg-fresh"))

        assert result["success"] is True and result["output"] == "fresh output\n"
        assert "stale_registration" not in json.dumps(result)

