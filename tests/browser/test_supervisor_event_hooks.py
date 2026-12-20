"""Extra per-supervisor CDP event handlers (``CDPSupervisor.add_event_handler``).

A plugin that needs an event the supervisor does not track (the InstaBox control POC streams
``Page.screencastFrame``) subscribes ON the instance instead of editing the class-wide
``_EVENT_HANDLERS``. The contract the POC depends on:

* the handler is called as ``handler(supervisor, params, session_id)`` on the supervisor loop;
* a sync handler (returns ``None``) leaves the read loop free to keep reading that same socket;
* an extra handler takes precedence over the class table for its method, and once its remover
  runs the built-in handler answers again;
* ``add_event_handler(method, None)`` unsubscribes, and a stale remover can never drop a newer
  owner's handler.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from browser.supervisor import _SupervisorRegistry
from tests.browser.test_browser_supervisor_capture import _FakeCDP, _wait

FRAME_EVENT = {"method": "Page.screencastFrame", "params": {"data": "AAAA", "sessionId": 7}, "sessionId": "S1"}
NAV_EVENT = {
    "method": "Page.frameNavigated",
    "params": {"frame": {"id": "F1", "url": "https://example.test/"}},
    "sessionId": "S1",
}


def _push(cdp: _FakeCDP, payload: dict) -> None:
    """Send one event frame from the CDP server to the supervisor's socket, in order."""
    asyncio.run_coroutine_threadsafe(cdp.connections[-1].send(json.dumps(payload)), cdp.loop).result(5)


@pytest.fixture
def pair():
    cdp, registry = _FakeCDP(), _SupervisorRegistry()
    sup = registry.get_or_start("fixture", cdp.url, start_timeout=5)
    try:
        yield cdp, registry, sup
    finally:
        registry.stop_all()


def test_extra_handler_receives_the_event_and_its_remover_unsubscribes(pair):
    cdp, registry, sup = pair
    seen: list = []

    def handler(supervisor, params, session_id):
        seen.append((supervisor, params, session_id))
        return None

    remove = sup.add_event_handler("Page.screencastFrame", handler)
    _push(cdp, FRAME_EVENT)
    _wait(lambda: seen)
    assert seen[0][0] is sup
    assert seen[0][1] == FRAME_EVENT["params"]
    assert seen[0][2] == "S1"

    remove()
    handle = registry.capture("fixture")
    _push(cdp, FRAME_EVENT)
    # The round-trip is the ordering fence: everything the server sent before the reply was read.
    assert handle.call("Target.getTargets", timeout=3)["result"]["targetInfos"][0]["targetId"] == "T1"
    assert len(seen) == 1, "the removed handler must not be called again"


def test_a_sync_handler_leaves_the_read_loop_free(pair):
    cdp, registry, sup = pair
    frames: list = []
    sup.add_event_handler("Page.screencastFrame", lambda s, p, sid: frames.append(p["sessionId"]) or None)
    handle = registry.capture("fixture")
    for n in range(3):
        _push(cdp, {"method": "Page.screencastFrame", "params": {"data": "AAAA", "sessionId": n}, "sessionId": "S1"})
    reply = handle.call("Target.getTargets", timeout=3)  # the loop answered while the frames were handled
    assert reply["result"]["targetInfos"][0]["targetId"] == "T1"
    _wait(lambda: len(frames) == 3)
    assert frames == [0, 1, 2]


def test_an_extra_handler_wins_over_the_class_table_until_it_is_removed(pair):
    cdp, _registry, sup = pair
    seen: list = []
    remove = sup.add_event_handler("Page.frameNavigated", lambda s, p, sid: seen.append(p["frame"]["id"]) or None)
    _push(cdp, NAV_EVENT)
    _wait(lambda: seen)
    assert sup.snapshot().frame_tree["top"] is None, "the class handler must not have seen this event"

    remove()
    _push(cdp, NAV_EVENT)
    _wait(lambda: sup.snapshot().frame_tree["top"] is not None)
    assert sup.snapshot().frame_tree["top"]["frame_id"] == "F1"


def test_none_unsubscribes_and_a_stale_remover_cannot_drop_a_newer_handler(pair):
    cdp, registry, sup = pair
    seen: list = []
    handle = registry.capture("fixture")
    sup.add_event_handler("Page.screencastFrame", lambda s, p, sid: seen.append("first") or None)
    sup.add_event_handler("Page.screencastFrame", None)
    _push(cdp, FRAME_EVENT)
    assert handle.call("Target.getTargets", timeout=3)["result"]["targetInfos"][0]["targetId"] == "T1"
    assert seen == []

    stale = sup.add_event_handler("Page.screencastFrame", lambda s, p, sid: seen.append("old") or None)
    newer: list = []
    sup.add_event_handler("Page.screencastFrame", lambda s, p, sid: newer.append("new") or None)
    stale()  # a remover for a handler that is no longer the registered one must do nothing
    _push(cdp, FRAME_EVENT)
    _wait(lambda: newer)
    assert seen == [] and newer == ["new"]
