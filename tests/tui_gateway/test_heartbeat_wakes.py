"""A background-process heartbeat is a wake for the model, not a message from the user.

Desktop and the TUI paint every ``prompt.submit`` row as a user bubble unless the backend types it
otherwise, and the process row on the status stack already tells the human the job is running —
so a heartbeat row is ``hidden`` and ``display.background_process_notifications: off`` mutes every
process-driven wake on these surfaces exactly as it does on the messaging gateway.
"""

from __future__ import annotations

import queue
import threading
import time
from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

from tui_gateway import server

HEARTBEAT = {"type": "heartbeat", "session_id": "proc_hb", "seq": 2, "elapsed": 130.0, "interval": 60,
             "command": "npm test", "output": "1 failing\n"}
COMPLETION = {"type": "completion", "session_id": "proc_done", "command": "npm test", "exit_code": 1}
TERMINAL_SUCCESS = {"type": "completion", "session_id": "proc_success", "command": "npm test", "exit_code": 0}
TERMINAL_ERROR = {"type": "completion", "session_id": "proc_error", "command": "npm test", "exit_code": 1,
                  "error": "worker failed"}
DELEGATION = {"type": "async_delegation", "delegation_id": "d1", "session_key": "s", "results": []}


@pytest.fixture
def surface(monkeypatch):
    submits: list = []
    monkeypatch.setattr("tools.async_delegation.claim_event_delivery", lambda evt, consumer: "claimed")
    monkeypatch.setattr("tools.async_delegation.complete_event_delivery", lambda *a, **k: None)
    monkeypatch.setattr(server, "_run_prompt_submit", lambda rid, sid, session, text, **kw: submits.append((text, kw)) or True)
    monkeypatch.setattr(server, "_emit", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_owns_notification_event", lambda sid, session, evt: True)
    return submits


def _session(profile_home=None) -> dict:
    return {"history_lock": threading.RLock(), "running": False, "history": [], "agent": None,
            "profile_home": str(profile_home) if profile_home else None}


def test_a_heartbeat_wake_is_typed_hidden(surface):
    session = _session()
    assert server._notif_claim_turn(session) is True

    server._notif_dispatch_event("sid", session, dict(HEARTBEAT), "beat text")

    ((text, kwargs),) = surface
    assert text == "beat text"
    assert kwargs["display_kind"] == "hidden"


def test_off_mutes_process_wakes_but_subagent_results_still_land(surface, tmp_path):
    """The same ``off`` the messaging gateway honours; a finished ``delegate_task(background=true)``
    is a result the user asked for, never a notification to opt out of."""
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"display": {"background_process_notifications": "off"}}), encoding="utf-8"
    )
    session = _session(tmp_path)
    registry = SimpleNamespace(completion_queue=queue.Queue(), is_completion_consumed=lambda session_id: False)
    completions: list = []

    for evt in (HEARTBEAT, COMPLETION):
        assert server._notif_handle_event("sid", session, dict(evt), set(), registry, lambda e: "t", completions) is True
    assert completions == [] and surface == [], "a muted wake never reaches a turn"
    assert session["running"] is False, "and never keeps the session claimed"

    assert server._notif_handle_event("sid", session, dict(DELEGATION), set(), registry, lambda e: "t", completions) is True
    assert [kw["display_kind"] for _, kw in surface] == ["async_delegation_complete"]


def _deliver(sid, session, event, registry, surface):
    return server._notif_handle_event(sid, session, event, session.setdefault("_notification_emitted", set()),
                                      registry, lambda e: "process output", None)


def test_live_process_heartbeat_wakes_once(surface, monkeypatch):
    from tools.process_registry import ProcessSession, process_registry

    event_queue = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", event_queue)
    running = {}
    monkeypatch.setattr(process_registry, "_running", running)
    proc = ProcessSession(id="live-hb", command="npm test", session_key="s", owner_task_id="s",
                         started_at=time.time(), notify_on_complete=True)
    running[proc.id] = proc
    session = _session()
    registry = SimpleNamespace(completion_queue=event_queue, is_completion_consumed=lambda _sid: False,
                               get=process_registry.get)
    event = {**HEARTBEAT, "session_id": proc.id, "session_key": "s"}
    assert _deliver("sid", session, event, registry, surface) is True
    assert len(surface) == 1 and surface[0][1]["display_kind"] == "hidden"
    assert session["running"] is True
    assert running == {proc.id: proc}
    monkeypatch.setattr(server, "_notif_release_turn", lambda target: (target.update(running=False), target.pop("_notif_turn_claim", None)))
    server._notif_release_turn(session)  # model turn settled before the event is replayed
    assert _deliver("sid", session, dict(event), registry, surface) is True
    assert len(surface) == 1, "an already delivered live heartbeat must not wake twice"
    assert session["running"] is False
    assert running == {proc.id: proc}


def test_stale_heartbeat_after_process_exit_does_not_wake(surface, monkeypatch):
    from tools.process_registry import ProcessSession, process_registry

    event_queue = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", event_queue)
    running = {}
    monkeypatch.setattr(process_registry, "_running", running)
    proc = ProcessSession(id="stale-hb", command="npm test", session_key="s", owner_task_id="s",
                         started_at=time.time(), notify_on_complete=True)
    running[proc.id] = proc
    proc.exited = True
    session = _session()
    registry = SimpleNamespace(completion_queue=event_queue, is_completion_consumed=lambda _sid: False,
                               get=process_registry.get)
    emitted = session.setdefault("_notification_emitted", set())
    event = {**HEARTBEAT, "session_id": proc.id, "session_key": "s"}

    assert server._notif_handle_event("sid", session, event, emitted, registry, lambda e: "process output", None) is True
    assert surface == [] and session["running"] is False, "an exited process heartbeat must not wake the model"
    assert event_queue.empty()
    assert running == {proc.id: proc}


def test_unknown_process_heartbeat_is_suppressed(surface, monkeypatch):
    from tools.process_registry import process_registry

    event_queue = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", event_queue)
    monkeypatch.setattr(process_registry, "_running", {})
    registry = SimpleNamespace(completion_queue=event_queue, is_completion_consumed=lambda _sid: False,
                               get=process_registry.get)
    session = _session()
    event = {**HEARTBEAT, "session_id": "evicted-hb", "session_key": "s"}

    assert _deliver("sid", session, event, registry, surface) is True
    assert surface == [] and session["running"] is False


def test_delivered_marker_suppresses_heartbeat_without_process(surface, monkeypatch):
    from tools.process_registry import process_registry

    event_queue = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", event_queue)
    monkeypatch.setattr(process_registry, "_running", {})
    registry = SimpleNamespace(completion_queue=event_queue, is_completion_consumed=lambda _sid: False,
                               get=process_registry.get)
    event = {**HEARTBEAT, "session_id": "evicted-delivered", "session_key": "s"}
    emitted = {("delivered", *server._notification_event_dedup_key(event))}
    session = _session()

    assert server._notif_handle_event("sid", session, event, emitted, registry, lambda e: "output", None) is True
    assert surface == [] and session["running"] is False


def test_process_exit_after_stale_check_releases_claim(surface, monkeypatch):
    from tools.process_registry import ProcessSession, process_registry

    event_queue = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", event_queue)
    running = {}
    monkeypatch.setattr(process_registry, "_running", running)
    proc = ProcessSession(id="race-hb", command="npm test", session_key="s", owner_task_id="s",
                         started_at=time.time(), notify_on_complete=True)
    running[proc.id] = proc
    session = _session()
    registry = SimpleNamespace(completion_queue=event_queue, is_completion_consumed=lambda _sid: False,
                               get=process_registry.get)
    original = server._notif_heartbeat_obsolete
    calls = 0

    def exits_after_claim(evt, emitted, current_registry):
        nonlocal calls
        calls += 1
        if calls == 1:
            return False
        proc.exited = True
        return original(evt, emitted, current_registry)

    monkeypatch.setattr(server, "_notif_heartbeat_obsolete", exits_after_claim)
    event = {**HEARTBEAT, "session_id": proc.id, "session_key": "s"}
    assert _deliver("sid", session, event, registry, surface) is True
    assert calls == 2
    assert surface == [] and session["running"] is False


def test_terminal_completion_and_error_still_deliver(surface, monkeypatch):
    from tools.process_registry import process_registry

    event_queue = queue.Queue()
    monkeypatch.setattr(process_registry, "completion_queue", event_queue)
    registry = SimpleNamespace(completion_queue=event_queue, is_completion_consumed=lambda _sid: False)
    accepted = []
    monkeypatch.setattr(server, "_notif_submit", lambda *a, **k: accepted.append((a, k)) or True)

    for event in (TERMINAL_SUCCESS, TERMINAL_ERROR):
        session = _session()
        assert server._notif_handle_event("sid", session, dict(event), set(), registry, lambda e: "terminal result", None)
        assert session["running"] is True
    assert len(accepted) == 2, "success and error terminal results each remain deliverable"
