"""Sender-only delivery of background-process notices raised in a shared chat.

A process watcher's notice names a command line and an output tail that belong to the person who
started the job. Posted into a group it shows everyone; where the adapter can address one member
(``send_private_notice`` overridden — Slack ``chat.postEphemeral``) the notice goes to that member
only, and everywhere else (or when the private send fails) it is posted to the chat as before.
``notify_on_complete`` injection is a separate lane and must stay untouched.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run import GatewayRunner
from gateway.session import SessionSource


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _FakeRegistry:
    """Return pre-canned sessions, then None once exhausted."""

    def __init__(self, sessions, consumed=False):
        self._sessions = list(sessions)
        self._consumed = consumed

    def get(self, session_id):
        if self._sessions:
            return self._sessions.pop(0)
        return None

    def is_completion_consumed(self, session_id):
        return self._consumed


class _RecordingAdapter(BasePlatformAdapter):
    """Real adapter contract: public ``send`` recorded, private notices recorded separately.

    ``private_result`` is what an override returns, so a platform that refuses the ephemeral send
    is exercised through the same path a real connector takes.
    """

    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="***"), Platform.SLACK)
        self.sent = []
        self.private = []
        self.private_result = SendResult(success=True, message_id="ephemeral-1")

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append({"chat_id": chat_id, "content": content, "metadata": metadata})
        return SendResult(success=True, message_id="public-1")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "group"}


class _PrivateNoticeAdapter(_RecordingAdapter):
    async def send_private_notice(self, chat_id, user_id, content, reply_to=None, metadata=None):
        self.private.append(
            {"chat_id": chat_id, "user_id": user_id, "content": content, "metadata": metadata})
        return self.private_result


def _build_runner(monkeypatch, tmp_path, adapter) -> GatewayRunner:
    (tmp_path / "config.yaml").write_text(
        "display:\n  background_process_notifications: concise\n", encoding="utf-8")
    import gateway.run as gateway_run
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    runner = GatewayRunner(GatewayConfig())
    runner.adapters[Platform.SLACK] = adapter
    return runner


def _seed_origin(runner, session_key, *, chat_type, chat_id="C123", user_id="U999"):
    """Persist the conversation the watcher routes through (chat_type lives only here)."""
    runner.session_store._entries[session_key] = SimpleNamespace(
        session_id="sess-1",
        origin=SessionSource(
            platform=Platform.SLACK, chat_id=chat_id, chat_type=chat_type,
            user_id=user_id, user_name="requester"))
    return session_key


def _watcher(session_key, *, user_id="U999", notify_on_complete=False):
    """The descriptor ``_register_completion_watcher`` builds: no ``chat_type`` key."""
    return {
        "session_id": "proc_notice",
        "check_interval": 0,
        "session_key": session_key,
        "platform": "slack",
        "chat_id": "C123",
        "user_id": user_id,
        "user_name": "requester",
        "notify_on_complete": notify_on_complete,
    }


@pytest.fixture
def exited_process(monkeypatch):
    import terminal_backends.process_registry as pr_module
    monkeypatch.setattr(pr_module, "process_registry", _FakeRegistry([SimpleNamespace(
        output_buffer="done\n", exited=True, exit_code=0, command="echo done", started_at=None,
    )], consumed=False))

    async def _instant_sleep(*_a, **_kw):
        pass
    monkeypatch.setattr(asyncio, "sleep", _instant_sleep)


# ---------------------------------------------------------------------------
# Delivery: private in a shared chat, public everywhere else
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_group_watcher_notice_goes_privately_to_requester(monkeypatch, tmp_path, exited_process):
    """A group watcher's completion notice is delivered to its requester only."""
    adapter = _PrivateNoticeAdapter()
    runner = _build_runner(monkeypatch, tmp_path, adapter)
    key = _seed_origin(runner, "agent:main:slack:group:C123", chat_type="group")

    await runner._run_process_watcher(_watcher(key))

    assert len(adapter.private) == 1
    notice = adapter.private[0]
    assert notice["chat_id"] == "C123"
    assert notice["user_id"] == "U999"
    assert notice["content"].startswith("✅ Background task finished")
    assert adapter.sent == []


@pytest.mark.asyncio
async def test_dm_watcher_notice_stays_public(monkeypatch, tmp_path, exited_process):
    """A DM is already private: the notice is posted in the chat, never as an ephemeral."""
    adapter = _PrivateNoticeAdapter()
    runner = _build_runner(monkeypatch, tmp_path, adapter)
    key = _seed_origin(runner, "agent:main:slack:dm:C123", chat_type="dm")

    await runner._run_process_watcher(_watcher(key))

    assert [s["chat_id"] for s in adapter.sent] == ["C123"]
    assert adapter.sent[0]["content"].startswith("✅ Background task finished")
    assert adapter.private == []


@pytest.mark.asyncio
async def test_group_notice_is_public_without_a_private_override(monkeypatch, tmp_path):
    """No platform support (base ``send_private_notice`` is a plain send) keeps the public post."""
    adapter = _RecordingAdapter()
    runner = _build_runner(monkeypatch, tmp_path, adapter)
    key = _seed_origin(runner, "agent:main:slack:group:C123", chat_type="group")

    await runner._send_watcher_message("slack", "C123", None, "receipt", _watcher(key))

    assert [s["content"] for s in adapter.sent] == ["receipt"]
    assert adapter.private == []


@pytest.mark.asyncio
async def test_failed_private_notice_falls_back_to_the_chat(monkeypatch, tmp_path):
    """A refused ephemeral send never swallows the notice: it is re-posted publicly."""
    adapter = _PrivateNoticeAdapter()
    adapter.private_result = SendResult(success=False, error="missing_scope")
    runner = _build_runner(monkeypatch, tmp_path, adapter)
    key = _seed_origin(runner, "agent:main:slack:group:C123", chat_type="group")

    await runner._send_watcher_message("slack", "C123", None, "receipt", _watcher(key))

    assert len(adapter.private) == 1
    assert [s["content"] for s in adapter.sent] == ["receipt"]
    # Same route pin on both attempts.
    assert adapter.sent[0]["metadata"] == adapter.private[0]["metadata"]


@pytest.mark.asyncio
async def test_notify_on_complete_still_injects_the_completion_event(
    monkeypatch, tmp_path, exited_process
):
    """The wake lane is untouched: an agent-notify watcher enqueues its completion, privately."""
    adapter = _PrivateNoticeAdapter()
    runner = _build_runner(monkeypatch, tmp_path, adapter)
    runner._enqueue_process_completion_notification = AsyncMock(return_value=True)
    key = _seed_origin(runner, "agent:main:slack:group:C123", chat_type="group")

    await runner._run_process_watcher(_watcher(key, notify_on_complete=True))

    runner._enqueue_process_completion_notification.assert_awaited_once()
    evt = runner._enqueue_process_completion_notification.await_args.args[1]
    assert evt["type"] == "completion"
    assert (evt["chat_id"], evt["user_id"]) == ("C123", "U999")
    # The wake still routes to the group conversation the notice came from (the spawned watcher
    # carries no chat_type; the persisted origin supplies it).
    assert runner._build_process_event_source(evt).chat_type == "group"
    # The injected turn reports the result; no separate receipt is posted beside it.
    assert adapter.private == []
    assert adapter.sent == []
