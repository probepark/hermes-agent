"""A refusal in a shared chat reaches only the sender, when the adapter can address one.

A slash-access denial (``/stop is admin-only here``) and an ``/approve`` / ``/deny`` refusal
(``Only <requester> can answer this approval``) concern one member, but the reply they replace
was posted in the channel. Where the adapter can address one member of a shared chat
(``send_private_notice`` overridden — Slack ``chat.postEphemeral``) the notice goes to that member
alone and the handler returns None (nothing left to post); everywhere else, and when the private
send fails, the same text comes back for the ordinary public reply. The Stop button is the live
case: a member clicking it in a channel must not publish their refusal to everyone.
"""

from unittest.mock import MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session import SessionSource, build_session_key
from tests.gateway.test_slash_access_dispatch import _make_event, _make_runner, _make_source

ADMIN, MEMBER = "111", "999"
GATED = {"allow_admin_from": [ADMIN], "user_allowed_commands": [],
         "group_allow_admin_from": [ADMIN], "group_user_allowed_commands": []}

GROUP = dict(platform=Platform.MATRIX, chat_id="!room:hs", chat_type="group")
DM = dict(platform=Platform.MATRIX, chat_id="!dm:hs", chat_type="dm")


class _Adapter(BasePlatformAdapter):
    """A shared-chat platform that can show one member a notice (never the channel)."""

    def __init__(self, private: str = "ok"):
        super().__init__(PlatformConfig(enabled=True, token="t"), Platform.MATRIX)
        self.sent: list[str] = []
        self.private_sends: list[tuple[str, str, str, dict | None]] = []
        self._private = private

    async def connect(self, *, is_reconnect: bool = False):
        return True

    async def disconnect(self):
        pass

    async def get_chat_info(self, chat_id):
        return {}

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append(content)
        return SendResult(success=True, message_id=f"out-{len(self.sent)}")

    async def send_private_notice(self, chat_id, user_id, content, reply_to=None, metadata=None):
        self.private_sends.append((str(chat_id), str(user_id), content, metadata))
        if self._private == "raise":
            raise RuntimeError("chat.postEphemeral failed")
        return SendResult(success=self._private == "ok", message_id="private-1")


class _PlainAdapter(_Adapter):
    """A platform without a private notice: the base class's override is a plain public send."""

    send_private_notice = BasePlatformAdapter.send_private_notice


def _runner(adapter):
    runner = _make_runner(platform=Platform.MATRIX, platform_extra=dict(GATED))
    runner.adapters[Platform.MATRIX] = adapter
    return runner


def _source(user_id: str, **route) -> SessionSource:
    return _make_source(user_id=user_id, **route)


def _busy(runner, source) -> str:
    key = build_session_key(source)
    runner._running_agents[key] = MagicMock()
    runner._session_state(key).turn.started_ts = 0
    return key


def _stop_event(source) -> MessageEvent:
    return _make_event("/stop", source)


@pytest.mark.asyncio
async def test_a_non_admins_stop_in_a_group_while_busy_is_private():
    """The Stop button case: the clicker hears the refusal, the channel does not."""
    adapter = _Adapter()
    runner = _runner(adapter)
    source = _source(MEMBER, **GROUP)
    _busy(runner, source)

    result = await runner._handle_message(_stop_event(source))

    assert result is None  # delivered privately: nothing left for the adapter to post
    assert adapter.sent == []  # no public reply
    assert len(adapter.private_sends) == 1
    chat_id, user_id, text, _metadata = adapter.private_sends[0]
    assert (chat_id, user_id) == (GROUP["chat_id"], MEMBER)
    assert "⛔" in text and "/stop is admin-only here" in text


@pytest.mark.asyncio
async def test_the_same_refusal_on_the_idle_path_is_private():
    adapter = _Adapter()
    runner = _runner(adapter)
    source = _source(MEMBER, **GROUP)

    result = await runner._handle_message(_stop_event(source))

    assert result is None
    assert adapter.sent == []
    assert [entry[1] for entry in adapter.private_sends] == [MEMBER]


@pytest.mark.asyncio
async def test_a_dm_refusal_stays_the_public_reply():
    """A DM is already private: the ordinary reply carries it, no private send is attempted."""
    adapter = _Adapter()
    runner = _runner(adapter)
    source = _source(MEMBER, **DM)

    result = await runner._handle_message(_stop_event(source))

    assert result is not None and "/stop is admin-only here" in result
    assert adapter.private_sends == []


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_kind", ["no_private_support", "private_raises", "private_fails"])
async def test_without_a_working_private_send_the_refusal_is_public_as_before(adapter_kind):
    adapter = {"no_private_support": _PlainAdapter,
               "private_raises": lambda: _Adapter("raise"),
               "private_fails": lambda: _Adapter("fail")}[adapter_kind]()
    runner = _runner(adapter)
    source = _source(MEMBER, **GROUP)

    result = await runner._handle_message(_stop_event(source))

    assert result is not None and "/stop is admin-only here" in result
    assert adapter.sent == []  # the runner returns the text; the adapter posts it


@pytest.mark.asyncio
async def test_a_group_members_deny_refusal_is_private(tmp_path, monkeypatch):
    """``/deny`` on someone else's approval: the refusal names the requester, so it goes to the
    denier alone rather than telling the room who is asking for what."""
    from approval import gate as approval
    from tests.gateway.test_approval_answer_slash_gate import _raise_approval
    from tests.gateway.test_approval_requester_binding import write_approvers

    approval._gateway_queues.clear()
    write_approvers([ADMIN])  # narrowed: the requester alone may answer this approval
    adapter = _Adapter()
    # The member may run /deny here: the refusal under test is the approval's, not the slash gate's.
    runner = _make_runner(platform=Platform.MATRIX, platform_extra={
        "group_allow_admin_from": [ADMIN], "group_user_allowed_commands": ["deny"]})
    runner.adapters[Platform.MATRIX] = adapter
    source = _source(MEMBER, **GROUP)
    entry = _raise_approval(build_session_key(source), "matrix", requester=ADMIN)
    try:
        result = await runner._handle_message(MessageEvent(
            text="/deny", message_type=MessageType.COMMAND, source=source, message_id="m-deny"))

        assert result is None
        assert adapter.sent == []
        assert len(adapter.private_sends) == 1
        assert "Only Req can answer this approval" in adapter.private_sends[0][2]
        assert entry.result is None  # the refusal answered nothing
    finally:
        approval._gateway_queues.clear()
