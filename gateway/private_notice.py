"""Sender-only delivery of system notices raised in a shared chat.

A refusal (``/stop is admin-only here``) or a background-process receipt concerns one person, yet
posting it in a group channel shows it to everyone and leaks what it carries (command lines,
internal paths). Where the adapter can address one member of a shared chat
(``send_private_notice`` overridden — Slack ``chat.postEphemeral``), the notice goes to that
member only; everywhere else, and when the private send fails, the caller posts it as before.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from gateway.platforms.base import BasePlatformAdapter

logger = logging.getLogger(__name__)


def supports_private_notices(adapter: Any) -> bool:
    """Whether *adapter* can show a notice to one member of a shared chat (the base
    ``send_private_notice`` is a plain public send)."""
    return (isinstance(adapter, BasePlatformAdapter)
            and type(adapter).send_private_notice is not BasePlatformAdapter.send_private_notice)


async def send_private_in_shared_chat(
    adapter: Any, *, chat_type: Any, chat_id: Any, user_id: Any, content: str,
    metadata: Optional[dict[str, Any]] = None,
) -> bool:
    """Deliver *content* to *user_id* only when the chat is shared (not a DM) and the platform can
    address one member. True = delivered privately; False = the caller posts publicly as before."""
    if not (chat_type and str(chat_type) != "dm" and chat_id and user_id and content):
        return False
    if not supports_private_notices(adapter):
        return False
    try:
        result = await adapter.send_private_notice(str(chat_id), str(user_id), content, metadata=metadata)
    except Exception:  # a failed private send falls back to the public post
        logger.debug("Private notice failed; falling back to the chat", exc_info=True)
        return False
    return bool(getattr(result, "success", False))


async def reply_to_sender_only(runner: Any, source: Any, text: str) -> Optional[str]:
    """``text`` sent to ``source``'s sender alone in a shared chat, else returned for the caller's
    public reply. WHY: a refusal is the caller's business — the Stop button in a shared channel
    must not post "/stop is admin-only here" to everyone — so it goes to that member only where
    the adapter can address one (Slack ``chat.postEphemeral``), and stays a normal public reply
    everywhere else. None means it was delivered privately: the caller sends nothing more."""
    delivered = await send_private_in_shared_chat(
        runner._delivery_adapter_for(source),
        chat_type=getattr(source, "chat_type", None),
        chat_id=getattr(source, "chat_id", None),
        user_id=getattr(source, "user_id", None),
        content=text,
        metadata=runner._thread_metadata_for_source(source),
    )
    return None if delivered else text


async def send_watcher_notice(
    adapter: Any, source: Any, watcher: dict[str, Any], chat_id: Any, thread_id: Any,
    message_text: str, platform_name: str,
) -> None:
    """Push one background-process notice, privately to the requester in a shared chat where the
    platform can address one member, else to the channel as before.

    An explicit ``private_to`` (work a private turn left running) goes through
    ``send_result_notice`` and never falls back to the channel. Otherwise the notice carries a
    command line and output tail for one person; posted into a group it shows everyone, so a
    shared chat whose platform can address one member (Slack ``chat.postEphemeral``) gets it
    privately, and a DM, unsupported platform or failed private send keeps the public post.
    ``watchers`` from a spawn carry ``user_id`` (``HERMES_SESSION_USER_ID``) but no ``chat_type``
    (``_ROUTING_FIELDS`` has none), so the chat type comes from the persisted origin the same
    event routes through."""
    from gateway.run import _non_conversational_metadata
    from gateway.session_private_reply import send_result_notice
    send_meta = {"thread_id": thread_id} if thread_id else None
    metadata = _non_conversational_metadata(send_meta, platform=platform_name)
    private_to = watcher.get("private_to")
    if not private_to and await send_private_in_shared_chat(
        adapter,
        chat_type=watcher.get("chat_type") or getattr(source, "chat_type", None),
        chat_id=chat_id,
        user_id=watcher.get("user_id") or getattr(source, "user_id", None),
        content=message_text,
        metadata=metadata,
    ):
        return
    await send_result_notice(adapter, source, private_to, chat_id, message_text, metadata=metadata)
