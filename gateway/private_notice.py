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
