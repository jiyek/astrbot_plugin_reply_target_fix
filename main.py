"""Point a group reply's @ and quote at the message it is really answering.

AstrBot decorates every outgoing group reply with the sender and the message id
of whatever triggered it.  In a busy group that target is often wrong: the
trigger is a sticker, an "@bot 你怎么看", or a side remark, while the generated
text answers an older message.  The rendered reply then quotes the trigger and
mentions its sender although the text talks about somebody else, which reads as
"the reply landed on the wrong message".

This plugin re-scores three kinds of candidates right before the message leaves
AstrBot -- the current message, the message it quotes, and the recent group
history -- and rewrites the leading ``Reply`` / ``At`` components only when the
evidence is unambiguous.  The decision is local and deterministic: asking a
model for a second opinion costs seconds between generation and delivery.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import deque
from typing import Any
from weakref import WeakValueDictionary

from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star
from astrbot.core.message.components import At, AtAll, Plain, Reply

_PROMPT_MARKER = "【群聊指向｜补充规则】"
_GROUP_PROMPT_RULES = (
    "\n\n"
    + _PROMPT_MARKER
    + "\n"
    + (
        "- 「他/她/它」不一定指第三方：如果上下文在说你的反应、你说过的话、"
        "你对谁的态度，那这个第三人称指的就是你自己。\n"
        "- 回复里的「你/您」只指当前发言人；要回应另一位群友时，写出他的群名片"
        "或 QQ，不要用「他/她」含糊带过。\n"
        "- 一条回复只对一个人说；要同时接两个人的话，用名字分别点明，"
        "或先只回一个人。\n"
        "- 先正面回答最后一条消息。要接更早的话，用「你刚才说……」把那句点出来，"
        "不要不动声色地继续上一轮。\n"
        "- 不要复读你上一轮已经说过的意思；接续要推进，不要原地重讲。\n"
    )
)

_CQ_IMAGE_RE = re.compile(r"\[CQ:image[^\]]*\]")
_CQ_FACE_RE = re.compile(r"\[CQ:face[^\]]*\]")
_CQ_AT_RE = re.compile(r"\[CQ:at,qq=([^\],]+)[^\]]*\]")
_CQ_RE = re.compile(r"\[CQ:[^\]]*\]")
_WHITESPACE_RE = re.compile(r"\s+")
_MATCH_PLACEHOLDERS_RE = re.compile(
    r"\[(?:转发消息|图片|表情|语音|视频|文件|空|引用消息)\]|\[CQ:[^\]]*\]|"
    r"[@＠](?:\d+|all)(?![a-z0-9_])",
    re.I,
)
_MATCH_PLACEHOLDERS_KEEP_MENTIONS_RE = re.compile(
    r"\[(?:转发消息|图片|表情|语音|视频|文件|空|引用消息)\]|\[CQ:[^\]]*\]",
    re.I,
)
_SECOND_PERSON_RE = re.compile(r"[你您妳]")
_MEDIA_WORD_RE = re.compile(r"图|照片|表情|贴纸|语音|视频|封面|这首歌")
_NAME_STOP_WORDS = frozenset(
    {
        "ai",
        "bot",
        "he",
        "her",
        "hi",
        "it",
        "me",
        "no",
        "ok",
        "she",
        "the",
        "yes",
        "you",
        "不要",
        "今天",
        "你好",
        "可以",
        "就是",
        "我们",
        "所以",
        "明天",
        "知道",
        "应该",
        "谢谢",
        "这样",
        "这个",
        "那个",
    }
)
_AT_PREFIX_RE = re.compile(r"[@＠]\s*$")
_POLITE_ADDRESS_PREFIX_RE = re.compile(
    r"(?:你好|谢谢|多谢|请问|辛苦|抱歉|\b(?:hi|hey|hello|dear))\s*[，,]?\s*$",
    re.I,
)
_ADDRESS_END_RE = re.compile(r"^[\s，,：:！!。！？?、]+")
_ADDRESS_CLAUSE_RE = re.compile(
    r"^(?:[你您妳]|请|麻烦|"
    r"帮(?:我|忙|一下|下|个|着|他|她|大家|咱)|"
    r"能不能|可不可以|"
    r"别(?!人|的|处|家|样|致|离|扭)|"
    r"快(?:点|来|去|看|说|发|把|给|走|停|回|帮|睡|休息|起来|过来)|"
    r"来(?:吧|呀|啊|一下|看看|看|听|帮|聊聊|玩|试试|这边|这里)|"
    r"一起)"
)
_SENTENCE_ENDINGS = ("。", "！", "？", "!", "?", "\n")
_SHORT_ADDRESS_CLAUSE_MAX_LEN = 16
_DECISION_SLOT = "_reply_target_fix_decision_slot"
_SEND_WRAPPER = "_reply_target_fix_send_wrapper"
_REPLY_BEFORE_PUNCTUATION = "_reply_target_fix_before_punctuation"

_MAX_LINE_TEXT = 160
_MAX_CURRENT_TEXT = 300
_MAX_REPLY_TEXT = 600
_HISTORY_TTL_SECONDS = 8.0
_HISTORY_TIMEOUT_SECONDS = 3.0
_MEDIA_TYPES = {"image", "face", "record", "video", "file"}
_DEFAULT_MIN_EVIDENCE = 3
_CURRENT_SCORE_MARGIN = 2
_NAME_SCORE = 6
"""Score added when the reply spells out a group member's card or nickname."""
_FUNCTION_CHARS = frozenset(
    "的了是我你他她它不在有这个那就都很吗呢吧啊呀哦嗯么什怎谁哪为以因如果"
    "时候已经还又却而且但与和也没要想会说能可只才从对里过之其让把被给"
)
"""Characters that only carry grammar; a phrase built from them proves nothing."""


def _as_bool(value: Any) -> bool:
    """Coerce an AstrBot config value into a boolean."""
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "off", ""}
    return bool(value)


def _as_int(value: Any, default: int) -> int:
    """Coerce a config value into an int, falling back to ``default``."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into the inclusive ``low``-``high`` range."""
    return max(low, min(high, value))


def _clip(value: Any, limit: int) -> str:
    """Collapse whitespace and truncate a value for matching and logging."""
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        return text[: max(0, limit - 1)].rstrip() + "…"
    return text


def _normalize_for_match(
    value: Any, *, keep_line_breaks: bool = False, keep_mentions: bool = False
) -> str:
    """Normalize case and drop generated message placeholders before scoring."""
    text = str(value or "").casefold()
    placeholder_re = (
        _MATCH_PLACEHOLDERS_KEEP_MENTIONS_RE
        if keep_mentions
        else _MATCH_PLACEHOLDERS_RE
    )
    text = placeholder_re.sub(" ", text)
    if keep_line_breaks:
        return "\n".join(" ".join(line.split()) for line in text.splitlines()).strip()
    return _WHITESPACE_RE.sub(" ", text).strip()


def _current_message_id(event: AstrMessageEvent) -> str:
    return str(getattr(getattr(event, "message_obj", None), "message_id", "") or "")


def _named_addressee(reply_text: str, line: dict[str, Any]) -> bool:
    """Recognize a QQ ID or a name used to address a participant.

    A name that merely starts a sentence and is followed by a comma is not
    enough evidence: ``好好学习，才能进步。`` is an ordinary statement and must
    not retarget the reply at the group member whose card happens to be
    ``好好学习``.  A real vocative needs an explicit address marker or a
    following clause that talks to the addressee.

    Args:
        reply_text: Normalized outgoing reply text.
        line: Candidate history line with ``sender_id`` and ``name``.

    Returns:
        Whether the reply directly addresses that participant.
    """
    sender_id = str(line.get("sender_id") or "")
    if sender_id.isascii() and sender_id.isdecimal():
        for match in re.finditer(
            rf"(?:(?P<explicit>[@＠]\s*|(?<![a-z0-9_])qq号?\s*[:：]?\s*)|(?<![a-z0-9_])){sender_id}(?![a-z0-9_])",
            reply_text,
        ):
            before, after = reply_text[: match.start()], reply_text[match.end() :]
            rest = _ADDRESS_END_RE.sub("", after)
            if not rest.strip():
                # A bare numeric mention or placeholder-only @ is too weak; it
                # may be a counter or an artifact rather than an addressee.
                continue
            if match.group("explicit"):
                return True
            before_stripped = before.rstrip(" \t")
            starts_sentence = not before_stripped or before_stripped.endswith(
                _SENTENCE_ENDINGS
            )
            if not starts_sentence or not _ADDRESS_END_RE.match(after):
                continue
            subclause = re.split(r"[，,。！？!?\n；;]", rest, maxsplit=1)[0].strip()
            if _ADDRESS_CLAUSE_RE.match(subclause) or (
                len(subclause) <= _SHORT_ADDRESS_CLAUSE_MAX_LEN
                and _SECOND_PERSON_RE.search(subclause)
            ):
                return True
    name = _normalize_for_match(line.get("name"))
    if len(name) < 2 or name.isdecimal() or name in _NAME_STOP_WORDS:
        return False
    if not any(char.isalnum() and char not in _FUNCTION_CHARS for char in name):
        return False
    left = r"(?<![a-z0-9_])" if name[0].isascii() and name[0].isalnum() else ""
    right = r"(?![a-z0-9_])" if name[-1].isascii() and name[-1].isalnum() else ""
    for match in re.finditer(left + re.escape(name) + right, reply_text):
        before, after = reply_text[: match.start()], reply_text[match.end() :]
        has_right_boundary = not after or bool(_ADDRESS_END_RE.match(after))
        if _AT_PREFIX_RE.search(before):
            return True
        if has_right_boundary and _POLITE_ADDRESS_PREFIX_RE.search(before):
            return True
        before_stripped = before.rstrip(" \t")
        starts_sentence = not before_stripped or before_stripped.endswith(
            _SENTENCE_ENDINGS
        )
        starts_clause = starts_sentence or before_stripped.endswith(("，", ","))
        if not starts_clause or not has_right_boundary:
            continue
        rest = _ADDRESS_END_RE.sub("", after)
        if not rest.strip():
            # A standalone name or a name followed only by sentence stops is
            # a vocative ("好好学习！"), not a comma-separated clause tail.
            if starts_sentence:
                return True
            continue
        subclause = re.split(r"[，,。！？!?\n；;]", rest, maxsplit=1)[0].strip()
        if _ADDRESS_CLAUSE_RE.match(subclause) or (
            len(subclause) <= _SHORT_ADDRESS_CLAUSE_MAX_LEN
            and _SECOND_PERSON_RE.search(subclause)
        ):
            return True
    return False


def _component_type(component: Any) -> str:
    """Return a lower-case component type name for either enum or string."""
    value = getattr(component, "type", "")
    value = getattr(value, "value", value)
    return str(value or "").lower()


def _onebot_message_text(message: Any) -> str:
    """Render an OneBot v11 message (array or CQ string) as short plain text.

    Args:
        message: OneBot ``message`` field, either a segment list or a string.

    Returns:
        A readable one-line summary such as ``@123 [图片] 你好``.
    """
    if isinstance(message, str):
        text = _CQ_IMAGE_RE.sub("[图片]", message)
        text = _CQ_FACE_RE.sub("[表情]", text)
        text = _CQ_AT_RE.sub(r"@\1", text)
        text = _CQ_RE.sub("", text)
        return _clip(text, _MAX_LINE_TEXT)
    if not isinstance(message, list):
        return ""
    parts: list[str] = []
    for segment in message:
        if not isinstance(segment, dict):
            continue
        seg_type = str(segment.get("type") or "").lower()
        data = segment.get("data") if isinstance(segment.get("data"), dict) else {}
        if seg_type == "text":
            parts.append(str(data.get("text") or ""))
        elif seg_type == "at":
            parts.append(f"@{data.get('qq')}")
        elif seg_type == "image":
            parts.append("[图片]")
        elif seg_type == "face":
            parts.append("[表情]")
        elif seg_type == "record":
            parts.append("[语音]")
        elif seg_type == "video":
            parts.append("[视频]")
        elif seg_type == "forward":
            parts.append("[转发消息]")
        elif seg_type == "reply":
            continue
    return _clip("".join(parts).strip(), _MAX_LINE_TEXT)


def _normalize_history_item(item: Any) -> dict[str, Any] | None:
    """Normalize one ``get_group_msg_history`` entry.

    Args:
        item: A raw OneBot message object.

    Returns:
        A dict with ``sender_id``, ``name``, ``message_id``, ``text`` and
        ``ts``, or ``None`` when the entry has no usable sender.
    """
    if not isinstance(item, dict):
        return None
    sender = item.get("sender") if isinstance(item.get("sender"), dict) else {}
    sender_id = str(item.get("user_id") or sender.get("user_id") or "").strip()
    if not sender_id:
        return None
    name = (
        str(sender.get("card") or "").strip()
        or str(sender.get("nickname") or "").strip()
        or sender_id
    )
    text = _onebot_message_text(item.get("message"))
    if not text:
        text = _clip(item.get("raw_message"), _MAX_LINE_TEXT)
    try:
        ts = float(item.get("time") or 0)
    except (TypeError, ValueError):
        ts = 0.0
    return {
        "sender_id": sender_id,
        "name": name,
        "message_id": str(item.get("message_id") or item.get("id") or "").strip(),
        "text": text,
        "ts": ts,
    }


def _extract_history_messages(payload: Any) -> list[dict[str, Any]]:
    """Extract normalized messages from an OneBot API response.

    Args:
        payload: Raw response returned by ``get_group_msg_history``.

    Returns:
        Normalized messages ordered from oldest to newest.
    """
    if not isinstance(payload, dict):
        return []
    data = payload.get("data")
    items: Any = None
    if isinstance(data, dict):
        items = data.get("messages") or data.get("message")
    elif isinstance(data, list):
        items = data
    if items is None:
        items = payload.get("messages")
    if not isinstance(items, list):
        return []
    records = [
        record
        for record in (_normalize_history_item(item) for item in items)
        if record is not None
    ]
    records.sort(key=lambda record: record.get("ts") or 0.0)
    return records


def _shared_phrase_len(
    reply_text: str, candidate_text: str, min_chars: int = _DEFAULT_MIN_EVIDENCE
) -> int:
    """Return the length of the longest contiguous phrase two texts share.

    Track matching suffixes at their actual positions so unrelated overlapping
    windows cannot be joined into a phrase. Ignore grammatical-only matches.

    Args:
        reply_text: Normalized text the bot is about to send.
        candidate_text: Normalized text of one candidate message.
        min_chars: Minimum length of a shared phrase.

    Returns:
        The length in characters of the longest shared block, or 0.
    """
    if len(reply_text) < min_chars or len(candidate_text) < min_chars:
        return 0
    positions: dict[str, list[int]] = {}
    for index, char in enumerate(candidate_text):
        positions.setdefault(char, []).append(index)
    previous: dict[int, int] = {}
    last_content = -1
    best = 0
    for index, char in enumerate(reply_text):
        if char.isalnum() and char not in _FUNCTION_CHARS:
            last_content = index
        current = {}
        for offset in positions.get(char, []):
            length = previous.get(offset - 1, 0) + 1
            current[offset] = length
            if length >= min_chars and last_content >= index - length + 1:
                best = max(best, length)
        previous = current
    return best


def _pick_target(
    reply_text: str,
    lines: list[dict[str, Any]],
    current_index: int,
    min_chars: int,
    *,
    reply_before_punctuation: str = "",
    reply_addressing_text: str = "",
    debug_scores: list[tuple[int, str, dict[str, Any], int, bool]] | None = None,
) -> dict[str, Any]:
    """Choose the message a reply is answering, or keep the default target.

    Args:
        reply_text: Normalized outgoing text, with line breaks for detecting direct address.
        lines: Candidates with ``sender_id``, ``name``, ``message_id``,
            ``text`` and ``index``.
        current_index: ``index`` of the triggering message.
        min_chars: Minimum shared phrase length that counts as evidence.
        reply_before_punctuation: The same reply with its original sentence stops,
            used only for direct-address matching.
        reply_addressing_text: Text that keeps explicit ``@QQ`` mentions, used
            only for direct-address matching.
        debug_scores: Optional destination for the computed candidate scores.

    Returns:
        A decision dict whose ``action`` is ``keep`` or ``retarget``.
    """
    phrase_text = _WHITESPACE_RE.sub(" ", reply_text)
    addressing_text = reply_addressing_text or reply_text
    scored: list[tuple[int, str, dict[str, Any], int, bool]] = []
    for line in lines:
        text = _normalize_for_match(line.get("text"))
        phrase = _shared_phrase_len(phrase_text, text, min_chars)
        score = phrase if phrase >= min_chars else 0
        name_hit = _named_addressee(addressing_text, line)
        if not name_hit and reply_before_punctuation:
            name_hit = _named_addressee(reply_before_punctuation, line)
        if name_hit:
            score += _NAME_SCORE
        scored.append((score, str(line.get("sender_id") or ""), line, phrase, name_hit))
    if debug_scores is not None:
        debug_scores.extend(scored)
    best = max((item[0] for item in scored), default=0)
    if best <= 0:
        return {"action": "keep", "reason": "no_evidence"}
    winners = [item for item in scored if item[0] == best]
    if len({item[1] for item in winners}) > 1:
        return {"action": "keep", "reason": "ambiguous"}
    if any(int(item[2].get("index") or 0) == current_index for item in winners):
        return {"action": "keep", "reason": "anchored_on_current"}
    current_score = next(
        (item[0] for item in scored if item[2].get("index") == current_index), 0
    )
    if current_score and best - current_score < _CURRENT_SCORE_MARGIN:
        return {"action": "keep", "reason": "current_score_margin"}
    _score, sender_id, line, phrase, name_hit = max(
        winners, key=lambda item: int(item[2].get("index") or 0)
    )
    message_id = str(line.get("message_id") or "")
    if sender_id in {"", "0", "None"} or message_id in {"", "None"}:
        return {"action": "keep", "reason": "target_unresolved"}
    return {
        "action": "retarget",
        "sender_id": sender_id,
        "name": str(line.get("name") or sender_id),
        "message_id": message_id,
        "phrase": phrase,
        "reason": (f"name:{line.get('name')}" if name_hit else f"phrase:{phrase}"),
    }


def _split_leading_header(chain: list[Any]) -> tuple[list[Any], list[Any]]:
    """Split a message chain into leading Reply/At components and the body.

    Args:
        chain: Outgoing message chain, already decorated by AstrBot.

    Returns:
        A ``(header, body)`` tuple; ``header`` may be empty.
    """
    end = 0
    for component in chain:
        if isinstance(component, (Reply, At)):
            end += 1
        else:
            break
    return list(chain[:end]), list(chain[end:])


def _strip_leading_blank(body: list[Any]) -> list[Any]:
    """Remove the separator newline AstrBot adds after a mention."""
    if body and isinstance(body[0], Plain) and (body[0].text or "").startswith("\n"):
        body = list(body)
        body[0] = Plain(text=body[0].text[1:])
        if not body[0].text:
            body = body[1:]
    return body


def _apply_decision(chain: list[Any], decision: dict[str, Any]) -> list[Any]:
    """Rewrite the leading Reply/At components according to ``decision``.

    Args:
        chain: Outgoing message chain.
        decision: Resolution with an ``action`` of ``keep``, ``drop`` or
            ``retarget``; ``mention_mode`` of ``keep`` leaves the @ untouched.

    Returns:
        The original chain when nothing changes, otherwise a new chain.
    """
    action = str(decision.get("action") or "keep")
    if action == "keep" or not chain:
        return chain
    header, body = _split_leading_header(chain)
    if not header:
        return chain
    at_all = [
        component
        for component in header
        if isinstance(component, At) and str(component.qq) == "all"
    ]
    mentions = [
        component
        for component in header
        if isinstance(component, At) and str(component.qq) != "all"
    ]
    # Explicit headers from other plugins must keep their chosen targets.
    current_mid = decision.get("current_message_id")
    current_sender = decision.get("current_sender_id")
    if current_mid is not None and any(
        isinstance(component, Reply) and str(component.id or "") != current_mid
        for component in header
    ):
        return chain
    if current_sender is not None and any(
        str(component.qq) != current_sender for component in mentions
    ):
        return chain
    has_reply = any(isinstance(component, Reply) for component in header)
    if action == "drop":
        new_header: list[Any] = list(at_all)
    else:
        new_header = []
        message_id = str(decision.get("message_id") or "")
        sender_id = str(decision.get("sender_id") or "")
        target_name = str(decision.get("name") or "")
        if has_reply and message_id:
            new_header.append(Reply(id=message_id))
        if decision.get("mention_mode") == "keep":
            new_header.extend(mentions)
        elif mentions and sender_id:
            new_header.append(At(qq=sender_id, name=target_name))
        new_header.extend(at_all)
    if not new_header:
        body = _strip_leading_blank(body)
    updated = [*new_header, *body]
    return updated if updated != chain else chain


class ReplyTargetFixPlugin(Star):
    """Rewrite the @ / quote target of group replies based on meaning."""

    def __init__(self, context: Context, config: AstrBotConfig) -> None:
        super().__init__(context)
        self.config = config or {}
        settings = self.config
        self.enabled = _as_bool(settings.get("enabled", True))
        mode = str(settings.get("target_mode", "semantic") or "").strip().lower()
        self.target_mode = (
            mode if mode in {"semantic", "quoted", "current"} else "semantic"
        )
        when = str(settings.get("when_addressed", "quote_only") or "").strip().lower()
        self.when_addressed = (
            when if when in {"quote_only", "keep", "retarget"} else "quote_only"
        )
        self.resolve_recent_speakers = _as_bool(
            settings.get("resolve_recent_speakers", True)
        )
        self.history_count = int(
            _clamp(_as_int(settings.get("history_count", 15), 15), 5, 50)
        )
        self.max_history_lines = int(
            _clamp(_as_int(settings.get("max_history_lines", 10), 10), 2, 20)
        )
        self.min_evidence_chars = int(
            _clamp(
                _as_int(settings.get("min_evidence_chars"), _DEFAULT_MIN_EVIDENCE), 2, 8
            )
        )
        self.uncertain_action = (
            "drop"
            if str(settings.get("uncertain_action", "drop")).strip().lower() == "drop"
            else "keep"
        )
        self.fix_private = _as_bool(settings.get("fix_private", False))
        self.shadow_mode = _as_bool(settings.get("shadow_mode", False))
        self.debug_scores = _as_bool(settings.get("debug_scores", False))
        self.prompt_rules_enabled = _as_bool(settings.get("prompt_rules_enabled", True))
        self._history_cache: dict[str, tuple[float, list[dict[str, Any]], float]] = {}
        self._history_warned: deque[str] = deque(maxlen=64)
        self._history_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )

    # ------------------------------------------------------------------ hooks

    @filter.on_llm_request(priority=-300000)
    async def add_group_attribution_rules(
        self,
        event: AstrMessageEvent,
        req: Any,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Append pronoun/addressee rules to the group chat system prompt."""
        if not self.enabled or not self.prompt_rules_enabled:
            return
        if event.get_platform_name() != "aiocqhttp":
            return
        try:
            if event.is_private_chat() or not event.get_group_id():
                return
        except Exception:
            return
        prompt = str(getattr(req, "system_prompt", "") or "")
        if _PROMPT_MARKER in prompt:
            return
        try:
            req.system_prompt = prompt + _GROUP_PROMPT_RULES
        except Exception as exc:  # noqa: BLE001 - never break the main request
            logger.debug("[引用目标] 注入人称规则失败: %s", _clip(exc, 160))

    @filter.on_decorating_result(priority=-39999)
    async def capture_reply_punctuation(self, event: AstrMessageEvent) -> None:
        """Preserve sentence stops that Punct Guard can remove between components.

        Args:
            event: The event whose reply is about to be normalized.
        """
        if (
            not self.enabled
            or self.target_mode != "semantic"
            or event.get_platform_name() != "aiocqhttp"
            or event.is_private_chat()
        ):
            return
        result = event.get_result()
        event.set_extra(_REPLY_BEFORE_PUNCTUATION, None)
        if (
            result is not None
            and result.is_llm_result()
            and sum(isinstance(part, Plain) for part in result.chain) > 1
            and "。" in (text := self._reply_text(result))
        ):
            event.set_extra(
                _REPLY_BEFORE_PUNCTUATION,
                (result, _normalize_for_match(text, keep_line_breaks=True)),
            )

    @filter.on_decorating_result(priority=-1000010)
    async def fix_reply_target(self, event: AstrMessageEvent) -> None:
        """Resolve the real addressee and rewrite @/quote before sending."""
        slot: dict[str, Any] = {"decision": None}
        event.set_extra(_DECISION_SLOT, slot)
        if not self.enabled or self.target_mode == "current":
            return
        result = event.get_result()
        if result is None or not result.is_llm_result() or not result.chain:
            return
        if event.get_platform_name() != "aiocqhttp":
            return
        try:
            is_private = event.is_private_chat()
        except Exception:
            return
        if is_private and not self.fix_private:
            return
        if not is_private and not event.get_group_id():
            return
        quoted = next(
            (comp for comp in event.get_messages() if isinstance(comp, Reply)),
            None,
        )
        try:
            decision = await self._decide(event, result, quoted, is_private=is_private)
        except Exception as exc:
            logger.debug("[ReplyTarget] Resolution failed: %s", type(exc).__name__)
            return
        if (
            event.get_extra(_DECISION_SLOT) is not slot
            or event.get_result() is not result
        ):
            return
        if decision.get("action", "keep") == "keep":
            if self.debug_scores:
                logger.info(
                    "[ReplyTarget] Default target kept: %s",
                    decision.get("reason") or "-",
                )
            return
        if self.shadow_mode:
            logger.info(
                "[ReplyTarget] Shadow decision: %s (%s)",
                self._describe_decision(decision),
                decision["reason"],
            )
            return

        decision["current_message_id"] = _current_message_id(event)
        decision["current_sender_id"] = str(event.get_sender_id() or "")
        slot["decision"] = decision
        original_send = event.send
        if original_send is event.get_extra(_SEND_WRAPPER):
            return

        async def send_with_target(*args: Any, **kwargs: Any) -> Any:
            message = args[0] if args else kwargs.get("message")
            chain = getattr(message, "chain", None)
            current_slot = event.get_extra(_DECISION_SLOT) or {}
            pending = current_slot.get("decision")
            applied = False
            if (
                pending
                and isinstance(chain, list)
                and chain
                and isinstance(chain[0], (Reply, At))
            ):
                # The first headed send owns the decision, even if its header is explicitly set.
                current_slot["decision"] = None
                try:
                    updated = _apply_decision(chain, pending)
                    if updated is not chain:
                        message.chain = updated
                        applied = True
                except Exception as exc:
                    logger.debug(
                        "[ReplyTarget] Message rewrite failed: %s", type(exc).__name__
                    )
            outcome = await original_send(*args, **kwargs)
            if applied and outcome is not False:
                logger.info(
                    "[引用目标] %s | Trigger=%s | Reason=%s",
                    self._describe_decision(pending),
                    pending["current_sender_id"] or "-",
                    pending.get("reason") or "-",
                )
            return outcome

        event.send = send_with_target
        event.set_extra(_SEND_WRAPPER, send_with_target)

    # --------------------------------------------------------------- decision

    async def _decide(
        self,
        event: AstrMessageEvent,
        result: Any,
        quoted: Any,
        *,
        is_private: bool = False,
    ) -> dict[str, Any]:
        """Return the resolution decision for the current reply."""
        if self.target_mode == "quoted" or is_private:
            return self._decision_from_quoted(event, quoted)
        reply_text = _normalize_for_match(
            self._reply_text(result), keep_line_breaks=True
        )
        addressing_text = _normalize_for_match(
            self._reply_text(result), keep_line_breaks=True, keep_mentions=True
        )
        before_punctuation = ""
        snapshot = event.get_extra(_REPLY_BEFORE_PUNCTUATION)
        if snapshot and snapshot[0] is result:
            earlier = snapshot[1]
            # Use the saved punctuation only if later hooks left the wording intact.
            if earlier != reply_text and _WHITESPACE_RE.sub(
                "", earlier.replace("。", "")
            ) == _WHITESPACE_RE.sub("", reply_text.replace("。", "")):
                before_punctuation = earlier[:_MAX_REPLY_TEXT]
        if len(reply_text) > _MAX_REPLY_TEXT:
            reply_text = reply_text[: _MAX_REPLY_TEXT - 1].rstrip() + "…"
        if len(addressing_text) > _MAX_REPLY_TEXT:
            addressing_text = addressing_text[: _MAX_REPLY_TEXT - 1].rstrip() + "…"
        if not reply_text:
            return {"action": "keep", "reason": "empty_reply"}
        lines, current_index = await self._prepare_context(event, quoted)
        scores = [] if self.debug_scores else None
        decision = _pick_target(
            reply_text,
            lines,
            current_index,
            self.min_evidence_chars,
            reply_before_punctuation=before_punctuation,
            reply_addressing_text=addressing_text,
            debug_scores=scores,
        )
        if scores is not None:
            logger.info(
                "[ReplyTarget] Candidates: %s",
                self._describe_candidates(scores, current_index),
            )
        if decision.get("action") == "retarget":
            addressed = self._addressed_to_bot(event)
            if addressed and self.when_addressed == "keep":
                return {"action": "keep", "reason": "addressed_keep"}
            if addressed and self.when_addressed == "quote_only":
                decision["mention_mode"] = "keep"
            current_id = _current_message_id(event)
            if current_id and decision.get("message_id") == current_id:
                return {"action": "keep", "reason": "target_is_current"}
            return decision
        if decision.get("reason") in {
            "no_evidence",
            "ambiguous",
            "target_unresolved",
        } and self._is_media_only(event):
            if self._addressed_to_bot(event):
                return {"action": "keep", "reason": "addressed_media"}
            if _SECOND_PERSON_RE.search(reply_text) or _MEDIA_WORD_RE.search(
                reply_text
            ):
                return {"action": "keep", "reason": "replying_to_media"}
            if self.uncertain_action == "drop":
                return {"action": "drop", "reason": "media_only_no_target"}
            return {"action": "keep", "reason": "media_only_keep"}
        return decision

    def _decision_from_quoted(
        self,
        event: AstrMessageEvent,
        quoted: Any,
    ) -> dict[str, Any]:
        """Legacy "always quote the quoted message" behaviour."""
        if quoted is None:
            return {"action": "keep", "reason": "no_quote"}
        sender_id = str(getattr(quoted, "sender_id", "") or "").strip()
        message_id = str(getattr(quoted, "id", "") or "").strip()
        if sender_id.casefold() in {"", "0", "none"} or message_id.casefold() in {
            "",
            "none",
        }:
            return {"action": "keep", "reason": "quote_unresolved"}
        if sender_id == str(event.get_self_id() or ""):
            return {"action": "keep", "reason": "quoted_self"}
        if message_id == _current_message_id(event):
            return {"action": "keep", "reason": "target_is_current"}
        addressed = self._addressed_to_bot(event)
        if addressed and self.when_addressed == "keep":
            return {"action": "keep", "reason": "addressed_keep"}
        return {
            "action": "retarget",
            "sender_id": sender_id,
            "name": str(getattr(quoted, "sender_nickname", "") or ""),
            "message_id": message_id,
            "reason": "quoted_mode",
            "mention_mode": "keep"
            if addressed and self.when_addressed == "quote_only"
            else "retarget",
        }

    # ---------------------------------------------------------------- context

    async def _prepare_context(
        self,
        event: AstrMessageEvent,
        quoted: Any,
    ) -> tuple[list[dict[str, Any]], int]:
        """Build the numbered candidate list used for evidence matching."""
        self_id = str(event.get_self_id() or "")
        current_sender = str(event.get_sender_id() or "")
        current_name = str(event.get_sender_name() or current_sender)
        current_mid = _current_message_id(event)
        history = (
            await self._fetch_group_history(event)
            if self.resolve_recent_speakers
            else []
        )
        # A response cannot answer messages received after its triggering turn.
        current_position = next(
            (
                i
                for i, item in enumerate(history)
                if current_mid and item["message_id"] == current_mid
            ),
            None,
        )
        if current_position is not None:
            history = history[: current_position + 1]
        else:
            current_ts = getattr(event.message_obj, "timestamp", 0)
            if current_ts:
                history = [
                    item
                    for item in history
                    if not item["ts"] or item["ts"] <= current_ts
                ]

        lines: list[dict[str, Any]] = []
        seen: set[str] = set()
        for record in history:
            if record.get("sender_id") == self_id:
                continue
            message_id = record.get("message_id") or ""
            if message_id and message_id in seen:
                continue
            if message_id:
                seen.add(message_id)
            lines.append(
                {
                    "sender_id": record["sender_id"],
                    "name": record["name"],
                    "message_id": message_id,
                    "text": record["text"] or "",
                    "is_current": False,
                }
            )

        current_line = {
            "sender_id": current_sender,
            "name": current_name,
            "message_id": current_mid,
            "text": (
                _clip(event.get_message_str(), _MAX_CURRENT_TEXT)
                or _clip(event.get_message_outline(), _MAX_CURRENT_TEXT)
                or "[空]"
            ),
            "is_current": True,
        }
        matched = next(
            (
                line
                for line in lines
                if current_mid and line["message_id"] == current_mid
            ),
            None,
        )
        if matched is not None:
            matched["is_current"] = True
            matched["text"] = current_line["text"]
        else:
            lines.append(current_line)

        if quoted is not None:
            quoted_id = str(getattr(quoted, "id", "") or "").strip()
            quoted_sender = str(getattr(quoted, "sender_id", "") or "").strip()
            if quoted_id.casefold() in {"", "none"}:
                quoted_id = ""
            known = next(
                (
                    line
                    for line in lines
                    if quoted_id and line["message_id"] == quoted_id
                ),
                None,
            )
            if known is not None:
                known["is_quoted"] = True
            elif (
                quoted_id
                and quoted_sender != self_id
                and quoted_sender.casefold() not in {"", "0", "none"}
            ):
                quoted_text = str(getattr(quoted, "message_str", "") or "")
                if not quoted_text:
                    quoted_text = " ".join(
                        str(getattr(comp, "text", "") or "")
                        for comp in (getattr(quoted, "chain", None) or [])
                    )
                insert_at = next(
                    (
                        index
                        for index, line in enumerate(lines)
                        if line.get("is_current")
                    ),
                    len(lines),
                )
                lines.insert(
                    insert_at,
                    {
                        "sender_id": quoted_sender,
                        "name": str(
                            getattr(quoted, "sender_nickname", "") or quoted_sender
                        ),
                        "message_id": quoted_id,
                        "text": _clip(quoted_text, _MAX_LINE_TEXT) or "[引用消息]",
                        "is_current": False,
                        "is_quoted": True,
                    },
                )

        while len(lines) > self.max_history_lines:
            removable = next(
                (
                    index
                    for index, line in enumerate(lines)
                    if not line.get("is_current") and not line.get("is_quoted")
                ),
                None,
            )
            if removable is None:
                break
            lines.pop(removable)

        for index, line in enumerate(lines, start=1):
            line["index"] = index
        current_index = next(
            index for index, line in enumerate(lines, start=1) if line.get("is_current")
        )
        return lines, current_index

    async def _fetch_group_history(
        self, event: AstrMessageEvent
    ) -> list[dict[str, Any]]:
        """Fetch recent group messages through the OneBot API (cached)."""
        group_id = str(event.get_group_id() or "")
        if not group_id.isdigit():
            return []
        bot = getattr(event, "bot", None)
        call_action = getattr(bot, "call_action", None)
        if not callable(call_action):
            return []
        cache_key = f"{event.get_platform_id()}:{group_id}"
        current_mid = _current_message_id(event)
        async with self._history_locks.setdefault(cache_key, asyncio.Lock()):
            now = time.monotonic()
            fetched_at, previous, retry_at = self._history_cache.get(
                cache_key,
                (float("-inf"), [], 0.0),
            )
            if now < retry_at:
                return previous if now - fetched_at <= _HISTORY_TTL_SECONDS else []
            if now - fetched_at <= _HISTORY_TTL_SECONDS and (
                not current_mid
                or any(item["message_id"] == current_mid for item in previous)
            ):
                return previous

            issue = "empty response"
            try:
                payload = await asyncio.wait_for(
                    call_action(
                        "get_group_msg_history",
                        group_id=int(group_id),
                        count=self.history_count,
                    ),
                    timeout=_HISTORY_TIMEOUT_SECONDS,
                )
                records = _extract_history_messages(payload)
            except Exception as exc:
                records = []
                issue = type(exc).__name__

            now = time.monotonic()
            if len(self._history_cache) >= 32 and cache_key not in self._history_cache:
                oldest = min(
                    self._history_cache,
                    key=lambda key: max(self._history_cache[key][::2]),
                )
                self._history_cache.pop(oldest)
            if records:
                self._history_cache[cache_key] = (now, records, 0.0)
                return records
            if cache_key not in self._history_warned:
                self._history_warned.append(cache_key)
                logger.warning(
                    "[ReplyTarget] Group history unavailable (%s); retrying after cooldown",
                    issue,
                )
            self._history_cache[cache_key] = (
                fetched_at,
                previous,
                now + _HISTORY_TTL_SECONDS,
            )
            return previous if now - fetched_at <= _HISTORY_TTL_SECONDS else []

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _describe_decision(decision: dict[str, Any]) -> str:
        """Render a decision as one short log fragment."""
        if str(decision.get("action") or "") == "drop":
            return "Removed automatic mention and quote"
        name = decision.get("name") or decision.get("sender_id") or "?"
        sender = decision.get("sender_id") or "?"
        message_id = decision.get("message_id") or "?"
        if decision.get("mention_mode") == "keep":
            return f"Quote retargeted to {name} ({sender}), message {message_id}"
        return f"Automatic header retargeted to {name} ({sender}), message {message_id}"

    @staticmethod
    def _describe_candidates(
        scores: list[tuple[int, str, dict[str, Any], int, bool]],
        current_index: int,
    ) -> str:
        """Render every candidate's score for one debug log line."""
        parts: list[str] = []
        for score, sender_id, line, phrase, name_hit in scores:
            mark = "*" if int(line.get("index") or 0) == current_index else ""
            parts.append(
                f"{mark}{line.get('index')}.{line.get('name')}"
                f"({sender_id}) score={score} phrase={phrase} named={int(name_hit)}"
            )
        return " || ".join(parts)

    @staticmethod
    def _reply_text(result: Any) -> str:
        """Return the plain text the bot is about to send."""
        try:
            return str(result.get_plain_text() or "").strip()
        except Exception:  # noqa: BLE001 - optional helper
            return ""

    @staticmethod
    def _is_media_only(event: AstrMessageEvent) -> bool:
        """Return whether the inbound message is media without real text."""
        has_media = any(
            _component_type(component) in _MEDIA_TYPES
            for component in event.get_messages()
        )
        if not has_media:
            return False
        return not _normalize_for_match(event.get_message_str())

    @staticmethod
    def _addressed_to_bot(event: AstrMessageEvent) -> bool:
        """Return whether the inbound message explicitly mentions the bot.

        Only a real ``@bot`` or a quote of one of the bot's own messages
        counts.  ``is_at_or_wake_command`` is deliberately ignored: the
        companion plugin also sets it for conversation follow-ups, which are
        exactly the turns whose default mention target is often wrong.
        """
        self_id = str(event.get_self_id() or "")
        for component in event.get_messages():
            if isinstance(component, AtAll):
                continue
            if isinstance(component, At):
                if self_id and str(component.qq) == self_id:
                    return True
            elif isinstance(component, Reply):
                sender = str(getattr(component, "sender_id", "") or "")
                if self_id and sender == self_id:
                    return True
        return False


__all__ = ["ReplyTargetFixPlugin"]
