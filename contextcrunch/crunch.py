"""Deterministic context pruning for OpenAI-style chat transcripts.

This is a coarse character-based budget tool, not a tokenizer or a summarizer.
It removes the oldest removable blocks until the estimated budget is met.
An assistant message with tool_calls and all immediately following results are
one atomic block, so OpenAI tool_call-id pairing can never be broken by pruning.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Block:
    indices: list[int]
    kind: str
    pinned: bool = False

    @property
    def size(self) -> int:
        return len(self.indices)


@dataclass
class CrunchResult:
    messages: list[dict[str, Any]]
    before_chars: int
    after_chars: int
    approx_tokens_before: int
    approx_tokens_after: int
    dropped_blocks: int
    dropped_messages: int
    dropped_indices: list[int] = field(default_factory=list)
    marker: str | None = None
    within_budget: bool = True
    budget: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "within_budget": self.within_budget,
            "before_chars": self.before_chars,
            "after_chars": self.after_chars,
            "approx_tokens_before": self.approx_tokens_before,
            "approx_tokens_after": self.approx_tokens_after,
            "dropped_blocks": self.dropped_blocks,
            "dropped_messages": self.dropped_messages,
            "dropped_indices": self.dropped_indices,
            "marker": self.marker,
            "note": "approx tokens = ceil(JSON characters / 4); this is not a model tokenizer",
        }


def message_chars(message: dict[str, Any]) -> int:
    return len(json.dumps(message, ensure_ascii=False, separators=(",", ":")))


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return (sum(message_chars(m) for m in messages) + 3) // 4


def build_blocks(messages: list[dict[str, Any]], keep_recent: int = 6, keep_first_user: bool = True) -> list[Block]:
    """Partition a message list into protocol-safe blocks and mark protected blocks."""
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("messages must be a list of objects")
    blocks: list[Block] = []
    i = 0
    first_user_marked = False
    while i < len(messages):
        message = messages[i]
        role = message.get("role")
        if role == "system":
            blocks.append(Block([i], "system", True))
            i += 1
            continue
        if role == "assistant" and message.get("tool_calls"):
            expected = {call.get("id") for call in message.get("tool_calls", []) if isinstance(call, dict) and call.get("id")}
            indices = [i]
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool" and messages[j].get("tool_call_id") in expected:
                expected.discard(messages[j].get("tool_call_id"))
                indices.append(j)
                j += 1
            blocks.append(Block(indices, "tool_round", False))
            i = j
            continue
        pinned = False
        if role == "user" and keep_first_user and not first_user_marked:
            pinned = True
            first_user_marked = True
        blocks.append(Block([i], str(role or "unknown"), pinned))
        i += 1
    if keep_recent > 0:
        for block in blocks[-keep_recent:]:
            block.pinned = True
    return blocks


def crunch(
    messages: list[dict[str, Any]],
    max_tokens: int,
    keep_recent: int = 6,
    keep_first_user: bool = True,
    marker: bool = True,
) -> CrunchResult:
    """Return a pruned copy of messages. The input list is never mutated."""
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if not isinstance(keep_recent, int) or keep_recent < 0:
        raise ValueError("keep_recent must be a non-negative integer")
    original = copy.deepcopy(messages)
    blocks = build_blocks(original, keep_recent, keep_first_user)
    before_tokens = estimate_tokens(original)
    keep_indices = {index for block in blocks for index in block.indices}
    dropped_indices: list[int] = []
    dropped_blocks = 0
    def assemble() -> tuple[list[dict[str, Any]], str | None]:
        kept = [copy.deepcopy(m) for idx, m in enumerate(original) if idx in keep_indices]
        text: str | None = None
        if marker and dropped_blocks:
            text = f"[ContextCrunch omitted {dropped_blocks} older block(s), {len(dropped_indices)} message(s). Original approximate tokens: {before_tokens}. Current budget: {max_tokens}.]"
            insert_at = 0
            while insert_at < len(kept) and kept[insert_at].get("role") == "system":
                insert_at += 1
            kept.insert(insert_at, {"role": "system", "content": text})
        return kept, text

    # Drop the oldest unpinned blocks only until the budget is met. Never drop
    # when the input already fits. Include the omission marker in the budget:
    # dropping until the bare conversation fits can otherwise overshoot again.
    while before_tokens > max_tokens and estimate_tokens(assemble()[0]) > max_tokens:
        candidate = next((b for b in blocks if not b.pinned and set(b.indices) <= keep_indices), None)
        if candidate is None:
            break
        keep_indices -= set(candidate.indices)
        dropped_indices.extend(candidate.indices)
        dropped_blocks += 1
    kept, actual_marker = assemble()
    after = estimate_tokens(kept)
    return CrunchResult(
        messages=kept,
        before_chars=sum(message_chars(m) for m in original),
        after_chars=sum(message_chars(m) for m in kept),
        approx_tokens_before=before_tokens,
        approx_tokens_after=after,
        dropped_blocks=dropped_blocks,
        dropped_messages=len(dropped_indices),
        dropped_indices=sorted(dropped_indices),
        marker=actual_marker,
        within_budget=after <= max_tokens,
        budget=max_tokens,
    )
