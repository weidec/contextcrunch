# ContextCrunch

**Drop old context without breaking tool-call pairing.**

ContextCrunch is a deterministic, protocol-safe transcript pruner. When a conversation gets too long, it removes the oldest unpinned blocks until an approximate budget is met while preserving:

- every `system` message;
- the first `user` task message;
- the latest `keep_recent` blocks;
- each assistant message with `tool_calls` **together with all its immediately following tool results**.

No LLM summary, no randomness, no silent mutation of your input.

## Quick start

```bash
python -m contextcrunch crunch transcript.json --max-tokens 8000 --out pruned.json

# always keep 3 trailing blocks, no synthetic marker
python -m contextcrunch crunch transcript.json --max-tokens 8000 --keep-recent 3 --no-marker --out pruned.json
```

Input: a HarnessCraft-style transcript object with `messages`, any object with `messages`, or a raw messages list. Output writes the same wrapper metadata plus `contextcrunch` stats and the pruned `messages`.

The command prints:

```json
{
  "budget": 8000,
  "within_budget": true,
  "approx_tokens_before": 15432,
  "approx_tokens_after": 7860,
  "dropped_blocks": 14,
  "dropped_messages": 28,
  "marker": "[ContextCrunch omitted ...]",
  "note": "approx tokens = ceil(JSON characters / 4); this is not a model tokenizer"
}
```

Exit code is 0 if the result fits the budget, 1 if impossible to fit without removing protected messages, 2 for invalid input.

## Python API

```python
from contextcrunch import crunch

result = crunch(transcript["messages"], max_tokens=8000, keep_recent=6)
transcript["messages"] = result.messages
print(result.to_dict())
```

An omission marker is inserted as a `system` message after the existing leading system messages when anything is dropped. Disable it with `marker=False`.

## Block model

1. Each `system` message is a pinned block.
2. The first `user` message is pinned when `keep_first_user=True` (default).
3. An assistant message with `tool_calls` plus all immediately following `tool` messages whose ids match its calls form one atomic `tool_round` block.
4. Every other message is its own block.
5. The last `keep_recent` blocks are pinned.
6. While the budget is exceeded, the oldest unpinned block is dropped. It never drops a block when the input already fits.

`max_tokens` is a coarse budget using `ceil(JSON characters / 4)`, not exact provider tokenization. Treat it as a deterministic guardrail, not a billing estimate.

## Test it

```bash
python -m unittest discover -s tests -v
```

7 tests cover no-op fits, budget-driven pruning, tool-round atomicity, pinning rules, impossible budgets, marker/first-user options, input immutability and CLI round-trip.

## Limits

ContextCrunch is deletion, not semantic compression: dropped facts cannot influence later answers. It does not tokenize with the target model, summarize, deduplicate, or preserve arbitrary cross-turn references. Raise `keep_recent` or use a real summarizer when recent detail matters. Always validate pruned transcripts with [TraceScope](https://github.com/weidec/tracescope) if your runtime requires strict pairing.

MIT licensed. Part of the HarnessCraft toolkit.

