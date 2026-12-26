from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .crunch import crunch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="contextcrunch", description="Protocol-safe transcript pruning for agent context budgets.")
    parser.add_argument("--version", action="version", version=f"contextcrunch {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("crunch", help="prune a transcript JSON object (with messages) or a raw messages list")
    c.add_argument("transcript")
    c.add_argument("--max-tokens", type=int, required=True, help="approximate context budget (characters/4, not exact tokens)")
    c.add_argument("--keep-recent", type=int, default=6, help="always keep this many trailing protocol blocks (default 6)")
    c.add_argument("--keep-first-user", action=argparse.BooleanOptionalAction, default=True)
    c.add_argument("--no-marker", action="store_true", help="do not insert the synthetic omission system message")
    c.add_argument("--out", help="write the pruned transcript (normally required to use the result)")
    args = parser.parse_args(argv)
    try:
        raw: Any = json.loads(Path(args.transcript).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Could not read transcript: {exc}", file=sys.stderr)
        return 2
    try:
        if isinstance(raw, list):
            messages = raw
            wrapper = None
        elif isinstance(raw, dict) and isinstance(raw.get("messages"), list):
            messages = raw["messages"]
            wrapper = raw
        else:
            raise ValueError("transcript must be a messages list or an object containing messages")
        result = crunch(messages, args.max_tokens, args.keep_recent, args.keep_first_user, not args.no_marker)
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    if args.out:
        if wrapper is not None:
            output = dict(wrapper)
            output["messages"] = result.messages
            output["contextcrunch"] = result.to_dict()
        else:
            output = result.messages
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {target}", file=sys.stderr if not sys.stdout.isatty() else sys.stderr)
    return 0 if result.within_budget else 1


if __name__ == "__main__":
    raise SystemExit(main())

