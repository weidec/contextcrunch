from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from contextcrunch.crunch import build_blocks, crunch, estimate_tokens


def make_trace(rounds: int = 24):
    messages = [
        {"role": "system", "content": "You are a careful coding agent. " + "rules " * 30},
        {"role": "user", "content": "Find and fix the bug in the project. " + "context " * 30},
    ]
    for i in range(rounds):
        call_id = f"call_{i}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/module_{i:02d}.py"})}}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": f"{i:4d}: " + "print('some source line') " * 18})
    messages.append({"role": "assistant", "content": "Final answer: fixed the bug and tests passed."})
    return messages


def pairing_ok(messages):
    pending = set()
    for message in messages:
        if message.get("role") == "assistant":
            pending.update(call["id"] for call in message.get("tool_calls", []))
        elif message.get("role") == "tool":
            if message.get("tool_call_id") not in pending:
                return False
            pending.discard(message.get("tool_call_id"))
    return not pending


class ContextCrunchTests(unittest.TestCase):
    def test_no_change_when_within_budget_and_input_not_mutated(self):
        messages = make_trace(4)
        original = json.loads(json.dumps(messages))
        result = crunch(messages, max_tokens=100000)
        self.assertEqual(messages, original)
        self.assertEqual(messages, result.messages)
        self.assertEqual(0, result.dropped_blocks)
        self.assertIsNone(result.marker)
        self.assertTrue(result.within_budget)

    def test_prunes_to_budget_while_preserving_protocol_and_pins(self):
        messages = make_trace(30)
        result = crunch(messages, max_tokens=700, keep_recent=3)
        self.assertTrue(result.within_budget, result.to_dict())
        self.assertLessEqual(result.approx_tokens_after, 700)
        self.assertGreater(result.dropped_blocks, 0)
        self.assertEqual("system", result.messages[0]["role"])
        self.assertEqual("You are a careful coding agent. " + "rules " * 30, result.messages[0]["content"])
        self.assertEqual("system", result.messages[1]["role"])
        self.assertTrue(result.marker and result.marker.startswith("[ContextCrunch omitted"))
        self.assertEqual(result.marker, result.messages[1]["content"])
        self.assertEqual("user", result.messages[2]["role"])
        self.assertEqual(messages[1]["content"], result.messages[2]["content"])
        self.assertTrue(pairing_ok(result.messages))
        self.assertEqual(messages[-1], result.messages[-1])
        self.assertEqual(result.approx_tokens_after, estimate_tokens(result.messages))

    def test_tool_round_blocks_are_atomic(self):
        messages = make_trace(10)
        blocks = build_blocks(messages, keep_recent=1)
        round_blocks = [b for b in blocks if b.kind == "tool_round"]
        self.assertEqual(10, len(round_blocks))
        for block in round_blocks:
            self.assertEqual(2, len(block.indices))
            self.assertEqual("assistant", messages[block.indices[0]]["role"])
            self.assertEqual("tool", messages[block.indices[1]]["role"])
        result = crunch(messages, max_tokens=350, keep_recent=1)
        self.assertTrue(pairing_ok(result.messages))

    def test_impossible_budget_reports_false_but_keeps_protected(self):
        messages = make_trace(5)
        tiny = crunch(messages, max_tokens=1, keep_recent=1)
        self.assertFalse(tiny.within_budget)
        self.assertTrue(pairing_ok(tiny.messages))
        self.assertIn("ContextCrunch omitted", tiny.messages[1]["content"])
        self.assertEqual("user", tiny.messages[2]["role"])

    def test_disable_first_user_pin_and_marker(self):
        messages = make_trace(8)
        result = crunch(messages, max_tokens=300, keep_recent=1, keep_first_user=False, marker=False)
        self.assertIsNone(result.marker)
        self.assertTrue(pairing_ok(result.messages))
        self.assertNotIn("Find and fix the bug in the project. " + "context " * 30, [m.get("content") for m in result.messages])

    def test_invalid_budget_and_messages(self):
        with self.assertRaises(ValueError):
            crunch([], max_tokens=0)
        with self.assertRaises(ValueError):
            crunch([], max_tokens=10, keep_recent=-1)
        with self.assertRaises(ValueError):
            build_blocks(["not a message"])

    def test_cli_writes_pruned_transcript_preserving_metadata(self):
        messages = make_trace(12)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "trace.json"
            src.write_text(json.dumps({"model": "m", "status": "completed", "messages": messages}), encoding="utf-8")
            out = Path(td) / "out" / "pruned.json"
            root = Path(__file__).resolve().parents[1]
            p = subprocess.run([sys.executable, "-m", "contextcrunch", "crunch", str(src), "--max-tokens", "500", "--keep-recent", "2", "--out", str(out)], cwd=str(root), capture_output=True, text=True)
            self.assertEqual(0, p.returncode, p.stderr)
            summary = json.loads(p.stdout)
            self.assertTrue(summary["within_budget"])
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual("m", saved["model"])
            self.assertEqual("completed", saved["status"])
            self.assertTrue(pairing_ok(saved["messages"]))
            self.assertEqual(summary["dropped_messages"], saved["contextcrunch"]["dropped_messages"])


if __name__ == "__main__":
    unittest.main()
