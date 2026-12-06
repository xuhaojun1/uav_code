"""Answer scoring and evidence-backed code queries for non-metric video memory.

``extract_answer`` follows Self-in-Space's Apache-2.0 official eval parser at
864552e0ba4fe912eb4a24c120b6d233dc223d90 (lora/src/eval/eval.py), with its
unreachable legacy code omitted. No generated program is passed to exec/eval.
"""

from __future__ import annotations

import ast
import math
import re

from ..code_runtime import CodeRuntime, ProgramError
from ..memory import Memory, MemoryView
from .sis_data import MEMORY_TASKS


def extract_answer(response: str) -> str | None:
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return None
    check = text.strip()
    if not check:
        return None
    match = re.match(r"^\(?([A-D])\)?(?:[.:)]|\s*$|\n)", check)
    if match:
        return match.group(1)
    for pattern in [
        r"(?i:answer)\s*(?:(?i:is)|:)\s*\(?([A-D])\b",
        r"答案\s*(?:是|为|：|:)\s*\(?([A-D])\b",
        r"选\s*([A-D])\b",
    ]:
        match = re.search(pattern, check)
        if match:
            return match.group(1)
    match = re.search(r"^\s*\(?([A-D])\)?\s*[.:)]?\s*$", check, re.MULTILINE)
    if match:
        return match.group(1)
    matches = re.findall(r"(?:(?i:option)\s+|\()([A-D])\b", check)
    return matches[-1] if matches else None


def episodic_view(store, episode: str, records: list[dict]) -> MemoryView:
    memory = Memory(store, episode)
    for record in records:
        payload = {**record, "source": "vlm_estimate", "metric_geometry": False}
        # Offline clip-end QA: event time is the sampled frame index, not seconds.
        # This is NOT a streaming latency/availability simulation.
        memory.append("task", record["end_frame"], payload, event_id=f"{episode}:{record['record_id']}")
    return memory.snapshot(max(record["end_frame"] for record in records))


class QACodeRuntime(CodeRuntime):
    """Reuse the bounded AST interpreter with a separate QA output capability."""

    def __init__(self, record_ids):
        super().__init__(max_operations=3000)
        self.record_ids = set(record_ids)
        self.memory_reads = 0

    def assign(self, target, value):
        if isinstance(target, ast.Name) and target.id == "ReturnAnswer":
            raise ProgramError("Reserved output capability")
        return super().assign(target, value)

    def expression(self, node):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "ReturnDecision":
                raise ProgramError("Navigation decisions are disabled in QA")
            if isinstance(node.func, ast.Attribute):
                receiver = self.expression(node.func.value)
                if isinstance(receiver, MemoryView):
                    if node.func.attr not in {"history", "summary"}:
                        raise ProgramError("Video QA permits only history/summary memory reads")
                    self.memory_reads += 1
            if isinstance(node.func, ast.Name) and node.func.id == "ReturnAnswer":
                self.tick()
                if node.keywords or len(node.args) != 2 or self.decision is not None:
                    raise ProgramError("ReturnAnswer(letter, evidence_ids) is required exactly once")
                answer, evidence = [self.expression(arg) for arg in node.args]
                if not isinstance(answer, str) or answer not in {"A", "B", "C", "D"}:
                    raise ProgramError("Answer must be one uppercase option letter")
                if (
                    not isinstance(evidence, list)
                    or not 1 <= len(evidence) <= 10
                    or any(not isinstance(x, str) or x not in self.record_ids for x in evidence)
                ):
                    raise ProgramError("Evidence must cite existing memory record IDs")
                if not self.memory_reads:
                    raise ProgramError("Code must read the provided memory snapshot")
                self.decision = {"kind": "answer", "answer": answer, "evidence_ids": evidence}
                return None
        return super().expression(node)

    def run(self, code, memory):
        self.memory_reads = 0
        result = super().run(code, memory)
        if result["decision"].get("kind") != "answer":
            raise ProgramError("Missing ReturnAnswer")
        result["memory_reads"] = self.memory_reads
        return result


def strip_code(response: str) -> str:
    match = re.search(r"```(?:python)?\s*([\s\S]*?)```", response)
    return match.group(1).strip() if match else response.strip()


def wilson_interval(correct: int, total: int) -> list[float] | None:
    if not total:
        return None
    z, p = 1.96, correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0, center - radius), min(1, center + radius)]


def score_predictions(rows: list[dict], predictions: list[dict]) -> dict:
    gold = {row["question_id"]: row for row in rows}
    indexed = {}
    for result in predictions:
        key = (result["mode"], result["question_id"])
        if key in indexed:
            raise ValueError(f"Duplicate prediction {key}")
        if result["question_id"] not in gold:
            raise ValueError("Prediction is outside the fixed selection")
        indexed[key] = result
    modes = sorted({mode for mode, _ in indexed})
    scores = {}
    for mode in modes:
        # Every scheduled sample, including failures, remains in the denominator.
        eligible = rows if mode == "video_full" else [row for row in rows if row["task_type"] in MEMORY_TASKS]
        stats, correct, failures = {}, 0, 0
        for row in eligible:
            result = indexed.get((mode, row["question_id"]), {})
            answer = result.get("answer")
            hit = answer is not None and answer == row["answer"].upper()
            correct += int(hit)
            failures += int(answer is None)
            entry = stats.setdefault(row["task_type"], {"correct": 0, "total": 0})
            entry["total"] += 1
            entry["correct"] += int(hit)
        scores[mode] = {
            "correct": correct,
            "total": len(eligible),
            "accuracy": correct / len(eligible) if eligible else None,
            "invalid_or_missing": failures,
            "wilson_95": wilson_interval(correct, len(eligible)),
            "per_task": stats,
            "macro_accuracy": sum(x["correct"] / x["total"] for x in stats.values()) / len(stats)
            if stats
            else None,
            "input_tokens": sum(
                x.get("usage", {}).get("input_tokens", 0) for (m, _), x in indexed.items() if m == mode
            ),
            "output_tokens": sum(
                x.get("usage", {}).get("output_tokens", 0) for (m, _), x in indexed.items() if m == mode
            ),
            "latency_s": sum(
                x.get("usage", {}).get("latency_s", 0) for (m, _), x in indexed.items() if m == mode
            ),
        }
    paired = {}
    memory_rows = [row for row in rows if row["task_type"] in MEMORY_TASKS]
    for left in modes:
        for right in modes:
            if left >= right:
                continue
            wins, losses, both, neither = 0, 0, 0, 0
            for row in memory_rows:
                a = indexed.get((left, row["question_id"]), {}).get("answer") == row["answer"]
                b = indexed.get((right, row["question_id"]), {}).get("answer") == row["answer"]
                wins += int(b and not a)
                losses += int(a and not b)
                both += int(a and b)
                neither += int(not a and not b)
            paired[f"{right}_vs_{left}"] = {
                "n": len(memory_rows),
                "wins": wins,
                "losses": losses,
                "both_correct": both,
                "both_wrong": neither,
            }
    return {
        "scores": scores,
        "paired_memory_subset": paired,
        "scope": "smoke only; too small for efficacy claims",
    }
