"""Frozen synthetic protocol development checks, NOT a SIS efficacy benchmark.

No SIS question, video, prediction or extracted observation is loaded. Gold is
used only after generation for scoring, never in prompts or repair feedback.
The existing Qwen vision server is used without images, not a separate coder.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import requests

from ..store import EventStore
from .sis_data import sha256
from .sis_qa import (
    CODE_MAX_NEW_TOKENS,
    CODE_PROMPT,
    CODE_PROTOCOL_VERSION,
    code_question_prompt,
    episodic_view,
    run_code,
)

CORPUS_VERSION = "synthetic-protocol-dev-v1"


def synthetic_cases():
    def record(index, landmark, action="stationary", relation=None, scene="s0"):
        return {
            "record_id": f"dev_{index}",
            "start_frame": index * 10,
            "end_frame": index * 10 + 9,
            "summary": f"The visible landmark is {landmark}.",
            "landmarks": [landmark],
            "action": action,
            "relative_relations": [relation] if relation else [],
            "uncertain": [],
            "scene_id": scene,
        }

    # Literal specs are intentionally independent of the real benchmark. Balanced A/B/C/D gold.
    specs = [
        (
            "first_landmark",
            [record(0, "bridge"), record(1, "tower"), record(2, "lake")],
            "Which landmark is listed in the earliest record?",
            ["bridge", "tower", "lake", "hangar"],
            "A",
        ),
        (
            "latest_action",
            [record(0, "bridge", "left"), record(1, "tower", "right"), record(2, "lake", "descend")],
            "What action is recorded at the greatest end_frame?",
            ["left", "descend", "right", "stationary"],
            "B",
        ),
        (
            "count_landmark",
            [record(0, "bridge"), record(1, "tower"), record(2, "bridge")],
            "How many records list bridge in landmarks?",
            ["zero", "one", "two", "three"],
            "C",
        ),
        (
            "temporal_predecessor",
            [record(0, "tower"), record(1, "hangar"), record(2, "lighthouse")],
            "Which landmark is in the record immediately before the lighthouse record?",
            ["tower", "lighthouse", "bridge", "hangar"],
            "D",
        ),
        (
            "filtered_action_count",
            [
                record(0, "bridge", "left"),
                record(1, "tower", "right"),
                record(2, "lake", "left"),
                record(3, "hangar", "left"),
            ],
            "How many records with start_frame >= 20 have action left?",
            ["two", "one", "zero", "three"],
            "A",
        ),
        (
            "latest_relation",
            [
                record(0, "bridge", relation="bridge is view-left of tower"),
                record(1, "bridge", relation="bridge is view-right of tower"),
            ],
            "In the latest record, which view-relative side of the tower is the bridge on?",
            ["left", "right", "above", "not specified"],
            "B",
        ),
        (
            "recorded_absence",
            [record(0, "bridge"), record(1, "tower"), record(2, "lake")],
            "Does any provided record list helipad in landmarks?",
            ["yes in all records", "yes in the first record", "no", "yes in the last record"],
            "C",
        ),
        (
            "distinct_landmarks",
            [record(0, "bridge"), record(1, "tower"), record(2, "bridge"), record(3, "lake")],
            "How many distinct landmark names are listed across all records?",
            ["one", "two", "four", "three"],
            "D",
        ),
        (
            "landmark_action_join",
            [record(0, "bridge", "left"), record(1, "tower", "ascend"), record(2, "bridge", "right")],
            "What action is in the latest record that lists bridge?",
            ["right", "left", "ascend", "stationary"],
            "A",
        ),
        (
            "scene_filter",
            [
                record(0, "bridge", scene="s0"),
                record(1, "tower", scene="s0"),
                record(2, "lake", scene="s1"),
                record(3, "hangar", scene="s1"),
            ],
            "Which landmark is in the earliest record whose scene_id is s1?",
            ["bridge", "lake", "tower", "hangar"],
            "B",
        ),
        (
            "latest_matching_time",
            [record(0, "bridge"), record(1, "tower"), record(2, "bridge")],
            "What is the end_frame of the latest record listing bridge?",
            ["9", "19", "29", "39"],
            "C",
        ),
        (
            "ordered_action_pair",
            [record(0, "bridge", "left"), record(1, "tower", "ascend"), record(2, "bridge", "right")],
            "Which ordered action pair occurs in records that list bridge, from earliest to latest?",
            ["right then left", "left then ascend", "ascend then right", "left then right"],
            "D",
        ),
    ]
    return [
        {
            "question_id": f"protocol_dev_{i:02d}",
            "task_type": name,
            "video_name": "synthetic-no-video",
            "records": records,
            "question": question,
            "options": dict(zip("ABCD", options)),
            "answer": answer,
        }
        for i, (name, records, question, options, answer) in enumerate(specs)
    ]


class LoopbackModel:
    def __init__(self, endpoint):
        parsed = urlsplit(endpoint)
        if (
            parsed.scheme != "http"
            or parsed.hostname != "127.0.0.1"
            or parsed.port is None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Only a plain http://127.0.0.1:PORT endpoint is allowed")
        self.endpoint = endpoint
        response = requests.get(endpoint + "/health", timeout=10)
        response.raise_for_status()
        self.health = response.json()
        if self.health.get("kind") != "vision" or not self.health.get("ready"):
            raise ValueError("Use the ready vision model, not a separate code model")

    def generate(self, frames, prompt, max_new_tokens):
        if frames:
            raise ValueError("Synthetic protocol development supplies no video")
        response = requests.post(
            self.endpoint + "/generate",
            json={
                "messages": [{"role": "user", "content": prompt}],
                "max_new_tokens": max_new_tokens,
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()


def summarize(cases, results, config):
    indexed = {r["question_id"]: r for r in results}
    if len(indexed) != len(results) or set(indexed) - {c["question_id"] for c in cases}:
        raise ValueError("Duplicate or foreign development prediction")
    first_valid = final_valid = correct = computational = attempts = 0
    error_counts = Counter()
    for case in cases:
        result = indexed.get(case["question_id"], {})
        traces = result.get("attempts", [])
        first_valid += bool(traces and "execution" in traces[0])
        final_valid += result.get("answer") is not None
        correct += result.get("answer") == case["answer"]
        attempts += len(traces)
        for trace in traces:
            if "diagnostic" in trace:
                error_counts[trace["diagnostic"]["code"]] += 1
        if traces and "execution" in traces[-1]:
            tree = ast.parse(traces[-1]["code"])
            computational += any(isinstance(n, (ast.For, ast.If, ast.IfExp)) for n in ast.walk(tree))
    return {
        "config": config,
        "total": len(cases),
        "completed": len(results),
        "first_pass_valid": first_valid,
        "final_valid": final_valid,
        "invalid_or_missing": len(cases) - final_valid,
        "correct": correct,
        "accuracy": correct / len(cases),
        "attempts": attempts,
        "programs_with_branch_or_loop": computational,
        "errors_by_code": dict(error_counts),
        "gold_distribution": dict(Counter(c["answer"] for c in cases)),
        "input_tokens": sum(r.get("usage", {}).get("input_tokens", 0) for r in results),
        "output_tokens": sum(r.get("usage", {}).get("output_tokens", 0) for r in results),
        "latency_s": sum(r.get("usage", {}).get("latency_s", 0) for r in results),
        "scope": "synthetic development only; not SIS, video perception, held-out efficacy or navigation",
    }


def evaluate(out, model, repairs=1):
    cases = synthetic_cases()
    corpus = "".join(json.dumps(c, sort_keys=True, ensure_ascii=False) + "\n" for c in cases)
    config = {
        "protocol_version": CODE_PROTOCOL_VERSION,
        "corpus_version": CORPUS_VERSION,
        "corpus_sha256": hashlib.sha256(corpus.encode()).hexdigest(),
        "code_prompt_sha256": hashlib.sha256(CODE_PROMPT.encode()).hexdigest(),
        "adapter_sha256": {
            name: sha256(Path(__file__).with_name(name)) for name in ("sis_qa.py", "sis_protocol_dev.py")
        },
        "model_server": {key: model.health.get(key) for key in ("kind", "model", "device")},
        "greedy": True,
        "max_new_tokens": CODE_MAX_NEW_TOKENS,
        "repairs": repairs,
        "input": "synthetic memory, question and options only; no benchmark data or gold",
    }
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Configuration differs; use a fresh output directory")
    corpus_path = out / "cases.jsonl"
    if corpus_path.exists() and corpus_path.read_text() != corpus:
        raise ValueError("Development corpus differs; use a fresh output directory")
    config_path.write_text(json.dumps(config, indent=2))
    corpus_path.write_text(corpus)  # Freeze before any model generation.
    path = out / "predictions.jsonl"
    results = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    summarize(cases, results, config)  # Check resume keys before running.
    done = {r["question_id"] for r in results}
    store = EventStore(out / "memory.sqlite")
    try:
        for case in cases:
            if case["question_id"] in done:
                continue
            view = episodic_view(store, case["question_id"], case["records"])
            shared = view.history(kind="task", limit=100)
            prompt = code_question_prompt(case, shared)
            result = {
                "question_id": case["question_id"],
                "task_type": case["task_type"],
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "memory_content_sha256": hashlib.sha256(
                    json.dumps(shared, sort_keys=True).encode()
                ).hexdigest(),
            }
            try:
                result.update(run_code(model, [], prompt, view, [r["record_id"] for r in shared], repairs))
            except (requests.RequestException, ValueError, KeyError) as exc:
                result.update(answer=None, error=f"{type(exc).__name__}: {exc}", fallback=False)
            results.append(result)
            with path.open("a") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            (out / "summary.json").write_text(json.dumps(summarize(cases, results, config), indent=2))
            print(
                json.dumps(
                    {
                        "question_id": case["question_id"],
                        "answer": result.get("answer"),
                        "attempts": len(result.get("attempts", [])),
                        "error": result.get("error"),
                    }
                ),
                flush=True,
            )
    finally:
        store.close()
    report = summarize(cases, results, config)
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "complete": True,
                **{
                    k: report[k]
                    for k in (
                        "total",
                        "first_pass_valid",
                        "final_valid",
                        "correct",
                        "programs_with_branch_or_loop",
                    )
                },
            }
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8761")
    parser.add_argument("--repairs", type=int, choices=[0, 1, 2], default=1)
    args = parser.parse_args()
    evaluate(args.out, LoopbackModel(args.endpoint), args.repairs)


if __name__ == "__main__":
    main()
