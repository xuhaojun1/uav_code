"""Question/options-only SIS diagnostic using the existing local vision server.

No images, captions, annotations, or answer labels enter the request. This is
not a replacement for the video baseline: it measures answer-option priors on
the identical fixed subset, with separate results and provenance.
"""

import argparse
import json
from pathlib import Path

import requests

from .sis_data import sha256
from .sis_eval import question_prompt
from .sis_qa import extract_answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8761")
    args = parser.parse_args()
    if not args.endpoint.startswith("http://127.0.0.1:"):
        parser.error("This diagnostic permits only a loopback model endpoint")
    health = requests.get(args.endpoint + "/health", timeout=10)
    health.raise_for_status()
    config = {
        "selection_sha256": sha256(args.selection),
        "model_server": health.json(),
        "input": "question/options only, no video or observational memory",
        "greedy": True,
        "max_new_tokens": 128,
        "source_sha256": sha256(Path(__file__)),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Configuration differs; choose a fresh output directory")
    config_path.write_text(json.dumps(config, indent=2))
    path = args.out / "predictions.jsonl"
    results = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    done = {result["question_id"] for result in results}
    rows = [json.loads(line) for line in args.selection.read_text().splitlines() if line.strip()]
    for row in rows:
        if row["question_id"] in done:
            continue
        result = {"question_id": row["question_id"], "task_type": row["task_type"]}
        try:
            response = requests.post(
                args.endpoint + "/generate",
                json={"messages": [{"role": "user", "content": question_prompt(row)}], "max_new_tokens": 128},
                timeout=180,
            )
            response.raise_for_status()
            generated = response.json()
            result.update(
                response=generated["text"], answer=extract_answer(generated["text"]), usage=generated["usage"]
            )
        except (requests.RequestException, ValueError, KeyError) as exc:
            result.update(answer=None, error=f"{type(exc).__name__}: {exc}")
        results.append(result)
        with path.open("a") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(json.dumps(result, ensure_ascii=False), flush=True)
    indexed = {result["question_id"]: result for result in results}
    stats = {}
    for row in rows:
        result = indexed.get(row["question_id"], {})
        entry = stats.setdefault(row["task_type"], {"correct": 0, "total": 0})
        entry["total"] += 1
        entry["correct"] += int(result.get("answer") == row["answer"])
    correct = sum(entry["correct"] for entry in stats.values())
    report = {
        "config": config,
        "total": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "invalid_or_missing": sum(result.get("answer") is None for result in results),
        "per_task": stats,
        "input_tokens": sum(result.get("usage", {}).get("input_tokens", 0) for result in results),
        "output_tokens": sum(result.get("usage", {}).get("output_tokens", 0) for result in results),
        "latency_s": sum(result.get("usage", {}).get("latency_s", 0) for result in results),
    }
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"complete": True, "correct": correct, "total": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
