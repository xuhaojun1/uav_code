"""Pinned, checksum-verified SIS-Bench smoke data from the authors' mirror.

Only selected videos are downloaded. Annotation answers are kept outside the
perception pipeline and removed by ``public_question`` before model prompting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import urlencode

import requests

DATASET = "choucisan/SIS-Bench"
REVISION = "a7daaaea78a0569ee5bdccccc7ee5ac2ce199edc"
ANNOTATION_SHA256 = "891a3ef8e70e7f2d7ba0609425e726b594b77c7cc312fe42b842c288c43030ba"
SOURCE_COMMIT = "864552e0ba4fe912eb4a24c120b6d233dc223d90"
MEMORY_TASKS = frozenset(
    {
        "landmark_recall",
        "landmark_appearance_order",
        "positional_relationship",
        "action_recall",
        "action_sequence",
    }
)
API = f"https://modelscope.cn/api/v1/datasets/{DATASET}/repo"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative(path: str) -> Path:
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts or "\\" in path:
        raise ValueError(f"Unsafe dataset path: {path!r}")
    return Path(*relative.parts)


def public_question(row: dict) -> dict:
    # Explicit whitelist: do not pass answer, answer_label, or future gold fields.
    return {key: row[key] for key in ("question_id", "question", "options", "task_type", "video_name")}


def stratified_sample(rows: list[dict], per_task=2, seed=20261206) -> list[dict]:
    if per_task < 1:
        raise ValueError("per_task must be positive")
    groups = {}
    seen = set()
    for row in rows:
        qid = row["question_id"]
        if qid in seen:
            raise ValueError(f"Duplicate question ID: {qid}")
        seen.add(qid)
        groups.setdefault(row["task_type"], []).append(row)
    selected = []
    for task, group in sorted(groups.items()):
        key = lambda row: hashlib.sha256(f"{seed}:{row['question_id']}".encode()).hexdigest()
        selected.extend(sorted(group, key=key)[:per_task])
    return selected


def download_file(path: str, destination: Path, expected_hash: str, max_bytes: int) -> dict:
    safe_relative(path)
    if destination.is_file() and sha256(destination) == expected_hash:
        return {"path": path, "size": destination.stat().st_size, "sha256": expected_hash, "cached": True}
    if destination.exists():
        raise ValueError(f"Existing file has a different checksum; left intact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + ".part")
    url = API + "?" + urlencode({"Source": "SDK", "Revision": REVISION, "FilePath": path, "View": False})
    digest, size = hashlib.sha256(), 0
    with requests.get(url, stream=True, timeout=(20, 90)) as response:
        response.raise_for_status()
        if int(response.headers.get("Content-Length", 0)) > max_bytes:
            raise ValueError(f"Download exceeds budget: {path}")
        with part.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValueError(f"Download exceeds budget: {path}")
                    digest.update(chunk)
                    handle.write(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"Checksum mismatch for {path}; partial file not promoted")
    part.rename(destination)
    return {"path": path, "size": size, "sha256": expected_hash, "cached": False}


def list_directory(directory: str) -> list[dict]:
    result, page = [], 1
    while True:
        response = requests.get(
            API + "/tree",
            params={"Revision": REVISION, "Root": directory, "PageNumber": page, "PageSize": 100},
            timeout=(20, 45),
        )
        response.raise_for_status()
        body = response.json()
        if body.get("Code") != 200:
            raise ValueError(f"Dataset listing failed: {body.get('Message')}")
        files = body["Data"]["Files"]
        result.extend(files)
        total = body["Data"].get("TotalCount", body.get("TotalCount", len(files)))
        if len(result) >= total or not files:
            return result
        page += 1


def prepare(root: Path, per_task=2, seed=20261206, max_gb=4.0) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    annotation = root / "SIS-Bench.jsonl"
    download_file("SIS-Bench.jsonl", annotation, ANNOTATION_SHA256, 10 * 1024 * 1024)
    rows = [json.loads(line) for line in annotation.read_text().splitlines() if line.strip()]
    if len(rows) != 4856:
        raise ValueError(f"Unexpected annotation count: {len(rows)}")
    selected = stratified_sample(rows, per_task, seed)
    requested = sorted({"video/" + row["video_name"] for row in selected})
    directories = sorted({str(PurePosixPath(path).parent) for path in requested})
    index = {}
    for directory in directories:
        print(json.dumps({"listing": directory}), flush=True)
        index.update({entry["Path"]: entry for entry in list_directory(directory)})
    files = []
    for path in requested:
        entry = index.get(path)
        if not entry or entry.get("Type") != "blob" or len(entry.get("Sha256", "")) != 64:
            raise ValueError(f"No checksum-verified mirror entry for {path}")
        files.append(entry)
    total_bytes = sum(entry["Size"] for entry in files)
    if total_bytes > max_gb * 1024**3:
        raise ValueError(f"Selected media exceeds {max_gb} GiB budget: {total_bytes} bytes")
    selection_path = root / f"smoke_{per_task}per_task_seed{seed}.jsonl"
    encoded = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected)
    if selection_path.exists() and selection_path.read_text() != encoded:
        raise ValueError("Existing selection differs; use another destination")
    selection_path.write_text(encoded)
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "annotation_sha256": ANNOTATION_SHA256,
        "source_commit": SOURCE_COMMIT,
        "seed": seed,
        "per_task": per_task,
        "n_questions": len(selected),
        "n_videos": len(files),
        "media_bytes": total_bytes,
        "selection": str(selection_path),
        "selection_sha256": sha256(selection_path),
        "questions": [{k: row[k] for k in ("question_id", "task_type", "video_name")} for row in selected],
        "files": [],
        "scope": "stratified smoke subset, not a full benchmark score",
    }
    print(
        json.dumps({"questions": len(selected), "videos": len(files), "download_bytes": total_bytes}),
        flush=True,
    )

    def fetch(entry):
        path = entry["Path"]
        result = download_file(path, root / safe_relative(path), entry["Sha256"], entry["Size"] + 1024)
        print(json.dumps({"downloaded": result}), flush=True)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        manifest["files"] = list(pool.map(fetch, files))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--per-task", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--max-gb", type=float, default=4.0)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.per_task, args.seed, args.max_gb), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
