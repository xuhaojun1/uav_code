"""Optional, bounded local JD Cloud query test. Never copies keys to a server.

This is an integration diagnostic, not a benchmark. One initial request and at
most one protocol repair; no HTTP retry, alternate model or answer fallback.
"""

import argparse
import json
import ssl
import urllib.error
import urllib.request
from pathlib import Path

from uav_codemem.world_agent import ask_world
from uav_codemem.world_code import load_world


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-url", default="https://modelservice.jdcloud.com/v1")
    parser.add_argument("--model", default="gt-6.2-sol-a")
    parser.add_argument("--repairs", type=int, choices=[0, 1], default=1)
    parser.add_argument("--as-of", type=float, help="Restrict model index and queries to this knowledge time")
    args = parser.parse_args()
    if not args.base_url.startswith("https://"):
        raise SystemExit("An HTTPS model endpoint is required")
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=False)
    world = load_world(args.artifact)
    if args.as_of is not None:
        world = world.at(args.as_of)
    key = Path(args.key_file).read_text().strip()
    if not key or "\n" in key:
        raise SystemExit("Credential file must contain one token")
    requests_sent = 0

    def generate(messages):
        nonlocal requests_sent
        requests_sent += 1
        payload = {"model": args.model, "messages": messages, "max_completion_tokens": 768}
        request = urllib.request.Request(
            args.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(payload).encode(),
            method="POST",
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(
                request, timeout=90, context=ssl.create_default_context()
            ) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            # Do not log headers, credential contents, or raw gateway errors.
            raise RuntimeError(f"Model endpoint returned HTTP {exc.code}; no retry") from None
        return {
            "text": body["choices"][0]["message"]["content"],
            "usage": body.get("usage"),
            "model": body.get("model", args.model),
        }

    try:
        result = ask_world(args.question, world, generate, args.repairs)
    except (RuntimeError, ValueError, TypeError, KeyError, urllib.error.URLError) as exc:
        result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    result.update(
        api_requests=requests_sent,
        requested_model=args.model,
        base_url=args.base_url,
        question=args.question,
        query_snapshot_as_of=world.as_of,
        benchmark_claim=False,
        credential_logged=False,
    )
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if key in text:
        raise RuntimeError("Refusing to save credential-containing response")
    (output / "result.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
