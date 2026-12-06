# SIS QA code protocol v2.2

This contract is for SIS QA, not the separate World Memory v1 `ReturnEvidence` DSL.
The 146-test count below is historical for this protocol-development version;
the current project suite has 222 passing tests. See [project_status.md](project_status.md)
for the three execution paths and [research_plan.md](research_plan.md) for independent evaluation.

This fixes generation/execution reliability, not visual extraction quality or
benchmark efficacy. The previous SIS smoke remains unchanged. Development uses
12 newly authored synthetic cases, no SIS video/question/observation/prediction.

## Contract

`sis-qa-code-v2.2` accepts one plain Python-subset cell or exactly one Python fence.
Prose around fences, multiple cells and incomplete fences are errors, not
silently ignored. The prompt is built separately from ordinary QA: no conflicting
bare-answer instruction is appended. Question/options/memory are serialized as
data; gold is excluded by the public-question allowlist.

```python
rows = mem.history(kind='task', limit=100)
selected = []
for r in rows:
    if r['end_frame'] < 20 and 'bridge' in r['summary']:
        selected = selected + [r]
answer = 'B' if len(selected) == 1 else 'A'
# Negative queries can cite the examined records, not an empty evidence list.
evidence = selected if selected else rows
ReturnAnswer(answer, cite(evidence))
```

- Read-only `mem.history` and `mem.summary` are the only memory capabilities.
- `cite(selected_rows)` explicitly converts selected records to unique
  IDs in their order. It does not infer an answer or inject a memory read.
  `evidence_ids` remains an explicit backward-compatible alias, not a fallback.
- QA-only bounded list comprehensions, aggregate generator arguments,
  `list.append`, augmented assignment, sum/any/all/next, and
  `earliest`/`latest`/`unique` avoid unnecessary syntax friction. Generated code
  still runs through the AST interpreter, never exec/eval. Generators are eagerly
  materialized within 100 items, only as direct aggregate arguments; this is a
  documented subset, not a general Python kernel. Comprehension variables are local.
- `ReturnAnswer(letter, evidence_id_list)` must occur exactly once, as the last
  top-level statement. Assign values inside if/for, output outside them.
- Evidence must contain 1–10 unique string IDs present in the snapshot **and
  returned by this cell's memory reads**. An empty `history(limit=0)` does not
  satisfy the memory-read requirement. ID literals such as `'w2'` are not variables.
- Every cell/repair starts with fresh working variables. Navigation capabilities
  are unchanged and unavailable to QA. Memory snapshots cannot be mutated.
- No `exec`/`eval`, imports, filesystem, network, user-defined functions,
  lambda, set, while, string methods, break/continue or arbitrary iterators.
  Use bounded loops/comprehensions and documented helpers.
  Limits: 12,000 source bytes, 1,500 AST nodes, depth 64,
  3,000 interpreter operations, at most 100 loop items, existing JSON value budgets.
- Preflight rejects forbidden statements/expressions/calls even in unreachable
  branches. Runtime still checks actual values, keys, indices and operations.

Evidence provenance checks do **not** establish semantic correctness, faithful
perception, or a causal dependency of the answer on memory. A constant answer
after a valid read can still pass. Branch/loop counts are only diagnostics, not
proof of meaningful reasoning.

## Repair feedback

Feedback is a JSON diagnostic with code, message, source line/column where
available, and an actionable hint. It contains the prior response but never the
gold label, a correctness judgment, or a label-based retry.

| Code | Meaning | Repair direction |
| --- | --- | --- |
| `MEMORY_NOT_READ` | No supplied record was fetched | Start with `rows = mem.history(kind='task', limit=100)` |
| `EVIDENCE_TYPE` | Records/empty values passed instead of 1–10 string IDs | Use `cite(selected_rows)` |
| `UNKNOWN_NAME` | Undefined variable, e.g. `w2` | Define it, or use `'w2'` / `r['record_id']` |
| `UNKNOWN_EVIDENCE` / `UNREAD_EVIDENCE` | Invented or not-fetched record ID | Cite a record returned by this cell |
| `OUTPUT_COUNT` / `OUTPUT_POSITION` | Missing/multiple/nested/nonterminal output | One final top-level `ReturnAnswer` |
| `RESPONSE_FORMAT` / `SYNTAX` | Invalid response wrapper or incomplete Python | One complete replacement cell |
| `UNSUPPORTED_SYNTAX` / `UNSUPPORTED_CALL` | Outside the allowed subset | Rewrite using documented operations |

Default budget stays 640 generated tokens and at most one repair. The full
original task context is kept, with only the latest repair diagnostic appended.
Every attempt, error, execution, evidence set and token/latency cost is logged.
Failures remain failures: **no template, automatic code patch, bare-letter parser
or ordinary-QA fallback** is used.

## Independent development check

```bash
cd /data/xhj/code_uav
runtime/venv-stable/bin/python -m uav_codemem.benchmarks.sis_protocol_dev \
  --endpoint http://127.0.0.1:8761 \
  --out benchmarks/sis/runs/protocol_dev_v022
```

The ready existing **vision** server is required, not a different coder. No new
model/GPU allocation, videos or AirSim flight are needed. The 12 literal cases
cover temporal selection, event counting, relations, absence, distinct names,
scene filtering and simple joins. A/B/C/D gold is balanced (3 each). Cases and
their SHA-256 are written before the first model request. Gold is scored only
after generation. Results are development diagnostics, not held-out SIS scores.

Resume requires identical corpus, protocol, adapter source hashes, model identity
and generation budget. A changed implementation requires a fresh output folder.
The old SIS results and observation caches are not touched. `run_sis_smoke.sh`
defaults to a new `smoke_protocol_v02` output; its old selection is a regression
set only. Set `UAV_BENCH_SELECTION` to independently frozen unseen questions for
future efficacy testing. Do not tune on the old ten questions then claim a gain.

## Observed development results (2026-12-06)

| Development version | First-pass valid | Valid after <=1 repair | Correct / all scheduled |
| --- | --- | --- | --- |
| v2, strict original subset | 2/12 | 2/12 | 2/12 |
| v2.1, bounded idioms but ambiguous helper naming | 0/12 | 2/12 | 2/12 |
| v2.2, explicit `cite` contract | 9/12 | 11/12 | 9/12 |

These are successive revisions on the **same development corpus**, not held-out
improvement estimates. v2.1 frequently hallucinated an `ids()` helper after
ambiguous naming guidance; v2.2 removes that guidance and uses one explicit
example with `cite`. This illustrates protocol/model interaction, not proof of
a model's capability ceiling. No answer-label feedback or correct-answer retry
was used. Old run directories and source snapshots remain available.

Final v2.2 failures: one invalid string-method query; two valid but semantically
incorrect answers. Ten final valid cells contain a branch/loop/conditional
expression, which is only a syntax diagnostic, not proof of causal reasoning.
Local and remote regression suites pass 146 tests. No SIS case, video perception,
navigation or external paid API was evaluated in these development runs.
