# Benchmark scope and first SIS test

Status update (2026-12-06): the results below are historical SIS v1 smoke results,
not results for the new [World Memory v1](world_memory_v1.md). The new module has
222 passing local/remote tests but is not integrated into SIS; no new held-out
benchmark was run. Current plan and repository roles are in [project_status.md](project_status.md)
and [research_plan.md](research_plan.md). Preserve the historical scores and version-specific test counts.

The research claim is evaluated in two layers: understanding/memory first,
closed-loop navigation second. `configs/benchmarks.json` records the relevant
repositories. The current implementation runs SIS only; UCS and TravelUAV are
not yet integrated or evaluated.

| Role | Repository | Initial use |
| --- | --- | --- |
| UAV understanding | [Self-in-Space](https://github.com/IntelliSensing/Self-in-Space) | SIS-Bench: 13 perception, memory, and reasoning task types |
| Continual spatial memory | [UCS-Bench / DirectMe](https://github.com/cocowy1/UCS-Bench) | Timestamped long-video QA; not UAV-specific |
| Downstream navigation | [TravelUAV / OpenUAV](https://github.com/prince687028/TravelUAV) | Closed-loop target search; audit assistance and target-position privileges first |
| Interface reference | [SpatialClaw](https://github.com/NVlabs/SpatialClaw) | Design reference only; no source vendored, noncommercial upstream license |

## What this test is, and is not

- Source: Self-in-Space commit `864552e0ba4fe912eb4a24c120b6d233dc223d90`.
- Data: authors' ModelScope mirror `choucisan/SIS-Bench`, revision
  `a7daaaea78a0569ee5bdccccc7ee5ac2ce199edc` (December 2026 repaired paths/video).
- The annotation file must contain 4,856 rows and match SHA-256
  `891a3ef8e70e7f2d7ba0609425e726b594b77c7cc312fe42b842c288c43030ba`.
- Seed 20261206, two questions from each task, selected by deterministic
  question-ID hash before inference. This gives 26 questions / 26 videos.
- Ten of these questions are the five memory task types (two per task).
- The baseline uses Qwen2.5-VL-7B, bf16, greedy decoding, <=32 uniformly sampled
  frames, strict official-style answer prompting, 2 fps processor metadata,
  and 128/512 * 28 * 28 min/max visual pixels.
- Compatibility adaptation: existing transformers 4.51.3 / torch 2.4.1 and
  SDPA, rather than the latest upstream multi-family imports and FlashAttention.
  **This is a smoke test of an adapted official-style baseline, not a full
  reproduction of paper scores.** Raw videos vs paper-pre-sampled input can
  also differ. Do not compare this subset's accuracy to a paper's full score.
- Each failure remains in the scheduled denominator. No OOM, missing media,
  malformed answer, or code error is silently dropped. No label-based retry.

## Paired conditions on the ten memory questions

| Condition | Input to answer generation |
| --- | --- |
| `video_full` | All <=32 sampled frames, no explicit persisted memory |
| `last_window` | Last eight sampled frames only; a diagnostic history-removal control |
| `text_memory` | Last eight frames + textual serialization of estimated observations |
| `structured_memory` | Last eight frames + structured serialization of the same observations |
| `code_memory` | Last eight frames + **identical structured records**, bounded code reads and `ReturnAnswer` |

`video_full` sees past frames and therefore is **not** a no-history baseline.
Only compare conditions on the same ten questions; the overall 26-question
baseline and ten-question memory scores have different denominators.

The same Qwen2.5-VL model extracts each eight-frame segment once, with a generic
prompt that receives **no question, options, or answer**. Extraction records
are shared by all memory conditions and cached with video/frame provenance.
The structured/code pair records matching memory-content hashes. Extraction
cost is logged separately and is shared, not free.

Memory is implemented using the existing append-only SQLite store and task
events. It records estimated landmarks, view-relative relations, drone motion,
and presentation-order frame ranges. SIS real videos do not provide trusted
metric pose/depth to this adapter: **there are no invented world coordinates
or 3D fusion.** Concatenated clips are not assumed to be one continuous scene.
This first version answers at clip end; it is not an online streaming test.

Code reuses the bounded AST interpreter, with only read-only `history/summary`
capabilities, a 3,000-operation budget, and evidence IDs checked against the
current records. `ReturnAnswer` is separate from navigation decisions. Evidence
ID validation verifies record existence, **not semantic correctness of the
answer**. No arbitrary Python, filesystem, network, or `exec/eval` is enabled.
Code gets <=640 output tokens and at most one error-feedback repair; plain QA
gets <=128. Accordingly this first smoke is not compute-matched: report token
and latency overhead, and later add a matched-budget reasoning control.
There is no template or direct-answer fallback hidden in code accuracy.

## Observed first smoke (2026-12-06)

The 26-question video baseline scored **18/26**, versus **11/26** for a
question/options-only local-model control. The subset is small and its gold
options are not balanced (A=11, B=5, C=3, D=7); always choosing A also scores
11/26. These are diagnostics, not paper-reproduction scores.

On the exact same ten memory questions:

| Condition | Correct / scheduled | Invalid programs |
| --- | --- | --- |
| Full video | 6/10 | 0 |
| Last eight sampled frames | 5/10 | 0 |
| Text memory | 3/10 | 0 |
| Structured memory | 5/10 | 0 |
| Code memory | 2/10 | 6 |

All ten structured/code memory-content hashes matched. Six code programs
remained invalid after one repair (four omitted a memory read, one passed
records instead of evidence IDs, one referenced an undefined variable).
Four programs executed; they mainly wrapped a selected letter and cited
history IDs, without explicit filtering/sorting/composed reasoning. Observation
extraction produced 40 windows, with two JSON failures retained as raw text.
Some estimates confused shot changes with drone motion. No code-memory gain
has been established; fix protocol and event structure on independent
development data before any larger efficacy test.

Answer-stage mean latency was 5.97 s for full video, 0.99 s for structured
memory and 2.27 s for code (including repair). The shared memory-build cost
was an additional 217.74 s across ten videos, not free. Do not claim
end-to-end speedup from query latency alone. Original AirSim/model services
remained running, GPU 3 was released, and local/remote CPU tests passed (68).

## Commands on gpu5114

For the code-protocol repair and its independent synthetic checks, see
[code_protocol.md](code_protocol.md). Historical results above are v1, not v2.
New runner defaults use a fresh `smoke_protocol_v02` output directory; the old
selection is regression data, not an unseen efficacy test. `UAV_BENCH_SELECTION`
can point to a separately frozen selection. No real SIS cases were re-run for
the protocol development check.

Use a dedicated environment and the existing model weights. Do not change the
currently running AirSim/vision/code services.

```bash
cd /data/xhj/code_uav
runtime/venv-stable/bin/python -m venv --system-site-packages benchmarks/sis/.venv
benchmarks/sis/.venv/bin/pip install --only-binary=:all: av==12.3.0

benchmarks/sis/.venv/bin/python -m uav_codemem.benchmarks.sis_data \
  --root /data/xhj/code_uav/benchmarks/sis/data --per-task 2 --max-gb 4

bash scripts/run_sis_smoke.sh both
# Or run baseline first, then memory; identical configuration is resumed:
bash scripts/run_sis_smoke.sh baseline
bash scripts/run_sis_smoke.sh memory

# Optional question/options-only diagnostic; no images or captions are sent.
runtime/venv-stable/bin/python -m uav_codemem.benchmarks.sis_text_control \
  --selection benchmarks/sis/data/smoke_2per_task_seed20261206.jsonl \
  --out benchmarks/sis/runs/text_only_v01
```

The runner saves configuration, adapter hashes, sampled frame indices, raw
responses, observation JSON, code/repair traces, SQLite evidence, predictions,
per-task scores, paired wins/losses and token/latency statistics. Resume is only
allowed with an identical configuration. A different implementation, sampling
or generation budget requires a new output directory.

## Attribution

The answer parser follows the upstream Self-in-Space Apache-2.0 implementation;
its license is retained in `docs/third_party/Self-in-Space-LICENSE`. The data
remains external and is not redistributed in this source repository. Cite
Self in Space (Zou et al., ACM MM 2026) when publishing benchmark results.
