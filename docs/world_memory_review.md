# Code as UAV World Memory: VideoCoS-first review

Reviewed 2026-12-06. This is an implementation review and proposed architecture,
not a reproduction of any repository's benchmark or a completed 3D UAV mapper.
External README instructions were treated as source material, not executed.

Implementation update (2026-12-06): the independent [World Memory v1](world_memory_v1.md)
now implements immutable evidence, stable scene-scoped entities, causal/revision snapshots,
explicit evidence resolution, deterministic typed artifacts and read-only spatial queries.
This review's fuller architecture remains a roadmap: automatic code-rule repair, visual
reprojection gates, camera-history geometry and end-to-end VideoCoS codification are not implemented.
Current status and repository roles: [project_status.md](project_status.md), [repository_map.md](repository_map.md).

## Conclusion

**VideoCoS is the closest architectural match to persistent spatial memory.**
Use it as the main reference for evidence-to-world-state codification and
state-to-query separation. PatchWorld contributes predict/correct belief updates
and replay-gated repair. WorldCoder contributes reusable transition rules and
counterexample-triggered refinement. GIF-MCTS is a later option for expensive
offline candidate search. EdenLive is mainly the renderer/interactive-game side,
not a video-observation-to-UAV-memory solution.

The current SIS adapter is still separate from this new V1 architecture. It chunks video, asks the VLM
for observations, appends them to SQLite, and generates one query cell for each
QA (plus bounded repair). This is scheduled by the evaluator, not autonomous
tool use. `mem.history` generally retrieves all four observation records. The
QA cells neither build nor revise a persistent world model. The navigation
prototype has a separate geometric memory path, but real SIS videos lack the
trusted metric pose/depth required to reuse it directly.

## What the repositories actually expose

### VideoCoS — main spatial-state reference

Repository: https://github.com/Yui010206/VideoCoS-code
Reviewed commit: `91e105d6c9637030207d31c249937960ebd35507`.

- `codification/codify/contract.py` defines frame/time/camera conventions and
  immutable, hash-verified evidence versions, including cameras, objects,
  observations, unresolved facts and world structure.
- `codification/codify/instances.py` provides lifting, cross-track consensus,
  identity clustering and revisit merging. This is more than appending captions.
- `codification/codify/gates.py` measures silhouette/geometry/structure failures
  and prioritizes repair. `consistency.py` compares observations with scene views.
- `codification/README.md` separates perception from a coding agent that writes,
  builds, checks and repairs scene programs. Every build is a saved revision.
- **T1–T4 reasoning does not expose arbitrary Python:** `reasoning/harness/protocol.py`
  exposes `scene_inventory`, `inspect_entities`, `measure_pair`,
  `viewpoint_relation`, `camera_history`, and `submit_answer`.
- T5–T7 update tasks additionally expose scene editing/simulation. `tools.py`
  logs successful edits and can replay them after a worker crash.
- `sandbox.py` uses OS-level Docker isolation, no network, read-only evidence,
  a writable revision folder, no credentials, and resource/time caps. This is
  preferable to running generated world-model modules in the host process.

Limits relevant to our UAV project:

1. Main walkthrough tasks are rooms, not aerial navigation. Coding a scene once
   is not already online drone SLAM or a streaming belief updater.
2. The documented full perception stack requires >=80 GB GPUs; four 24 GB 4090s
   do not automatically satisfy a single-process 80 GB requirement. Porting or
   replacing perception is necessary, not just installing Blender.
3. `handoff.py` refuses non-metric scenes for metric reasoning. Its imports of
   `videocos.engine.*` have no matching package in this checkout; full codification
   handoff dependencies need resolution. The reasoning harness contains ported
   query implementations. We have not run its end-to-end pipeline.
4. No top-level explicit source LICENSE was found in this reviewed checkout.
   Borrow architecture; clarify permission before vendoring its code. Data/model
   licenses must be checked separately.
5. Reconstructing a plausible-looking scene can hide lost history or geometry
   errors. Render consistency alone cannot prove query-answer correctness.

### PatchWorld — belief correction and patch acceptance

Repository: https://github.com/HKBU-KnowComp/PatchWorld
Reviewed commit: `5079da9203913381f45ed2e1df92c73c30571e2e` (MIT).

`worldmodel_base.py` explicitly separates `parse_observation`, `init_belief`,
`predict_belief(belief, action)`, `correct_belief(prior, observation)` and
`readout_observation`. It includes graph states and weighted latent hypotheses.
`worldmodel_inducer.py` generates candidate patches, replays trajectories, saves
versions and accepts improvements through a validation gate. Its fallback
`validation_trajectories or trajectories` must not be mistaken for independent
held-out validation; provide separate data explicitly.

`residual_memory.py` is a **train-only** observation/action-to-next-observation
wrapper and includes environment-specific heuristics. It is not general UAV
memory and must not be populated with test answers/transitions. Module loading
with timeouts in the validator is not equivalent to OS security isolation.

### WorldCoder — learning reusable dynamics

Repository: https://github.com/haotang1995/WorldCoder
Reviewed commit: `9d9fc8d55b7537e2cc1e667a13185a0f2c9d9404` (MIT).

`agent/agent.py` stores experience transitions, checks model consistency and calls
`refine_world_model`; the result is reused by planning. `world_model/main.py`
stores transition/reward code. `synthesizer/evaluator.py` separates prediction,
reward and terminal-state failures. This is rule learning, not merely a spatial
scene cache. Its host `eval_code` uses exec with timeout/I/O redirection; do not
copy this as a security boundary.

### GIF-MCTS and EdenLive — secondary references

https://github.com/nicoladainese96/code-world-models (Apache-2.0): README and
`src/mcts/gif_mcts/gif_mcts.py` were inspected through GitHub API, not installed.
Generate/fix/improve actions search code candidates under a model-call budget
and retain the best tested program. Replay buffers supply the dynamics-learning
evidence. This is useful for offline code selection, too costly for per-frame
memory maintenance. It is not itself a UAV scene-memory benchmark.

https://github.com/VAST-AI-Research/EdenLive: README and EdenGolem documentation
were inspected through GitHub API. It separates an upstream program's state
evolution from neural rendering, and publishes a prompt-to-game skill and game
sources. This is more than only a video renderer, but it does not infer an
uncertain world state from our drone observations. First-party code is Apache-2.0;
some model/workbench components have other, including noncommercial, licenses.

## UAV adaptation — V1 subset implemented, fuller design still proposed

Steps 1–3 and 5 have partial implementations in V1: raw frame journal, entity observations,
trusted state updater and typed read API. They do not yet include full scene segmentation,
identity hypotheses, visibility intervals, prediction rules or camera_history.
Step 4's coding-agent rule repair and isolated acceptance worker remain unimplemented.

Keep the VideoCoS separation, without requiring full Blender meshes initially:

1. **Immutable evidence:** sensor-frame references, camera calibration/pose/depth
   when genuinely available, 2D tracks, timestamps, source and uncertainty.
   Segment scene changes. Preserve raw evidence instead of overwriting facts.
2. **Persistent executable state:** stable entities, observed geometry or local
   relations, visibility/history intervals, uncertain identity hypotheses, camera
   history, scene IDs and provenance. No invented global coordinates.
3. **Deterministic updater:** trusted generic code applies observations and
   known actions; separates predictions from observed corrections. Cheap state
   changes run without asking an LLM to regenerate code every frame.
4. **Rare coding-agent repair:** association/update rules may be proposed or
   revised when replay counterexamples expose a failure. Candidate code runs in
   an isolated worker; accept only after old/new replay and invariant checks.
   Keep active rule version separate from mutable scene state and raw evidence.
5. **Typed read API:** find_entities, entity_at, relation_at, first_seen/last_seen,
   camera_history and count. A reasoning model selects bounded tools, sees their
   results and submits an answer. Composed code queries remain an optional mode,
   with the same atomic functions and evidence as the fixed-tool control.

Blender can later become a renderer/debugging backend for the same state.
AirSim sensor depth/pose is useful to verify geometry engineering; privileged
ground-truth entities/targets must be kept separate from realistic benchmark
input. Real aerial video needs pose/scale estimation and uncertainty handling.

## How to distinguish model limits from memory implementation failures

Use independent scenes and hold observation/query data fixed:

| Observation/state input | Query implementation | Isolates |
| --- | --- | --- |
| Controlled correct state | Handwritten reference query | Runtime/API correctness |
| Same correct state | Model-generated query | Query generation and protocol |
| Estimated state | Same reference query | Perception, identity and state loss |
| Same estimated state | Generated query / typed tools | End-to-end tradeoff |

Changing the coding model must be a separately reported factor, not hidden in
the code-memory condition. Keep the observer and answering model fixed when
testing the memory representation. Measure parser validity, actual evidence
reads, query correctness, state consistency, temporal recall and update latency
separately. Then test downstream navigation. Neither unit tests nor tuned
synthetic development scores establish unseen SIS efficacy.
