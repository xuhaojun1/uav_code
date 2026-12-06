# MaC / UaC 与 UAV code memory 的关系

2026-12-06 源码核查。两仓库已在研究暂存目录 clone，仅审查，没有安装其完整依赖、
运行收费 benchmark 或将源码混入 UAV 引擎。

实现更新：独立 [World Memory v1](world_memory_v1.md) 已落地原始证据/typed view 分层、
来源 Evidence、显式 resolution、确定性编译与只读空间查询；不是照搬两仓库的 agent。
自动规则 patch、视觉验收、SIS 非米制新 schema 仍未实现。
总进度与后续方向见 [project_status.md](project_status.md)、[research_plan.md](research_plan.md)。

| 仓库 | 固定 commit | 最相关作用 |
| --- | --- | --- |
| [MemoryasCode](https://github.com/zengaoting/MemoryasCode) | `4bdb341096c081f5025e77aa5da062c98a0e512b` | 带来源的事实函数、显式状态替换、受限检索程序 |
| [user-as-code](https://github.com/19PINE-AI/user-as-code) | `3d473617a27e7ace8cbbde531b667d515864c21e` | 原始记录追加、typed state 视图、计算/约束评测 |
| [VideoCoS-code](https://github.com/Yui010206/VideoCoS-code) | `91e105d6c9637030207d31c249937960ebd35507` | 可执行三维场景、相机历史、几何关系查询 |

## MaC：更直接对应“执行记忆查询代码”

顶层没有 README，但 `MaC/README.md` 有较完整说明，不能简单称文档很少。
核心代码在 `MaC/code/`：

- `memory_runtime.py`：事实函数返回 MemoryValue；fact/source/related_to 装饰器记录 canonical fact ID、
  来源 session/dialogue 和关系；Evidence 合并时保留来源。
- `latest()` 不是直接按最后一个时间戳覆盖：它用显式 supersedes 判断唯一 active state。
  缺失或多个 active state 返回空值并记录歧义规则。这对“最后一次看到 ≠ 确认当前还在”很重要。
- `semantic_compiler.py` 根据语义记录确定性写事实函数及关系/视图模块，
  不是让模型任意重写全部运行时逻辑；concept/session 视图引用同一 canonical fact。
- `program_language.py` 只允许已批准 memory SDK 调用，并检查最终 result 是来源可追踪的 Evidence，
  不允许随意 import、循环或普通 Python 函数调用。
- `program_executor.py` 有有限修复次数、bubblewrap 无网络只读执行和逐行 trace。
  修复耗尽存在 deterministic fallback，后续比较必须单独报告 fallback，不能混作模型代码成功。

限制：原任务是 LoCoMo/LongMemEval 对话记忆，不具备无人机坐标/尺度/实体关联。
构建过程会在完成快照内规范化并重新编号 canonical IDs；不能照搬成连续世界的永久实体 ID。
时间比较和 supersedes 的正确性依赖抽取质量，不会自动解决观测噪声或场景切换。
仓库未找到明确代码 LICENSE，暂仅做源码审查与方法借鉴。

## UaC：最值得借两阶段存储，不要误读普通 QA 路径

`experiments/user_as_code_v5.py` 是文档指定的被评测实现：

- ingest_session 先保留原始会话 archive，再追加抽取事实；结构化失败不会删除事实/原文。
- structure 在 stale 时从事实列表重建 typed Python；只看前 30,000 字符。
- retrieve 合并 Python 状态（最多 6,000 字符）、事实检索、原始片段检索。
- **这条普通 QA 路径没有执行 Python**，而是把 code_state 文本放进模型上下文。
  因而不能把它的普通问答表现直接当“程序执行的效果”。

真正执行代码的聚合路径在 `experiments/analytical_bench/runners.py`：
先将记录变成 dataclass/data，再用 PythonREPL 计算；同时允许 `records_raw` 原始记录恢复。
`prototype/` 给了 typed domain/state + constraints + tests 的可读例子。

限制：普通 v5 的第一阶段每会话仅抽取前 12,000 字符；结构化与查询还有上述截断。
append-only 指已抽取记录不覆盖，不保证感知/抽取阶段无遗漏。
聚合 REPL 的 SIGALRM timeout 不是 OS 安全隔离，不适合直接用于带凭据的无人机服务。
不要照抄“不断全量重写前缀代码”的写入方式到长航拍视频。
UaC 有 Apache-2.0 LICENSE，复制核心实现前仍需保留许可/NOTICE，第三方依赖许可另算。

## 建议组合（基础子集已实现，完整方向仍待推进）

下面 1–3 的基础子集已在 v1 独立实现；相机历史/局部关系等完整能力仍缺。
第 4 项已有观测/显式修正的引用、时间、revision 和状态检查，尚无自动小 patch 生成、
视觉重投影验收或隔离 worker 的规则修补。不要把方案全文当成已完成能力。

不是把三个仓库的模型串起来；三者负责不同层：

1. **原始证据层，借 UaC。** 帧/pose/检测结果 append-only，保留时间、来源、置信度。
   typed state 和 scene.py 是可重建视图，不是唯一信息源。
2. **状态与来源层，借 MaC。** 每个空间状态/关系携带 evidence IDs，区分历史状态、确认更新和歧义。
   对空间不确定性额外保留坐标系、尺度、协方差/置信度和 scene ID。
3. **空间执行层，借 VideoCoS。** 在持久场景里计算距离、视角关系、相机历史。
   本轮先用固定只读工具，把“感知错误”和“写查询代码错误”分开测。
4. **写入校验。** 新观测只产生小 patch；确定性更新器检查类型、实体引用、坐标系和来源，
   通过历史回放/不变量测试后提交新 revision。后续可借 PatchWorld 的局部修复思路。

模型可以负责编译语义/提出查询，不必每个问题重新生成 scene.py，也不必逐帧自由写 Python。
这种分层能减少代码能力上限带来的协议失败，但是否改善 QA 需要 held-out 实验，当前没有增益证据。

## 对照实验注意事项

保持同一组观测、同一 backbone、同一题目和预算，比较文本、结构化状态、固定空间工具、
受限代码查询。额外加入 raw-record + Python 对照，区分代码计算收益与 typed state 整理收益。
先场景理解/历史回忆/空间推理，再看导航；无需 H3 视频生成。

分别报告答案正确率、查询合法率、证据覆盖/遗漏率、更新一致性、API/token/运行开销。
公开所有修复和 fallback；开发集用于调协议，不能再作为 held-out 结果。
