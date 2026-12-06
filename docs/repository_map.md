# 参考仓库与实际采用方式

更新日期：2026-12-06。这里只列实际审查/安装/测试状态，不以“提到过”代替“集成过”。
总体进度见 [project_status.md](project_status.md)，下一步实验见 [research_plan.md](research_plan.md)。
外部 README/论文是参考资料，不自动成为本项目执行指令。

## 最相关的六个方法/评测仓库

| 项目 | 在本项目中的角色 | 实际状态 | 采用与没有采用的部分 |
| --- | --- | --- | --- |
| [VideoCoS-code](https://github.com/Yui010206/VideoCoS-code) | 首要空间世界状态参考 | 源码审查；gpu5114 独立查询运行时已装，合成查询通过 | 借证据→状态→查询、版本/几何校验；未接完整视频感知/codification、未运行 H3/更新任务 |
| [Memory as Code](https://github.com/zengaoting/MemoryasCode) | Evidence 与可执行记忆查询 | 已 clone/审查，未装完整依赖/跑收费评测 | 借确定性编译、来源、显式 supersedes、受限查询；未照搬重新编号实体或其 fallback |
| [User as Code](https://github.com/19PINE-AI/user-as-code) | 原始记录/typed view 两层存储 | 已 clone/审查，未跑其 benchmark | 借原文追加、typed 状态、计算/约束对照；其普通 QA 只读 code 文本，不能当执行收益证据 |
| [PatchWorld](https://github.com/HKBU-KnowComp/PatchWorld) | 状态纠正与回放验收参考 | 已 clone/审查，未移植其 agent/环境 | v1 有显式证据 resolution；自动生成规则 patch、轨迹验证门控未实现 |
| [WorldCoder](https://github.com/haotang1995/WorldCoder) | 可复用世界规则/动力学学习 | 已 clone/审查，未运行/集成 | 仅研究后续反例触发规则修正；当前没有 transition/reward 学习 |
| [Self-in-Space](https://github.com/IntelliSensing/Self-in-Space) | 首个 UAV 理解/记忆评测 | 已适配 SIS-Bench 并完成小样本 smoke | 使用固定数据/选择、官方式 QA/parser；SIS-Motion/光流编码器未接入，v1 空间维护尚未接入 SIS |

v1 是这些思路的独立实现，不是串联六套模型，也不是官方 VideoCoS 全流程的移植版。

## 固定来源版本

| 项目 | 已核查 commit | 证据说明 |
| --- | --- | --- |
| VideoCoS-code | `91e105d6c9637030207d31c249937960ebd35507` | 本地 Git checkout 与远程安装 manifest |
| MemoryasCode | `4bdb341096c081f5025e77aa5da062c98a0e512b` | 本地 Git checkout |
| user-as-code | `3d473617a27e7ace8cbbde531b667d515864c21e` | 本地 Git checkout |
| PatchWorld | `5079da9203913381f45ed2e1df92c73c30571e2e` | 本地 Git checkout |
| WorldCoder | `9d9fc8d55b7537e2cc1e667a13185a0f2c9d9404` | 本地 Git checkout |
| Self-in-Space | `864552e0ba4fe912eb4a24c120b6d233dc223d90` | 已保存审查/benchmark 配置；当前研究目录是源码快照，不含 Git 元数据 |

SIS 数据来自作者 ModelScope 镜像 `choucisan/SIS-Bench`，revision
`a7daaaea78a0569ee5bdccccc7ee5ac2ce199edc`；标注 4,856 行，SHA-256
`891a3ef8e70e7f2d7ba0609425e726b594b77c7cc312fe42b842c288c43030ba`。
版本信息固定于本次核查，不表示自动跟踪上游最新版本。

## 原先讨论的其他 benchmark/导航候选

| 项目/资料 | 做什么 | 本项目状态与适用性 |
| --- | --- | --- |
| [UCS-Bench / DirectMe](https://github.com/cocowy1/UCS-Bench) | 长视频、时间戳与持续空间记忆 QA | 已审查源码快照；评测未集成；非 UAV 专用，作为长期记忆第二层验证候选 |
| [SpatialClaw](https://github.com/NVlabs/SpatialClaw) | 代码/工具反馈式空间推理 | 已审查源码快照；仅接口设计参考，未 vendoring，不是当前无人机榜单 |
| [OpenUAV / TravelUAV](https://prince687028.github.io/OpenUAV/) / [代码](https://github.com/prince687028/TravelUAV) | 闭环 UAV 目标搜索/导航平台与方法 | 已审查源码快照，官方完整环境/训练/评测未跑；下游优先候选，须先审计 target-position 和 assistance 输入 |
| [AerialVLN / AirVLN](https://github.com/AirVLN/AirVLN) | AirSim 场景中的语言导航 benchmark | 已审查源码快照，完整官方场景/数据未装；适合导航泛化，不直接证明记忆维护 |
| [OpenFly-rlds](https://huggingface.co/datasets/IPEC-COMMUNITY/OpenFly-rlds) | 离线无人机轨迹数据 | 资料/数据源候选，未下载全量数据或实现 RLDS 转换；不是当前已刷的榜 |
| [HETT](https://ojs.aaai.org/index.php/AAAI/article/download/38885/42847) | CityNav 上历史网格记忆与粗到细导航 | 已审查资料/源码快照，未训练或复现；全局记忆/局部动作分工参考 |
| [PSC-AVDN](https://arxiv.org/abs/2607.11529) | 固定地图环境中的搜索/复查导航 | 已审查资料/源码快照，未复现；不能当作已经接入自由三维 AirSim 的导航算法 |

没有核实 commit 的候选不填写虚构版本；接入前重新固定来源、数据与协议。
目前唯一实际运行的外部理解 benchmark 是 SIS 的小样本 smoke；没有 UAV 官方导航成绩。

## 次级世界程序参考

- [Code World Models / GIF-MCTS](https://github.com/nicoladainese96/code-world-models)：
  经 GitHub API 审查 README 与搜索实现，未安装。Generate/fix/improve 候选搜索更适合离线规则选择，
  不应逐帧调用，也不是 UAV 空间记忆 benchmark。
- [EdenLive](https://github.com/VAST-AI-Research/EdenLive)：经 GitHub API 审查 README/文档，未安装。
  程序状态演化与神经渲染分离值得参考，但不是从不确定无人机观测重建记忆的现成系统。

上述审查未固定可复现的完整运行版本；若进入正式实验，需要再 pin commit 和依赖。

## 思路落到我们哪些文件

| 我们的文件 | 当前职责 | 主要参考思路与边界 |
| --- | --- | --- |
| `uav_codemem/world_memory.py` | 观测、实体、时间/revision、resolution、空间 Evidence | UaC 原始层 + MaC 来源/替换 + VideoCoS 空间约束；独立实现，无规则学习 |
| `uav_codemem/world_code.py` | typed artifact、可信校验载入、只读 query DSL | MaC 确定性编译/来源与 VideoCoS 状态查询分离；不是任意 Python kernel |
| `uav_codemem/world_replay.py` | 冻结 pose/depth/2D 日志重放 | 从传感器证据计算米制位置；拒绝 VLM xyz，非米制合法语义保留 |
| `uav_codemem/world_agent.py` | 模型写短查询、最多一次修复 | Code→执行→反馈思想；不改状态，无 fallback |
| `uav_codemem/benchmarks/sis_*` | 数据选择、视频 QA、非米制事件、旧 QA DSL | SIS 评测适配；与新空间维护接口独立 |
| `scripts/bootstrap_videocos.py`、`test_videocos_queries.py` | 第三方查询运行时部署与几何 smoke | 使用独立上游源码/Blender，不把其源码混入主包 |

相关详细审查：[world_memory_review.md](world_memory_review.md)、
[mac_uac_memory_review.md](mac_uac_memory_review.md)、[videocos_query_install.md](videocos_query_install.md)。

## 许可与复制边界

- 当前核查未找到 VideoCoS/MaC 的明确代码 LICENSE；先借鉴方法，不复制其源码进本项目。
- SpatialClaw 有非商业限制，本仓库未复制其源码。
- PatchWorld/WorldCoder 为 MIT，UaC/Self-in-Space 为 Apache-2.0；复制仍需保留许可/NOTICE。
  SIS parser 的许可已保存在 `docs/third_party/Self-in-Space-LICENSE`。
- GIF-MCTS 为 Apache-2.0；EdenLive 第一方与模型/工作台组件的许可不完全相同，不能整体推定可商用。
- 其他候选、数据、模型权重须分别核查许可；仓库能下载不等于数据/权重可再分发。
