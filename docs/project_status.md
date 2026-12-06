# UAV Code as Memory：项目进度与交接

更新日期：2026-12-06。实现基线：`21d712d`（World Memory v1）。
本文件记录已完成工作与已知问题；后续实验方案见 [research_plan.md](research_plan.md)，
参考仓库、实际使用方式与许可边界见 [repository_map.md](repository_map.md)。

## 一句话状态

已有可维护、可回放、可查询的空间记忆第一版，工程链路已跑通；
**还没有独立 benchmark 证明 code memory 的收益，也没有官方导航成绩。**
当前重点是感知/关联质量与公平对照，不是继续安装视频生成模型。

## 目标与当前选择

- 先验证航拍场景理解、历史回忆、空间/时间推理，再验证导航下游。
- 原始证据是信息源；typed Python 是可重建状态视图，不是唯一存储。
- 可信代码维护状态；模型主要提出只读查询，不逐帧自由重写整个世界程序。
- 借 VideoCoS 的空间状态/查询分离、MaC 的 Evidence/显式状态替换、UaC 的原始记录与 typed view 分层。
- PatchWorld 式自动规则修补、WorldCoder 式动力学学习是后续方向，当前未实现。
- 不需要 H3；Blender 保留为可选几何验证后端，不是 v1 运行前提。

## 三条代码路径：不要混为同一个协议

| 路径 | 入口/输出 | 已实现与边界 |
| --- | --- | --- |
| 旧 AirSim 导航原型 | `uav_codemem.cli` / `ReturnDecision` | 世界/自身/探索/任务记忆，有界动作校验；模型失败可记录 template_fallback；仅仿真 |
| SIS 非米制 QA | `uav_codemem.benchmarks.sis_*` / `ReturnAnswer` | 航拍窗口抽取记录 + 受限查询，`cite` 校验已读证据；最多一次修复，无答案 fallback |
| 新 World Memory v1 | `world_memory/world_code/world_replay/world_agent` / `ReturnEvidence` | typed 空间状态、因果快照、冲突/过期处理、可信编译、只读查询；与前两条路径独立 |

SIS 每题由 evaluator 调度查询，不是 Qwen 自主决定何时维护世界。
新 v1 的查询接口也不是通用 Python kernel：最多 12 个固定 SDK 查询调用，禁止循环、
任意属性、文件、网络与动作。SIS 的有界循环语法不适用于新 v1。

模型查询均由 AST 解释器处理，不 exec/eval。
新 v1 仅对 hash 校验且与可信编译器源码逐字一致的 typed artifact 执行已验证内存字节；
不能把它当成任意 Python 沙盒。

## 已完成的阶段与证据

### 1. AirSim + 本地模型基础闭环

已部署 Blocks 1.8.1 离屏 Vulkan、RGB/DepthPlanar/pose 接入、Qwen2.5-VL-7B 与
Qwen2.5-Coder-7B 服务。历史最终 run：`runs/airsim_closedloop_v05`。

- 6 步模型代码，0 模板回退；2 次转向、1 次移动 RPC 成功。
- 3/6 步视觉 JSON 解析失败，均安全停留；实测水平位移约 2.54m，最终降落成功。
- 未确认找到目标；没有 SR/SPL/NE，不是官方导航复现。

详细历史记录见 [verification.md](verification.md)。其中 52 项测试是当时的版本计数，不是当前总数。

### 2. SIS-Bench 小样本 smoke

固定 13 类各 2 题，共 26 题；其中 10 题是记忆子集。不是全量论文复现。
26 题视频基线 18/26；仅题目/选项控制 11/26，恒选 A 也为 11/26，说明小样本先验偏置不能忽略。

同一 10 题记忆子集：

| 条件 | 正确/计划题数 | 无效代码 |
| --- | --- | --- |
| 完整采样视频 | 6/10 | 0 |
| 最后 8 个采样帧 | 5/10 | 0 |
| 文本记忆 | 3/10 | 0 |
| 结构化记忆 | 5/10 | 0 |
| 旧 code memory | 2/10 | 6 |

结构化/code 共享相同观测内容与 hash；但生成预算不同，不能称 compute-matched。
抽取了 40 个窗口，2 个 JSON 失败保留原文；SIS 无可信米制 pose/depth，未做 3D 融合。
共享记忆构建耗时 217.74s，不能仅凭查询延迟宣称端到端加速。
这些题已经参与错误分析，后续只能作为回归集，不能再称未见测试集。
完整设置和证据位置见 [benchmarks.md](benchmarks.md)。新 World Memory v1 尚未接入 SIS。

### 3. SIS 查询协议修复

在新编写的 12 个合成开发题上修复 `cite`、输入/输出约定、白名单语法和诊断反馈。
v2.2 首次合法 9/12，最多一次修复后合法 11/12，正确 9/12。
这是同一开发集上的迭代，不是 held-out SIS 增益；合法程序仍可能给出错误答案。
详见 [code_protocol.md](code_protocol.md)。其中 146 项测试为该历史版本的计数。

### 4. VideoCoS 只读查询安装

固定源码与 Blender 4.5.14 LTS、独立 Python 3.11/ffmpeg 已安装。
官方离线测试 7 项通过；合成 Blender 场景 10 项查询检查通过，无 API 调用。
作者 demo 下载遇到 CDN TLS 校验问题，尚未跑通作者 demo。
完整视频感知/codification、Docker 更新任务、T5–T7、H3 均未运行。
该 demo 下载问题不阻塞我们独立 v1。详见 [videocos_query_install.md](videocos_query_install.md)。

### 5. World Memory v1：当前实现

已实现追加式观测、episode/scene 实体隔离、知识时间/revision 快照、静态冲突、动态 TTL、
非米制语义保留、显式证据修正、确定性 typed Python 导出和只读 Evidence 查询。
模型不参与基础回放，也不能直接写持久世界程序。

- 本地、gpu5114 **各 222 项测试通过**，其中本轮新增 69 项；新增代码静态检查通过。
- 合成回放：4 帧、6 条米制观测、2 个 track；最终 1 ok、1 stale。
- 冻结 AirSim：4 帧、7 个检测；3 条米制、4 条 non_metric，后者均缺少框内有效深度。
  5 个 track 不代表认证的 5 个真实物体。
- 导出/载入后查询结果一致；这是实现一致性，不是感知正确率或表示优越性。
- 1 次 gt-6.2-sol-a 调用首次生成合法历史距离查询，0 修复/0 fallback，返回约 16.88m 与证据。
  输入是合成状态；索引时间 12、查询时间 2，不可当因果 held-out 成绩。
  保存的程序在知识时间 2 的状态上离线重放结果一致，未新增 API 调用。

详见 [world_memory_v1.md](world_memory_v1.md)。提交 `21d712d` 已推送；11 个发布文件与服务器 hash 一致。
过去协议诊断另有 3 次 HTTP 尝试（2 次 400、1 次成功）；两轮已保存 API 记录合计 4 次尝试、
2 次成功响应。不要把 400 算模型输出，也不要混成模型排名。凭据未保存到代码/状态/日志。

## 位置、运行方式与当前环境

- GitHub：<https://github.com/xuhaojun1/uav_code>，分支 `main`。
- 本地正式仓库：`/Users/xuhaojun.9/jd/project/code_uav/`。
- 远程：`ssh gpu5114`；同步目录 `/data/xhj/code_uav/`，不是 Git checkout。
- 稳定环境：`/data/xhj/code_uav/runtime/venv-stable/bin/python`。
- 冻结 v1 最终结果：`runs/world_v1_airsim_frozen_20261206_final/`；输入为
  `runs/airsim_vlm_code_v01/processed_observations.jsonl`，未改写原输入。
- SIS 历史 run：`benchmarks/sis/runs/`；VideoCoS 成功部署 run：
  `benchmarks/videocos/runs/query_install_20261206_v3/`。

2026-12-06 本次只读核查：AirSim RPC 可达，vision/code 均 ready；4 张 RTX 4090 约 24GB，
GPU 0 渲染、1/2 模型、3 空闲。`/data` 约 1.1TB 可用；`/archive2` 约 2.0TB 可用但为只读挂载。
服务/GPU/磁盘是时点信息，下次执行前应重新核查，不要为占满四卡启动无关服务。

```bash
cd /data/xhj/code_uav
runtime/venv-stable/bin/python -m pytest -o addopts= -q
runtime/venv-stable/bin/python -m uav_codemem.world_replay demo \
  --out /data/xhj/code_uav/runs/world_v1_demo_NEW
```

选择不存在的输出目录；基础回放不需模型/API/GPU，不执行飞行。
现有 API endpoint 为 `https://modelservice.jdcloud.com/v1`，模型名 `gt-6.2-sol-a`；
凭据仅由本地调用者提供，不复制到服务器。不要在总结/日志里记录凭据内容。

## 下一轮最重要的缺口

1. 独立评测尚缺：先分离“受控正确状态上的查询”和“真实观测的维护”，再接未见 SIS。
2. 感知与关联：有效深度不足、无外观/多假设身份跟踪；SIS 的窗口语义可能混淆场景切换和自身运动。
3. 自身/相机历史：新 v1 仅保留 camera journal，尚无独立几何 camera_history；旧导航自身记忆不是已移植功能。
4. 修正只是引用/因果/状态检查，尚无视觉重投影验收、自动学习规则或 OS 隔离的候选修补。
5. 几何位置、误差半径、TTL/关联门限均是启发式；track 数不是物体数，未检测不证明不存在。

没有证据将问题归因于 Qwen 能力上限。换模型只能作为独立诊断因素；
Python + 相同可信函数应与 JSON + 相同函数结果一致，必须把维护机制、计算和表示格式的收益分开。
后续具体顺序和验收规则见 [research_plan.md](research_plan.md)。

## 继续工作前的约束

保护用户修改，先检查 Git；每次实验新目录并保留失败分母、修复、fallback、来源与运行配置。
不覆盖旧结果、不关闭 TLS、不 sudo/remount、不自动下载 H3。
不修改其他 UAV 项目或其凭据，不变更现有服务/依赖，不在文档更新任务中启动新飞行/API/训练。
