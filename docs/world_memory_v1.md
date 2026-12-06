# UAV World Memory v1

2026-12-06。第一版实现了证据驱动的记忆维护器、typed Python 状态导出和只读代码查询。
它与原有 SIS 查询协议、AirSim 飞行/动作校验相互独立，不改原有运行行为。
不依赖 VideoCoS demo、H3、Blender、Docker 或大模型来完成基础回放。

项目历史/进度、参考仓库和下一轮实验分别见 [project_status.md](project_status.md)、
[repository_map.md](repository_map.md)、[research_plan.md](research_plan.md)。

## 现在真正实现了什么

1. 原始观测追加写入 SQLite；同一 observation ID 重复提交是幂等操作，不能覆盖旧内容。
2. scene/episode 隔离的稳定实体 ID；无可信 instance key 时，只做保守的米制位置关联。
   非米制观测不靠相同标签强行合并，track 数不能当作真实物体数量。
3. 区分 observed_at 和 available_at，并支持按知识时间和 revision 重建状态。
4. 静态状态只融合相容观测；位置、坐标系或语义冲突不默默覆盖，返回歧义/不可用。
   动态位置取最新已到达观测，检查明显速度异常；过期位置返回 stale。
5. 显式证据修正：只能引用同场景、同实体、已到达且未失效的观测。
   使用 expected_revision 防止旧提案提交；回放后必须得到一个 fresh/compatible 状态。
   原始观测仍在历史中，修正不会物理删除证据。
6. 确定性生成可执行 `world.py`：Observation、EntityFact、Resolution、SceneNote 等 typed 常量
   加可信 WorldView 运行时。模型不自由编写或修改这份持久状态。
7. 加载时检查 state/code hash，并要求 Python 与可信编译器重新生成的源码逐字一致；
   仅执行已验证的内存字节，防止验证后文件更换。任意模型查询程序从不交给 exec/eval。
8. 只读查询包括 find、position、distance、relative、history、notes、summary。
   返回 Evidence，携带来源 ID、查询上下文 ID、状态、时间、revision 和限制说明。
9. 可选模型入口：模型写短查询 cell，最多一次协议修复；无模板或自然答案 fallback。

## 文件

| 文件 | 职责 |
| --- | --- |
| `uav_codemem/world_memory.py` | typed 观测、状态维护、因果快照、显式修正、空间/历史函数 |
| `uav_codemem/world_code.py` | 确定性 Python 编译与验证载入、受限查询解释器 |
| `uav_codemem/world_replay.py` | 已冻结 pose/depth/2D 检测日志的回放与 CLI |
| `uav_codemem/world_agent.py` | 短查询生成、执行反馈与一次修复接口 |
| `scripts/world_query_api.py` | 本地小预算 JD Cloud 诊断，默认 gt-6.2-sol-a |
| `tests/test_world_*.py` | 新维护器、查询、编译、回放和模型接口测试 |

## 最快跑起来

本地在 code_uav 仓库已安装依赖的 Python 环境中运行；远程使用下面的独立原稳定环境：

```bash
cd /data/xhj/code_uav
runtime/venv-stable/bin/python -m uav_codemem.world_replay demo \
  --out /data/xhj/code_uav/runs/world_v1_demo_NEW

runtime/venv-stable/bin/python -m uav_codemem.world_replay replay \
  --observations /data/xhj/code_uav/runs/airsim_vlm_code_v01/processed_observations.jsonl \
  --out /data/xhj/code_uav/runs/world_v1_airsim_NEW \
  --episode airsim-frozen-v1 --scene-id airsim-blocks
```

必须选不存在的输出目录，脚本不覆盖结果。回放不会调用 AirSim 或执行飞行，不会重跑 VLM。
输入米制位置仅由 2D bbox + sensor pose/depth 推出，忽略检测字典里的 p_world。
没有有效深度、未知坐标系或不合法深度编码时，保留合法 2D 语义为 non_metric，不补造坐标。
缺失检测也不是已验证的目标不存在。

每次 run 输出：

```text
raw_observations.jsonl           原始 frame 记录，不重写源文件
world.sqlite                    观测、日志、修正事件
update_trace.jsonl               接受/拒绝、non_metric 保留及 revision
revisions/step_*/world.py        每步 typed 状态版本
artifact/{world.py,state.json,manifest.json}  最终可执行记忆
query_probes.json                只读查询及来源
summary.json                    实际回放统计
```

## 查询与更新例子

查询不是每题重写 scene.py；同一个版本的世界状态被重复读取：

```python
bridges = mem.find('scene-0', label='bridge')
cars = mem.find('scene-0', label='car')
a = bridges['value']['entities'][0]['entity_id']
b = cars['value']['entities'][0]['entity_id']
result = mem.distance(a, b)
ReturnEvidence(result)
```

先检查类别是否存在；这里是已知存在实体的示例，不是通用缺失处理程序。
无实体时应返回 find 的库存证据，不制造 ID。程序允许赋值、字面量、索引和固定 SDK 调用，
禁止 import/循环/函数/任意属性/文件/网络/动作；最多 12 次查询，最后一次 ReturnEvidence。

历史问答必须先选定 WorldView 的知识时间，避免把当前索引带进过去的题目。
API 诊断脚本支持 `--as-of`；查询 cell 混合晚于最终结果的知识上下文会被拒绝。

修正例子（这是操作接口，不是模型已学会正确修正的结论）：

```python
memory.resolve(
    resolution_id='fix-001', entity_id=entity_id, scene_id='scene-0', timestamp=processing_time,
    superseded_ids=['older-observation'], replacement_ids=['checked-observation'],
    reason='Depth evidence was checked', expected_revision=memory.store.version,
)
```

校验保证引用、因果和状态一致性，**不保证调用者选的替代观测在视觉上正确**。
V1 没有自动图像重投影验收，也没有学习世界动力学规则。

## 可选 API 诊断

只在本地运行；key 文件路径由调用者提供，不复制到服务器/状态/日志：

```bash
python scripts/world_query_api.py \
  --artifact runs/world_v1_demo_NEW/artifact \
  --key-file /明确的本地凭据路径 \
  --question 'bridge 与 car 的距离是多少？' --as-of 2 \
  --out runs/world_v1_api_NEW --repairs 1
```

默认 endpoint 为 `https://modelservice.jdcloud.com/v1`，模型为 `gt-6.2-sol-a`。
单次最多 768 completion tokens，总共最多两次请求；省略 temperature，无 HTTP 自动重试。
这是 bounded 请求/token 预算，不是精确美元预算；没有可靠价格就不估计费用。

## 本轮验证

- 本地、gpu5114 全部 **222 tests passed**，其中本轮新增 69 项。新增文件静态检查通过。
- 合成投影回放：4 帧、6 条实体观测、2 个 track；最后一帧目标离开视野后，动态目标位置变 stale。
  原数据视图与 Python 导出后载入的查询结果一致。
- 已有 AirSim 日志冻结回放：4 帧、7 个检测；3 条有有效米制位置，4 条无有效框内深度。
  无深度语义保留为 non_metric，不当作米制坐标；关联结果不代表真实物体个数。
- `gt-6.2-sol-a` 单例诊断：**1 次 API 请求**，656 input / 56 completion / 712 total tokens。
  模型生成历史距离查询，首次合法、无修复、无 fallback，返回约 16.88m 与来源和不确定性。
  输入是合成状态索引，不是视频；返回实际模型标识 `gpt-6.2-sol-2026-11-17`。
  该诊断当前索引时间为 12、查询时间为 2；样例中所有实体观测均在 2 之前，
  仍不能将它当作因果/held-out benchmark。后续时序评测统一用 `--as-of` 限制模型索引。

## 下一阶段仍需什么

这版是可运行的记忆维护底座，不是“已证明更好的 code memory”。
Python 是 typed state + 可信查询函数；同样的函数配 JSON 数据理应给出同样结果。
科研对照必须加入“结构化数据 + 相同工具”，区分计算收益、表达形式与维护机制的收益。

下一步固定独立题目/轨迹，对比文本、结构化、固定空间工具、受限代码查询；
分别测信息遗漏、实体关联、更新冲突、答案/证据正确率和开销。
当前真实回放暴露的输入限制是深度可用性与跨帧身份，不是 H3 或 GPU 安装。

V1 不做完整视频三维重建、mesh/碰撞查询、相机可见性推断、自动场景切分或自动 code-rule 学习；
历史 camera 记录保留在 journal，尚未提供独立几何 camera_history 工具。
不接管旧 SIS/导航评测，不复用旧开发题来宣称 held-out 增益，不下载 H3。
位置融合、误差半径、TTL 与关联门限均为工程启发式，需独立校准；单实体 active 观测超过 256
时位置查询返回 capacity，不以截断后的结果假装精确。
