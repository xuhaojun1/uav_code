# UAV-CodeMem v0.1

项目交接入口：[当前进度](docs/project_status.md) · [参考仓库与实际使用方式](docs/repository_map.md) ·
[下一轮研究计划](docs/research_plan.md)。更新于 2026-12-06；区分已实现、历史验证与待实施方向。

无人机可执行时空记忆原型：追加式 SQLite 证据日志、严格因果快照、
对象/自身运动/探索记忆、受限 Python 推理和独立动作校验。

This is a simulation research prototype, not a real-aircraft flight stack.
All model-generated query programs run in a small interpreted Python subset, never in `exec`.
Typed world-state artifacts are deterministically compiled and loaded only after exact-source validation.
No SpatialClaw source code is vendored; its code-and-feedback design is acknowledged.

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
.venv/bin/uav-codemem demo --out runs/demo
```

完整部署、数据格式、局限与实际验证结果见 `docs/`。GPU 模型服务是可选组件，
离线单元测试和合成回放不需要模型或 GPU。

已在 gpu5114 完成真实 AirSim + 两个 7B 模型的六步模拟闭环：6 步模型代码、0 模板回退，
2 次转向/1 次移动 RPC 成功，最终降落成功。3 步 VLM JSON 解析失败并停留，未确认找到目标。
完整边界和统计见 `docs/verification.md`。

新增两层 benchmark 路线：SIS-Bench 无人机场景理解与记忆、UCS-Bench 长期空间记忆，
再以 OpenUAV/TravelUAV 验证下游导航。第一版 SIS 适配器支持固定分层小样本、
官方数据哈希校验、视频 QA 基线和相同事件记忆内容上的结构化/code 配对对照。
它是离线非米制记忆 smoke，不能当作论文全量复现或导航提升证据。
运行方法和公平比较边界见 `docs/benchmarks.md`。

## World Memory v1

新增真正负责状态维护的独立模块：原始观测不覆盖、稳定实体/场景隔离、因果版本快照、
带证据的冲突修正，以及可执行 typed Python 状态导出。无有效深度的检测保留为非米制记忆，
不会让模型编造三维坐标；模型只生成只读查询，不自由改写持久世界程序。

```bash
python -m uav_codemem.world_replay demo --out runs/world_v1_demo_NEW
python -m uav_codemem.world_replay replay \
  --observations /明确路径/processed_observations.jsonl --out runs/world_v1_replay_NEW
```

输出 `world.sqlite`、每步 revision、`artifact/world.py`、来源与查询 trace。
完整说明与可选 `gt-6.2-sol-a` 小预算查询见 [world_memory_v1](docs/world_memory_v1.md)。
本地和 gpu5114 当前 **222 项测试通过**；这不是 benchmark 提升结论。
