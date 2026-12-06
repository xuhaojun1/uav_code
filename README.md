# UAV-CodeMem v0.1

无人机可执行时空记忆原型：追加式 SQLite 证据日志、严格因果快照、
对象/自身运动/探索记忆、受限 Python 推理和独立动作校验。

This is a simulation research prototype, not a real-aircraft flight stack.
All generated programs run in a small interpreted Python subset, never in `exec`.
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
测试 52 项通过；完整边界和统计见 `docs/verification.md`。
