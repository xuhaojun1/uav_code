# v0.1 实际验证：2026-12-06

本页保留旧 AirSim v0.1 的历史结果，包括当时的 52 项测试计数；不要改写成新记忆模块的成绩。
当前项目各路径、222 项测试与 World Memory v1 回放见 [project_status.md](project_status.md)。
官方导航 SR/SPL/NE 仍未评测。

这是仿真原型。没有官方 SR/SPL/NE 成绩，没有宣称找到目标或完成真机部署。

- 本地/远程测试：52 项通过；Ruff 检查通过。
- 合成 4 帧回放：2 个对象，inspect → approach → approach → inspect。
- 实际 AirSim：Blocks 1.8.1，Vulkan RenderOffscreen，原始 RGB 和米制 DepthPlanar 成功采集。
- Qwen2.5-VL-7B 和 Qwen2.5-Coder-7B：分别在 GPU 1/2 加载，实际推理接口成功。

最终运行：`/data/xhj/code_uav/runs/airsim_closedloop_v05`。

| 项目 | 结果 |
|---|---|
| 步数 | 6 |
| code source | llm 6，template_fallback 0，本轮无修复 |
| 控制 | rotate 2、move 1；三个 RPC 均成功 |
| 感知解析失败 | 3 步，安全停留，不执行移动 |
| 起飞 | 6 个有界垂直脉冲，目标 10 m，实测 9.975 m |
| 实测水平位移 | 约 2.54 m，不是假称已到建议的 4 m waypoint |
| 本轮新增碰撞 | 0；不等于碰撞安全保证 |
| 目标验证 | verified_found=false |
| 降落 | 成功，随后解除武装、释放 API 控制 |
| 事件/对象 | 93 / 2 |
| 循环耗时 | 46.83 s，不含初始化/降落 |

初轮没有移动的四步观测测试为 llm 2 / fallback 2，后续修复了顶层 ReturnDecision 提示和 found 证据校验。
保留所有旧 run，包括失败的初始化尝试；未覆盖旧 SQLite 日志。

路径 API 在残余约 6 cm 处仍超时，默认改用时长有界的速度控制，仍检查 RPC 与传感器状态。
默认不是直接执行模型给出的坐标，也不是任意 Python exec。

当前主要问题：VLM 输出 JSON 在复杂视图下不稳定（本轮 3/6 失败），应优先接结构化生成/修复或 grounding。
后续再做固定预算下的 code vs 文本/固定工具基线及记忆、探索、确认消融。

服务器项目 `/data/xhj/code_uav` 约 39 GB；`/archive2` 只读；`/data` 约 1.1 TB 可用。
最后检查时 GPU 0 的 AirSim、GPU 1/2 的模型服务运行，GPU 3 预留。
停止服务：`runtime/venv-stable/bin/python scripts/services.py stop --root /data/xhj/code_uav`。
