# gpu5114 部署

部署根目录：`/data/xhj/code_uav`。`/archive2` 在当前容器为只读，暂不能用于写入。
原有 `/data/xhj/uav_rsi` 只读复用 Blocks.zip，不修改它的代码、环境或凭据。

```bash
cd /data/xhj/code_uav
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple PIP_DEFAULT_TIMEOUT=120 \
  /opt/conda/bin/python scripts/bootstrap_remote.py \
  --root /data/xhj/code_uav --vlm \
  --blocks-zip /data/xhj/uav_rsi/sim/airsim_blocks/Blocks.zip

runtime/venv-stable/bin/python -m pytest
runtime/venv-stable/bin/python -m uav_codemem.cli demo --out runs/demo
runtime/venv-stable/bin/python scripts/bootstrap_graphics.py --root /data/xhj/code_uav

# Download model weights (roughly 30 GB total, plus caches).
# On gpu5114 the HF weight CDN fails TLS validation; ModelScope works.
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  runtime/venv-stable/bin/python -m pip install -e '.[download]'
runtime/venv-stable/bin/python scripts/download_models.py --root /data/xhj/code_uav --source modelscope

# Start only project-owned detached services; no arbitrary process kill.
runtime/venv-stable/bin/python scripts/services.py start --root /data/xhj/code_uav
runtime/venv-stable/bin/python scripts/services.py status --root /data/xhj/code_uav

# Read-only AirSim sensor capture + memory/code; no aircraft motion.
runtime/venv-stable/bin/python -m uav_codemem.cli airsim \
  --out runs/airsim_capture --steps 4 --label building --color yellow \
  --task 'Find the yellow building' \
  --vision-endpoint http://127.0.0.1:8761 --code-endpoint http://127.0.0.1:8762

# Explicitly enabled simulated takeoff and bounded motion (never real aircraft).
runtime/venv-stable/bin/python -m uav_codemem.cli airsim \
  --out runs/airsim_motion --steps 6 --allow-motion --altitude 10 \
  --label building --color yellow --task 'Find the yellow building' \
  --vision-endpoint http://127.0.0.1:8761 --code-endpoint http://127.0.0.1:8762

runtime/venv-stable/bin/python scripts/services.py stop --root /data/xhj/code_uav
```

GPU 建议：0 AirSim 渲染；1 Qwen2.5-VL-7B；2 Qwen2.5-Coder-7B；3 预留并行评测。
不要求为占满显卡而运行多余服务。两种模型服务仅监听服务器 loopback。

AirSim Linux 图形依赖解压在 `runtime/sysroot`，不使用 sudo；系统 NVIDIA 驱动保持不变。
已验证 `-RenderOffscreen` Vulkan 路径，不需要 Xvfb。可选 Xvfb 在此容器仍缺少系统路径下的
xkbcomp，不应作为默认启动路径。所有相机/无人机初始位姿均显式指定，避免 Blocks 1.8.1 的 NaN 创建问题。
模型下载支持 HF 镜像与 ModelScope，TLS 校验不关闭；此服务器实际使用 ModelScope。
固定 accelerate 1.4.0 等版本以复用 `/opt/conda` 的 torch 2.4.1+cu118。

每次 run 使用新目录，避免覆盖已有 SQLite 记忆。
输出含 `summary.json`、`trace.jsonl`、每步 Python 程序、关键帧、深度及 SQLite 证据日志。
code source 字段明确区分 `llm`、`template`、`template_fallback`。
真实模型推理后，运动前会再次采集原始位姿和深度；过期感知、模型失败或未知障碍会阻止移动。
运动模式结束会尝试受控降落，再解除武装及释放 API 控制；降落失败则请求 hover 并保留控制。
默认 `--takeoff-mode velocity`：以最长 1 秒、最大 2 m/s 的垂直速度脉冲和逐次传感器反馈升高，
再稳定保持目标高度；检查 RPC 成功和实测高度（误差不超过 0.5 米）。总上升截止为 80 秒。
移动也采用有界 `moveByVelocityZ`，每个脉冲不超过 2 秒，之后停止水平速度。
Blocks 的路径 API 在约 6 cm 的残余误差处仍未完成，即使截止从 20 延长到 60 秒；
官方 moveOnPath 使用精确端点完成逻辑。因此默认不依赖它，而不是把 False 当成功。
`--takeoff-mode altitude/builtin` 保留严格路径 API 诊断模式。降落截止 60 秒，RPC socket 截止 90 秒。
AirSim 历史碰撞标志和本轮新增碰撞分开记录，不把初始生成时的地面接触算作本轮碰撞。
`processed_observations.jsonl` 包含实际检测和可用时间，可用于离线回放；
`validation_frames/` 保存推理后的动作校验帧，`trace.jsonl` 保存 RPC 返回与执行时间。
