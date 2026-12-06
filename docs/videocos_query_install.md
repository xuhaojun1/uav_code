# VideoCoS：只装场景记忆查询，不装 H3

项目更新：独立 [World Memory v1](world_memory_v1.md) 已完成，不依赖本文尚未下载成功的作者 demo。
本页的 7 项官方测试和 10 项合成查询是 VideoCoS 查询运行时部署结果，不是 SIS/导航成绩。
统一进度与参考仓库状态见 [project_status.md](project_status.md)、[repository_map.md](repository_map.md)。

## 已完成与边界（2026-12-06）

gpu5114 已安装固定版本 VideoCoS 源码、Blender 4.5.14 LTS、独立 Python 3.11 环境、
pytest 8.3.5、便携 ffmpeg 7.0.2。缺少的 libxkbcommon0 只解压到本项目独立 sysroot。
没有 sudo、Docker daemon 安装、系统库/驱动升级，也没有更改现有 AirSim、vision、code 服务。

本轮安装的是 **已有 scene.blend → 空间/历史查询**。不安装 H3、Wan 等神经视频生成模型；
也没有安装完整的视频感知模型或跑通视频 → scene.py/scene.blend 的 codification。
后者仍需要感知证据、Docker 代码隔离及上游 handoff 依赖检查，不能和查询阶段混为一谈。

| 内容 | 实际状态 |
| --- | --- |
| 官方源码 | commit `91e105d6c9637030207d31c249937960ebd35507`，独立安装，未 vendoring |
| Blender/ffmpeg | 已安装，版本命令和实际查询正常 |
| 官方离线测试 | 7 passed；全 45 题 demo 的拆分测试 1 deselected |
| 实际 Blender 查询 | 合成场景 10 项检查通过，API 请求为 0 |
| 作者预构建 demo | CDN TLS 证书校验失败，尚未下载，未跑 fake demo |
| Docker 更新测试、T5–T7 | 未运行，不计作通过 |
| 视频感知、场景代码构建 | 未安装完整模型，未验证端到端 |
| H3 神经视频生成 | 未安装、不需要 |

合成检查包括：固定查询工具集、禁用自动脚本、三个实体库存、5m 中心距离、3m 包围盒间距、
3m 右侧关系、精确历史帧位姿、相机历史、更新/非法帧/未知 ID 拒绝、答案提交及输入文件 hash 不变。
这是部署验证，**不是场景理解准确率，更不是 code memory 效果提升证明**。

最终成功目录：`/data/xhj/code_uav/benchmarks/videocos/runs/query_install_20261206_v3/`。
v1（缺系统库）与 v2（测试 Task 参数缺失）的失败日志仍保留，没有覆盖。

## 路径

```text
/data/xhj/code_uav/
  third_party/videocos/91e105d6c9637030207d31c249937960ebd35507/  # 原始源码
  third_party/videocos/downloads/                              # 校验后的归档
  runtime/videocos/venv/                                      # 独立 Python
  runtime/videocos/blender/blender-4.5.14-linux-x64/             # 真正 Blender
  runtime/videocos/sysroot/                                   # 专用图形库
  runtime/videocos/launcher/blender                            # 局部 LD_LIBRARY_PATH
  runtime/videocos/install.json                               # 版本、路径、校验值
  benchmarks/videocos/demo/                                   # 只读 T1–T4 evidence（待下载）
  benchmarks/videocos/runs/                                   # 每次新建 run
```

`VIDEOCOS_BLENDER_DIR` 应指向 **launcher** 目录，而不是真正 Blender 目录；
上游 worker 清理环境变量，启动器才能让缺失库只对该进程生效。
`/data` 本次检查还有约 1.1 TB 可用；`/archive2` 只读，没有修改挂载。

## 重跑查询 smoke

选择一个不存在的输出目录；脚本拒绝覆盖已有结果：

```bash
cd /data/xhj/code_uav
runtime/videocos/venv/bin/python scripts/test_videocos_queries.py \
  --root /data/xhj/code_uav \
  --out /data/xhj/code_uav/benchmarks/videocos/runs/query_smoke_NEW_NAME
```

只运行固定 QueryTools，不调用模型 API、`run_python` 或飞行控制。可信合成 fixture 构建脚本
只用于生成已知测试几何，不读取视频、不代表三维重建。
上游 `--no-docker` 对 T1–T4 有正式支持，并拒绝 update tasks；这不等价于 OS sandbox。
不要把任意未知 .blend 或模型生成 Python 放在这个模式下执行。

## 重新安装/补 demo

本次源归档来自 `git archive`，SHA256：
`4d5babff02f6d84dfd3a3eaaa476cc0dad71813ea464d6147474f224a7ab6570`。
从相同 commit 导出的归档必须匹配，脚本也检查安装后源码文件未改。

```bash
cd /data/xhj/code_uav
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
  /opt/conda/bin/python scripts/bootstrap_videocos.py \
  --root /data/xhj/code_uav \
  --source-archive /data/xhj/code_uav/third_party/videocos/downloads/VideoCoS-91e105d.tar \
  --skip-demo
```

删掉 `--skip-demo` 会尝试下载固定 demo revision：
`d96a0f74996bd7185a5cc91fdbfaac6565b83fc4`。
官方 HF 与镜像跳转后的 Xet CDN 均有证书问题；现有 conda CA 和直接连接也未解决。
未关闭 TLS，未修改可信证书。网络恢复后可再次尝试，或用 `--demo-archive /明确路径/VideoCoS-demo.zip`
提供已取得的 zip；固定 SHA256 为
`70cda44b6f00da4f1a83f54f1710bed6d1cca193dd14b5c006f17bdb336bad1e`。

安装脚本只解压含 T1–T4 题目的 scene.blend、scene.py、bench_records.json，
逐文件校验作者 SHA256SUMS，不下载原始视频、不解压生成结果或 T5–T7 场景。
demo ready 后 smoke 会运行官方 `--fake --families T1,T2,T3,T4 --no-docker`。
fake 的 scripted turns 不是网络 API 请求，fake 分数没有模型效果意义。

## 为什么不需要 H3

我们的验证对象是记忆状态、历史证据及空间推理，不是新视角视频画质。
Blender 的依赖图/几何查询与 H3 神经视频生成相互独立。
未来从视频写 scene.py 时，可以保留少量 Blender 重投影渲染做证据一致性检查；
这种内部验证不需要 H3，不能把所有几何校验也一起去掉。

上游源码未找到明确顶层代码 LICENSE，暂不复制进本项目 Apache-2.0 源码。
后续借鉴应区分方法重实现、独立第三方依赖和源码复制的许可要求。
