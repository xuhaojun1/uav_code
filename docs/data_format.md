# Observation JSONL

每行是一个已获得的观测；所有相对文件路径相对于 JSONL 的目录。

```json
{"frame_id":"frame_00001","timestamp":1.0,"available_at":1.1,
 "rgb":"frames/00001.png","depth":"frames/00001.depth.npy","depth_kind":"z",
 "intrinsics":[[320,0,319.5],[0,320,179.5],[0,0,1]],
 "world_from_camera":[[1,0,0,0],[0,0,1,0],[0,-1,0,10],[0,0,0,1]],
 "position":[0,0,10],"pose_source":"sensor",
 "detections":[{"label":"car","color":"red","bbox":[100,100,180,160],"confidence":0.8}]}
```

- 时间为 episode 内非负秒数；available_at >= timestamp，表示结果何时可被决策使用。
- 世界坐标为 ENU 米制；相机为 x 右、y 下、z 前；world_from_camera 是相机到世界变换。
- depth 必须为浮点 HxW NPY 米制数组。z 是相机轴向深度，ray 是沿视线的距离。
- 不能直接输入 OpenUAV/AerialVLN 导出的 uint8/0..1 编码深度；需从原始接口拿米制深度，
  或显式且正确地解码并转换其 depth convention。
- bbox 是原图像素坐标，不是归一化坐标。视觉服务会把 0..1000 bbox 转换到原图。
- 必须有可信位姿/尺度；未知位姿情况下不能把模型猜测坐标写进米制记忆。
- 回放不得向 code 注入目标真值位置、未来帧、完整未观测地图或评分用 privileged diagnostics。

在线运行中 `observations.jsonl` 是原始采集记录，`processed_observations.jsonl` 包含检测结果及
模型延迟后的 `available_at`。若要回放同一批检测，选择后者并不再传入视觉服务参数。
运动前刷新帧保存于 `validation_frames/`，只用于新鲜深度和自身状态，不会凭空补上目标识别。
`collision_raw` 是 AirSim 粘滞的历史标志；`collision` 表示本轮开始后出现的新碰撞。
