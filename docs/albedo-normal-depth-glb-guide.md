# 基于 Albedo/Normal/Depth 的更干净 GLB 生成说明

## 结论先说

- 可以明显减少碎屑、提升几何稳定性。
- 但在当前 Hunyuan3D-2 开源推理链路下，`albedo/normal/depth` 不能直接作为完整几何监督输入，因此不能承诺“绝对完美”重建。
- 可落地方案是：用 `depth + normal` 生成更可靠前景掩码，再驱动 shape 生成，并在 mesh 后处理阶段去除浮岛碎片。

## 为什么会有碎屑

- 单图 3D 重建本身存在不确定性，背景干扰或遮挡容易诱发离散小连通块。
- 当输入前景边界不干净（例如 alpha 不准）时，体素解码后 marching cubes 会提取到小碎片。

## 增强方案（本仓库可直接实现）

1. **输入图预处理**
   - 使用 `albedo` 作为颜色。
   - 从 `depth` 估计前景 mask（自动阈值 + 形态学开闭）。
   - 用 `normal` 有效性进一步约束 mask（过滤无效背景区域）。
   - 输出 RGBA 条件图（alpha 来自融合 mask）。

2. **形状生成**
   - 用上述 RGBA 作为 `Hunyuan3DDiTFlowMatchingPipeline` 输入。
   - 可按显存/速度调 `octree_resolution`、`num_chunks`。

3. **网格清理**
   - `FloaterRemover` 去除小连通碎片。
   - `DegenerateFaceRemover` 清理退化面。
   - 可选保留最大连通域，进一步抑制孤立碎块。

4. **贴图生成**
   - 使用 `albedo` 图做纹理生成输入，得到带颜色 `glb`。

## 目录与文件建议

- 输入目录（示例）：
  - `assets/demo1_albedo.png`
  - `assets/demo1_depth.png`
  - `assets/demo1_normal.png`
- 输出目录（示例）：
  - `tmp/demo1_mask.png`
  - `tmp/demo1_rgba.png`
  - `tmp/demo1_clean.glb`

## 运行前环境变量（离线）

```bash
export HY3DGEN_MODELS=/home/admin/Hunyuan3D-2/models
export HF_HUB_OFFLINE=1
```

## 使用脚本

请使用新增脚本 `enhanced_maps_demo.py`，支持：

- `--albedo` / `--depth` / `--normal`
- `--output`
- `--shape-subfolder`（默认 `hunyuan3d-dit-v2-0`）
- `--paint-subfolder`（默认 `hunyuan3d-paint-v2-0`）
- `--mc-algo`（`mc` 或 `dmc`）

## 重要边界

- 若 depth 是相对深度（非真实尺度），仍可用于分割前景，但不等价于精确几何重建。
- normal 图若质量差，只建议作为 mask 辅助，不应强行作为主约束。
- 要进一步提升精度，通常需要多视图输入或额外几何优化步骤（当前最小脚本未包含）。
