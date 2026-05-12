import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image

from hy3dgen.shapegen import (
    DegenerateFaceRemover,
    FloaterRemover,
    Hunyuan3DDiTFlowMatchingPipeline,
)
from hy3dgen.texgen import Hunyuan3DPaintPipeline


def _load_rgb(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def _load_depth(depth_path: str, target_hw: tuple[int, int]) -> np.ndarray:
    depth = np.array(Image.open(depth_path).convert("L"), dtype=np.uint8)
    h, w = target_hw
    if depth.shape != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    return depth


def _load_normal_valid_mask(normal_path: str, target_hw: tuple[int, int]) -> np.ndarray:
    normal = np.array(Image.open(normal_path).convert("RGB"), dtype=np.uint8)
    h, w = target_hw
    if normal.shape[:2] != (h, w):
        normal = cv2.resize(normal, (w, h), interpolation=cv2.INTER_LINEAR)
    normal_f = normal.astype(np.float32) / 255.0
    # normal validity: vector length should not be near zero.
    length = np.linalg.norm(normal_f * 2.0 - 1.0, axis=2)
    return (length > 0.15).astype(np.uint8)


def build_rgba_from_maps(albedo_path: str, depth_path: str, normal_path: str):
    albedo = _load_rgb(albedo_path)
    h, w = albedo.shape[:2]
    depth = _load_depth(depth_path, (h, w))
    normal_valid = _load_normal_valid_mask(normal_path, (h, w))

    # Robust depth normalization + OTSU foreground split.
    d = depth.astype(np.float32)
    p1, p99 = np.percentile(d, [1, 99])
    if p99 <= p1:
        d_norm = np.clip(d, 0, 255).astype(np.uint8)
    else:
        d_norm = np.clip((d - p1) / (p99 - p1) * 255.0, 0, 255).astype(np.uint8)
    _, depth_mask = cv2.threshold(d_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Combine depth and normal priors.
    mask = ((depth_mask > 0) & (normal_valid > 0)).astype(np.uint8) * 255

    # Morphology: remove speckles and fill small holes.
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    rgba = np.dstack([albedo, mask])
    return Image.fromarray(rgba, mode="RGBA"), Image.fromarray(mask, mode="L")


def keep_largest_component(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    parts = mesh.split(only_watertight=False)
    if not parts:
        return mesh
    return max(parts, key=lambda m: len(m.faces))


def parse_args():
    parser = argparse.ArgumentParser(description="Generate cleaner textured GLB from albedo/normal/depth.")
    parser.add_argument("--albedo", required=True, help="Path to albedo image.")
    parser.add_argument("--depth", required=True, help="Path to depth image.")
    parser.add_argument("--normal", required=True, help="Path to normal image.")
    parser.add_argument("--output", default="tmp/enhanced_demo.glb", help="Output GLB path.")
    parser.add_argument("--tmp-dir", default="tmp", help="Temporary outputs directory.")
    parser.add_argument("--shape-subfolder", default="hunyuan3d-dit-v2-0")
    parser.add_argument("--paint-subfolder", default="hunyuan3d-paint-v2-0")
    parser.add_argument("--mc-algo", default="mc", choices=["mc", "dmc"])
    parser.add_argument("--octree-resolution", type=int, default=384)
    parser.add_argument("--num-chunks", type=int, default=8000)
    return parser.parse_args()


def main():
    args = parse_args()

    model_root = os.environ.get("HY3DGEN_MODELS", "/home/admin/Hunyuan3D-2/models")
    model_path = os.path.join(model_root, "tencent", "Hunyuan3D-2")

    required_subdirs = [
        args.shape_subfolder,
        "hunyuan3d-delight-v2-0",
        args.paint_subfolder,
    ]
    missing = [s for s in required_subdirs if not os.path.isdir(os.path.join(model_path, s))]
    if missing:
        raise FileNotFoundError(f"Missing local model folders under {model_path}: {missing}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rgba_img, mask_img = build_rgba_from_maps(args.albedo, args.depth, args.normal)
    rgba_preview = tmp_dir / "enhanced_input_rgba.png"
    mask_preview = tmp_dir / "enhanced_input_mask.png"
    rgba_img.save(rgba_preview)
    mask_img.save(mask_preview)
    print(f"[INFO] Saved fused RGBA input to: {rgba_preview}")
    print(f"[INFO] Saved fused mask to: {mask_preview}")

    pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        model_path, subfolder=args.shape_subfolder
    )
    pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained(
        model_path, subfolder=args.paint_subfolder
    )

    mesh = pipeline_shapegen(
        image=rgba_img,
        octree_resolution=args.octree_resolution,
        num_chunks=args.num_chunks,
        mc_algo=args.mc_algo,
    )[0]

    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = keep_largest_component(mesh)

    # Use albedo as texture guide.
    albedo_img = Image.open(args.albedo).convert("RGB")
    mesh = pipeline_texgen(mesh, image=albedo_img)
    mesh.export(str(output_path))
    print(f"[DONE] Exported GLB: {output_path}")


if __name__ == "__main__":
    main()
