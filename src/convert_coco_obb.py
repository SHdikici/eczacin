"""Roboflow COCO OBB JSON etiketlerini Ultralytics YOLO-OBB (.txt) formatına dönüştürür.

Roboflow COCO OBB şeması:
    "obb": [cx, cy, w, h, angle_rad]

Ultralytics YOLO-OBB şeması:
    class_id x1 y1 x2 y2 x3 y3 x4 y4   (0..1 arası normalize 4 köşe)

Kullanım:
    python -m src.convert_coco_obb --input veri.zip --output data/yolo
    python -m src.convert_coco_obb --input extracted_dir --output data/yolo
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


SPLIT_MAP = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test",
}


def obb_to_corners(cx: float, cy: float, w: float, h: float, angle_rad: float) -> List[Tuple[float, float]]:
    """Merkez, genişlik, yükseklik ve açı (radyan) bilgisinden 4 köşe noktası üretir."""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    hw = w / 2.0
    hh = h / 2.0

    local_corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    corners = []
    for lx, ly in local_corners:
        rx = cx + lx * cos_a - ly * sin_a
        ry = cy + lx * sin_a + ly * cos_a
        corners.append((rx, ry))
    return corners


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, val))


def convert_split(split_dir: Path, target_root: Path, split_name: str, class_map: Dict[int, int]) -> Tuple[int, int]:
    """Tek bir bölümü (train/valid/test) YOLO-OBB formatına dönüştürür."""
    ann_file = split_dir / "_annotations.coco.json"
    if not ann_file.exists():
        return 0, 0

    data = json.loads(ann_file.read_text(encoding="utf-8"))
    images_by_id = {img["id"]: img for img in data.get("images", [])}
    anns_by_img: Dict[int, List[dict]] = defaultdict(list)
    for ann in data.get("annotations", []):
        anns_by_img[ann["image_id"]].append(ann)

    out_img_dir = target_root / "images" / split_name
    out_lbl_dir = target_root / "labels" / split_name
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    img_count = 0
    ann_count = 0

    for img_id, img_info in images_by_id.items():
        fname = img_info["file_name"]
        src_img = split_dir / fname
        if not src_img.exists():
            continue

        img_w = float(img_info["width"])
        img_h = float(img_info["height"])

        shutil.copy2(src_img, out_img_dir / fname)
        lines: List[str] = []

        for ann in anns_by_img.get(img_id, []):
            cat_id = int(ann["category_id"])
            if cat_id not in class_map:
                continue
            cls_idx = class_map[cat_id]
            cx, cy, w, h, angle_rad = [float(v) for v in ann["obb"]]
            corners = obb_to_corners(cx, cy, w, h, angle_rad)
            coords = " ".join(
                f"{_clamp01(x / img_w):.6f} {_clamp01(y / img_h):.6f}"
                for x, y in corners
            )
            lines.append(f"{cls_idx} {coords}")
            ann_count += 1

        lbl_path = out_lbl_dir / f"{Path(fname).stem}.txt"
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        img_count += 1

    return img_count, ann_count


def convert_coco_obb_to_yolo(input_path: str | Path, output_dir: str | Path) -> Path:
    """COCO OBB klasörünü veya .zip dosyasını YOLO-OBB veri setine dönüştürür."""
    inp = Path(input_path)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    tmp_ctx = tempfile.TemporaryDirectory() if inp.suffix.lower() == ".zip" else None
    try:
        if tmp_ctx is not None:
            src_root = Path(tmp_ctx.name)
            with zipfile.ZipFile(inp, "r") as zf:
                zf.extractall(src_root)
        else:
            src_root = inp

        # İlk bulunan _annotations.coco.json dosyasından sınıf listesini çıkar
        first_json = next(iter(sorted(src_root.glob("*/_annotations.coco.json"))), None)
        if first_json is None:
            raise FileNotFoundError(f"COCO OBB _annotations.coco.json bulunamadı: {src_root}")

        sample_data = json.loads(first_json.read_text(encoding="utf-8"))
        # supercategory == 'none' olan üst grup kategorisini atla (Roboflow standardı)
        categories = [
            c for c in sample_data.get("categories", [])
            if c.get("supercategory") != "none"
        ]
        if not categories:
            categories = sample_data.get("categories", [])

        categories.sort(key=lambda c: int(c["id"]))
        class_map = {int(c["id"]): idx for idx, c in enumerate(categories)}
        names = {idx: str(c["name"]) for idx, c in enumerate(categories)}

        found_splits = []
        for src_name, dst_name in SPLIT_MAP.items():
            split_dir = src_root / src_name
            if not split_dir.is_dir():
                continue
            if dst_name == "val" and "val" in found_splits:
                continue
            n_img, n_ann = convert_split(split_dir, out_root, dst_name, class_map)
            if n_img > 0:
                found_splits.append(dst_name)
                print(f"[{dst_name:5s}] {n_img:4d} görüntü, {n_ann:4d} OBB etiketi dönüştürüldü.")

        # data.yaml oluştur
        yaml_lines = [
            f"path: {out_root.resolve()}",
            f"train: images/train",
            f"val: images/{'val' if 'val' in found_splits else 'train'}",
        ]
        if "test" in found_splits:
            yaml_lines.append("test: images/test")
        yaml_lines.append("")
        yaml_lines.append("names:")
        for idx, name in names.items():
            yaml_lines.append(f"  {idx}: {name}")
        yaml_lines.append("")

        yaml_path = out_root / "data.yaml"
        yaml_path.write_text("\n".join(yaml_lines), encoding="utf-8")
        print(f"data.yaml oluşturuldu -> {yaml_path}")
        return yaml_path
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="COCO OBB -> Ultralytics YOLO-OBB dönüştürücü")
    parser.add_argument("--input", required=True, help="Roboflow COCO OBB .zip dosyası veya klasörü")
    parser.add_argument("--output", default="data/yolo", help="Hedef YOLO-OBB klasörü")
    args = parser.parse_args()
    convert_coco_obb_to_yolo(args.input, args.output)


if __name__ == "__main__":
    main()
