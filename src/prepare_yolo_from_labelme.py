#!/usr/bin/env python3
"""
Конвертация разметки LabelMe (JSON с shapes/polygon) в YOLO bbox labels + подготовка структуры датасета.

Ожидаемый вход:
  dataset/1/*.jpg
  dataset/1/*.json  (LabelMe), где:
    - imageWidth, imageHeight
    - shapes[].label (например: person/car/van/bus)
    - shapes[].points (polygon), shape_type=polygon

Выход:
  datasets/<name>/
    images/train, images/val
    labels/train, labels/val

Неизвестные классы (например, truck) пропускаются с подсчётом.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


CLASSES = ["person", "car", "van", "bus", "truck"]  # порядок = id в YOLO (0..)
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


@dataclass(frozen=True)
class Box:
    cls_id: int
    xc: float
    yc: float
    w: float
    h: float

    def to_yolo_line(self) -> str:
        return f"{self.cls_id} {self.xc:.6f} {self.yc:.6f} {self.w:.6f} {self.h:.6f}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare YOLO dataset from LabelMe polygons.")
    p.add_argument(
        "--src-dir",
        type=Path,
        default=Path("dataset/1"),
        help="Папка с .jpg и .json (по умолчанию: dataset/1)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("datasets/autopilot_labelme"),
        help="Куда собрать датасет YOLO (по умолчанию: datasets/autopilot_labelme)",
    )
    p.add_argument("--val-ratio", type=float, default=0.2, help="Доля val (по умолчанию: 0.2)")
    p.add_argument("--seed", type=int, default=42, help="Seed для сплита (по умолчанию: 42)")
    p.add_argument("--copy", action="store_true", help="Копировать изображения (по умолчанию: hardlink при возможности)")
    return p.parse_args()


def polygon_to_box(points: list[list[float]], img_w: int, img_h: int, cls_id: int) -> Box | None:
    xs = [p[0] for p in points if len(p) >= 2]
    ys = [p[1] for p in points if len(p) >= 2]
    if not xs or not ys:
        return None
    x1, x2 = max(0.0, min(xs)), min(float(img_w), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(img_h), max(ys))
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 1.0 or bh <= 1.0:
        return None
    xc = (x1 + x2) / 2.0 / img_w
    yc = (y1 + y2) / 2.0 / img_h
    w = bw / img_w
    h = bh / img_h
    # clamp to [0,1]
    xc = min(1.0, max(0.0, xc))
    yc = min(1.0, max(0.0, yc))
    w = min(1.0, max(0.0, w))
    h = min(1.0, max(0.0, h))
    return Box(cls_id=cls_id, xc=xc, yc=yc, w=w, h=h)


def link_or_copy(src: Path, dst: Path, force_copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if force_copy:
        shutil.copy2(src, dst)
        return
    try:
        # hardlink (быстро и без дубля по месту)
        dst.hardlink_to(src)
    except Exception:
        shutil.copy2(src, dst)


def main() -> int:
    args = parse_args()
    src_dir: Path = args.src_dir
    out_dir: Path = args.out_dir

    jsons = sorted(src_dir.glob("*.json"))
    if not jsons:
        raise SystemExit(f"Не найдено JSON в {src_dir}")

    pairs: list[tuple[Path, Path]] = []
    for jp in jsons:
        # imagePath может не совпадать со stem, поэтому сначала берём по imagePath из json
        try:
            data = json.load(open(jp, "r", encoding="utf-8"))
        except Exception:
            continue
        image_name = data.get("imagePath") or (jp.stem + ".jpg")
        ip = (src_dir / image_name)
        if ip.exists():
            pairs.append((ip, jp))

    if not pairs:
        raise SystemExit("Не найдено пар (jpg+json).")

    random.seed(args.seed)
    random.shuffle(pairs)

    n_val = max(1, int(round(len(pairs) * args.val_ratio)))
    val = pairs[:n_val]
    train = pairs[n_val:]
    if not train:
        train, val = val, train

    skipped_unknown: dict[str, int] = {}
    skipped_invalid = 0
    written = 0

    def handle_split(split: str, items: list[tuple[Path, Path]]) -> None:
        nonlocal skipped_invalid, written
        img_out = out_dir / "images" / split
        lbl_out = out_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path, json_path in items:
            data = json.load(open(json_path, "r", encoding="utf-8"))
            img_w = int(data.get("imageWidth") or 0)
            img_h = int(data.get("imageHeight") or 0)
            if img_w <= 0 or img_h <= 0:
                skipped_invalid += 1
                continue

            boxes: list[Box] = []
            for s in data.get("shapes", []):
                label = (s.get("label") or "").strip()
                if label not in CLASS_TO_ID:
                    if label:
                        skipped_unknown[label] = skipped_unknown.get(label, 0) + 1
                    continue
                if (s.get("shape_type") or "polygon") != "polygon":
                    skipped_invalid += 1
                    continue
                pts = s.get("points") or []
                b = polygon_to_box(pts, img_w, img_h, CLASS_TO_ID[label])
                if b is None:
                    skipped_invalid += 1
                    continue
                boxes.append(b)

            # always write label file (can be empty but exists)
            (lbl_out / (img_path.stem + ".txt")).write_text(
                "\n".join(b.to_yolo_line() for b in boxes) + ("\n" if boxes else ""),
                encoding="utf-8",
            )
            link_or_copy(img_path, img_out / img_path.name, force_copy=args.copy)
            written += 1

    handle_split("train", train)
    handle_split("val", val)

    print(f"Готово: {out_dir}")
    print(f"images: train={len(train)} val={len(val)} written={written}")
    if skipped_unknown:
        print(f"unknown labels skipped: {skipped_unknown}")
    if skipped_invalid:
        print(f"invalid shapes skipped: {skipped_invalid}")
    print(f"classes (YOLO order): {CLASSES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

