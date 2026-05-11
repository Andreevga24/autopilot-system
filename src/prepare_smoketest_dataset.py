#!/usr/bin/env python3
"""
Создаёт минимальную структуру датасета для YOLO (smoke test).

Внимание: разметка создаётся ПУСТАЯ (txt-файлы без боксов), чтобы можно было
прогнать пайплайн обучения и убедиться, что всё запускается.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare YOLO smoketest dataset (empty labels).")
    p.add_argument(
        "--images-dir",
        type=Path,
        default=Path("dataset/1"),
        help="Папка с исходными JPG (по умолчанию: dataset/1)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("datasets/autopilot_smoketest"),
        help="Куда создать датасет (по умолчанию: datasets/autopilot_smoketest)",
    )
    p.add_argument("--val-ratio", type=float, default=0.2, help="Доля val (по умолчанию: 0.2)")
    p.add_argument("--seed", type=int, default=42, help="Seed для сплита (по умолчанию: 42)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    images_dir = args.images_dir
    out_dir = args.out_dir

    imgs = sorted([p for p in images_dir.glob("*.jpg") if p.is_file()])
    if not imgs:
        raise SystemExit(f"Не найдено JPG в {images_dir}")

    random.seed(args.seed)
    random.shuffle(imgs)

    n_val = max(1, int(round(len(imgs) * args.val_ratio)))
    val = imgs[:n_val]
    train = imgs[n_val:]
    if not train:
        train, val = val, train

    def ensure_split(split: str, src: list[Path]) -> None:
        img_out = out_dir / "images" / split
        lbl_out = out_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for p in src:
            dst_img = img_out / p.name
            if not dst_img.exists():
                dst_img.write_bytes(p.read_bytes())
            (lbl_out / (p.stem + ".txt")).touch(exist_ok=True)

    ensure_split("train", train)
    ensure_split("val", val)

    print(f"Готово: {out_dir}")
    print(f"train: {len(train)} images, val: {len(val)} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

