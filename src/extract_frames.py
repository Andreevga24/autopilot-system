#!/usr/bin/env python3
"""
Извлечение кадров из видео с заданным интервалом по времени (по умолчанию 1 кадр каждые 3 с).
Интервал задаётся через FPS ролика: каждые round(fps * interval) кадров — один JPEG.
Сохранение в JPEG.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Сохранять кадры из видео через каждые N секунд как JPEG.",
    )
    p.add_argument("video", type=Path, help="Путь к видеофайлу")
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Папка для JPEG (по умолчанию: <имя_видео>_frames рядом с файлом)",
    )
    p.add_argument(
        "-i",
        "--interval",
        type=float,
        default=3.0,
        help="Интервал между кадрами в секундах (по умолчанию: 3)",
    )
    p.add_argument(
        "-q",
        "--jpeg-quality",
        type=int,
        default=92,
        help="Качество JPEG 1–100 (по умолчанию: 92)",
    )
    return p.parse_args()


def extract_frames(
    video_path: Path,
    output_dir: Path,
    interval_sec: float,
    jpeg_quality: int,
) -> tuple[int, float, int]:
    if interval_sec <= 0:
        raise ValueError("interval должен быть > 0")
    if not (1 <= jpeg_quality <= 100):
        raise ValueError("jpeg_quality должен быть от 1 до 100")
    if not video_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1.0 or fps > 480.0:
        fps = 25.0
    frame_step = max(1, int(round(fps * interval_sec)))

    output_dir.mkdir(parents=True, exist_ok=True)
    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]

    saved = 0
    frame_idx = 0
    stem = video_path.stem

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_step == 0:
            saved += 1
            t_sec = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t_sec <= 0 and frame_idx > 0:
                t_sec = frame_idx / fps
            name = f"{stem}_{saved:06d}_t{t_sec:07.2f}s.jpg"
            out_path = output_dir / name
            if not cv2.imwrite(str(out_path), frame, jpeg_params):
                cap.release()
                raise RuntimeError(f"Не удалось записать: {out_path}")
        frame_idx += 1

    cap.release()
    return saved, fps, frame_step


def main() -> int:
    args = parse_args()
    out = args.output_dir
    if out is None:
        out = args.video.parent / f"{args.video.stem}_frames"

    try:
        n, fps, frame_step = extract_frames(
            args.video.resolve(),
            out.resolve(),
            args.interval,
            args.jpeg_quality,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(e, file=sys.stderr)
        return 1

    dt = frame_step / fps
    print(f"Сохранено кадров: {n} (FPS={fps:.2f}, шаг около {dt:.2f} сек) -> {out}")
    return 0 if n else 2


if __name__ == "__main__":
    raise SystemExit(main())
