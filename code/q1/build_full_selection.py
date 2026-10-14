#!/usr/bin/env python3
"""Create the 100-row Q1 selection contract from label-100.xlsx."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
#: 原始视频根目录：其下每个视频一个子目录，形如 ``<视频ID>/<片段号>.mp4``。
#: 随包不含原始数据；复用时把环境变量 ``Q1_VIDEO_ROOT`` 指向附件1 解压后的
#: “原始多模态样本”目录，或直接修改本行默认值。
VIDEO_ROOT = Path(os.environ.get("Q1_VIDEO_ROOT", ROOT / "raw"))
CSV_PATH = Path("/tmp/q1_label_csv/label-100.csv")
OUTPUT = ROOT / "methods/Q1/probes/full_selection.json"


def main() -> None:
    rows = []
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            video_id = row["video_id"].strip()
            clip_id = row["clip_id"].strip()
            video = VIDEO_ROOT / video_id / f"{clip_id}.mp4"
            if not video.is_file():
                raise FileNotFoundError(video)
            rows.append(
                {
                    "id": f"{video_id}$_${clip_id}",
                    # 只记相对原始视频根目录的位置，不落任何工作目录名
                    "video": f"{video_id}/{clip_id}.mp4",
                    "text": row["text"],
                    "label": float(row["label"]),
                    "annotation": row["annotation"],
                }
            )
    if len(rows) != 100:
        raise ValueError(f"Expected 100 rows, found {len(rows)}")
    OUTPUT.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source": "label-100.xlsx",
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{OUTPUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
