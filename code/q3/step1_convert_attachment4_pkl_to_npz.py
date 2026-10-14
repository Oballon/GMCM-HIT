#!/usr/bin/env python3
"""问题三 步骤 1：把附件4 的 20 个 pkl 合并成一个 npz，并做缺失审计。

附件4 的 pkl 由 numpy 2.x 写出，Python 3.8 的 numpy 读不了，因此这一步需要在
**numpy 2.x 的环境**（例如另一个 Python 3.12 环境）里跑；产物 `attachment4_raw.npz`
之后由 step2 / step3 / window_length_sensitivity 在 py3.8 环境读取。

审计内容（论文 §6.8 与 §7 报告的三条）：内容区长度、正文中的 [UNK] 个数、
内容区内音频/视觉的全零行个数。

用法::

    python step1_convert_attachment4_pkl_to_npz.py \
        --src "<附件4 对齐版本目录>" \
        --out <输出目录>/attachment4_raw.npz
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

# 附件4 对齐版本的默认文件名形如 01.pkl ... 20.pkl
SAMPLE_COUNT = 20


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="附件4 pkl -> attachment4_raw.npz（需 numpy 2.x 环境）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--src", type=Path, required=True,
                        help="附件4「对齐版本」目录，内含 01.pkl ... 20.pkl")
    parser.add_argument("--out", type=Path, default=Path("attachment4_raw.npz"),
                        help="输出 npz 路径（默认当前目录）")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    src = Path(args.src)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    ids, raw_texts, text_bert, audio, vision = [], [], [], [], []
    unk_count, av_zero_rows, content_lens = [], [], []

    for index in range(1, SAMPLE_COUNT + 1):
        path = src / ("%02d.pkl" % index)
        with path.open("rb") as stream:
            record = pickle.load(stream)
        ids.append(str(record["id"]))
        raw_texts.append(str(record["raw_text"]))
        tb = np.asarray(record["text_bert"], dtype=np.int64)   # (3, 50)
        au = np.asarray(record["audio"], dtype=np.float32)     # (50, 74)
        vi = np.asarray(record["vision"], dtype=np.float32)    # (50, 35)
        assert tb.shape == (3, 50) and au.shape == (50, 74) and vi.shape == (50, 35), (
            index, tb.shape, au.shape, vi.shape)
        text_bert.append(tb)
        audio.append(au)
        vision.append(vi)

        input_ids, attention = tb[0], tb[1]
        content = (attention == 1) & (input_ids != 101) & (input_ids != 102)
        content_lens.append(int(content.sum()))
        unk_count.append(int(((input_ids == 100) & content).sum()))
        av_zero_rows.append((
            int((np.abs(au[content]).sum(axis=1) == 0).sum()),
            int((np.abs(vi[content]).sum(axis=1) == 0).sum()),
        ))

    np.savez(
        args.out,
        ids=np.asarray(ids),
        raw_texts=np.asarray(raw_texts),
        text_bert=np.stack(text_bert),
        audio=np.stack(audio),
        vision=np.stack(vision),
        content_len=np.asarray(content_lens),
        unk_count=np.asarray(unk_count),
        av_zero_rows=np.asarray(av_zero_rows),
    )
    print("wrote", args.out)
    print("ids:", ids)
    print("content_len:", content_lens)
    print("text UNK count per sample:", unk_count)
    print("A/V content zero rows per sample:", list(av_zero_rows))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
