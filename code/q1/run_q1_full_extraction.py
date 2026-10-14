#!/usr/bin/env python3
"""Run the frozen Q1 768/74/35 extraction chain on all 100 samples.

The run is resumable. Raw inputs are never modified; all generated files go
under the work directory (see ``WORK`` below) and methods/Q1/probes.

[注意] 本脚本当年依赖同目录下的 ``run_current_chain_one_sample.py``（提供
``aggregate`` / ``decoded_video_pts`` / ``mat_names`` / ``openface_columns``
四个辅助函数），该模块未能随包保留，因此本脚本**无法直接运行**：它记录的是
冻结链路的编排与参数，不是可执行的完整复现入口。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy.io import loadmat
from transformers import BertConfig, BertModel, BertTokenizer, Wav2Vec2ForCTC

from run_current_chain_one_sample import (
    aggregate,
    decoded_video_pts,
    mat_names,
    openface_columns,
)
from run_probe import WORK, emission, forced, greedy_anchors, wav, word_text_features


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SELECTION_PATH = HERE / "full_selection.json"
OUTPUT_DIR = WORK / "q1_full"
WAV_DIR = OUTPUT_DIR / "covarep_input"
FACE_DIR = OUTPUT_DIR / "openface"
REPORT_PATH = HERE / "q1_full_run_summary.json"
CHECKPOINT_PATH = HERE / "q1_full_run_checkpoint.json"
MATLAB_LOG = HERE / "q1_full_covarep_matlab.log"
SR = 16000


def words_from_text(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.replace("’", "'").upper())


def safe_name(sample_id: str) -> str:
    return sample_id.replace("$_$", "__").replace("/", "_")


def input_wav_path(number: int, row: dict) -> Path:
    video = ROOT / row["video"]
    return WAV_DIR / f"{number:03d}__{video.parent.name}__{video.stem}.wav"


def convert_wavs(rows: list[dict]) -> None:
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for number, row in enumerate(rows, 1):
        target = input_wav_path(number, row)
        if target.is_file() and target.stat().st_size > 44:
            continue
        video = ROOT / row["video"]
        command = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(video),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-c:a",
            "pcm_s16le",
            str(target),
        ]
        subprocess.run(command, check=True)


def run_covarep() -> None:
    matlab = Path("/Applications/MATLAB_R2026b.app/bin/matlab")
    covarep = WORK / "toolchain/covarep"
    if not matlab.is_file():
        raise FileNotFoundError(matlab)
    covarep_text = str(covarep).replace("'", "''")
    legacy_audio = str(
        covarep / "external" / "backcompatibility_2015"
    ).replace("'", "''")
    input_text = str(WAV_DIR).replace("'", "''")
    command_text = (
        f"addpath(genpath('{covarep_text}'));"
        f"if exist('{legacy_audio}','dir'), rmpath(genpath('{legacy_audio}')); end;"
        f"COVAREP_feature_extraction('{input_text}',0.01);"
    )
    command = [str(matlab), "-batch", command_text]
    with MATLAB_LOG.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=7200,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"MATLAB COVAREP failed with exit code {completed.returncode}; "
            f"see {MATLAB_LOG}"
        )
    missing = [
        input_wav_path(number, row).with_suffix(".mat")
        for number, row in enumerate(json.loads(SELECTION_PATH.read_text())["rows"], 1)
        if not input_wav_path(number, row).with_suffix(".mat").is_file()
    ]
    if missing:
        raise RuntimeError(f"COVAREP missing {len(missing)} MAT outputs; first={missing[0]}")


def run_openface(video: Path, out_dir: Path, binary: Path, model: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{video.stem}.csv"
    if not csv_path.exists():
        command = [
            str(binary),
            "-f",
            str(video),
            "-mloc",
            str(model),
            "-aus",
            "-out_dir",
            str(out_dir),
        ]
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        completed = subprocess.run(
            command,
            cwd=binary.parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if completed.returncode:
            raise RuntimeError(
                f"OpenFace failed for {video}: {completed.stdout}\n{completed.stderr}"
            )
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    return csv_path


def load_checkpoint() -> dict[str, dict]:
    if not CHECKPOINT_PATH.is_file():
        return {}
    data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    return {
        str(item["sample_id"]): item
        for item in data.get("results", [])
        if item.get("status") == "PASS"
    }


def write_checkpoint(results: list[dict], failures: list[dict], started: float) -> None:
    payload = {
        "schema_version": 1,
        "question_id": "Q1",
        "scope": "100-sample Q1 768/74/35 full extraction checkpoint",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "samples_completed": len(results),
        "failures": failures,
        "results": results,
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    CHECKPOINT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    started = time.perf_counter()
    if not SELECTION_PATH.is_file():
        raise FileNotFoundError(SELECTION_PATH)
    selection = json.loads(SELECTION_PATH.read_text(encoding="utf-8"))
    rows = selection["rows"]
    if len(rows) != 100:
        raise ValueError(f"Expected 100 selection rows, found {len(rows)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    convert_wavs(rows)
    mat_files = [
        input_wav_path(i, row).with_suffix(".mat")
        for i, row in enumerate(rows, 1)
    ]
    missing_mat = {index for index, path in enumerate(mat_files, 1) if not path.is_file()}
    if len(missing_mat) > 2:
        raise RuntimeError(
            "COVAREP MAT outputs are incomplete for more than two samples. "
            "Run the standalone MATLAB batch command first, then rerun this "
            "Python aggregation script."
        )

    speech_path = WORK / "pretrained/wav2vec2-base-960h"
    text_path = WORK / "pretrained/bert-base-uncased"
    speech = Wav2Vec2ForCTC.from_pretrained(
        speech_path, local_files_only=True, attn_implementation="eager"
    ).eval()
    vocab = json.loads((speech_path / "vocab.json").read_text())
    blank = speech.config.pad_token_id
    stride, receptive = 1, 1
    for kernel, step in zip(speech.config.conv_kernel, speech.config.conv_stride):
        receptive += (kernel - 1) * stride
        stride *= step
    tokenizer = BertTokenizer.from_pretrained(text_path, local_files_only=True)
    text_model = BertModel.from_pretrained(
        text_path,
        config=BertConfig(**json.loads((text_path / "config.json").read_text())),
        local_files_only=True,
    ).eval()
    face_binary = WORK / "toolchain/OpenFace/build/bin/FeatureExtraction"
    face_model = WORK / "toolchain/OpenFace/build/bin/model/main_clnf_general.txt"
    if not face_binary.is_file() or not face_model.is_file():
        raise FileNotFoundError("OpenFace FeatureExtraction or CLNF model is missing")

    previous = load_checkpoint()
    results = []
    failures = []

    for number, row in enumerate(rows, 1):
        sample_started = time.perf_counter()
        sample_id = row["id"]
        metadata_path = OUTPUT_DIR / f"{number:03d}_{safe_name(sample_id)}.json"
        npz_path = OUTPUT_DIR / f"{number:03d}_{safe_name(sample_id)}.npz"
        refs_path = OUTPUT_DIR / f"{number:03d}_vision_frame_refs.json"
        if sample_id in previous and metadata_path.is_file() and npz_path.is_file() and refs_path.is_file():
            results.append(previous[sample_id])
            print(f"RESUME {number}/100 {sample_id}", flush=True)
            continue

        result = {"sample_id": sample_id, "number": number, "status": "FAIL"}
        try:
            video = ROOT / row["video"]
            words = words_from_text(row["text"])
            wav_path = input_wav_path(number, row)
            if number in missing_mat:
                audio_features = np.empty((0, 74), dtype=np.float64)
                audio_names = [f"COVAREP_{i:02d}" for i in range(74)]
                audio_times = np.empty(0, dtype=np.float64)
                audio_missing_reason = (
                    "COVAREP failed on the source WAV; no audio feature values "
                    "were imputed."
                )
            else:
                covarep = loadmat(wav_path.with_suffix(".mat"))
                audio_features = np.asarray(covarep["features"], dtype=np.float64)
                audio_names = mat_names(covarep["names"])
                audio_times = 0.005 + np.arange(len(audio_features), dtype=np.float64) * 0.01
                audio_missing_reason = None

            face_csv = run_openface(video, FACE_DIR / f"{number:03d}", face_binary, face_model)
            face = pd.read_csv(face_csv)
            face.columns = face.columns.str.strip()
            intensity, presence = openface_columns(face)
            au_names = intensity + presence
            success = (
                pd.to_numeric(face["success"], errors="coerce")
                .fillna(0)
                .to_numpy(dtype=np.int64)
                == 1
            )
            csv_vision_times = pd.to_numeric(
                face["timestamp"], errors="coerce"
            ).to_numpy(dtype=np.float64)
            vision_features = face[au_names].apply(
                pd.to_numeric, errors="coerce"
            ).to_numpy(dtype=np.float64)
            vision_valid = success & np.isfinite(vision_features).all(axis=1)
            frame_ids = pd.to_numeric(face["frame"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
            pts = decoded_video_pts(video)
            if len(pts) == len(csv_vision_times):
                pts_delta = np.abs(pts - csv_vision_times)
                sequential_frames = np.array_equal(frame_ids, np.arange(1, len(frame_ids) + 1))
                if sequential_frames:
                    vision_times = pts[frame_ids - 1]
                    pts_assigned_delta = np.abs(vision_times - pts)
                else:
                    vision_times = csv_vision_times
                    pts_assigned_delta = np.array([])
            else:
                pts_delta = np.array([])
                pts_assigned_delta = np.array([])
                sequential_frames = False
                vision_times = csv_vision_times

            x = wav(video)
            duration = len(x) / SR
            emissions = emission(speech, x)
            m1_intervals, confidence = forced(
                emissions, words, vocab, blank, duration, stride, receptive
            )
            b1_intervals, matched, decoded_words = greedy_anchors(
                emissions, words, vocab, blank, duration, stride, receptive
            )
            text_features = word_text_features(words, tokenizer, text_model)
            aligned = aggregate(
                m1_intervals,
                text_features,
                audio_times,
                audio_features,
                vision_times,
                vision_features,
                vision_valid,
                frame_ids,
            )
            if audio_missing_reason is not None:
                aligned["audio"] = np.zeros((len(words), 74), dtype=np.float32)
                aligned["audio_mask"] = np.zeros((len(words), 74), dtype=bool)
                aligned["audio_frame_counts"] = np.zeros(len(words), dtype=np.int32)
            baseline_aligned = aggregate(
                b1_intervals,
                text_features,
                audio_times,
                audio_features,
                vision_times,
                vision_features,
                vision_valid,
                frame_ids,
            )
            if audio_missing_reason is not None:
                baseline_aligned["audio"] = np.zeros((len(words), 74), dtype=np.float32)
                baseline_aligned["audio_mask"] = np.zeros((len(words), 74), dtype=bool)
                baseline_aligned["audio_frame_counts"] = np.zeros(len(words), dtype=np.int32)
            legal = bool(
                np.all(m1_intervals[:, 0] >= 0)
                and np.all(m1_intervals[:, 1] <= duration + 1e-8)
                and np.all(m1_intervals[:, 1] > m1_intervals[:, 0])
                and np.all(np.diff(m1_intervals[:, 0]) >= 0)
            )
            baseline_legal = bool(
                np.all(b1_intervals[:, 0] >= 0)
                and np.all(b1_intervals[:, 1] <= duration + 1e-8)
                and np.all(b1_intervals[:, 1] > b1_intervals[:, 0])
                and np.all(np.diff(b1_intervals[:, 0]) >= 0)
            )
            np.savez_compressed(
                npz_path,
                intervals_seconds=m1_intervals,
                text=aligned["text"],
                audio=aligned["audio"],
                audio_mask=aligned["audio_mask"],
                vision=aligned["vision"],
                vision_mask=aligned["vision_mask"],
                audio_frame_counts=aligned["audio_frame_counts"],
                vision_frame_counts=aligned["vision_frame_counts"],
            )
            refs_path.write_text(
                json.dumps(aligned["vision_frame_refs"], indent=2) + "\n",
                encoding="utf-8",
            )
            baseline_npz = OUTPUT_DIR / f"{number:03d}_{safe_name(sample_id)}_b1.npz"
            baseline_refs = OUTPUT_DIR / f"{number:03d}_vision_frame_refs_b1.json"
            np.savez_compressed(
                baseline_npz,
                intervals_seconds=b1_intervals,
                text=baseline_aligned["text"],
                audio=baseline_aligned["audio"],
                audio_mask=baseline_aligned["audio_mask"],
                vision=baseline_aligned["vision"],
                vision_mask=baseline_aligned["vision_mask"],
                audio_frame_counts=baseline_aligned["audio_frame_counts"],
                vision_frame_counts=baseline_aligned["vision_frame_counts"],
            )
            baseline_refs.write_text(
                json.dumps(baseline_aligned["vision_frame_refs"], indent=2) + "\n",
                encoding="utf-8",
            )

            similarity = SequenceMatcher(
                None, words, decoded_words, autojunk=False
            ).ratio()
            matched_fraction = float(sum(matched) / max(len(words), 1))
            mismatch_warning = bool(similarity < 0.7 or matched_fraction < 0.5)
            result.update(
                {
                    "status": "PASS" if legal and baseline_legal else "FAIL",
                    "source_video": str(video.relative_to(ROOT)),
                    "source_text": row["text"],
                    "transcript_source": "label-100.xlsx",
                    "alignment_text_role": "known_transcript_constraint_for_M1",
                    "words": words,
                    "free_decode_words": decoded_words,
                    "decoded_words": decoded_words,
                    "decoded_word_role": "Wav2Vec2_greedy_free_decode_for_B1_diagnostic_only",
                    "free_decode_similarity": float(similarity),
                    "free_decode_matched_anchor_fraction": matched_fraction,
                    "transcript_mismatch_warning": mismatch_warning,
                    "annotation_prompt": (
                        "CHECK_SOURCE_TRANSCRIPT_VS_VIDEO"
                        if mismatch_warning
                        else None
                    ),
                    "duration_seconds": duration,
                    "word_count": len(words),
                    "legal_m1_intervals": legal,
                    "legal_b1_intervals": baseline_legal,
                    "m1_intervals_seconds": m1_intervals.tolist(),
                    "m1_confidence_diagnostic": confidence,
                    "b1_matched_anchor_count": int(sum(matched)),
                    "b1_unmatched_word_count": int(len(words) - sum(matched)),
                    "b1_disagreement_seconds": [
                        float(
                            max(
                                abs(m1_intervals[i, 0] - b1_intervals[i, 0]),
                                abs(m1_intervals[i, 1] - b1_intervals[i, 1]),
                            )
                        )
                        if matched[i]
                        else None
                        for i in range(len(words))
                    ],
                    "feature_shapes": {
                        "text": list(aligned["text"].shape),
                        "audio": list(aligned["audio"].shape),
                        "vision": list(aligned["vision"].shape),
                    },
                    "baseline_feature_shapes": {
                        "text": list(baseline_aligned["text"].shape),
                        "audio": list(baseline_aligned["audio"].shape),
                        "vision": list(baseline_aligned["vision"].shape),
                    },
                    "all_features_finite": bool(
                        np.isfinite(aligned["text"]).all()
                        and np.isfinite(aligned["audio"]).all()
                        and np.isfinite(aligned["vision"]).all()
                    ),
                    "baseline_all_features_finite": bool(
                        np.isfinite(baseline_aligned["text"]).all()
                        and np.isfinite(baseline_aligned["audio"]).all()
                        and np.isfinite(baseline_aligned["vision"]).all()
                    ),
                    "audio_zero_columns": [
                        audio_names[i]
                        for i in range(len(audio_names))
                        if np.all(audio_features[:, i] == 0)
                    ],
                    "audio_missing_reason": audio_missing_reason,
                    "audio_valid": audio_missing_reason is None,
                    "vision_valid_frames": int(vision_valid.sum()),
                    "vision_total_frames": int(len(vision_valid)),
                    "vision_coverage_fraction": float(vision_valid.mean()),
                    "audio_frame_counts_per_word": aligned["audio_frame_counts"].tolist(),
                    "vision_frame_counts_per_word": aligned["vision_frame_counts"].tolist(),
                    "pts_cross_check": {
                        "decoded_frame_count": int(len(pts)),
                        "openface_frame_count": int(len(csv_vision_times)),
                        "frame_count_match": bool(len(pts) == len(csv_vision_times)),
                        "frame_ids_sequential_one_based": bool(sequential_frames),
                        "pooling_timestamp_source": (
                            "decoded_pts" if len(pts_assigned_delta) else "openface_csv"
                        ),
                        "strictly_increasing_pts": bool(
                            len(pts) < 2 or np.all(np.diff(pts) > 0)
                        ),
                        "csv_timestamp_max_abs_delta_seconds": (
                            float(pts_delta.max()) if len(pts_delta) else None
                        ),
                        "csv_timestamp_mean_abs_delta_seconds": (
                            float(pts_delta.mean()) if len(pts_delta) else None
                        ),
                        "assigned_pts_max_abs_delta_seconds": (
                            float(pts_assigned_delta.max())
                            if len(pts_assigned_delta)
                            else None
                        ),
                    },
                    "outputs": {
                        "npz": str(npz_path.relative_to(ROOT)),
                        "vision_frame_refs": str(refs_path.relative_to(ROOT)),
                        "baseline_npz": str(baseline_npz.relative_to(ROOT)),
                        "baseline_vision_frame_refs": str(baseline_refs.relative_to(ROOT)),
                    },
                }
            )
            metadata_path.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            results.append(result)
            print(
                f"PASS {number}/100 {sample_id} "
                f"mismatch={mismatch_warning} "
                f"runtime={time.perf_counter() - sample_started:.1f}s",
                flush=True,
            )
        except Exception as exc:
            result.update(
                {
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            failures.append(result)
            print(f"FAIL {number}/100 {sample_id}: {exc}", flush=True)
        write_checkpoint(results, failures, started)

    report = {
        "schema_version": 1,
        "question_id": "Q1",
        "scope": "100-sample Q1 768/74/35 full extraction",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "samples_requested": 100,
        "samples_completed": len(results),
        "failures": failures,
        "status": "PASS" if len(results) == 100 and not failures else "FAIL",
        "results": results,
        "runtime_seconds": round(time.perf_counter() - started, 3),
        "limitations": [
            "COVAREP upstream output has already replaced NaN values with zero.",
            "OpenFace success is an extraction flag, not a human facial-quality label.",
            "free_decode_words is a diagnostic free decode, not a transcript truth source.",
            "transcript_mismatch_warning requires source_text versus video review.",
        ],
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "samples_completed": report["samples_completed"],
                "failures": len(failures),
                "runtime_seconds": report["runtime_seconds"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
