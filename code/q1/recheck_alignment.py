"""Bounded nine-sample timing/CTC recheck, NOT the new 768/74/35 extractor."""
import json
import re
import time
import shutil
from datetime import datetime, timezone
import numpy as np
import imageio_ffmpeg
from transformers import Wav2Vec2ForCTC
from run_probe import ROOT, WORK, HERE, SR, SEED, wav, emission, forced, greedy_anchors


def timestamps(path, kind):
    video = kind == 'video'
    args = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-nostats', '-copyts',
            '-i', str(path), '-map', '0:v:0' if video else '0:a:0']
    args += ['-vf', 'showinfo', '-an'] if video else ['-af', 'ashowinfo', '-vn']
    args += ['-f', 'null', '-']
    import subprocess
    p = subprocess.run(args, capture_output=True, text=True, timeout=90)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    lines = [line for line in p.stderr.splitlines()
             if ('Parsed_showinfo' if video else 'Parsed_ashowinfo') in line
             and 'pts_time:' in line]
    ts = np.array([float(re.search(r'pts_time:([\d.eE+\-]+)', line)[1]) for line in lines])
    if not len(ts):
        raise ValueError('No decoded timestamps: '+kind)
    return ts


def main():
    started = time.monotonic()
    samples = json.loads((HERE/'probe_inputs.json').read_text())['samples']
    folder = WORK/'pretrained/wav2vec2-base-960h'
    model = Wav2Vec2ForCTC.from_pretrained(folder, local_files_only=True,
                                        attn_implementation='eager').eval()
    vocab = json.loads((folder/'vocab.json').read_text())
    stride, receptive = 1, 1
    for kernel, step in zip(model.config.conv_kernel, model.config.conv_stride):
        receptive += (kernel-1)*stride
        stride *= step
    results, failures = [], []
    for row in samples:
        p = ROOT/row['video']
        before = (p.stat().st_size, p.stat().st_mtime_ns)
        print('Recheck', row['id'], flush=True)
        try:
            vt, at = timestamps(p, 'video'), timestamps(p, 'audio')
            x = wav(p)
            duration = len(x)/SR
            words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", row['text'].replace('’', "'").upper())
            em = emission(model, x)
            spans, confidence = forced(em, words, vocab, model.config.pad_token_id,
                                       duration, stride, receptive)
            baseline, matched, recognized = greedy_anchors(em, words, vocab,
                                        model.config.pad_token_id, duration, stride, receptive)
            # Both decoded timestamps retain container time. Audio extraction
            # starts at its first decoded sample; shift CTC intervals accordingly.
            origin = min(float(at[0]), float(vt[0]))
            audio_offset = float(at[0])-origin
            video_times = vt-origin
            common_spans = spans+audio_offset
            common_base = baseline+audio_offset
            comparison = np.max(np.abs(spans-baseline), axis=1)
            matched = np.asarray(matched, dtype=bool)
            # Approximate 8 fps frame selection on actual decoded timestamps.
            targets = np.arange(video_times[0], video_times[-1]+1e-9, 1/8)
            chosen = np.unique([int(np.argmin(np.abs(video_times-t))) for t in targets])
            selected_times = video_times[chosen]
            legal = bool(np.isfinite(spans).all() and (spans[:,0]>=0).all()
                and (spans[:,1]<=duration+1e-8).all()
                and (spans[:,1]>spans[:,0]).all()
                and (spans[:-1,1]<=spans[1:,0]+1e-8).all())
            raw_counts = [int(((video_times>=a)&(video_times<b)).sum()) for a,b in common_spans]
            sampled_refs = [chosen[(selected_times>=a)&(selected_times<b)].tolist() for a,b in common_spans]
            results.append({'id':row['id'], 'source':row['video'], 'words':words,
                'ctc_intervals_audio_relative_seconds':spans.tolist(),
                'ctc_intervals_common_seconds':common_spans.tolist(),
                'baseline_intervals_common_seconds':common_base.tolist(),
                'ctc_confidence_diagnostic':confidence, 'legal_ctc_intervals':legal,
                'baseline_matched_anchor':matched.tolist(),
                'matched_anchor_boundary_disagreement_seconds':[
                    float(d) if ok else None for d,ok in zip(comparison,matched)],
                'recognized_words':recognized,
                'timeline':{'original_video_first_pts_seconds':float(vt[0]),
                    'original_audio_first_pts_seconds':float(at[0]),
                    'common_origin_seconds':origin, 'audio_offset_seconds':audio_offset,
                    'video_pts_strictly_increasing':bool((np.diff(vt)>0).all()),
                    'audio_pts_strictly_increasing':bool((np.diff(at)>0).all()),
                    'video_decoded_frames':len(vt), 'audio_decoded_blocks':len(at),
                    'video_max_pts_gap_seconds':float(np.diff(vt).max()) if len(vt)>1 else None,
                    'content_lipsync':'NOT_VERIFIED',
                    'caveat':'PTS checks and matching starts do not prove content synchronization.'},
                'video_frames_per_word_before_sampling':raw_counts,
                'video_frame_refs_per_word_at_8fps':sampled_refs,
                'words_without_sampled_video_frame':sum(not r for r in sampled_refs),
                'raw_metadata_unchanged':before==(p.stat().st_size,p.stat().st_mtime_ns)})
        except Exception as exc:
            failures.append({'id':row['id'],'error':repr(exc)})
        if time.monotonic()-started>300:
            failures.append({'error':'300-second budget reached; remaining samples not run'})
            break
    differences = [d for r in results for d in r['matched_anchor_boundary_disagreement_seconds'] if d is not None]
    output = {'question_id':'Q1','generated_at':datetime.now(timezone.utc).isoformat(),
        'seed':SEED,'scope':'CTC/B1 and decoded timestamps only; no new feature extraction',
        'overall_new_pipeline_status':'BLOCKED_DEPENDENCIES_NOT_VALIDATED',
        'new_extractors':{'bert_base_768':'NOT_RUN; only bert-tiny assets available',
            'covarep_74':'NOT_RUN; MATLAB/Octave unavailable in PATH',
            'openface_35':'NOT_RUN; FeatureExtraction unavailable in PATH'},
        'executable_paths':{k:shutil.which(k) for k in ['matlab','octave','FeatureExtraction','docker','brew']},
        'summary':{'samples_requested':len(samples),'samples_completed':len(results),
            'word_count':sum(len(r['words']) for r in results),
            'all_ctc_intervals_legal':bool(results) and all(r['legal_ctc_intervals'] for r in results),
            'matched_anchors':len(differences),
            'matched_disagreement_mean_seconds':float(np.mean(differences)) if differences else None,
            'matched_disagreement_max_seconds':float(np.max(differences)) if differences else None,
            'words_without_video_frame_at_8fps':sum(r['words_without_sampled_video_frame'] for r in results),
            'runtime_seconds':round(time.monotonic()-started,3)},
        'human_boundary_accuracy':'NOT_MEASURED','perturbation_retest':'NOT_RUN',
        'results':results,'failures':failures}
    destination = HERE/'alignment_recheck_20260924.json'
    destination.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps(output['summary'],ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
