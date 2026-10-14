"""Q1 bounded extraction/alignment risk probe; no formal full-data run."""
from pathlib import Path
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
import os
import re
import resource
import subprocess
import time

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.fft import dct
import torch
from transformers import BertConfig, BertModel, BertTokenizer, Wav2Vec2ForCTC

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
#: 数据与工具链根目录。随包只含代码：中间数据、工具链与预训练权重都不在包内，
#: 当年它们散落在工作目录的数据区。复用时把环境变量 ``Q1_WORK`` 指向
#: 你自己的数据根目录（下面的相对布局即按此展开），或直接修改本行默认值。
WORK = Path(os.environ.get("Q1_WORK", ROOT / "work"))
SR = 16000
SEED = 20260923
torch.manual_seed(SEED)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
rng = np.random.default_rng(SEED)


def wav(path):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path),
               "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    out = subprocess.run(command, capture_output=True, check=True)
    return np.frombuffer(out.stdout, dtype="<f4").copy()


def acoustic_features(x):
    width, hop, nfft = 640, 160, 1024
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (320, 320)), width)[::hop].copy()
    times = np.arange(len(frames)) * hop / SR
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    centered = frames - frames.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered * np.hanning(width), n=nfft)) ** 2
    mel_top = 2595 * np.log10(1 + (SR/2)/700)
    hz = 700 * (10 ** (np.linspace(0, mel_top, 28) / 2595) - 1)
    bins = np.floor((nfft + 1) * hz / SR).astype(int)
    bank = np.zeros((26, nfft//2 + 1))
    for i in range(26):
        left, mid, right = bins[i:i+3]
        bank[i, left:mid] = np.arange(mid-left) / max(mid-left, 1)
        bank[i, mid:right] = (right-np.arange(mid,right)) / max(right-mid, 1)
    mfcc = dct(np.log(np.maximum(power @ bank.T, 1e-10)), axis=1, norm="ortho")[:, :13]
    delta = np.gradient(mfcc, axis=0)
    ac = np.fft.irfft(np.abs(np.fft.rfft(centered, n=2048))**2, n=2048)[:, :321]
    lag = np.argmax(ac[:, 40:321], axis=1) + 40
    strength = ac[np.arange(len(ac)), lag] / np.maximum(ac[:, 0], 1e-12)
    voiced = (strength >= .3) & (rms > 1e-4)
    pitch = np.where(voiced, SR/lag, 0)
    centroid = (power * np.fft.rfftfreq(nfft, 1/SR)).sum(axis=1) / np.maximum(power.sum(axis=1), 1e-12)
    return times, np.c_[mfcc, delta, rms, zcr, pitch, voiced.astype(float), centroid].astype(np.float32)


def visual_features(path, duration):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    uniform = [i for i in range(256) if sum(((i >> j) & 1) != ((i >> ((j+1)%8)) & 1) for j in range(8)) <= 2]
    lut = np.full(256, 58, dtype=np.uint8)
    lut[uniform] = np.arange(len(uniform))
    feats, times, frames, face_flags = [], [], [], []
    last = None
    for t in np.arange(0, duration, 1/8):
        index = int(round(t*fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] > 480:
            gray = cv2.resize(gray, (480, round(gray.shape[0]*480/gray.shape[1])))
        h, w = gray.shape
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24,24))
        found = len(faces) > 0
        xx, yy, ww, hh = max(faces, key=lambda b:b[2]*b[3]) if found else (0,0,w,h)
        crop = cv2.resize(gray[yy:yy+hh, xx:xx+ww], (64,64))
        center = crop[1:-1,1:-1]
        bits = np.zeros(center.shape, dtype=np.uint8)
        for j,(dy,dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
            bits |= ((crop[1+dy:63+dy,1+dx:63+dx] >= center).astype(np.uint8) << j)
        hist = np.bincount(lut[bits].ravel(), minlength=59).astype(float)
        hist /= hist.sum()
        motion = float(np.abs(crop.astype(float)-last).mean()/255) if last is not None else 0.
        feats.append(np.r_[hist, crop.mean()/255, crop.std()/255, motion, xx/w, yy/h, ww/w, hh/h, float(found)])
        times.append(index/fps)
        frames.append(index)
        face_flags.append(bool(found))
        last = crop.astype(float)
    cap.release()
    if not feats:
        raise ValueError("No video frames decoded")
    return np.array(times), np.array(feats,dtype=np.float32), frames, face_flags


def emission(model, x):
    x = (x-x.mean()) / np.sqrt(x.var()+1e-7)
    with torch.inference_mode():
        out = model(torch.from_numpy(x[None].astype(np.float32))).logits.log_softmax(dim=-1)
    return out[0].cpu().numpy()


def frame_interval(a, b, duration, stride, receptive):
    # A frame's center follows the convolutional receptive field; b is exclusive.
    start = (a*stride+(receptive-1)/2-stride/2)/SR
    end = ((b-1)*stride+(receptive-1)/2+stride/2)/SR
    return [max(0.,float(start)), min(duration,float(end))]


def forced(em, words, vocab, blank, duration, stride, receptive):
    transcript = "|".join(words)
    if any(c not in vocab for c in transcript):
        raise ValueError("Unsupported transcript character")
    target = np.array([vocab[c] for c in transcript],dtype=int)
    labels = np.full(2*len(target)+1, blank,dtype=int)
    labels[1::2] = target
    steps, states = em.shape[0], len(labels)
    dp = np.full(states,-np.inf)
    dp[0] = em[0,blank]
    dp[1] = em[0,target[0]]
    back = np.zeros((steps,states),dtype=np.uint8)
    skip_ok = np.zeros(states,dtype=bool)
    skip_ok[2:] = (labels[2:] != blank) & (labels[2:] != labels[:-2])
    for t in range(1,steps):
        move = np.r_[-np.inf,dp[:-1]]
        skip = np.r_[-np.inf,-np.inf,dp[:-2]]
        skip[~skip_ok] = -np.inf
        alternatives = np.stack([dp,move,skip])
        choice = alternatives.argmax(axis=0)
        dp = alternatives[choice,np.arange(states)] + em[t,labels]
        back[t] = choice
    state = states-1 if dp[-1] >= dp[-2] else states-2
    if not np.isfinite(dp[state]):
        raise ValueError("No complete CTC path for provided transcript")
    path = np.empty(steps,dtype=int)
    for t in range(steps-1,-1,-1):
        path[t] = state
        if t:
            state -= int(back[t,state])
    spans, scores, pos = [], [], 0
    for word in words:
        char_frames = [np.flatnonzero(path==2*k+1) for k in range(pos,pos+len(word))]
        if any(len(x)==0 for x in char_frames):
            raise ValueError("Missing target character in path")
        spans.append(frame_interval(char_frames[0][0], char_frames[-1][-1]+1, duration,stride,receptive))
        scores.append(float(np.mean([np.exp(em[tt,target[k]]).mean() for k,tt in zip(range(pos,pos+len(word)),char_frames)])))
        pos += len(word)+1
    return np.array(spans), scores


def greedy_anchors(em, words, vocab, blank, duration, stride, receptive):
    inverse = {v:k for k,v in vocab.items()}
    ids = em.argmax(axis=1)
    chunks, start = [], 0
    for t in range(1,len(ids)+1):
        if t==len(ids) or ids[t]!=ids[start]:
            if ids[start] != blank:
                chunks.append((inverse[int(ids[start])],start,t))
            start=t
    rec_words, rec_spans, chars = [], [], []
    for ch,a,b in chunks + [("|",len(ids),len(ids))]:
        if ch=="|":
            if chars:
                rec_words.append("".join(c[0] for c in chars))
                rec_spans.append(frame_interval(chars[0][1],chars[-1][2],duration,stride,receptive))
                chars=[]
        elif len(ch)==1:
            chars.append((ch,a,b))
    spans=np.full((len(words),2),np.nan)
    matched=np.zeros(len(words),dtype=bool)
    for block in SequenceMatcher(None,words,rec_words,autojunk=False).get_matching_blocks():
        for k in range(block.size):
            spans[block.a+k]=rec_spans[block.b+k]
            matched[block.a+k]=True
    i=0
    while i<len(words):
        if matched[i]:
            i+=1
            continue
        j=i
        while j<len(words) and not matched[j]:
            j+=1
        left=spans[i-1,1] if i else 0.
        right=spans[j,0] if j<len(words) else duration
        if right<=left:
            raise ValueError("No positive interval for unmatched transcript run")
        widths=np.array([max(len(w),1) for w in words[i:j]],dtype=float)
        edges=np.r_[0,np.cumsum(widths)/widths.sum()]*(right-left)+left
        spans[i:j]=np.c_[edges[:-1],edges[1:]]
        i=j
    return spans,matched.tolist(),rec_words


def word_text_features(words,tokenizer,model):
    inputs=tokenizer([w.lower() for w in words],is_split_into_words=True,return_tensors="pt",truncation=False)
    wids=inputs.word_ids()
    if inputs["input_ids"].shape[1]>512:
        raise ValueError("Text exceeds probe encoder position capacity; chunking required")
    with torch.inference_mode():
        out=model(**inputs).last_hidden_state[0].numpy()
    return np.array([out[[j for j,v in enumerate(wids) if v==i]].mean(axis=0) for i in range(len(words))],dtype=np.float32)


def aligned_features(intervals, text, at, af, vt, vf, frame_ids):
    audio,vision,refs,nearest=[] ,[],[],[]
    for left,right in intervals:
        use=(at>=left)&(at<right)
        near=not bool(use.any())
        a=af[use].mean(axis=0) if not near else af[np.argmin(np.abs(at-(left+right)/2))]
        vi=int(np.argmin(np.abs(vt-(left+right)/2)))
        audio.append(a);vision.append(vf[vi]);nearest.append(near)
        refs.append({"frame_index":int(frame_ids[vi]),"frame_time_seconds":float(vt[vi]),
                     "distance_to_word_midpoint_seconds":float(abs(vt[vi]-(left+right)/2)),
                     "face_detected":bool(vf[vi,-1])})
    return {"text":text,"audio":np.array(audio,dtype=np.float32),"vision":np.array(vision,dtype=np.float32)},refs,nearest


def main():
    start=time.monotonic()
    contract=json.loads((HERE/"probe_contract.json").read_text())
    selected=json.loads((HERE/"probe_inputs.json").read_text())
    speech_path=WORK/"pretrained/wav2vec2-base-960h"
    text_path=WORK/"pretrained/bert-tiny"
    speech=Wav2Vec2ForCTC.from_pretrained(speech_path,local_files_only=True,attn_implementation="eager").eval()
    vocab=json.loads((speech_path/"vocab.json").read_text())
    blank=speech.config.pad_token_id
    stride,receptive=1,1
    for k,s in zip(speech.config.conv_kernel,speech.config.conv_stride):
        receptive+=(k-1)*stride
        stride*=s
    tokenizer=BertTokenizer.from_pretrained(text_path,local_files_only=True)
    textmodel=BertModel.from_pretrained(text_path,config=BertConfig(**json.loads((text_path/"config.json").read_text())),local_files_only=True).eval()
    artifact_dir=HERE/"samples"
    artifact_dir.mkdir(parents=True,exist_ok=True)
    results=[]
    failures=[]
    for number,row in enumerate(selected["samples"],1):
        print("Probe",number,row["id"],flush=True)
        t0=time.monotonic()
        try:
            path=ROOT/row["video"]
            x=wav(path)
            duration=len(x)/SR
            if re.search(r"\d",row["text"]):
                raise ValueError("Numeric transcript requires explicit verbalization; preserve original and review")
            words=re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?",row["text"].replace("’","'").upper())
            em=emission(speech,x)
            main_spans,confidence=forced(em,words,vocab,blank,duration,stride,receptive)
            base_spans,matched,decoded=greedy_anchors(em,words,vocab,blank,duration,stride,receptive)
            tf=word_text_features(words,tokenizer,textmodel)
            at,af=acoustic_features(x)
            vt,vf,frames,face_flags=visual_features(path,duration)
            result={"id":row["id"],"source_video":row["video"],"source_text":row["text"],"normalized_words":words,
                    "decoded_duration_seconds":duration,"ctc_frames":len(em),"greedy_transcript":" ".join(decoded),
                    "face_detection_fraction":float(np.mean(face_flags)),"sampled_frames":len(vt),"methods":{}}
            for name,spans in [("M1_known_transcript_ctc",main_spans),("B1_greedy_anchors",base_spans)]:
                fs,refs,nearest=aligned_features(spans,tf,at,af,vt,vf,frames)
                finite=all(np.isfinite(a).all() for a in fs.values())
                legal=bool((spans[:,0]>=0).all() and (spans[:,1]<=duration+1e-8).all() and
                           (spans[:,1]>spans[:,0]).all() and (np.diff(spans[:,0])>=0).all())
                output=artifact_dir/f"{number:02d}_{name}.npz"
                np.savez_compressed(output,intervals_seconds=spans,**fs)
                lengths=spans[:,1]-spans[:,0]
                result["methods"][name]={"intervals_seconds":spans.tolist(),"finite":bool(finite),"legal_intervals":legal,
                    "artifact":str(output.relative_to(ROOT)),"feature_shapes":{m:list(a.shape) for m,a in fs.items()},
                    "feature_variance":{m:float(a.var()) for m,a in fs.items()},
                    "mean_temporal_variance":{m:float(a.var(axis=0).mean()) for m,a in fs.items()},
                    "unique_feature_rows":{m:int(len(np.unique(a,axis=0))) for m,a in fs.items()},
                    "all_zero_rows":{m:int((a==0).all(axis=1).sum()) for m,a in fs.items()},
                    "unique_intervals":len(np.unique(spans,axis=0)),"top_word_duration_mass":float(lengths.max()/lengths.sum()),
                    "frame_refs":refs,"audio_nearest_frame_used_count":sum(nearest),
                    "alignment_confidence":confidence if name.startswith("M1") else None,
                    "interpolated_word_count":0 if name.startswith("M1") else len(words)-sum(matched),
                    "ctc_anchor_match_mask":None if name.startswith("M1") else matched}
            if number in (1,8):
                noise=rng.normal(0,np.sqrt(np.mean(x*x))*0.01,len(x)).astype(np.float32)
                pert=emission(speech,x+noise)
                ms,_=forced(pert,words,vocab,blank,duration,stride,receptive)
                bs,_,_=greedy_anchors(pert,words,vocab,blank,duration,stride,receptive)
                for name,new,old in [("M1_known_transcript_ctc",ms,main_spans),("B1_greedy_anchors",bs,base_spans)]:
                    shift=np.abs(new-old)
                    result["methods"][name]["perturbation"]={"snr_db":40,"mean_boundary_shift_seconds":float(shift.mean()),"max_boundary_shift_seconds":float(shift.max())}
            result["seconds"]=round(time.monotonic()-t0,3)
            results.append(result)
        except Exception as exc:
            failures.append({"id":row["id"],"error":type(exc).__name__+": "+str(exc)})
            print("FAILED",failures[-1],flush=True)
        if time.monotonic()-start>contract["time_budget_seconds"]:
            failures.append({"id":"remaining_samples","error":"Probe time budget reached"})
            break
    detail={"schema_version":1,"question_id":"Q1","seed":SEED,"results":results,"failures":failures,
            "environment":{"torch":torch.__version__,"opencv":cv2.__version__,"device":"cpu","threads":4},
            "ctc_time_mapping":{"stride_samples":stride,"receptive_field_samples":receptive,"sample_rate_hz":SR},
            "total_seconds":round(time.monotonic()-start,3),"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
            "pretrained_sources":[json.loads((p/"provenance.json").read_text()) for p in (speech_path,text_path)]}
    (HERE/"probe_details.json").write_text(json.dumps(detail,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    methods=[]
    for name,role in [("M1_known_transcript_ctc","main_candidate"),("B1_greedy_anchors","usable_baseline")]:
        entries=[r["methods"][name] for r in results]
        legal=bool(entries) and all(e["finite"] and e["legal_intervals"] for e in entries)
        duration=sum(r["decoded_duration_seconds"] for r in results)
        measured=sum(r["seconds"] for r in results)
        methods.append({"id":name,"role":role,
            "executability":{"status":"PASS" if legal and not failures else "FAIL","samples_completed":len(results),"samples_requested":len(selected["samples"])},
            "data_coverage":{"status":"PASS" if len(results)==len(selected["samples"]) else "FAIL","selection_ref":"methods/Q1/probes/probe_inputs.json","word_rows":sum(len(r["normalized_words"]) for r in results),"face_detection_fractions":[r["face_detection_fraction"] for r in results]},
            "assumption_checks":[{"name":"true_word_boundary_accuracy","status":"CONDITIONAL","evidence":"No manual word-time reference labels exist yet; confidence and monotonicity do not prove accuracy."},{"name":"frontal_face_availability","status":"CONDITIONAL","evidence":"Face failure produces explicit whole-frame fallback, not a fabricated facial feature."}],
            "output_degeneracy":{"status":"CONDITIONAL" if legal else "FAIL","unique_intervals":[e["unique_intervals"] for e in entries],"top_word_duration_mass":[e["top_word_duration_mass"] for e in entries],"interpolated_words":sum(e["interpolated_word_count"] for e in entries),"feature_variance":[e["feature_variance"] for e in entries],"mean_temporal_variance":[e["mean_temporal_variance"] for e in entries],"unique_feature_rows":[e["unique_feature_rows"] for e in entries],"note":"Temporal variation and nonzero features do not demonstrate emotion relevance; no predeclared quantitative degeneracy threshold."},
            "perturbation_sensitivity":{"status":"CONDITIONAL","tests":[{"id":r["id"],**r["methods"][name]["perturbation"]} for r in results if "perturbation" in r["methods"][name]],"note":"Report shifts; no user-approved error tolerance or accuracy ground truth."},
            "scale_check":{"status":"PASS" if not failures else "CONDITIONAL","shared_pipeline_probe_seconds":detail["total_seconds"],"peak_rss_mib":detail["peak_rss_mib"],"projection_100_seconds":(measured/duration*1120.144 if duration else None),"projection_note":"Rough duration scaling of shared pipeline including perturbation overhead; not a measured 100-sample run."},
            "verdict":"CONDITIONAL" if legal and not failures else "FAIL",
            "conditions":["Human approves method and low-confidence review policy before formal extraction.","Review typical and low-confidence alignments against original audio/video.","Do not claim facial action units or causal emotion interpretation from LBP/appearance descriptors."],
            "evidence_refs":["methods/Q1/probes/probe_details.json","methods/Q1/probes/probe_contract.json"]})
    summary={"schema_version":1,"question_id":"Q1","generated_at":datetime.now(timezone.utc).isoformat(),
             "data_refs":[str(WORK/"data_profile.json"),"methods/Q1/probes/probe_inputs.json"],"methods":methods,"failures":failures}
    (HERE/"risk_probe_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"completed":len(results),"failures":failures,"seconds":detail["total_seconds"],"verdicts":{m["id"]:m["verdict"] for m in methods}},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
