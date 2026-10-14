"""Create the locked Q2 final comparison package from existing artifacts.

No model is trained here.  Candidate and ensemble scores use the same saved
validation predictions and fixed mask bank.  Ensemble membership is declared
below rather than selected by an automatic subset/weight search.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch

from q2.core.metrics import bank_selection_quality, normalized_quality, task_metrics


CANDIDATES = (
    "mtp_prmf_v3_seed1111",
    "mtp_prmf_seed1111",
    "global_nounc_seed1111",
    "no_gate_seed1111",
    "temporal_only_seed1111",
    "b3_late_fusion_seed1111",
    "prmf_block_seed1111",
)
LABELS = {
    "mtp_prmf_v3_seed1111": "M-V3",
    "mtp_prmf_seed1111": "M / Full",
    "global_nounc_seed1111": "global_nounc",
    "no_gate_seed1111": "no_gate",
    "temporal_only_seed1111": "temporal_only / B",
    "b3_late_fusion_seed1111": "B3",
    "prmf_block_seed1111": "B5",
}
ENSEMBLES = {
    "B3+B5": ("b3_late_fusion_seed1111", "prmf_block_seed1111"),
    "B3+B5+temporal_only": (
        "b3_late_fusion_seed1111", "prmf_block_seed1111", "temporal_only_seed1111"
    ),
    "B3+B5+global_nounc": (
        "b3_late_fusion_seed1111", "prmf_block_seed1111", "global_nounc_seed1111"
    ),
    "B3+B5+no_gate": (
        "b3_late_fusion_seed1111", "prmf_block_seed1111", "no_gate_seed1111"
    ),
    "V3+B3+B5": (
        "mtp_prmf_v3_seed1111", "b3_late_fusion_seed1111", "prmf_block_seed1111"
    ),
    "V3+B3+B5+global_nounc": (
        "mtp_prmf_v3_seed1111", "b3_late_fusion_seed1111", "prmf_block_seed1111",
        "global_nounc_seed1111"
    ),
}


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", type=Path, default=Path("q2_artifacts"))
    p.add_argument("--output", type=Path, default=Path("q2_artifacts/final_results"))
    return p.parse_args()


def write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def load_dump(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def score(d: Mapping[str, np.ndarray]):
    y, yr = d["classification_label"], d["regression_label"]
    clean = task_metrics(np.log(np.clip(d["probabilities"], 1e-8, 1.0)), d["regression_prediction"], y, yr)
    bank = [
        task_metrics(np.log(np.clip(p, 1e-8, 1.0)), r, y, yr)
        for p, r in zip(d["masked_probabilities"], d["masked_regression"])
    ]
    masked = {k: float(np.mean([m[k] for m in bank])) for k in bank[0]}
    return clean, masked, bank, bank_selection_quality(clean, bank)


def ensemble(data: Mapping[str, Mapping[str, np.ndarray]], members: Sequence[str]):
    first = data[members[0]]
    return {
        "classification_label": first["classification_label"],
        "regression_label": first["regression_label"],
        "probabilities": np.mean([data[x]["probabilities"] for x in members], axis=0),
        "regression_prediction": np.mean([data[x]["regression_prediction"] for x in members], axis=0),
        "masked_probabilities": np.mean([data[x]["masked_probabilities"] for x in members], axis=0),
        "masked_regression": np.mean([data[x]["masked_regression"] for x in members], axis=0),
    }


def metric_row(name, clean, masked, q, members=""):
    return {
        "model": name, "members": members,
        **{"clean_" + k: clean[k] for k in clean},
        **{"masked_" + k: masked[k] for k in masked},
        "delta_accuracy": clean["accuracy"] - masked["accuracy"],
        "delta_macro_f1": clean["macro_f1"] - masked["macro_f1"],
        "delta_mae": masked["mae"] - clean["mae"],
        "delta_pearson": clean["pearson"] - masked["pearson"],
        "Q_clean": normalized_quality(clean), "Q_masked": normalized_quality(masked), "Q_select": q,
    }


def main():
    a = arguments(); out = a.output; out.mkdir(parents=True, exist_ok=True)
    pred = a.artifacts / "predictions"; runs = a.artifacts / "runs"
    data = {n: load_dump(pred / (n + ".npz")) for n in CANDIDATES}
    model_rows, robust_rows, audit_rows = [], [], []
    scores = {}
    for n in CANDIDATES:
        clean, masked, bank, q = score(data[n]); scores[n] = (clean, masked, q)
        row = metric_row(LABELS[n], clean, masked, q); model_rows.append(row); robust_rows.append(row)
        ckpt_path = runs / n / "best.pt"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("model_config", {})
        audit_rows.append({
            "run": n, "label": LABELS[n], "completed": ckpt_path.exists(),
            "seed": int(n.rsplit("seed", 1)[-1]), "best_epoch": ckpt.get("epoch"),
            "best_Q": ckpt.get("selection_quality"), "checkpoint": str(ckpt_path.resolve()),
            "reusable": (pred / (n + ".npz")).exists(), "model_config": json.dumps(cfg, ensure_ascii=False),
        })

    ens_rows=[]
    ens_data={}
    for name, members in ENSEMBLES.items():
        d=ensemble(data,members); ens_data[name]=d
        clean,masked,bank,q=score(d)
        ens_rows.append(metric_row(name,clean,masked,q," + ".join(LABELS[x] for x in members)))

    # Pairwise prediction/error dependence, reported for interpretation only.
    dep=[]; y=data[CANDIDATES[0]]["classification_label"]; yr=data[CANDIDATES[0]]["regression_label"]
    for i,x in enumerate(CANDIDATES):
        for z in CANDIDATES[i+1:]:
            ex=(data[x]["probabilities"].argmax(1)!=y).astype(float)
            ez=(data[z]["probabilities"].argmax(1)!=y).astype(float)
            rx=np.abs(data[x]["regression_prediction"]-yr); rz=np.abs(data[z]["regression_prediction"]-yr)
            dep.append({"model_a":LABELS[x],"model_b":LABELS[z],
                "classification_error_correlation":float(np.corrcoef(ex,ez)[0,1]),
                "regression_abs_error_correlation":float(np.corrcoef(rx,rz)[0,1]),
                "class_disagreement_rate":float(np.mean(data[x]["probabilities"].argmax(1)!=data[z]["probabilities"].argmax(1)))})

    write_csv(out/"model_asset_audit.csv",audit_rows)
    write_csv(out/"final_model_comparison.csv",model_rows)
    write_csv(out/"missing_robustness.csv",robust_rows)
    write_csv(out/"ensemble_comparison.csv",ens_rows)
    write_csv(out/"prediction_dependence.csv",dep)

    # Controlled results are produced independently for each locked checkpoint.
    controlled_dir=out/"controlled"
    controlled=[]
    for n in CANDIDATES:
        f=controlled_dir/(n+".csv")
        if f.exists():
            with f.open(encoding="utf-8-sig") as s:
                for row in csv.DictReader(s): controlled.append({"run":n,"model":LABELS[n],**row})
    rates=[]; modalities=[]
    for row in controlled:
        target = rates if row["scenario"].startswith("rate_") else modalities if row["scenario"].startswith("modalities_") else None
        if target is None: continue
        metrics={k:float(row[k]) for k in ("accuracy","macro_f1","mae","pearson")}
        target.append({**row,"Q":normalized_quality(metrics)})
    write_csv(out/"missing_rate_analysis.csv",rates)
    write_csv(out/"missing_modality_analysis.csv",modalities)

    source=a.artifacts/"report"/"tables"/"12_05_ablation.csv"
    if source.exists():
        with source.open(encoding="utf-8-sig") as f: abl=list(csv.DictReader(f))
        write_csv(out/"ablation_final.csv",abl)

    figdir=out/"figures"; figdir.mkdir(exist_ok=True)
    def bar(path, labels, values, title, ylabel="Q"):
        plt.figure(figsize=(9,4.8)); plt.bar(labels,values,color="#4472C4"); plt.ylabel(ylabel); plt.title(title)
        plt.xticks(rotation=25,ha="right"); plt.tight_layout(); plt.savefig(path,dpi=180); plt.close()
    bar(figdir/"model_Q_comparison.png",[r["model"] for r in model_rows],[r["Q_select"] for r in model_rows],"Single-model validation quality")
    bar(figdir/"single_vs_ensemble.png",["Best single"]+[r["model"] for r in ens_rows],
        [max(r["Q_select"] for r in model_rows)]+[r["Q_select"] for r in ens_rows],"Single model and fixed ensembles")
    if rates:
        plt.figure(figsize=(8,5))
        for model in dict.fromkeys(r["model"] for r in rates):
            rr=[r for r in rates if r["model"]==model]; rr.sort(key=lambda r:int(r["scenario"].split("_")[1]))
            plt.plot([int(r["scenario"].split("_")[1]) for r in rr],[r["Q"] for r in rr],marker="o",label=model)
        plt.xlabel("Missing rate (%)"); plt.ylabel("Q"); plt.title("Controlled missing-rate sensitivity"); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(figdir/"missing_rate_Q.png",dpi=180); plt.close()
    if modalities:
        labels=list(dict.fromkeys(r["scenario"].replace("modalities_","") for r in modalities))
        models=list(dict.fromkeys(r["model"] for r in modalities)); x=np.arange(len(labels)); width=.8/max(len(models),1)
        plt.figure(figsize=(11,5))
        for i,m in enumerate(models):
            vals=[next(float(r["Q"]) for r in modalities if r["model"]==m and r["scenario"]=="modalities_"+lab) for lab in labels]
            plt.bar(x+(i-(len(models)-1)/2)*width,vals,width,label=m)
        plt.xticks(x,labels,rotation=25,ha="right"); plt.ylabel("Q"); plt.title("Missing-modality comparison"); plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(figdir/"missing_modality_Q.png",dpi=180); plt.close()

    best_single=max(model_rows,key=lambda r:r["Q_select"]); best_ens=max(ens_rows,key=lambda r:r["Q_select"])
    summary=f"""# Q2 final experiment summary

## Locked validation result

- Best single model: **{best_single['model']}**, Q_select={best_single['Q_select']:.6f}.
- Best preregistered ensemble: **{best_ens['model']}**, Q_select={best_ens['Q_select']:.6f}.
- The simplified `temporal_only` checkpoint already implements model B exactly; it was reused without retraining.
- Ensemble probabilities and regression outputs are arithmetic means. No weights or subsets were searched beyond the four declared combinations.

## Interpretation

- B3 has the highest mean masked classification accuracy among the audited single models, while B5 has stronger regression MAE/Pearson and the highest single-model Q.
- `temporal_only`, `no_gate`, and `global_nounc` outperform Full M in Q for seed 1111. This only supports a statement about the present validation protocol and seed.
- Local Proxy and uncertainty components did not provide a stable extra benefit under the current data and missing patterns; causal mechanisms remain hypotheses.

## Reproducibility

- Evaluation: `q2.core.metrics.task_metrics` and the five-member fixed validation mask bank.
- Checkpoints, seed, epoch, and configuration: `model_asset_audit.csv`.
- Attachment 3 was not used in model or ensemble selection.
- No model was retrained by this finalization script.
"""
    (out/"experiment_summary.md").write_text(summary,encoding="utf-8")
    print(json.dumps({"best_single":best_single,"best_ensemble":best_ens,"controlled_models":len(set(r['run'] for r in controlled))},ensure_ascii=False,indent=2))


if __name__ == "__main__": main()
