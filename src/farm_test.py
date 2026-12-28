"""Outside test: our trained VGG16 networks on farm photos they have never seen (Raju 2026, Zenodo 24557760, CC BY 4.0).

    python src/farm_test.py <folder with the .pt weights> [output name]

Rules fixed on 2026-12-28, before any real result existed:
- only the 338 photos the dataset's author used; nothing is tuned on them, and all versions below are reported
- each photo is stretched to a square, like any resize to a fixed input; no cropping, so no lesion is cut off
- the five fold networks (seed 42) are averaged
- main score: macro F1 over Healthy, BG and WSSV. The farm set has no BG+WSSV photo, so that answer always counts as wrong
- also: AUC for "BG?" and "WSSV?", which does not depend on a threshold
- main comparison: our method against the same network without background mixing
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score, roc_auc_score
import train as T

FARM = T.ROOT / "data/farm/farm_dataset_v1"; NAMES = ["Healthy", "BG", "WSSV"]
M = T.METHOD
VERSIONS = {"Plain network": {}, "Our method": M, "Without background mixing": {**M, "bg": "original"}, "Background removed instead": {**M, "bg": "grey"}}


def farm():
    d = pd.read_csv(FARM / "metadata.csv"); d = d[d.used_in_study == "yes"].reset_index(drop=True); X, K = [], []
    for r in d.itertuples():
        im = cv2.cvtColor(cv2.imread(str(FARM / r.file)), cv2.COLOR_BGR2RGB); m = cv2.imread(str(FARM / r.mask_file), 0)
        assert im.shape[:2] == m.shape, r.release_id
        X.append(cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA))
        K.append(cv2.GaussianBlur(cv2.resize((m > 127).astype(np.float32) * 255, (512, 512), interpolation=cv2.INTER_AREA), (0, 0), 2))
    return d, np.stack(X), np.stack(K)


def tensor(X, K, size, bg):
    x = torch.cat([T.shrink(torch.from_numpy(X[i:i + 32]).to(T.DEV).permute(0, 3, 1, 2).float(), size) for i in range(0, len(X), 32)])
    if bg == "grey":
        k = torch.cat([T.shrink(torch.from_numpy(K[i:i + 32]).to(T.DEV)[:, None], size) for i in range(0, len(K), 32)])
        for i in range(0, len(x), 32): a = k[i:i + 32].float() / 255; x[i:i + 32] = (x[i:i + 32] * a + 124 * (1 - a)).byte()
    return x


f1 = lambda y, q: f1_score(y, q, labels=[0, 1, 2], average="macro", zero_division=0)

if __name__ == "__main__":
    W = Path(sys.argv[1]); out = T.ROOT / "results" / (sys.argv[2] if len(sys.argv) > 2 else "farm_test.json")
    d, X, K = farm(); y = d.label.map({c: i for i, c in enumerate(NAMES)}).values; n = len(y); assert n == 338
    R, Q = {}, {}
    for v, kw in VERSIONS.items():
        c = {**T.DEFAULT, "net": T.MAIN, **kw}; fs = [W / f"{T.name_of({**c, 'fold': f})}.pt" for f in range(5)]
        if not all(f.exists() for f in fs): print("weights missing:", v); continue
        x = tensor(X, K, c["size"], c["bg"]); P = []
        for f in fs:
            m = T.build(T.MAIN, 2 if c["head"] == "two" else 4, False); m.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
            P.append(T.predict(m.to(T.DEV), x, np.arange(n), c["head"], bs=32)); del m
        p = np.mean(P, 0); q = Q[v] = p.argmax(1)
        R[v] = dict(f1=f1(y, q), fold_f1=[f1(y, a.argmax(1)) for a in P], accuracy=float((y == q).mean()), recall=dict(zip(NAMES, recall_score(y, q, labels=[0, 1, 2], average=None, zero_division=0).tolist())),
                    auc_bg=roc_auc_score(y == 1, p[:, 1] + p[:, 3]), auc_wssv=roc_auc_score(y == 2, p[:, 2] + p[:, 3]), confusion=confusion_matrix(y, q, labels=range(4)).tolist()[:3])
    # 95% intervals from resampling photos within each class. The animal is not recorded, so the true uncertainty is larger.
    rng = np.random.default_rng(0); B = [np.concatenate([rng.choice(np.flatnonzero(y == k), (y == k).sum()) for k in range(3)]) for _ in range(2000)]
    S = {v: np.array([f1(y[b], q[b]) for b in B]) for v, q in Q.items()}
    for v in R:
        R[v]["ci"] = np.percentile(S[v], [2.5, 97.5]).tolist()
        if v != "Our method" and "Our method" in S: R[v]["ours_minus_this_ci"] = np.percentile(S["Our method"] - S[v], [2.5, 97.5]).tolist()
    R["always_one_class"] = max(f1(y, np.full(n, k)) for k in range(3)); R["photos"] = dict(zip(NAMES, np.bincount(y).tolist()))
    out.write_text(json.dumps(R, indent=1)); print(json.dumps({k: (dict(f1=round(v["f1"], 3), ci=np.round(v["ci"], 3).tolist(), auc_bg=round(v["auc_bg"], 3), auc_wssv=round(v["auc_wssv"], 3)) if isinstance(v, dict) and "f1" in v else v) for k, v in R.items()}, indent=1))
