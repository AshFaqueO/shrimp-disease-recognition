"""Find one animal filed under two shrimp numbers: SIFT matches on the shrimp body + RANSAC, over all photo pairs. Writes results/repeat_candidates.csv (then checked by eye)."""
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; C = Path(os.environ.get("SHRIMP_SCRATCH", ROOT / "data")) / "cache"
D = pd.read_csv(C / "index.csv")
def kp(i):
    A = np.load(C / "images_512.npy", mmap_mode="r"); M = np.load(C / "masks_512.npy", mmap_mode="r")
    g = cv2.createCLAHE(2., (8, 8)).apply(cv2.cvtColor(np.array(A[i]), cv2.COLOR_RGB2GRAY))
    k, d = cv2.SIFT_create(250).detectAndCompute(g, M[i].astype(np.uint8) * 255)
    d = np.zeros((0, 128), np.float32) if d is None else d; d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6))
    return np.float32([q.pt for q in k]).reshape(-1, 2), d.astype(np.float32)
def ransac(j):
    pa, pb = j
    _, m = cv2.estimateAffinePartial2D(pa, pb, ransacReprojThreshold=6)
    return int(m.sum()) if m is not None else 0
if __name__ == "__main__":
    import torch
    n = len(D); g = D.shrimp.astype(str).values.astype(object)
    with ProcessPoolExecutor(min(7, os.cpu_count())) as ex: f = list(ex.map(kp, range(n), chunksize=20))
    K = max(len(p) for p, _ in f); d = torch.zeros(n, K, 128); v = torch.zeros(n, K, dtype=torch.bool)
    for i, (p, q) in enumerate(f): d[i, :len(q)] = torch.from_numpy(q); v[i, :len(q)] = True
    d, v = d.half().cuda(), v.cuda(); jobs, keys = [], []
    for a in range(n - 1):
        b = torch.arange(a + 1, n, device="cuda")
        for bb in b.split(128):
            s = torch.matmul(d[a][v[a]], d[bb].transpose(1, 2)).float(); t, j = s.topk(2, dim=2)
            ok = (2 - 2 * t[..., 0]).clamp(min=0).sqrt() < .8 * (2 - 2 * t[..., 1]).clamp(min=0).sqrt()
            for r in torch.nonzero(ok.sum(1) >= 8)[:, 0].tolist():
                o = ok[r].cpu().numpy(); q = int(bb[r]); keys.append((a, q)); jobs.append((f[a][0][o], f[q][0][j[r, :, 0].cpu().numpy()[o]]))
    print(len(jobs), "candidate pairs with 8+ keypoint matches", flush=True)
    with ProcessPoolExecutor(min(7, os.cpu_count())) as ex: k = list(ex.map(ransac, jobs, chunksize=200))
    r = pd.DataFrame([(D.file[a], D.file[b], x, g[a] == g[b]) for (a, b), x in zip(keys, k)], columns=["a", "b", "inliers", "same_id"])
    print("same-id quantiles", r[r.same_id].inliers.quantile([.1, .5, .9]).tolist(), "cross", r[~r.same_id].inliers.quantile([.5, .99, .999]).tolist())
    q = r[~r.same_id].sort_values("inliers", ascending=False); q.head(200).to_csv(ROOT / "results/repeat_candidates.csv", index=False); print(q.head(45).to_string())
