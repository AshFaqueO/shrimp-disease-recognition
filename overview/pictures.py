"""Pictures for the overview: one photo per group, real background mixing, and farm photos."""
import sys; from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "src"))
import numpy as np, torch, cv2, pandas as pd, train as T
O = R / "overview"; d = T.index(); X = T.images(384); g = 8
def save(name, ims): cv2.imwrite(str(O / name), cv2.cvtColor(np.hstack([np.hstack([cv2.resize(i, (384, 384), interpolation=cv2.INTER_AREA), np.full((384, g, 3), 255, np.uint8)]) for i in ims])[:, :-g], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
np_ = lambda x: (x.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
pick = [next(i for i in np.flatnonzero(d.y.values == k)[5:]) for k in range(4)]
save("groups.jpg", [np_(X[i].float() / 255) for i in pick])
i = pick[2]; tr = np.arange(len(d)); out = [np_(X[i].float() / 255)]; seen = [d.loc[i, ["bg_r", "bg_g", "bg_b"]].values.astype(float)]
torch.manual_seed(3); C = d[["bg_r", "bg_g", "bg_b"]].values.astype(float)
for s in range(400):                      # keep mixes whose colours clearly differ, so the effect is easy to see
    torch.manual_seed(s); b = torch.tensor([i], device=T.DEV); m = np_(T.mix_background(X[b].float() / 255, b, tr, 384, p=1.0)[0]); c = m[:40, :40].reshape(-1, 3).mean(0)
    if all(np.abs(c - q).sum() > 55 for q in seen[1:] + [out[0][:40, :40].reshape(-1, 3).mean(0)]): out.append(m); seen.append(c)
    if len(out) == 4: break
assert len(out) == 4; save("mixing.jpg", out)
F = R / "data/farm/farm_dataset_v1/images"; sq = lambda p: (lambda a: a[(a.shape[0] - min(a.shape[:2])) // 2:][:min(a.shape[:2]), (a.shape[1] - min(a.shape[:2])) // 2:][:, :min(a.shape[:2])])(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
save("farm.jpg", [sq(p) for p in [sorted((F / "Healthy").glob("P_*"))[20], sorted((F / "BG").glob("P_*"))[3], sorted((F / "WSSV").glob("P_*"))[40], sorted((F / "WSSV").glob("P_*"))[120]]])
