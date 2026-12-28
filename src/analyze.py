"""Tables, statistical checks and shortcut tests. Run after train.py. Writes results/analysis.json and results/cams_*.npz."""
import json

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import pandas as pd
import train as T

OUT = T.ROOT / "results"
df = T.index(); y = df.y.values; RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- bootstrap over shrimp (photos of one shrimp are not independent)
GROUPS = [np.flatnonzero(df.shrimp.values == s) for s in df.shrimp.unique()]
_gy = np.array([y[g[0]] for g in GROUPS])
def draws(n=1000, seed=0):
    r = np.random.default_rng(seed); by = [np.flatnonzero(_gy == k) for k in range(4)]
    for _ in range(n):  # resample shrimp within each class
        yield np.concatenate([GROUPS[j] for b in by for j in r.choice(b, len(b))])
SAMPLES = list(draws())
SEEDS = T.complete_seeds()        # only seeds for which every experiment finished
if not SEEDS: raise SystemExit("No seed is complete yet: run train.py again, it continues where it stopped.")
def preds(**kw): return np.stack([T.pooled(seed=s, **kw).argmax(1) for s in SEEDS])   # seeds x photos
def mf1(t, p):  # macro F1 from a fast confusion matrix
    c = np.bincount(t * 4 + p, minlength=16).reshape(4, 4); d = c.sum(0) + c.sum(1); return np.mean(2 * np.diag(c) / np.maximum(d, 1))
def ci(pred, other=None):
    """95% bootstrap interval of macro F1 (or of a difference), averaged over training seeds."""
    pred = np.atleast_2d(pred); other = None if other is None else np.atleast_2d(other)
    f = lambda P, s: np.mean([mf1(y[s], q[s]) for q in P])
    v = [f(pred, s) - (f(other, s) if other is not None else 0) for s in SAMPLES]
    return [float(np.percentile(v, q)) for q in (2.5, 97.5)]


def summary(**kw):
    """Pooled test metrics averaged over seeds; the confusion matrix is the mean over seeds."""
    ms = [T.metrics(y, T.pooled(seed=s, **kw)) for s in SEEDS]; Q = preds(**kw)
    m = {k: (np.mean([x[k] for x in ms], 0).tolist() if ms[0][k] is not None else None) for k in ms[0]}
    m.update(seed_f1=[x["f1"] for x in ms], seed_sd=float(np.std([x["f1"] for x in ms], ddof=1)) if len(ms) > 1 else 0., ci=ci(Q),
             confusion=np.mean([confusion_matrix(y, q, labels=range(4)) for q in Q], 0).tolist())
    return m


# ---------------------------------------------------------------- tests of what the network looks at
def load(net, fold, head="softmax", **kw):
    kw = {**kw, "head": head}
    T.run(net=net, fold=fold, save=True, **kw)      # trains again only if the weights are missing
    m = T.build(net, 2 if head == "two" else 4, False); m.load_state_dict(torch.load(T.CKPT / f"{T.name_of({**T.DEFAULT, 'net': net, 'fold': fold, **kw})}.pt"))
    return m.to(T.DEV).eval()


def to_tensor(a, size):  # list of 512 x 512 uint8 images -> uint8 tensor on the GPU, same resizing as training
    return torch.cat([T.shrink(torch.from_numpy(np.stack(a[i:i + 64])).to(T.DEV).permute(0, 3, 1, 2).float(), size) for i in range(0, len(a), 64)])


def boxes_mask(bx, S=512, pad=2):
    m = np.zeros((S, S), np.uint8)
    for _, b in bx.iterrows():
        x0, x1 = int((b.x - b.w / 2) * S) - pad, int(np.ceil((b.x + b.w / 2) * S)) + pad
        y0, y1 = int((b.y - b.h / 2) * S) - pad, int(np.ceil((b.y + b.h / 2) * S)) + pad
        m[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 1
    return m


def random_boxes(bx, body, lesion, S=512, tries=200):
    """The same boxes moved to disease-free places on the same shrimp. Each must cover as much of the body as the original,
    and touch neither a lesion nor another moved box. Returns None if a box does not fit; that photo is then left out."""
    out = []; used = lesion.astype(bool).copy(); ys, xs = np.nonzero(body & ~used)
    if not len(ys): return None
    for _, b in bx.iterrows():
        need = body[boxes_mask(b.to_frame().T).astype(bool)].mean() if boxes_mask(b.to_frame().T).any() else 0
        for _ in range(tries):
            j = RNG.integers(len(ys)); c = b.copy(); c.x, c.y = xs[j] / S, ys[j] / S; m = boxes_mask(c.to_frame().T).astype(bool)
            if m.any() and not (m & used).any() and body[m].mean() >= need - .05: used |= m; out.append(c); break
        else: return None
    return pd.DataFrame(out)


def shortcut_images():
    """Builds edited copies of the photos: lesions painted out, healthy skin painted out, background recoloured."""
    A = np.load(T.CACHE / "images_512.npy", mmap_mode="r"); M = np.load(T.CACHE / "masks_512.npy", mmap_mode="r")
    B = pd.read_csv(T.CACHE / "boxes.csv"); les, ctl, ids = [], [], []
    for i, bx in B.groupby("i"):
        lm = boxes_mask(bx); a = np.array(A[i])
        rb = random_boxes(bx, np.array(M[i]), lm)
        if rb is None: continue
        rm = boxes_mask(rb)
        les.append(cv2.inpaint(a, lm, 4, cv2.INPAINT_TELEA)); ctl.append(cv2.inpaint(a, rm, 4, cv2.INPAINT_TELEA)); ids.append(i)
    cols = ["bg_r", "bg_g", "bg_b"]; bgc = df[cols].values; other, same, src, shift = [], [], [], []
    for i in range(len(df)):
        a = np.array(A[i]).astype(np.float32); alpha = cv2.GaussianBlur(np.array(M[i]).astype(np.float32), (0, 0), 2)[..., None]
        dist = np.linalg.norm(bgc - bgc[i], axis=1); j = RNG.choice(np.flatnonzero(y != y[i]))          # donor from another class
        pool = np.flatnonzero((y == y[i]) & (df.shrimp.values != df.shrimp.values[i]))                 # donor from the same class ...
        js = [j, pool[np.argmin(np.abs(dist[pool] - dist[j]))]]; shift.append(dist[js])                 # ... with an equally large colour change
        for j, dst in zip(js, (other, same)):   # shift the background to the colour seen in photo j
            dst.append(np.clip(a * alpha + (a + bgc[j] - bgc[i]) * (1 - alpha), 0, 255).astype(np.uint8))
        src.append(js[0])
    return dict(ids=np.array(ids), lesion=les, control=ctl, other=other, same=same, src=np.array(src), shift=np.array(shift))


def last_conv(m, net): return m.layer4[-1] if net.startswith("resnet") else m.features[{"cnn": -3, "convnext_tiny": -1}.get(net, 29)]   # 29: the VGG16 layer used in the lesson


def gradcam(m, net, X, idx, cls, head="softmax", bs=16):
    """Heatmap of the evidence for class `cls`. Two-output head: the BG and WSSV scores, each signed by whether the class has that disease."""
    keep, out = {}, []
    def hook(_, __, o): o.retain_grad(); keep["a"] = o
    h = last_conv(m, net).register_forward_hook(hook)
    for i in range(0, len(idx), bs):
        x = (X[torch.as_tensor(idx[i:i + bs], device=T.DEV)].float() / 255 - T.MEAN) / T.STD; x.requires_grad_(True)
        k = torch.as_tensor(cls[i:i + bs], device=T.DEV); o = m(x); m.zero_grad()
        (o.gather(1, k[:, None]) if head == "softmax" else o * (2 * torch.stack([k % 2, k // 2], 1) - 1)).sum().backward()
        a = keep["a"]; c = F.relu((a.grad.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        out.append(F.interpolate(c, size=(224, 224), mode="bilinear", align_corners=False)[:, 0].detach().cpu().numpy())
    h.remove(); return np.concatenate(out)


def evidence_tests(net, S, out, **kw):
    size, head = kw.get("size", 224), kw.get("head", "softmax"); X = T.images(size)
    E = {k: to_tensor(v, size) if isinstance(v, list) else v for k, v in S.items()}; pos = {i: k for k, i in enumerate(E["ids"])}; n = len(df)
    P = {k: np.zeros((n, 4)) for k in ("original", "lesion", "control", "other", "same")}; cam = np.zeros((n, 224, 224), np.float32)
    for f in range(5):
        m = load(net, f, **kw); te = T.splits("shrimp", f)[2]
        P["original"][te] = T.predict(m, X, te, head)
        for k in ("other", "same"): P[k][te] = T.predict(m, E[k], te, head)
        d = np.array([i for i in te if i in pos])
        for k in ("lesion", "control"): P[k][d] = T.predict(m, E[k], [pos[i] for i in d], head)
        cam[te] = gradcam(m, net, X, te, P["original"][te].argmax(1), head)
    pr = {k: v.argmax(1) for k, v in P.items()}; dis = E["ids"]; r = {}
    ok = dis[pr["original"][dis] == y[dis]]                               # diseased photos the network got right
    r["lesion_erase"] = dict(n=len(ok), still_correct_lesion_erased=float((pr["lesion"][ok] == y[ok]).mean()),
                             still_correct_control=float((pr["control"][ok] == y[ok]).mean()))
    all_ok = np.flatnonzero(pr["original"] == y)
    r["background_swap"] = dict(n=len(all_ok), colour_change_other=float(E["shift"][:, 0].mean()), colour_change_same=float(E["shift"][:, 1].mean()), f1_original=mf1(y, pr["original"]), f1_other_class_colour=mf1(y, pr["other"]),
                                f1_same_class_colour=mf1(y, pr["same"]), ci_other_minus_same=ci(pr["other"], pr["same"]),
                                flips_other=float((pr["other"][all_ok] != y[all_ok]).mean()), flips_same=float((pr["same"][all_ok] != y[all_ok]).mean()),
                                flips_to_donor=float((pr["other"][all_ok] == y[E["src"][all_ok]]).mean()))
    M = F.interpolate(torch.from_numpy(np.array(np.load(T.CACHE / "masks_512.npy"))).float()[:, None], size=(224, 224), mode="area")[:, 0].numpy()
    B = pd.read_csv(T.CACHE / "boxes.csv"); L = {i: boxes_mask(b, 224, 0).astype(bool) for i, b in B.groupby("i")}
    s = cam.sum((1, 2)); s[s == 0] = np.nan
    on = (cam * M).sum((1, 2)) / s; r["cam"] = dict(on_shrimp=float(np.nanmean(on)), shrimp_area=float(M.mean()),
        on_shrimp_by_class={c: float(np.nanmean(on[y == k])) for k, c in enumerate(T.CLASSES)}, empty_maps=int(np.isnan(s).sum()))
    ib = np.array([(cam[i][L[i]].sum() / s[i], L[i].mean(), L[i].mean() / max(M[i].mean(), 1e-3)) for i in L if cam[i].any()])
    full = [i for i in L if cam[i].any()]; hit = np.array([L[i].ravel()[cam[i].argmax()] for i in full])
    r["cam"].update(in_boxes=float(np.nanmean(ib[:, 0])), box_area=float(ib[:, 1].mean()), box_share_of_body=float(ib[:, 2].mean()), peak_in_box=float(hit.mean()), photos_scored=len(full))
    np.savez_compressed(OUT / out, cam=cam.astype(np.float16), on=on, pred=pr["original"], prob=P["original"].max(1))
    return r


def background_colour_only():
    """K-nearest neighbours on six numbers: mean and spread of the background colour. The shrimp itself is never seen."""
    c = ["bg_r", "bg_g", "bg_b", "bg_rs", "bg_gs", "bg_bs"]; Z = df[c].values; p = np.zeros((len(df), 4))
    for f in range(5):
        tr, va, te = T.splits("shrimp", f); tr = np.r_[tr, va]
        p[te] = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Z[tr], y[tr]).predict_proba(Z[te])
    m = T.metrics(y, p); m["ci"] = ci(p.argmax(1)); m["majority_f1"] = mf1(y, np.zeros(len(y), int)); return m


def main():
    net = T.MAIN; R = dict(net=net, seeds=SEEDS, background_only=background_colour_only())
    R["shrimp"] = {n: summary(net=n) for n in T.NETS}; R["photo"] = {n: summary(net=n, split="photo") for n in T.NETS}
    R["params"] = {n: T.run(net=n)["params"] for n in T.NETS}
    R["leak"] = {n: dict(gain=R["photo"][n]["f1"] - R["shrimp"][n]["f1"], ci=ci(preds(net=n, split="photo"), preds(net=n))) for n in T.NETS}
    base = preds(net=net); R["vs_main"] = {n: ci(preds(net=n), base) for n in T.NETS if n != net}
    M = preds(net=net, **T.METHOD); row = lambda v: {**summary(net=net, **v), "diff_ci": ci(preds(net=net, **v), M)}
    R["method"] = {"Plain network": row({}), **{k: row(v) for k, v in T.ABLATION.items()}}
    R["others"] = {n: {**summary(net=n, **T.METHOD), "gain": 0., "gain_ci": ci(preds(net=n, **T.METHOD), preds(net=n))} for n in T.OTHERS}
    for n, m in R["others"].items(): m["gain"] = m["f1"] - R["shrimp"][n]["f1"]
    U = preds(net=net, **T.UNSEEN["Our method"])
    R["unseen_background"] = {k: {**summary(net=net, **v), "diff_ci": ci(preds(net=net, **v), U)} for k, v in T.UNSEEN.items()}
    pr = preds(net=net, **T.NO_CO); k = y == 3
    R["unseen_coinfection"] = dict(n=int(k.sum()), named_both=float((pr[:, k] == 3).mean()), wssv_found=float((pr[:, k] >= 2).mean()),
                                   bg_found=float((pr[:, k] % 2 == 1).mean()), called_healthy=float((pr[:, k] == 0).mean()), false_both=float((pr[:, ~k] == 3).mean()))
    g = T.background_groups(); R["background_groups"] = pd.crosstab(g, df.cls)[T.CLASSES].to_dict("split")
    S = shortcut_images()
    R["evidence"] = {"Plain network": evidence_tests(net, S, "cams_plain.npz"), "Our method": evidence_tests(net, S, "cams_method.npz", **T.METHOD)}
    (OUT / "analysis.json").write_text(json.dumps(R, indent=1)); show(R)


def show(R):
    f = lambda m: f"acc {m['accuracy']:.3f} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} [{m['ci'][0]:.3f},{m['ci'][1]:.3f}] sd {m.get('seed_sd', 0):.3f} WSSV {m['wssv_recall']:.3f} AUC {m['auc'] or 0:.3f}"
    print("seeds", R["seeds"]); print("background colour only:", f(R["background_only"]))
    for s in ("shrimp", "photo", "method", "others", "unseen_background"):
        print(f"-- {s}"); [print(f"{k:28s}", f(m), "diff", [round(x, 3) for x in m.get("diff_ci", m.get("gain_ci", []))]) for k, m in R[s].items()]
    for k in ("leak", "vs_main", "unseen_coinfection", "evidence", "background_groups"): print(k, json.dumps(R[k], default=str))
    for k in ("Plain network", "Our method"): print(k, "confusion", np.round(R["method"][k]["confusion"], 1).tolist(), "class F1", np.round(R["method"][k]["class_f1"], 3).tolist())


if __name__ == "__main__":
    main()
