"""Training for the shrimp project. Every run is cached in results/runs, so reruns are free.

    python src/train.py main        five plain networks, tested on unseen animals
    python src/train.py photo       the same networks, split by photo (leaky, for comparison)
    python src/train.py method      our method on VGG16, and the same with one part removed at a time
    python src/train.py strict      unseen background colour, and co-infection never shown in training
    python src/train.py others      our method on ResNet50 and ConvNeXt-Tiny
    python src/train.py all --seeds 42 43 44   everything; start one copy per GPU and they share the work
"""
import argparse, copy, json, os, random, time, warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torchvision import models

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
BIG = Path(os.environ.get("SHRIMP_SCRATCH", ROOT / "data"))   # large files; a temporary folder on Kaggle
CACHE, RUNS, CKPT = BIG / "cache", ROOT / "results/runs", BIG / "checkpoints"
QUICK = os.environ.get("SHRIMP_QUICK") == "1"                 # code test only: 1 epoch of 2 steps, meaningless scores
DEADLINE = float(os.environ.get("SHRIMP_DEADLINE", "inf"))    # start no new run after this time
CLASSES = ["Healthy", "BG", "WSSV", "BG+WSSV"]          # class index = BG bit + 2 * WSSV bit
NETS = ["cnn", "vgg16_frozen", "vgg16", "resnet50", "convnext_tiny"]
MAIN = "vgg16"                                           # network for our method: fixed in advance, so no test animal can influence the choice
OTHERS = ["resnet50", "convnext_tiny"]                   # does our method also help these?
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
DEFAULT = dict(net="resnet50", split="shrimp", fold=0, seed=42, aug="gpn", bg="original",
               pretrained=True, head="softmax", drop_coinfection=False, size=224,
               bs=32)
def recipe(net):
    """Epochs and learning rate. Parts that start from random weights need a higher rate, and the small CNN needs more epochs."""
    return (1 if QUICK else 45 if net == "cnn" else 15), (1e-3 if net in ("cnn", "vgg16_frozen") else 1e-4)

_df = None
def index():
    global _df
    if _df is None:
        _df = pd.read_csv(CACHE / "index.csv")
        _df["shrimp"] = _df.shrimp.astype(object); _df["y"] = _df.cls.map(CLASSES.index)
    return _df


# ---------------------------------------------------------------- data
_img, _alpha = {}, {}
def shrink(x, size): return F.interpolate(x, size=(size, size), mode="bilinear", antialias=True).round().clamp(0, 255).byte()
def images(size=224, bg="original"):
    """All photos as a uint8 tensor on the GPU. bg='grey' removes the background, as earlier work did."""
    key = (size, bg == "grey")
    if key not in _img:
        a = np.load(CACHE / "images_512.npy", mmap_mode="r")
        x = torch.cat([shrink(torch.from_numpy(np.array(a[i:i + 64])).to(DEV).permute(0, 3, 1, 2).float(), size) for i in range(0, len(a), 64)])
        if bg == "grey":
            for i in range(0, len(x), 64): k = soft_masks(size)[i:i + 64].float() / 255; x[i:i + 64] = (x[i:i + 64] * k + 124 * (1 - k)).byte()
        _img[key] = x
    return _img[key]


def soft_masks(size=224):
    """Shrimp masks with soft edges (255 = shrimp), so a recoloured background blends in."""
    if size not in _alpha:
        m = np.load(CACHE / "masks_512.npy", mmap_mode="r"); a = np.stack([cv2.GaussianBlur(np.array(k).astype(np.float32) * 255, (0, 0), 2) for k in m])
        _alpha[size] = torch.cat([shrink(torch.from_numpy(a[i:i + 64]).to(DEV)[:, None], size) for i in range(0, len(a), 64)])
    return _alpha[size]


def mix_background(x, b, tr, size, p=0.8):
    """Background mixing: shift the background to the colour of a random training photo from a random class.
    Every class then appears on every background colour, so the colour no longer predicts the disease."""
    d = index(); c = torch.as_tensor(d[["bg_r", "bg_g", "bg_b"]].values / 255, dtype=torch.float32, device=DEV); y = d.y.values
    pools = [torch.as_tensor(tr[y[tr] == k], device=DEV) for k in np.unique(y[tr])]; u = torch.rand(len(b), device=DEV)
    which = torch.randint(len(pools), (len(b),), device=DEV); donor = torch.stack([q[(u * len(q)).long()] for q in pools])[which, torch.arange(len(b), device=DEV)]
    on = (torch.rand(len(b), device=DEV) < p).float()[:, None]; shift = ((c[donor] - c[b]) * on)[:, :, None, None]
    return (x + shift * (1 - soft_masks(size)[b].float() / 255)).clamp(0, 1)


def splits(kind, fold):
    """Five test folds covering every photo once; validation is cut from the remaining photos."""
    d = index(); n = np.arange(len(d))
    if kind == "photo":
        f = list(StratifiedKFold(5, shuffle=True, random_state=0).split(n, d.y))
        rest, test = f[fold]
        tr, va = next(StratifiedKFold(6, shuffle=True, random_state=1).split(rest, d.y.values[rest]))
        return rest[tr], rest[va], test
    if kind == "shrimp":
        rest, test = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(n, d.y, d.shrimp))[fold]
    else:  # "background": hold out one of five background colour groups
        g = background_groups(); rest, test = n[g != fold], n[g == fold]
    tr, va = next(StratifiedGroupKFold(6, shuffle=True, random_state=1).split(rest, d.y.values[rest], d.shrimp.values[rest]))
    return rest[tr], rest[va], test


def background_groups():
    """Cluster shrimp by mean background colour, so all photos of a shrimp stay together."""
    d = index(); c = d.groupby("shrimp")[["bg_r", "bg_g", "bg_b"]].mean()
    lab = pd.Series(KMeans(5, n_init=20, random_state=0).fit_predict(c), c.index)
    return d.shrimp.map(lab).values


def augment(x, groups):
    """x: float batch in [0,1]. groups: any of g(eometric), p(hotometric), n(oise and occlusion)."""
    B, _, H, W = x.shape
    U = lambda a, b, *s: torch.empty(B, *s, device=x.device).uniform_(a, b)
    on = lambda p=0.5: (torch.rand(B, device=x.device) < p).float()
    if "g" in groups:
        k = on(0.8); ang = U(-20, 20) * np.pi / 180 * k; sh = torch.tan(U(-10, 10) * np.pi / 180 * k)
        z = 1 + U(-.15, .15) * k; fx, fy = 1 - 2 * on(), 1 - 2 * on(); c, s = torch.cos(ang), torch.sin(ang)
        th = torch.stack([torch.stack([c * z * fx, (c * sh - s) * z * fy, U(-.2, .2) * k], 1),
                          torch.stack([s * z * fx, (s * sh + c) * z * fy, U(-.2, .2) * k], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    if "p" in groups:
        k = on(0.8).view(B, 1, 1, 1); v = lambda r: 1 + U(-r, r, 1, 1, 1) * k
        x = x * v(.2)
        x = (x - x.mean((1, 2, 3), keepdim=True)) * v(.2) + x.mean((1, 2, 3), keepdim=True)
        g = (x * torch.tensor([.299, .587, .114], device=x.device).view(1, 3, 1, 1)).sum(1, keepdim=True)
        x = (x - g) * v(.2) + g
        h = (U(-.03, .03) * 2 * np.pi * k.view(B)); c, s = torch.cos(h), torch.sin(h)   # hue rotation in YIQ
        T = torch.tensor([[.299, .587, .114], [.596, -.274, -.322], [.211, -.523, .312]], device=x.device)
        R = torch.zeros(B, 3, 3, device=x.device); R[:, 0, 0] = 1
        R[:, 1, 1] = c; R[:, 1, 2] = -s; R[:, 2, 1] = s; R[:, 2, 2] = c
        x = torch.einsum("bij,bjhw->bihw", torch.linalg.inv(T) @ R @ T, x)
    if "n" in groups:
        k = torch.tensor([1., 4., 6., 4., 1.], device=x.device); k = (k[:, None] * k[None]) / 256
        bl = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k.expand(3, 1, 5, 5), groups=3)
        m = on(.3).view(B, 1, 1, 1); x = x * (1 - m) + bl * m
        x = x + torch.randn_like(x) * .05 * on(.3).view(B, 1, 1, 1)
        area, ar = U(.02, .10) * H * W, torch.exp(U(-1, 1)); eh, ew = (area * ar).sqrt(), (area / ar).sqrt()
        cy, cx = U(0, H), U(0, W); yy, xx = torch.arange(H, device=x.device).view(1, H, 1), torch.arange(W, device=x.device).view(1, 1, W)
        e = ((yy - cy.view(B, 1, 1)).abs() < eh.view(B, 1, 1) / 2) & ((xx - cx.view(B, 1, 1)).abs() < ew.view(B, 1, 1) / 2)
        e = (e & (on(.3).view(B, 1, 1) > 0))[:, None]; x = torch.where(e, MEAN.expand_as(x), x)
    return x.clamp(0, 1)


# ---------------------------------------------------------------- model
class CourseCNN(nn.Module):
    """The CNN from the cat/dog lesson: three blocks of two 3 x 3 convolutions, trained from scratch."""
    def __init__(self, outputs):
        super().__init__(); L = []
        for i, o, p in ((3, 32, .1), (32, 64, .2), (64, 128, .3)):
            for a in (i, o): L += [nn.Conv2d(a, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            L += [nn.MaxPool2d(2), nn.Dropout2d(p)]
        self.features = nn.Sequential(*L)
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(128 * 16, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(.4), nn.Linear(256, outputs))
    def forward(self, x): return self.classifier(self.features(x))


_base = {}
def torchvision_net(net, pretrained):
    """Load the ImageNet weights once and copy them for each run (loading them again every time leaks memory)."""
    if not pretrained: return getattr(models, net)()
    if net not in _base: _base[net] = getattr(models, net)(weights="IMAGENET1K_V1")
    return copy.deepcopy(_base[net])


class LessonVGG16(nn.Module):
    """VGG16 from the transfer-learning lesson: ImageNet convolution layers and a small new head. frozen=True trains only the head."""
    def __init__(self, outputs, pretrained=True, frozen=False):
        super().__init__(); self.features = torchvision_net("vgg16", pretrained).features
        for p in self.features.parameters(): p.requires_grad = not frozen
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(.4), nn.Linear(128, outputs))
    def forward(self, x): return self.classifier(self.features(x))


def build(net, outputs, pretrained=True):
    if net == "cnn": return CourseCNN(outputs)
    if net.startswith("vgg16"): return LessonVGG16(outputs, pretrained, net == "vgg16_frozen")
    m = torchvision_net(net, pretrained)
    if net.startswith("resnet"): m.fc = nn.Linear(m.fc.in_features, outputs)
    else: m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, outputs)
    return m


def to_probs(logits, head):
    """Four class probabilities. Two-output head: P(BG) and P(WSSV) are combined as independent events."""
    if head == "softmax": return logits.softmax(1)
    b, w = logits.sigmoid().unbind(1)
    return torch.stack([(1 - b) * (1 - w), b * (1 - w), (1 - b) * w, b * w], 1)


@torch.no_grad()
def predict(model, X, idx, head="softmax", bs=64):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        x = (X[torch.as_tensor(idx[i:i + bs], device=DEV)].float() / 255 - MEAN) / STD
        with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"):
            o = model(x)
        out.append(to_probs(o.float(), head))
    return torch.cat(out).cpu().numpy()


def metrics(y, p):
    pr = p.argmax(1); L = range(4)
    P, R, f, _ = precision_recall_fscore_support(y, pr, labels=L, average="macro", zero_division=0)
    has = y >= 2                                       # photo contains WSSV, alone or with BG
    r = dict(accuracy=accuracy_score(y, pr), precision=P, recall=R, f1=f, wssv_recall=float((pr[has] >= 2).mean()),
             class_f1=f1_score(y, pr, labels=L, average=None, zero_division=0).tolist(),
             class_recall=precision_recall_fscore_support(y, pr, labels=L, zero_division=0)[1].tolist())
    r["auc"] = roc_auc_score(y, p / p.sum(1, keepdims=True), multi_class="ovr", average="macro", labels=list(L)) if len(set(y)) == 4 else None
    return r


# ---------------------------------------------------------------- one training run
def name_of(c): return "_".join(f"{k}={v}" for k, v in c.items() if k in ("net", "split", "fold") or v != DEFAULT[k])


def run(save=False, **kw):
    c = {**DEFAULT, **kw}; name = name_of(c); fj, fz = RUNS / f"{name}.json", RUNS / f"{name}.npz"
    ck = CKPT / f"{name}.pt"
    if fj.exists() and fz.exists() and (ck.exists() or not save): return json.loads(fj.read_text())
    RUNS.mkdir(parents=True, exist_ok=True); CKPT.mkdir(parents=True, exist_ok=True)
    s = c["seed"] * 100 + c["fold"]; random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = False
    epochs, lr = recipe(c["net"])
    X, y = images(c["size"], c["bg"]), index().y.values
    tr, va, te = splits(c["split"], c["fold"])
    if c["drop_coinfection"]: tr, va = tr[y[tr] != 3], va[y[va] != 3]
    Y = torch.as_tensor(y, device=DEV); two = c["head"] == "two"
    model = build(c["net"], 2 if two else 4, c["pretrained"]).to(DEV)
    cnt = np.bincount(y[tr], minlength=4); w = np.where(cnt > 0, len(tr) / (max((cnt > 0).sum(), 1) * np.maximum(cnt, 1)), 0)
    w = torch.tensor(w, dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps = 2 if QUICK else len(tr) // c["bs"]; sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * epochs)
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda"); best, state, hist, t0 = -1, None, [], time.time()
    trt = torch.as_tensor(tr, device=DEV)
    for ep in range(epochs):
        model.train()
        perm, tot = trt[torch.randperm(len(trt), device=DEV)], 0.
        for i in range(steps):
            b = perm[i * c["bs"]:(i + 1) * c["bs"]]
            x = X[b].float() / 255
            if c["bg"] == "mix": x = mix_background(x, b, tr, c["size"])
            x = (augment(x, c["aug"]) - MEAN) / STD
            with torch.autocast(DEV, dtype=torch.float16, enabled=DEV == "cuda"): o = model(x)
            o = o.float()
            if two:
                t = torch.stack([(Y[b] % 2), (Y[b] // 2)], 1).float()
                loss = (F.binary_cross_entropy_with_logits(o, t, reduction="none").sum(1) * w[Y[b]]).sum() / w[Y[b]].sum()
            else: loss = F.cross_entropy(o, Y[b], weight=w)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.detach()
        pv = predict(model, X, va, c["head"]); L = sorted(set(y[va]))
        f = f1_score(y[va], pv.argmax(1), labels=L, average="macro", zero_division=0)
        hist.append(dict(epoch=ep + 1, loss=float(tot) / steps, val_f1=f))
        if f > best: best, state = f, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state); p = predict(model, X, te, c["head"])
    r = dict(config=c, val_f1=best, test=metrics(y[te], p), history=hist, seconds=round(time.time() - t0, 1),
             params=sum(q.numel() for q in model.parameters()), n=[len(tr), len(va), len(te)])
    def put(path, write):                              # write to a temporary name first, so a crash cannot leave half a file
        t = path.with_name("tmp_" + path.name); write(t); os.replace(t, path)
    put(fz, lambda t: np.savez(t, idx=te, p=p))
    if save: put(ck, lambda t: torch.save(state, t))
    put(fj, lambda t: t.write_text(json.dumps(r)))     # last: this file marks the run as finished
    print(f"{name}: val {best:.3f} test F1 {r['test']['f1']:.3f} acc {r['test']['accuracy']:.3f} [{r['seconds']}s]", flush=True)
    return r


def pooled(**kw):
    """Test predictions of all five folds joined: every photo predicted once by a network that never trained on it."""
    P = np.zeros((len(index()), 4)); seen = np.zeros(len(P), bool)
    for f in range(5):
        z = np.load(RUNS / f"{name_of({**DEFAULT, **kw, 'fold': f})}.npz"); P[z["idx"]] = z["p"]; seen[z["idx"]] = True
    assert seen.all(); return P


METHOD = dict(bg="mix", head="two", size=384)             # background mixing is our contribution; head and size support it
ABLATION = {"Our method": METHOD, "Without background mixing": {**METHOD, "bg": "original"}, "Background removed instead": {**METHOD, "bg": "grey"}, "Without two-output head": {**METHOD, "head": "softmax"},
            "Without larger input": {**METHOD, "size": 224}, "Without augmentation": {**METHOD, "aug": ""}, "Without pretrained weights": {**METHOD, "pretrained": False}}
UNSEEN = {"Plain network": dict(split="background"), "Our method": dict(split="background", **METHOD), "Without background mixing": dict(split="background", **{**METHOD, "bg": "original"}),
          "Background removed instead": dict(split="background", **{**METHOD, "bg": "grey"})}
NO_CO = dict(drop_coinfection=True, **METHOD)               # BG+WSSV photos are never shown in training


KEEP = ("Our method", "Without background mixing", "Background removed instead")
PARTS = ["main", "photo", "method", "strict", "others"]
def jobs(what, seed):
    """List of runs. Weights are kept for seed 42 of the plain networks, our method and its two background variants, for the evidence tests and for later tests on new photos."""
    if what in ("main", "photo"):
        return [dict(net=n, fold=f, seed=seed, split="shrimp" if what == "main" else "photo", save=what == "main" and seed == 42) for n in NETS for f in range(5)]
    if what == "others": return [dict(net=n, fold=f, seed=seed, **METHOD) for n in OTHERS for f in range(5)]
    return [dict(net=MAIN, fold=f, seed=seed, save=seed == 42 and any(v is ABLATION[k] for k in KEEP), **v) for v in (list(ABLATION.values()) if what == "method" else [*UNSEEN.values(), NO_CO]) for f in range(5)]


def finished(j): return (RUNS / f"{name_of({**DEFAULT, **{k: v for k, v in j.items() if k != 'save'}})}.json").exists()
def complete_seeds(): return [s for s in (42, 43, 44) if all(finished(j) for w in PARTS for j in jobs(w, s))]


def work(todo):
    """Do every run nobody else has claimed. Two copies of this script (one per GPU) can share one list."""
    for j in todo:
        name = name_of({**DEFAULT, **{k: v for k, v in j.items() if k != "save"}}); claim = RUNS / f"{name}.claim"
        if time.time() > DEADLINE: print("time limit reached, stopping", flush=True); return
        RUNS.mkdir(parents=True, exist_ok=True)
        try: os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError: continue
        try: run(**j)
        except BaseException: claim.unlink(missing_ok=True); raise      # give the run back, so it can be tried again


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what", nargs="+"); a.add_argument("--seeds", type=int, nargs="*", default=[42]); a = a.parse_args()
    for seed in a.seeds:
        for what in (PARTS if a.what == ["all"] else a.what):
            work(jobs(what, seed))
