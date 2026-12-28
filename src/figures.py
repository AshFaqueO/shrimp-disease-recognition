"""Report figures.  python src/figures.py data   (Figures 1-3)      python src/figures.py results   (Figures 4-5)"""
import json, sys
import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import train as T
plt.rcParams.update({"font.family": "serif", "font.size": 9, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": .03})
FIG = T.ROOT / "figures"; d = T.index(); A = np.load(T.CACHE / "images_512.npy", mmap_mode="r"); B = pd.read_csv(T.CACHE / "boxes.csv")
ORDER = T.CLASSES; COL = {"BG": "#ff2d2d", "WSSV": "#ffe600"}
def at(f): return int(d.index[d.file == f][0])
def show(ax, img, title="", boxes=None, lw=.8):
    ax.imshow(img); ax.set_title(title, fontsize=8, pad=3); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    if boxes is not None:
        S = img.shape[0]
        for b in B[B.i == boxes].itertuples(): ax.add_patch(Rectangle(((b.x - b.w / 2) * S, (b.y - b.h / 2) * S), b.w * S, b.h * S, fill=False, ec=COL[b.disease], lw=lw))

def data():
    ex = ["Healthy-95", "BG-52", "WSSV-114", "WSSV_BG-62"]
    fig, ax = plt.subplots(1, 8, figsize=(7.2, 1.15), gridspec_kw=dict(wspace=.05))
    for k, e in enumerate(ex):
        for j in (0, 1): i = at(f"{e}-img-{j + 1}.jpg"); show(ax[2 * k + j], A[i], f"{ORDER[k]} {chr(97 + j)}", i, .6); ax[2 * k + j].title.set_fontsize(6.8)
    fig.savefig(FIG / "fig1_samples.png"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=.38))
    n = d.groupby("cls").size()[ORDER]; b = ax[0].bar(ORDER, n, color=["#bdbdbd", "#8a8a8a", "#6b6b6b", "#474747"], ec="k", lw=.7, width=.65)
    ax[0].bar_label(b, fontsize=8, padding=1); ax[0].tick_params(axis="x", labelsize=7); ax[0].set_ylabel("Number of images"); ax[0].set_ylim(0, n.max() * 1.15); ax[0].set_title("(a) Images per class", fontsize=9)
    s = d.groupby(["cls", "shrimp"])[["bg_r", "bg_g", "bg_b"]].mean().reset_index()
    for k, c in enumerate(ORDER):
        v = s[s.cls == c][["bg_r", "bg_g", "bg_b"]].values.astype(np.uint8); hsv = cv2.cvtColor(v[None], cv2.COLOR_RGB2HSV)[0]
        v = v[np.lexsort((hsv[:, 1], hsv[:, 0]))]; ax[1].imshow(v[None], extent=(0, 1, 3 - k - .4, 3 - k + .4), aspect="auto", interpolation="nearest")
    ax[1].set_ylim(-.5, 3.5); ax[1].set_yticks([3, 2, 1, 0], ORDER); ax[1].set_xticks([0, .5, 1], ["0%", "50%", "100%"]); ax[1].set_xlabel("Share of shrimp in the class")
    ax[1].set_title("(b) Mean background colour of each shrimp", fontsize=9); fig.savefig(FIG / "fig2_classes.png"); plt.close(fig)

    import torch, torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode as I
    x = torch.from_numpy(cv2.resize(np.array(A[at("WSSV_BG-62-img-1.jpg")]), (320, 320), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float() / 255
    def aff(ang=0, tr=(0, 0), sc=1, sh=0):
        p = 160; q = TF.pad(x, p, padding_mode="reflect"); return TF.center_crop(TF.affine(q, ang, tr, sc, [sh], I.BILINEAR), 320)
    torch.manual_seed(1); er = x.clone(); er[:, 150:225, 120:200] = T.MEAN.cpu().view(3, 1, 1)
    ims = [("Original", x), ("Horizontal flip", x.flip(2)), ("Vertical flip", x.flip(1)), ("Rotation", aff(20)), ("Shift and zoom", aff(0, (28, 20), 1.15)), ("Shear", aff(sh=10)),
           ("Brightness", x * 1.2), ("Contrast", TF.adjust_contrast(x, 1.2)), ("Colour", TF.adjust_hue(TF.adjust_saturation(x, .8), .03)), ("Gaussian blur", TF.gaussian_blur(x, 7, 1.6)),
           ("Gaussian noise", x + torch.randn_like(x) * .05), ("Random erasing", er)]
    fig, ax = plt.subplots(2, 6, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=.05, hspace=.18))
    for a, (t, v) in zip(ax.flat, ims): show(a, v.clamp(0, 1).permute(1, 2, 0).numpy(), t); a.title.set_fontsize(7.4)
    fig.savefig(FIG / "fig3_augmentation.png"); plt.close(fig)

NAMES = dict(cnn="Lesson CNN", vgg16_frozen="VGG16, frozen", vgg16="VGG16, fine-tuned", resnet50="ResNet50", convnext_tiny="ConvNeXt-Tiny")
BLUE, ORANGE = "#257de0", "#f47230"          # plain network, our method (same colours in every figure)
def results():
    from analyze import SEEDS
    R = json.loads((T.ROOT / "results/analysis.json").read_text()); net = R["net"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw=dict(width_ratios=[1.15, 1.1, 1], wspace=.42))
    for n, ls, c in zip(T.NETS, [":", "-.", "--", "-", (0, (6, 1, 1, 1))], ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]):
        h = np.mean([[e["val_f1"] for e in T.run(net=n, fold=f, seed=s)["history"]] for f in range(5) for s in SEEDS], 0)
        ax[0].plot(np.arange(1, len(h) + 1) / len(h) * 100, h, ls=ls, c=c, lw=1.6, label=NAMES[n])
    ax[0].set(xlabel="Training done (%)", ylabel="Validation macro F1", ylim=(0, 1)); ax[0].grid(alpha=.25); ax[0].legend(fontsize=6.5, frameon=False, loc="lower right"); ax[0].set_title("(a) Plain networks", fontsize=8.5)
    U = R["unseen_background"]; tests = ["Same animals\nin training", "Unseen\nanimals", "Unseen\nbackground"]
    plain = [R["photo"][net], R["method"]["Plain network"], U["Plain network"]]; ours = [None, R["method"]["Our method"], U["Our method"]]
    for v, c, dx, lab in ((plain, BLUE, -.18, "Plain network"), (ours, ORANGE, .18, "Our method")):
        k = [i for i, m in enumerate(v) if m]; f = [v[i]["f1"] for i in k]; x = [i + (0 if i == 0 else dx) for i in k]
        e = np.abs(np.array([v[i]["ci"] for i in k]).T - f); ax[1].bar(x, f, .33, color=c, label=lab); ax[1].errorbar(x, f, e, fmt="none", ecolor="#333333", lw=.9, capsize=2)
        for q, w, hi in zip(x, f, e[1]): ax[1].text(q, w + hi + .015, f"{w:.2f}", ha="center", fontsize=6.5)
    ax[1].set_xticks(range(3), tests, fontsize=6.5); ax[1].set(ylabel="Test macro F1", ylim=(0, 1.18), yticks=np.arange(0, 1.1, .2)); ax[1].legend(fontsize=6.5, frameon=False, loc="upper right", ncol=2, columnspacing=.8, handlelength=1); ax[1].set_title("(b) Harder and harder tests", fontsize=8.5)
    C = np.array(R["method"]["Our method"]["confusion"]); P = C / C.sum(1, keepdims=True); ax[2].imshow(P, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax[2].text(j, i, f"{C[i, j]:.0f}\n({P[i, j]:.0%})", ha="center", va="center", fontsize=6.2, color="w" if P[i, j] > .55 else "k")
    ax[2].set_xticks(range(4), ["H", "BG", "WSSV", "Both"], fontsize=6.5); ax[2].set_yticks(range(4), ["H", "BG", "WSSV", "Both"], fontsize=6.5); ax[2].set(xlabel="Predicted", ylabel="True"); ax[2].set_title("(c) Our method, unseen animals", fontsize=8.5)
    [s.set_visible(False) for a in ax[:2] for k, s in a.spines.items() if k in ("top", "right")]
    fig.savefig(FIG / "fig4_results.png"); plt.close(fig)

    Z = {k: np.load(T.ROOT / f"results/cams_{k}.npz") for k in ("plain", "method")}; pred, prob = Z["method"]["pred"], Z["method"]["prob"]; y = d.y.values; pick = []
    for k in range(4):  # the photo of median confidence among the correct ones, so examples are not hand-picked
        ok = np.flatnonzero((y == k) & (pred == k)); ok = ok if len(ok) else np.flatnonzero(y == k); pick.append(ok[np.argsort(prob[ok])[len(ok) // 2]])
    w = np.flatnonzero((y >= 2) & (pred < 2)); w = w if len(w) else np.flatnonzero(pred != y); pick.append(w[np.argsort(prob[w])[-1]])   # most confident missed WSSV
    fig, ax = plt.subplots(3, 5, figsize=(6.4, 4.05), gridspec_kw=dict(wspace=.05, hspace=.06))
    for j, i in enumerate(pick):
        img = cv2.resize(np.array(A[i]), (448, 448), interpolation=cv2.INTER_AREA); show(ax[0, j], img, ORDER[y[i]] if j < 4 else f"Missed: {ORDER[y[i]]}\ncalled {ORDER[pred[i]]}", i)
        for r, k in enumerate(("plain", "method")):
            cam = Z[k]["cam"][i].astype(np.float32); m = cv2.resize(cam / max(cam.max(), 1e-6), (448, 448)); show(ax[r + 1, j], (img * .55 + plt.get_cmap("inferno")(m)[..., :3] * 255 * .45).astype(np.uint8))
    for r, t in enumerate(("Photo", "Plain network", "Our method")): ax[r, 0].set_ylabel(t, fontsize=8)
    fig.savefig(FIG / "fig5_gradcam.png"); plt.close(fig); print("examples", [d.file[i] for i in pick])

if __name__ == "__main__":
    FIG.mkdir(exist_ok=True); {"data": data, "results": results}[sys.argv[1]]()
