"""Builds the Kaggle notebook from src/.   python notebook/build.py [--quick]"""
import sys
from pathlib import Path
import nbformat as nbf
R = Path(__file__).resolve().parents[1]; quick = "--quick" in sys.argv
nb = nbf.v4.new_notebook(metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")))
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip())); code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip("\n")))
def src(f): code(f"%%writefile {{ROOT}}/src/{f}\n" + (R / "src" / f).read_text(encoding="utf8"))

md("""# Shrimp Disease Recognition from Photographs
**Computer Vision and Pattern Recognition | Final Project | AIUB**

Four classes: **Healthy**, **BG** (black gill), **WSSV** (white spot syndrome virus) and **BG+WSSV** (both diseases).
Dataset: ShrimpDiseaseImageBD, Mendeley Data v3, DOI 10.17632/jhrtdj9txm.3 (CC BY 4.0).

**The problem we found:** the colour of the background is linked to the disease label, so a network can score well without looking at the shrimp.
**What we propose:** *background mixing*. During training, the background of each photo is shifted to the colour of a random photo from a random class. The colour then says nothing about the disease, and the network has to use the shrimp.

1. **RQ1:** How well do the networks really do on animals and background colours they have never seen?
2. **RQ2:** Do they use the lesions, or the background?
3. **RQ3:** Does background mixing fix this better than removing the background, and which part of our method matters?
4. **RQ4:** Can the network recognise a shrimp with both diseases if it never saw one in training?

**From the lessons:** KNN, the cat/dog CNN, VGG16 transfer learning, augmentation, batch normalisation and dropout, cosine learning rate, confusion matrix and Grad-CAM.""")
md("## 1. Setup")
code(f"""
import json, os, subprocess, sys, time
from pathlib import Path
QUICK = {quick}                 # True = short test of the code only; the scores are then meaningless
SEEDS = [42, 43] if QUICK else [42, 43, 44]
HOURS = 10.5                  # start no new training run after this many hours (Kaggle stops a session at 12)

KAGGLE = Path("/kaggle/working").exists()
mode = "_quick" if QUICK else ""              # test results never mix with real ones
ROOT = Path(os.environ.get("NB_ROOT", "/kaggle/working/shrimp") + mode); SCRATCH = Path(os.environ.get("NB_SCRATCH", "/tmp/shrimp") + mode)
DATA = next(p.parent for p in Path(os.environ.get("NB_INPUT", "/kaggle/input")).rglob("Raw Images") if p.is_dir())
for d in (ROOT / "src", ROOT / "results/runs", ROOT / "figures", SCRATCH): d.mkdir(parents=True, exist_ok=True)
os.environ.update(SHRIMP_DATA=str(DATA), SHRIMP_SCRATCH=str(SCRATCH), SHRIMP_QUICK=str(int(QUICK)), SHRIMP_DEADLINE=str(time.time() + HOURS * 3600), PYTHONUNBUFFERED="1")

import cv2, matplotlib, numpy as np, pandas as pd, sklearn, torch, torchvision
from IPython.display import Image as Show, display
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| torchvision", torchvision.__version__, "| scikit-learn", sklearn.__version__)
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]); assert torch.cuda.is_available(), "Turn on the GPU in Settings > Accelerator"

def script(name, *args, **env):
    "Run one of the scripts below and show its output."
    r = subprocess.run([sys.executable, str(ROOT / "src" / name), *map(str, args)], env={{**os.environ, **env}}, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(r.stdout[-9000:]); assert r.returncode == 0, name + " failed"
""")
md("## 2. Dataset check and preprocessing\nEvery photo is opened, checked for damage and exact copies, resized, and given an automatic shrimp mask. The mask lets us measure the background colour without the shrimp.")
src("prepare.py"); code('script("prepare.py")')
md("### Is one animal filed under several shrimp numbers?\nIf so, photos of the same animal could land in both training and test data. SIFT keypoints on the shrimp body are matched between all photos. The strongest matches were then checked by eye, and the confirmed groups are listed in `clean.py`.")
src("find_repeats.py"); code('script("find_repeats.py", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")')
code("""
import matplotlib.pyplot as plt
c = pd.read_csv(ROOT / "results/repeat_candidates.csv"); sid = lambda f: f.split("-img-")[0]
pairs = [("Healthy-26", "BG-5"), ("Healthy-27", "BG-26"), ("BG-26", "WSSV-12")]
fig, ax = plt.subplots(1, 6, figsize=(15, 3))
for k, p in enumerate(pairs):
    r = next(x for x in c.itertuples() if {sid(x.a), sid(x.b)} == set(p))
    for j, f in enumerate((r.a, r.b)):
        im = cv2.imread(str(next((DATA / "Raw Images").rglob(f)))); ax[2 * k + j].imshow(cv2.cvtColor(cv2.resize(im, (500, 500)), cv2.COLOR_BGR2RGB))
        ax[2 * k + j].set_title(f"{sid(f)}\\n{r.inliers} matching points", fontsize=9); ax[2 * k + j].axis("off")
plt.suptitle("The same animal stored under different disease labels", y=1.08); plt.show()
""")
src("clean.py"); code('script("clean.py")')
md("## 3. Networks, augmentation and training\nThis one file holds the splits, the augmentation, the networks and the training loop. **All photos of one animal stay in the same split.** There are five test folds, so every shrimp is tested once by a network that never saw it.")
src("train.py"); src("analyze.py"); src("figures.py")
code("""
script("figures.py", "data", CUDA_VISIBLE_DEVICES="0")
for f in ("fig1_samples", "fig2_classes", "fig3_augmentation"): display(Show(str(ROOT / f"figures/{f}.png"), width=1000))
""")
code("""
sys.path.insert(0, str(ROOT / "src")); import train as T
d = T.index(); y = d.y.values
for kind in ("shrimp", "photo", "background"):
    for f in range(5):
        tr, va, te = T.splits(kind, f); s = [set(d.shrimp.values[i]) for i in (tr, va, te)]
        print(f"{kind:10s} fold {f}: train {len(tr)}, validation {len(va)}, test {len(te)}, test per class {np.bincount(y[te], minlength=4).tolist()}, animals in both train and test: {len(s[0] & s[2])}")
        if kind != "photo": assert not (s[0] & s[2] or s[0] & s[1] or s[1] & s[2])
""")
md("""## 4. Training
One copy of the script runs on each GPU, and the two share the list of runs:
- **main:** the lesson CNN, VGG16 (frozen and fine-tuned), ResNet50 and ConvNeXt-Tiny, tested on unseen animals
- **photo:** the same networks, split by photo (the leaky way)
- **method:** our method on VGG16, then with one part removed or replaced at a time (the ablation)
- **strict:** a background colour never seen in training, and co-infection never seen in training
- **others:** our method on ResNet50 and ConvNeXt-Tiny

VGG16 was fixed as the network for our method before training, so the test animals had no influence on that choice.""")
code("""
n = torch.cuda.device_count(); logs = [ROOT / f"results/train_gpu{i}.log" for i in range(n)]; t0 = last = time.time(); done = lambda: len(list((ROOT / "results/runs").glob("*.json")))
for attempt in (1, 2, 3):                       # finished runs are kept, so another attempt only does what is missing
    for f in (ROOT / "results/runs").glob("*.claim"): f.unlink()
    ps = [subprocess.Popen([sys.executable, str(ROOT / "src/train.py"), "all", "--seeds", *map(str, SEEDS)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)},
                           stdout=open(logs[i], "a"), stderr=subprocess.STDOUT) for i in range(n)]
    while any(p.poll() is None for p in ps):
        time.sleep(5)
        if time.time() - last > 900: last = time.time(); print(f"{(last - t0) / 60:.0f} min: {done()} runs done", flush=True)
    if all(p.returncode == 0 for p in ps): break
    print("a training process stopped with an error; exit codes", [p.returncode for p in ps], "- trying again")
for l in logs: print(l.read_text()[-14000:])
assert all(p.returncode == 0 for p in ps), "training failed"
print("seeds with every experiment finished:", T.complete_seeds(), f"| {(time.time() - t0) / 3600:.2f} hours")
""")
code("""
# Keep the trained VGG16 networks (seed 42) with the results, so they can be tested later on photos from other farms.
import shutil
(ROOT / "weights").mkdir(exist_ok=True); W = sorted((SCRATCH / "checkpoints").glob("net=vgg16_split=*.pt"))
for f in W: shutil.copy2(f, ROOT / "weights" / f.name)
print(len(W), "networks kept,", round(sum(f.stat().st_size for f in W) / 1e9, 2), "GB")
""")
md("## 5. Results\nTest predictions of the five folds are joined, so each score covers every photo once. Scores are averaged over the training seeds. The 95% intervals come from resampling whole shrimp, because photos of one shrimp are not independent.")
code('script("analyze.py", CUDA_VISIBLE_DEVICES="0")\nR = json.loads((ROOT / "results/analysis.json").read_text()); from figures import NAMES')
code("""
row = lambda m: {"Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"], "95% interval": f"{m['ci'][0]:.3f} to {m['ci'][1]:.3f}", "WSSV recall": m["wssv_recall"], "AUC": m["auc"]}
print("Seeds:", R["seeds"])
t2 = pd.DataFrame({NAMES[n]: {"Params (M)": R["params"][n] / 1e6, **row(R["shrimp"][n]), "F1, photo split": R["photo"][n]["f1"], "Inflation": R["leak"][n]["gain"]} for n in T.NETS}).T
t2.loc["Background colour only"] = {"Params (M)": np.nan, **row(R["background_only"]), "F1, photo split": np.nan, "Inflation": np.nan}
num = lambda t: t.style.format(lambda v: v if isinstance(v, str) else ("–" if v is None or pd.isna(v) else f"{v:.3f}"))
display(num(t2))
def table(g, ref="Our method"):
    m0 = R[g][ref]; return pd.DataFrame({k: {"Accuracy": m["accuracy"], "F1": m["f1"], "95% interval": f"{m['ci'][0]:.3f} to {m['ci'][1]:.3f}", "WSSV recall": m["wssv_recall"], "Difference in F1 from our method": m["f1"] - m0["f1"],
        "95% interval of difference": "–" if k == ref else f"{m['diff_ci'][0]:+.3f} to {m['diff_ci'][1]:+.3f}"} for k, m in R[g].items()}).T
print("Unseen animals (ablation)"); display(num(table("method"))); print("Unseen background colour"); display(num(table("unseen_background")))
print("Our method on other networks"); display(num(pd.DataFrame({NAMES[n]: {"Plain F1": R["shrimp"][n]["f1"], "Our method F1": m["f1"], "Gain": m["gain"], "95% interval of gain": f"{m['gain_ci'][0]:+.3f} to {m['gain_ci'][1]:+.3f}"} for n, m in R["others"].items()}).T))
""")
md("## 6. Does the network look at the disease?\n- **Lesion erasing:** paint out the marked lesions and compare with painting out equal-sized healthy patches.\n- **Background recolouring:** change only the background colour.\n- **Grad-CAM:** measure how much of the heat falls on the shrimp and inside the expert lesion boxes.\n- **Unseen co-infection:** train the two-output network without any BG+WSSV photo, then test it on them.")
code("""
print(json.dumps({"evidence tests": R["evidence"], "unseen co-infection": R["unseen_coinfection"]}, indent=1))
script("figures.py", "results", CUDA_VISIBLE_DEVICES="0")
for f in ("fig4_results", "fig5_gradcam"): display(Show(str(ROOT / f"figures/{f}.png"), width=1000))
""")
out = R / "notebook" / ("quick.ipynb" if quick else "shrimp-disease-recognition.ipynb"); nbf.validate(nb); nbf.write(nb, out); print(out, len(nb.cells), "cells")
