"""Dataset audit + preprocessing cache for ShrimpDiseaseImageBD (Mendeley v3).

Writes:
  data/cache/images_512.npy   uint8 RGB, N x 512 x 512 x 3
  data/cache/masks_512.npy    bool, shrimp foreground (automatic GrabCut mask)
  data/cache/index.csv        one row per photo: file, class, shrimp id, background colour ...
  data/cache/boxes.csv        one row per lesion box, with the disease name made explicit
  results/audit.json          every number quoted in the report's Dataset/Analysis sections
"""
import hashlib, json, os, re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SHRIMP_DATA", ROOT / "data/ShrimpDiseaseImageBD"))
CACHE = Path(os.environ.get("SHRIMP_SCRATCH", ROOT / "data")) / "cache"
SIZE = 512
FOLDERS = {"1. Healthy": "Healthy", "2. BG": "BG", "3. WSSV": "WSSV", "4. WSSV_BG": "BG+WSSV"}
# Box class ids are NOT consistent between folders: id 0 is BG in "1. BG", but WSSV in "2. WSSV".
BOX_NAMES = {"1. BG": {0: "BG"}, "2. WSSV": {0: "WSSV"}, "4. WSSV_BG": {0: "BG", 1: "WSSV"}}


def shrimp_mask(rgb):
    """Foreground mask from colour distance to the background, refined with GrabCut."""
    s = 256
    img = cv2.resize(rgb, (s, s), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = 10
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    med = np.median(border, 0)
    # chroma separates shrimp from blue sheets; lightness is needed for the few white sheets
    w = np.array([0.35, 1, 1]) if abs(med[2] - 128) > 12 else np.array([1, 1, 1])
    dist = np.sqrt((((lab - med) * w) ** 2).sum(-1))
    d8 = np.clip(dist * 255 / max(np.percentile(dist, 99.5), 1), 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = np.full((s, s), cv2.GC_PR_BGD, np.uint8)
    m[d8 > t] = cv2.GC_PR_FGD
    m[d8 > min(t * 1.5, 250)] = cv2.GC_FGD
    m[d8 < t * 0.4] = cv2.GC_BGD
    if (m == cv2.GC_FGD).sum() > 20 and (m == cv2.GC_BGD).sum() > 20:
        cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), m, None,
                    np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    fg = np.isin(m, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:  # keep the shrimp body and any large attached-looking pieces
        big = st[1:, cv2.CC_STAT_AREA].max()
        fg = np.isin(lb, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.1 * big]).astype(np.uint8)
    return cv2.resize(fg, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(bool)


def one(job):
    """Everything that needs the full-size photo; runs in a worker process."""
    f, cls = job
    cv2.setNumThreads(1)
    sid, view = re.search(r"-(\d+)-img-(\d+)", f.name).groups()
    try:
        im = Image.open(f).convert("RGB")
    except Exception as e:
        return f"{f.name}: {e}"
    a = np.asarray(im.resize((SIZE, SIZE), Image.LANCZOS))
    m = shrimp_mask(a)
    bgpix = a[~cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)]
    if len(bgpix) < 500: bgpix = a[~m]
    stat = np.concatenate([bgpix.mean(0), bgpix.std(0)])
    row = dict(file=f.name, path=str(f.relative_to(DATA)), cls=cls, shrimp=f"{cls}-{sid}", sid=int(sid),
               view=int(view), w=im.size[0], h=im.size[1], md5=hashlib.md5(f.read_bytes()).hexdigest(),
               mask_frac=m.mean(), **{f"bg_{k}": v for k, v in zip(["r", "g", "b", "rs", "gs", "bs"], stat)})
    return row, a, m


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [(f, c) for d, c in FOLDERS.items() for f in sorted((DATA / "Raw Images" / d).glob("*.jpg"))]
    with ProcessPoolExecutor(min(7, os.cpu_count())) as ex:
        out = list(ex.map(one, jobs, chunksize=8))
    bad = [o for o in out if isinstance(o, str)]
    rows, imgs, masks = zip(*[o for o in out if not isinstance(o, str)])
    df = pd.DataFrame(rows)
    np.save(CACHE / "images_512.npy", np.stack(imgs)); np.save(CACHE / "masks_512.npy", np.stack(masks))
    df.to_csv(CACHE / "index.csv", index=False)

    # lesion boxes (YOLO format, relative coordinates)
    box, missing = [], []
    lut = dict(zip(df.file, df.index))
    raw_md5 = dict(zip(df.file, df.md5)); same = 0; tot = 0
    for folder, names in BOX_NAMES.items():
        base = DATA / "Annotated Diseased Shrimp Images" / folder
        for f in sorted((base / "images").glob("*.jpg")):
            tot += 1; same += raw_md5.get(f.name) == hashlib.md5(f.read_bytes()).hexdigest()
            lab = base / "labels" / (f.stem + ".txt")
            lines = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
            if not lines: missing.append(f.name)
            for l in lines:
                x, y, w, h = map(float, l[1:5])
                box.append(dict(i=lut[f.name], file=f.name, disease=names[int(l[0])], x=x, y=y, w=w, h=h))
    bx = pd.DataFrame(box); bx.to_csv(CACHE / "boxes.csv", index=False)

    side = np.sqrt(bx.w * bx.h)
    authors = pd.read_excel(DATA / "ShrimpDiseaseBD_Summary.xlsx")
    afiles = [x for c in authors.File_Name.astype(str) for x in c.split()]
    g = df.groupby("cls")
    audit = dict(
        images=len(df), shrimp=int(df.shrimp.nunique()), images_per_class=g.size().to_dict(),
        shrimp_per_class=g.shrimp.nunique().to_dict(), photos_per_shrimp=df.groupby("shrimp").size().value_counts().to_dict(),
        sizes=df.groupby(["w", "h"]).size().rename(index=str).reset_index().astype(str).values.tolist(), unreadable=bad,
        exact_duplicates=int(df.md5.duplicated().sum()),
        annotated_images=tot, annotated_identical_to_raw=same, images_without_boxes=missing,
        boxes=len(bx), boxes_per_disease=bx.disease.value_counts().to_dict(),
        median_box_side_px_at_224={d: round(float(np.median(side[bx.disease == d]) * 224), 1) for d in ("BG", "WSSV")},
        share_boxes_under_8px_at_224={d: round(float((side[bx.disease == d] * 224 < 8).mean()), 3) for d in ("BG", "WSSV")},
        authors_rows=len(authors), authors_files_match=sorted(afiles) == sorted(df.file),
        mask_frac={k: round(float(v), 3) for k, v in g.mask_frac.mean().items()})
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "audit.json").write_text(json.dumps(audit, indent=1, default=str))
    print(json.dumps(audit, indent=1, default=str))


if __name__ == "__main__":
    main()
