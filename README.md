# Shrimp disease recognition

We use photos to tell whether a shrimp is healthy, has black gill (BG), has white spot disease (WSSV), or has both diseases.

**Status:** training, testing and the report draft are finished.

| VGG16 version (macro F1) | New shrimp | New background colours | Farm photos |
| --- | --- | --- | --- |
| Plain | 0.703 | 0.492 | 0.309 |
| Our full method | 0.732 | 0.557 | 0.386 |
| Without background mixing | 0.727 | 0.539 | 0.391 |
| Background removed instead | 0.725 | 0.605 | 0.287 |

Our full method beats plain VGG16, but background mixing alone gives no clear gain. Removing the background helps on new background colours and hurts on farm photos. No version is ready for farm use. All scores are in `results/analysis.json` and `results/farm_test.json`.

## Why change the background?

A nearest-neighbour classifier using background colour alone scored **0.53 macro F1**. Always guessing one class scored **0.13**. A network could learn the colour of the surface under the shrimp and miss the signs of disease.

During training, **background mixing** picks a class with equal probability, then a random training photo from that class. A mask protects the shrimp while we shift the background towards the other photo's colour. The first image is the original.

![The same shrimp in the original photo and three mixed versions](overview/mixing.jpg)

## What we compare

We compare a small CNN, frozen and fine-tuned VGG16, ResNet50 and ConvNeXt-Tiny. We test original, mixed and removed backgrounds on unseen animals and background colours. We also check whether Grad-CAM highlights marked lesions and whether a model can recognise both diseases after seeing only single diseases and healthy shrimp.

Earlier work already split this dataset by animal and removed backgrounds. Other studies swapped backgrounds across classes. Our study measures the colour clue here and tests whether mixing colours equally across classes helps. See [PLAN.md](PLAN.md) and [papers.md](papers.md).

| Folder | Contents |
| --- | --- |
| `src/` | Data checks, training, analysis and farm test |
| `notebook/` | Kaggle notebooks and their build script |
| `overview/` | Illustrated overview and PDF build script |
| `figures/` | Sample photos, class counts and augmentation examples |
| `results/` | Scores, test groups, data audit and cleaning summary |
| `results/runs/` | One record (`.json`) and the saved predictions (`.npz`) for each of the 360 training runs |
| `results/logs/` | Training logs from the two Kaggle GPUs |

## What we ran on Kaggle

The full notebook is `notebook/shrimp-disease-recognition.ipynb`. It ran on two Tesla T4 GPUs, with about 8 hours of training. The notebook does these steps in order:

1. **Prepare** (`prepare.py`): check the photos, resize them and make the shrimp masks.
2. **Clean** (`find_repeats.py`, `clean.py`): merge shrimp filed under several numbers and remove two with contradictory labels.
3. **Train** (`train.py`): 360 runs over five test groups and three seeds (42, 43, 44), covering the networks, our method, its versions with one part changed, and the harder tests.
4. **Analyse** (`analyze.py`, `figures.py`): scores, 95% intervals, Grad-CAM, background and lesion tests, and the figures.

The farm photo test (`farm_test.py`) ran afterwards on a local computer with the trained weights. File names in `results/runs/` describe the settings. For example, `bg=mix` means background mixing, `bg=grey` means the background was removed, and `head=two` means the two-output head.

The 20 saved weight files (1.2 GB) and the Grad-CAM arrays (142 MB) are too large for this repository. The notebook creates them again.

## How to run

**Kaggle** — Attach the extracted ShrimpDiseaseImageBD dataset with its `Raw Images` folder intact. Enable a GPU and internet access for pretrained weights. Run all cells in `notebook/quick.ipynb` to check the setup. Use `notebook/shrimp-disease-recognition.ipynb` for full training.

**Local** — Use Python 3.13 and a CUDA GPU. Extract the dataset under `data/ShrimpDiseaseImageBD/` or set `SHRIMP_DATA` to the folder containing `Raw Images`, the annotations and the summary spreadsheet. Run from the repository root.

```sh
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
python src/prepare.py
python src/find_repeats.py
python src/clean.py
python src/train.py all --seeds 42 43 44
python src/analyze.py
```

Another scikit-learn version may divide the shrimp into different test groups. `results/test_folds.csv` lists the groups behind our scores.

## Data and credits

The original photo collections are not included. Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- [ShrimpDiseaseImageBD](https://doi.org/10.17632/jhrtdj9txm.3), Islam et al., Mendeley Data, version 3. We use 1,140 photos after cleaning.
- [Farm photos](https://doi.org/10.5281/zenodo.24557760), A. H. Raju, Zenodo. We reserve 338 photos for a separate test. [overview/farm.jpg](overview/farm.jpg) shows cropped copies.
