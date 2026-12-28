# Project plan

**Working title:** Diagnosing the Shrimp, Not the Background: Background Mixing for Shrimp Disease Recognition

## The gap in one sentence
Earlier studies removed the background from photos in this dataset, but none that we read measured how much the background alone reveals about the four classes, or tested whether removing it helps on backgrounds the network has never seen; we do both, and propose background mixing as an alternative.

**Not ours to claim** (details in papers.md):
- splitting this dataset by animal: Juarto and Widianto, 2026
- removing its background: ShrimpXNet, 2025, and Truong et al., 2026
- giving a photo the background of a random class: Xiao et al., 2020, and AutoBackSwap, 2026, on other images. Ours only shifts the background's colour.

## What our own data check found
| Finding | Number | What we do about it |
|---|---|---|
| Background colour is linked to the class | KNN on background colour alone: 0.53 macro F1 (always guessing one class: 0.13) | **Background mixing** (our contribution) |
| Lesions are tiny | A WSSV spot is a median 4.6 pixels wide at 224 × 224 | 384 × 384 input |
| Some shrimp have both diseases | 220 of 1,140 photos | Two outputs: "BG?" and "WSSV?" |
| The same animal has several numbers | 17 animals, 2 of them with contradictory labels | Merge them; remove those 2 (9 photos) |

## Our contribution
**Background mixing.** While training, the background of each photo is shifted to the colour of a random training photo from a random class. The shrimp is not recoloured. Every disease then appears on every background colour. Nothing extra is needed when the network is used.

Earlier work (ShrimpXNet) removes the background instead. We compare with that directly.

Changing backgrounds in training is a known idea in general. Our part is showing that this dataset needs it, choosing the colours equally from every class, and testing it with lesion boxes and unseen backgrounds.

## Research questions
1. How well do the networks really do on animals and background colours they have never seen?
2. Do they use the lesions, or the background?
3. Does background mixing fix this better than removing the background, and which part of our method matters?
4. Can the network recognise a shrimp with both diseases if it never saw one in training?

## Pipeline
Photo → resize to 384 × 384 → **background mixing (ours)** → usual augmentation → network → two outputs (BG, WSSV) → weighted loss → one of four classes

## What we use from the lessons
| Lesson | Use here |
|---|---|
| KNN | Shows that background colour alone predicts the label |
| Cat/dog CNN (Conv, BatchNorm, Dropout) | Baseline trained from scratch |
| VGG16 transfer learning | Two baselines: frozen, and fine-tuned |
| Flip, rotation, colour jitter | Usual augmentation |
| Cosine learning rate | All training |
| Confusion matrix | Results |
| Grad-CAM | Scored against the experts' lesion boxes, not only shown as pictures |

Added: ResNet50 (used by earlier work), ConvNeXt-Tiny (best in ShrimpXNet) and AdamW.

## Experiments
| | Test | Question |
|---|---|---|
| A | Five networks, on unseen animals and with the leaky photo split | 1 |
| B | Plain network and our method on a background colour never seen in training | 1, 3 |
| C | Paint out the lesions; change only the background colour; score Grad-CAM against the boxes | 2 |
| D | **Ablation:** our method without background mixing, with the background removed instead, without two outputs, at 224 pixels, without augmentation, without pretrained weights | 3 |
| E | Train without any BG+WSSV photo, then test on them | 4 |

Every shrimp is tested once (five folds). Each run is repeated with three seeds. The best network is chosen by validation score, never by test score. The main metric is macro F1, with 95% intervals.

If background mixing does not help, the report will say so.

## Outside test on farm photos (rules fixed on 2026-12-28, before any real result)
338 phone photos from farms in Khulna (Raju 2026, Zenodo, CC BY 4.0): Healthy 110, BG 38, WSSV 190. Code: `src/farm_test.py`.
- Nothing is tuned on these photos. All four VGG16 versions are reported: plain, ours, without mixing, background removed.
- Main score: macro F1 over the three classes, averaging the five fold networks of seed 42. A BG+WSSV answer counts as wrong.
- Main comparison: ours against the same network without mixing. We report it whichever way it comes out.
- Limits: farmers' labels, not laboratory ones; no BG+WSSV; the animal is not recorded, so the intervals are too narrow; background is linked to class here too (many Healthy photos are on steel bowls).

## Limits we already know
- Training photos come from one dataset; the farm photos are only a small outside test.
- Many Healthy shrimp look like a different species from the diseased ones. We judged this by eye only; an expert should check it. Background mixing cannot fix this.

## Steps
1. Test the notebook on this PC, then in quick mode on Kaggle.
2. Run it in full on Kaggle's two GPUs.
3. Finish reading the papers in papers.md; cite only those we have read.
4. Write the report in the teacher's layout, and the text and diagram for the handwritten form.
