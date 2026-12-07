# Garment hole QC with classical image processing (ICE 415 term project)

**Website (report, poster, every test result):** <https://phsk04.github.io/ice415-garment-hole-qc/>
· **Live demo (runs in the browser):** <https://phsk04.github.io/ice415-garment-hole-qc/demo/>
· **Report:** [report/ICE415_report.pdf](report/ICE415_report.pdf)
· **Poster:** [A1](poster/poster_v2_A1.pdf), [A0](poster/poster_v2_A0.pdf)
· **Slides (6-minute talk):** [PDF](presentation/ICE415_Team9_presentation.pdf), [PowerPoint](presentation/ICE415_Team9_presentation.pptx)
· **Notebook:** [notebooks/dip_pipeline_demo.ipynb](notebooks/dip_pipeline_demo.ipynb)
· **Dataset + ground truth:** [latest release](https://github.com/PHSK04/ice415-garment-hole-qc/releases/latest)

Team: Phongsagon Sartkeaw (66080502229), Sheewarat Phayakkhanet (66080502255) · KMUTT

**Input:** one photo of a whole, new garment (on a green screen or on a mannequin).
**Output:** PASS / FAIL for the garment, plus a box around every suspected hole.

Our method is a classical DIP pipeline (no learning), built from techniques of weeks 1–10.
YOLO11n and YOLOv8n are **deep-learning baselines only**: they are trained and scored on the
same split so we can measure how far a hand-built pipeline is from a learned detector.

```
photo ─► S1 garment mask ─► S2 band-pass (FFT) ─► S3 black top-hat ─► S4 threshold
      ─► S5 opening + connected components ─► S6 gates (area, elongation, colour, clutter)
      ─► S7 garment score = max region score ─► FAIL if ≥ τ
```

| Stage | Operation (course topic) | Why this one |
|---|---|---|
| S1 | HSV colour threshold (green screen) or Lab distance to the wall + Otsu (mannequin), largest connected component, fill small holes, erosion | search only the fabric; the silhouette edge and the gap between sleeve and body are dark and look like holes |
| S2 | log(L), then a Gaussian band-pass (Difference of Gaussians) done by multiplying in the Fourier domain; background averaged over garment pixels only | a hole is a shadow, i.e. a *ratio* darker than the fabric around it: in log space that is the same number on white or navy cloth; the low-pass removes knit texture, the high-pass removes lighting fall-off |
| S3 | black top-hat (closing − image), square element | keeps dark details narrower than the element (a hole), drops wide dark areas (dark prints, folds, shadows) |
| S4 | global threshold t on the top-hat | after S2–S3 one threshold works for every fabric colour |
| S5 | opening 3×3, connected components (8-neighbour) | removes single-pixel texture, turns pixels into regions |
| S6 | gates on region area, elongation (second moments), colour shift in normalised rgb, Canny edge density around the region | holes are torn slits (elongated, a few hundred px); stains change colour, a shadow does not; prints are surrounded by edges |
| S7 | score = 1 − exp(−depth); garment score = max | QC decides per garment |

Every parameter (σ, top-hat size, t, the five gates, box growth: 17,496 settings) was chosen on the **validation**
garments only; the **test** garments were scored once at the end. The same rule chose τ for every method.

## Data

- Photos: *stain-hole-garment-bbox* v3 by leandro-pinto, Roboflow Universe, **CC BY 4.0**. None were taken by us.
  336 unique photos (12 exact duplicates removed) of 79 garments; labels are boxes of class `hole` and `stain`.
- Split **by garment**, not by photo: the photographer re-shot the same garments in later sessions, so a split by
  file leaks. Garments were matched with ORB + RANSAC (homography inliers), then by Lab colour and by eye
  (`training/work/qc/eye_check2.json`). Result: 49 / 13 / 17 garments = 216 / 51 / 69 photos (train / val / test).
  No garment appears in two splits (`training/work/qc/split.md`).
- A garment photo is "holed" if it has at least one `hole` box. Every good test photo carries stains.

**Get the data (ground truth included):** download `ice415_garment_holes_dataset.zip` (104 MB) from the
[latest release](https://github.com/PHSK04/ice415-garment-hole-qc/releases/latest) and unzip it in the repository root.
It creates `training/work/qc/dataset/` (336 photos at 1280 px, YOLO-format labels: 0 = hole, 1 = stain, already split by
garment) and `training/work/qc/split.json` / `groups.json`; `ATTRIBUTION.md` in the zip gives the licence. With it you can
skip steps 1–2 below. To rebuild from the original instead, download v3 from Roboflow Universe into
`training/work/datasets/stain-hole-garment-bbox-v3/` and run steps 1–2.

The saved predictions of all four methods are in `training/work/qc/eval/`, so `ice415_results.py` re-computes every
number without re-running the detectors (the photos are still needed for the figures).

## Run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r training/requirements.txt          # tested: Python 3.14, numpy 2.5, OpenCV 5.0, Ultralytics 8.4.212

# data (once)
python training/qc_group.py            # 1. find which photos show the same garment (ORB + RANSAC)
python training/qc_make_dataset.py     # 2. split by garment, resize to 1280 px, YOLO-format labels

# OUR METHOD
python training/dip_qc.py search       # 3. parameter study on VAL  -> training/work/qc/eval/dip_search.json
python training/dip_qc.py final        # 4. run the chosen setting on VAL and TEST -> preds_OURS_*.pkl

# baselines
python training/qc_dip_baseline.py     # first DIP try (local median difference), tuned on VAL
python training/qc_train.py E1 E2      # deep-learning baselines: YOLOv8n, YOLO11n (Apple-silicon GPU or CUDA)
python training/qc_eval.py E1 E2 DIP   # predictions + metrics for the baselines

# every number and figure of the poster and report (bootstrap 2,000 resamples)
python training/ice415_results.py      # -> poster/ice415/results.json, poster/ice415/figs/
```

`notebooks/dip_pipeline_demo.ipynb` runs the pipeline on one test photo and shows every stage.

## Files

| Path | What |
|---|---|
| `training/dip_qc.py` | **our pipeline** (S1–S7), parameter search, stage trace for failure analysis |
| `training/ice415_results.py` | all reported numbers: metrics, 95 % CIs, paired tests, ablation, parameter study, figures |
| `training/qc_eval.py` | shared scoring: box matching (IoU ≥ 0.5), τ from val, garment-level TPR / FRR / AUROC, cluster bootstrap |
| `training/qc_dip_baseline.py` | first DIP attempt (kept as a baseline) |
| `training/qc_train.py` | YOLO baselines |
| `notebooks/dip_pipeline_demo.ipynb` | runs S1–S7 on test photos and re-computes the test numbers |
| `poster/poster_v2_A1.pdf`, `poster_v2_A0.pdf` | the poster (`training/qc_poster_v2.py` rebuilds it from `poster/figs_v2/`) |
| `poster/ice415/` | figures of the report (`training/ice415_results.py`, `ice415_extra_figs.py`) and an 8-panel template version of the poster (`training/ice415_poster.py`) |
| `presentation/ICE415_Team9_presentation.pptx`, `.pdf` | slides for the 6-minute talk (8 slides, Thai speaker notes) |
| `web/` | the in-browser detector (ONNX Runtime Web, model `best.onnx`); deployed as the live demo at `docs/demo/` |
| `report/ICE415_report.pdf` | 6-page report (`training/ice415_report.py` rebuilds it) |
| `docs/` | project website, GitHub Pages (`training/ice415_site.py` rebuilds it) |
| `training/work/qc/eval/` | saved predictions (`preds_*.pkl`), metrics (`results.json`), parameter search (`dip_search.json`) |

## Metrics

- **Garment level (the QC decision):** TPR = holed photos flagged, FRR = good photos rejected, AUROC of the garment score.
- **Hole boxes (localisation):** precision, recall, F1; a box is correct when IoU ≥ 0.5 with a `hole` label.
- 95 % confidence intervals: cluster bootstrap over the 17 test garments (all photos of a garment are drawn together),
  2,000 resamples; differences between methods use paired resamples.
