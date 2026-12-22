# Anatomical Guide Overlays for Freehand Face Drawings at Varied Angles

CPSC 580 final project (Henry Zhang). Given a face sketch, the tool shows (1) a **guide** overlay of where the eyes, nose,
mouth and chin should be, with a tolerance; (2) a **detection** of where the artist drew them; (3) red arrows where the
drawing is outside tolerance; (4) a note for features hidden by the head angle (not compared); (5) a before/after picture
with flagged features moved. Two ResNet-34 heatmap models (guide, detector) were trained on synthetic sketches made from 300W-LP photos.

Report: see the PDF submitted on Canvas. GitHub: https://github.com/henryz0/face-guide-overlays

## Quick start (recommended for grading): DO NOT retrain. Use the evaluation notebook

Training takes 3 hours. The trained models are already included (`models/guide.pt`, `models/detector.pt`), so you only need the evaluation notebook.

### Option A: Kaggle (easiest, no setup)
1. Create a new Kaggle notebook, upload `notebooks/02_eval_tolerance.ipynb` (File > Import notebook).
2. Right side > Settings: turn **Internet ON** (needed once for pip, MediaPipe and dlib model files). GPU is optional (T4 is faster).
3. Right side > Add input:
   - **required:** the dataset **AFLW2000_300W-LP** by kameo4189. Open https://www.kaggle.com/datasets/kameo4189/aflw2000-300wlp and use "New Notebook" from that page, or paste that URL into the Add Input search box (do not search by name: other items such as notebooks can show up first). Check the file panel: it must show the folders `AFLW2000-3D` and `300W-LP`;
   - **required:** this code, as a dataset (upload the repo folder, with `models/guide.pt` and `models/detector.pt`) or let the first cell `git clone` it;
   - optional: FS2K (sketch benchmark) for the real-sketch results; your own sketches folder for the demo.
4. Run all cells. Takes about 10 min without FS2K, about 25 min with it.

The notebook finds the data automatically. It finds the code in `/kaggle/input`, in the current folder, or by cloning the repo. If the weights are not in the repo it downloads them via `get_weights.py`.

### Option B: your own computer
    git clone https://github.com/USERNAME/face-guide-overlays
    cd face-guide-overlays
    pip install -r requirements.txt
    python check_install.py              # should print ALL GOOD
    python get_weights.py                # only if models/*.pt are missing
    python evaluate.py --aflw /path/to/AFLW2000-3D --relax 1.0 --no-baselines
    python demo.py --dir sample_sketches --out demo_out --tol results/tolerance.json

`evaluate.py` first builds `cache_aflw.npz` from `--aflw` (about 1 min), then writes `results/` (results.md, tolerance.json, figures).
Run everything from the repo folder; the models are found in `models/`.
Add `--relax 0.62` for the tighter tolerance used in the report's second table; omit `--no-baselines` to also run MediaPipe and dlib (need Internet for the model download).

### Fastest check: demo only (1 minute, CPU is fine)
    pip install -r requirements.txt
    python get_weights.py
    python demo.py --dir sample_sketches --out demo_out
Single image: `python overlay.py my_sketch.png -o overlay.png` and `python correct.py my_sketch.png -o fixed`.
Outputs use the shipped tolerance file `tolerances/tolerance_relax1.0.json` unless you pass `--tol`.

## What is in this repo
| file | purpose |
|---|---|
| `common.py` | model (`FaceNet`), crops, sketch making, shared constants |
| `data.py` | 300W-LP / AFLW2000-3D loading and cache building |
| `train.py` | 3-hour training (not needed for grading) |
| `evaluate.py` | AFLW test, FS2K test, baselines, tolerance calibration, shift detection |
| `overlay.py`, `demo.py`, `correct.py` | the tool: overlay + arrows, batch demo, before/after |
| `locate.py`, `baselines.py` | head finding (MediaPipe, dlib, OpenCV Haar), baseline detectors |
| `prepare_fs2k.py` | labels FS2K sketches from their paired photos |
| `test_no_leak.py` | proof that the guide input cannot reveal the feature positions |
| `get_weights.py`, `check_install.py`, `nbhelpers.py` | helpers |
| `notebooks/02_eval_tolerance.ipynb` | **evaluation + tolerance + demo (use this)** |
| `notebooks/01_train_3h_kaggle.ipynb` | the 3-hour training run (optional) |
| `tolerances/` | tolerance tables used for the report (relaxation 1.0 and 0.62) |
| `models/` | `guide.pt`, `detector.pt` |

## Data
- **AFLW2000-3D** (evaluation, never trained on): Kaggle `https://www.kaggle.com/datasets/kameo4189/aflw2000-300wlp`.
- **300W-LP** (training only, same Kaggle dataset). Not needed for evaluation.
- **FS2K** (real traced sketches, optional): https://github.com/DengPingFan/FS2K. Needs `anno_train.json`, `anno_test.json` and the images; run `python prepare_fs2k.py --root <FS2K folder>` (the notebook does this).
- Your own sketches: any folder of .png/.jpg.

## Optional: retraining (3 hours)
Use `notebooks/01_train_3h_kaggle.ipynb` on Kaggle with GPU and the 300W-LP + AFLW2000-3D inputs. Or:

    python test_no_leak.py --w300 <300W_LP> --aflw <AFLW2000-3D>
    python train.py --w300 <300W_LP> --aflw <AFLW2000-3D> --hours 3
Quick smoke test (minutes): `python train.py --w300 ... --aflw ... --smoke --max-originals 200`.
Training results are not bit-exact reproducible (GPU, data order, time-based budget).

## Expected results (3-hour models, AFLW test of 1000 images)
Detector NME 2.87% of head size, guide 4.64%, yaw error 4.4 degrees. FS2K test (1046): detector 3.20, guide 4.12.
Numbers will differ slightly on CPU or other library versions.

## Troubleshooting
- Harmless messages: "Could not find cuda drivers" (MediaPipe), a MediaPipe `SHUTTING_DOWN` message at exit, pip dependency-conflict warnings.
- `NOT FOUND` for a sketch: no head finder found a face (common for stylised drawings). Pass `--jaw-json`/`--jaw` coordinates or crop the sketch.
- Download problems (Google Drive quota, no Internet): download the zip by hand from the link in `models/README.md`, unzip, and put the files in `models/` as `guide.pt` and `detector.pt`; or run `python get_weights.py --zip weights.zip`.
- `--no-baselines` skips MediaPipe/dlib comparisons if their model files cannot be downloaded.
