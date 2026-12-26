# Human Activity Recognition from Video

Machine Learning 2 final project, topic №2. The project recognises five activities (walk, run, sit, jump, fall) in short video clips from HMDB51 and compares traditional machine learning on optical-flow features with deep learning.

Team: Maratuly Yersultan (leader), Tolendi Erkebulan

@@RESULTS@@

## The website

**Mac:** double-click `start.command`. **Windows:** double-click `start.bat`. **Terminal:** `./start.sh`

The browser opens by itself at http://localhost:8000. The first start installs the Python packages and takes a few minutes. Later starts take about ten seconds. You need Python 3.11 or newer; nothing has to be activated, trained or built by hand. Stop the site with Ctrl+C or by closing the window.

If macOS refuses to open `start.command`, right-click it and choose *Open*.

* **Live Recognition:** press *Start Camera*, allow the camera and stand so that your whole body is visible. The first answer appears after about three seconds.
* **Video Analysis:** drop an MP4, MOV, AVI or WebM file (up to 120 seconds). Longer videos are split into segments of 2.5 seconds.
* **Model:** how the network works and its real results, read from `experiments/results/`.
* **History:** results of this browser tab. Videos are never kept.

**Phones and other computers in the same Wi-Fi:** use `share.command` (or `./start.sh --share`, on Windows `start.bat --share`) and scan the QR code.

**Another computer:** run `.venv/bin/python webapp/make_package.py`, copy `HUMAN_AI_app.zip`, unpack it there and start it as above. Internet access for visitors elsewhere is described in [webapp/DEPLOYMENT.md](webapp/DEPLOYMENT.md).

The model always chooses one of its five activities. Waving, standing or lying is not among them, although a scene without movement is reported as *No movement*.

## Command line

You need Python 3.11 or newer (tested with 3.14 on macOS), an internet connection and about 6 GB of free disk space.

```bash
cd human_activity_recognition
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyTorch uses an NVIDIA GPU, an Apple GPU or the CPU, whichever is available. To force one, set for example `HAR_DEVICE=cpu`.

### Classify your own video

```bash
python -m src.predict my_clip.mp4                    # model chosen on validation data
python -m src.predict my_clip.mp4 --model XGBoost    # any other trained model
```

This needs the trained weights in `experiments/checkpoints/`. They exist on the machine where the project was trained; on another machine, copy that folder or run the training below. Use clips of a few seconds that show one activity. The model always answers with one of the five classes, even if the video shows something else.

### Look at the results

Open the notebooks in VS Code or Jupyter and select the `.venv` interpreter. They are already executed, so you can read them without running anything.

| Notebook | Content |
|---|---|
| `01_dataset_exploration` | integrity, class balance, duration, resolution, possible shortcuts |
| `02_optical_flow_features` | optical flow, camera compensation, feature analysis |
| `03_traditional_machine_learning` | tuning, overfitting, feature importance |
| `04_deep_learning` | optimizers, learning rates, temporal ablation, learning curves |
| `05_final_comparison` | test results, confusion matrices, errors, answers to the research questions |

## Reproduce everything

Run all steps with `sh scripts/run_all.sh`, or one at a time:

| Step | Command | Time on an Apple M1 Pro |
|---|---|---|
| 1. Download five classes (340 MB) | `python -m src.data.download` | 1–3 min |
| 2. Metadata and frame cache | `python -m src.data.preprocessing` | 1 min |
| 3. Optical-flow features | `python -m src.features.feature_extraction` | 15 s |
| 4. Tune traditional models | `python -m src.training.train_ml` | 2 min |
| 5. Train deep models | `python -m src.training.train_dl` | @@DLTIME@@ |
| 6. Evaluate on the test set | `python -m src.training.evaluate` | @@EVALTIME@@ |
| 7. Notebooks | `python scripts/build_notebooks.py` | 1 min |
| 8. Documents | `python scripts/build_proposal.py`, `build_report.py`, `build_presentation.py` | seconds |
| 9. Tests | `python -m pytest -q` | 15 s |

Step 5 skips runs that already have a result in `experiments/results/dl_networks/`, so it can be interrupted and continued. Its parts can be run separately with `--stage embed`, `heads`, `networks` or `final`. To repeat a run, delete its JSON file. All settings are in `configs/config.yaml`.

The numbers in the text of the notebooks, the report and the slides describe the saved results. After a new training run, check the text against the new tables.

## Structure

```
configs/config.yaml      all settings
data/                    downloaded and processed data (not in Git)
src/data/                download, metadata and splits, frame cache
src/features/            optical flow, 27 original + 24 new features
src/models/              pipelines, CNN+LSTM, 3D CNNs
src/training/            train_ml.py, train_dl.py, evaluate.py
src/utils/               metrics, figures, seeds, configuration
src/predict.py           classify a video file
notebooks/               five executed notebooks
experiments/results/     every score, learning curve and prediction (CSV/JSON)
experiments/figures/     all figures (PNG)
experiments/checkpoints/ trained models (not in Git)
reports/                 proposal, final report, verification report
presentation/            defence slides
scripts/                 builders for notebooks and documents
tests/                   automated checks
webapp/                  website: backend (FastAPI), frontend (React), launcher
```

## Rules that keep the comparison honest

* The official HMDB51 split 1 is used. Only `src/training/evaluate.py` computes test scores.
* Clips of the same film never appear in both training and validation folds.
* Preprocessing is fitted inside the pipeline, on training folds only.
* Models and settings are selected on validation data. The test set does not choose the "best" model.
* The main models are trained with three seeds. Apple GPUs are not bit-for-bit reproducible, so repeated runs can differ slightly.

## Data licence

HMDB51: H. Kuehne, H. Jhuang, E. Garrote, T. Poggio, T. Serre, ICCV 2011, CC BY 4.0. See `data/README.md`.
