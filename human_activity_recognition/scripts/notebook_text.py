"""Cells of the five notebooks as (kind, text) pairs; kind is 'md' or 'code'."""

SETUP = '''
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from src.utils.config import load_config
from src.data.dataset import load_metadata, validate_metadata
from src.utils import visualization as viz

cfg = load_config()
RESULTS = cfg["paths"]["results"]
df = load_metadata(cfg)
'''

NB1 = [
("md", """# 1. Dataset exploration

**Goal.** Check the data before modelling: is it complete, balanced and split without leakage, and do the clips differ in ways that a model could misuse?

**Dataset.** HMDB51 (Kuehne et al., 2011) contains 51 action classes. We use five: `walk`, `run`, `sit`, `jump` and `fall_floor`. To download and prepare the data, run from the project root:

```
python -m src.data.download
python -m src.data.preprocessing
```"""),
("code", SETUP),
("md", "## 1.1 Structure and integrity\n\nEach row is one clip. `group` is the source film or upload, read from the file name. `fold` is the validation fold of a training clip (-1 for test clips)."),
("code", 'display(df[["name", "label", "split", "group", "quality", "camera", "frames", "width", "duration", "fold"]].groupby("label").head(1))\nprint("missing values:", int(df.isna().sum().sum()))'),
("code", "pd.Series(validate_metadata(df, cfg), name='value').to_frame()"),
("md", """The checks pass:

* 500 clips, 350 for training and 150 for testing. Every class has 70 and 30.
* The metadata from `Sina272/hmdb51-v3` are identical to the authors' official split 1.
* No clip and no *film + class* combination appears on both sides.

One thing to know: 30 films appear in both sets, but with **different** activities. A model that memorises how a film looks is therefore misled on the test set, not helped."""),
("md", "## 1.2 Class balance and video quality"),
("code", 'viz.class_and_quality(cfg, df); plt.show()'),
("md", """**Left.** The classes are perfectly balanced, so accuracy is meaningful, class weights are not needed and random guessing gives 20%.

**Right.** Quality is *not* balanced. HMDB51 tags each clip as bad, medium or good, and 95% of the jump clips are "bad", against 8% of the walk clips. A model could learn "blurry means jump" without understanding jumping. Section 1.5 measures this risk."""),
("md", "## 1.3 Duration, frame count, FPS and resolution"),
("code", 'viz.stream_properties(cfg, df); plt.show()\nprint("FPS values:", df["fps"].unique(), "| heights:", df["height"].unique())\ndisplay(df.groupby("label")[["frames", "duration"]].agg(["median", "min", "max"]).round(2).loc[cfg["classes"]])'),
("md", """* **Duration.** Walk and sit clips are longest (median 2.7 s and 2.6 s). Jumps and falls are shortest (about 1.7 s), because they are single events.
* **Frame count.** From 22 to 340 frames, median 62. Networks need a fixed length, so 16 frames are spread evenly over each clip.
* **FPS** is 30 for every clip, so speeds in pixels per frame are comparable between clips.
* **Resolution.** Height is always 240 px but width varies from 304 to 592 px. All frames are resized to 4:3 instead of cropped, so that people near the edge of wide-screen clips are not cut off."""),
("md", "## 1.4 Representative frames"),
("code", "viz.sample_frames(cfg, df); plt.show()"),
("md", """The clips come from films and web videos: dark scenes, moving cameras, people seen from behind or far away. In the fall example the person is on the ground for most of the clip and half hidden. The middle frame alone often does not reveal the activity, for example a jump looks like a crouch. This motivates models that use several frames."""),
("md", "## 1.5 Can the class be guessed without looking at the action?\n\nA small Random Forest receives only recording properties, no image content. It is scored with film-grouped cross-validation on the training clips. Chance is 0.20."),
("code", 'pd.read_csv(RESULTS / "shortcut_probe.csv")[["inputs", "test_accuracy", "test_macro_f1"]].rename(columns={"test_accuracy": "CV accuracy", "test_macro_f1": "CV macro F1"}).round(3)'),
("md", """**This is an important warning.** Duration, width, quality tag and camera tag together reach a macro F1 of 0.41, twice the chance level, without any information about movement. The original 27 optical-flow features reach only 0.30–0.35 under the same validation (notebook 3). Part of any model's score on HMDB51 may come from *how* a clip was recorded, and results must be read with that in mind.

None of these properties is given to our models as an input, but networks can see video quality in the pixels.

## Conclusions

1. The dataset is complete, balanced and free of film-and-class leakage.
2. Accuracy and macro F1 are both suitable. With 30 test clips per class, one clip changes a class recall by 3.3 points.
3. Validation folds must keep films together.
4. Video quality is tied to the class `jump`, and duration to walk and sit. These are possible shortcuts."""),
]

NB2 = [
("md", """# 2. Optical-flow features

**Goal.** Turn each clip into numbers that describe its movement, and check which of them separate the activities.

**Method.** Farneback optical flow estimates how far every pixel moves between two consecutive frames. The clip is sampled at 16 evenly spaced frame pairs. The median flow vector of a frame approximates **camera motion**; subtracting it leaves the **actor's motion**. All of this comes from the original project notebook."""),
("code", SETUP + "\nfrom src.features.feature_extraction import BASE_NAMES, EXTRA_NAMES, load_features\nX = load_features(cfg)\nprint(X.shape, '| missing values:', int(X.isna().sum().sum()))"),
("md", "## 2.1 Optical flow and camera compensation"),
("code", "viz.flow_examples(cfg, df); plt.show()"),
("md", """In the walk and jump clips the camera pans, so the raw flow colours the whole picture. After subtraction the background is dark and the person stands out. This is what the compensation is meant to do.

The figure also shows its limits:

* The black letterbox bars do not move with the camera. Subtracting the camera motion gives them *false* motion (the green bars in the walk clip).
* The median corrects panning only, not zoom or rotation.
* In the fall clip a dark object covers the lens, and the flow describes that object rather than the falling person."""),
("md", """## 2.2 The features

| Set | Number | Content |
|---|---|---|
| **base** (original notebook) | 27 | mean, SD and maximum of total speed, camera speed, actor speed, moving area, vertical motion, speed spread; actor speed in a 3×3 grid |
| **extended** (new) | +24 | direction histogram (8), actor speed and vertical motion in each quarter of the clip (8), position, spread and timing of the motion (8) |

The base set says *how much* motion there is. The new features add its *direction*, *place* and *time*. The hypothesis was that these separate, for example, a fall (down, then still) from a run (sideways, steady)."""),
("md", "## 2.3 Motion magnitude by activity (training clips)"),
("code", 'viz.feature_distributions(cfg, df, X, ["camera_speed_mean", "actor_speed_mean", "moving_area_mean"], "eda_motion_magnitude"); plt.show()'),
("md", """Falls have the strongest motion: the median actor speed is 0.84 px/frame against 0.49 for run, 0.46 for jump and 0.32 for walk and sit. The ranking makes sense, but the boxes overlap heavily. Speed also depends on how close the camera is, so a near walker can "move faster" than a distant runner. Magnitude alone cannot solve the task, and walk and sit are practically identical on it."""),
("md", "## 2.4 Direction and place of motion"),
("code", 'viz.feature_distributions(cfg, df, X, ["direction_down", "centroid_y_change", "centroid_x_range"], "eda_feature_distributions"); plt.show()'),
("md", """**Downward motion** is the clearest new signal. For sit and fall, 18–19% of the motion points down, against 10–11% for walk, run and jump. This separates sit from walk, which the magnitude could not. The other two features differ only slightly between classes."""),
("md", "## 2.5 Average motion profile"),
("code", '''PROFILE = ["total_speed_mean", "camera_speed_mean", "actor_speed_mean", "actor_speed_max", "moving_area_mean", "speed_spread_mean",
           "vertical_motion_mean", "vertical_motion_max", "grid_top_centre", "grid_mid_centre", "grid_bottom_centre",
           "direction_down", "direction_up", "direction_left", "direction_right", "centroid_y_change", "centroid_x_range",
           "motion_height", "peak_time", "peak_ratio"]
viz.class_profiles(cfg, df, X, PROFILE); plt.show()'''),
("md", "Read by column: falls are fast and point down, sitting is slow and vertical, walking and running are mostly horizontal. No single value is far from zero, so the classes differ by *combinations* of weak signals."),
("md", "## 2.6 Correlation"),
("code", "viz.correlation(cfg, df, X, PROFILE); plt.show()"),
("md", """The large red block shows that the speed, area and grid features are strongly correlated (0.8–1.0): most of the original 27 features measure the same thing, the overall amount of motion. The new direction, position and timing features are nearly uncorrelated with that block, so they add information.

## Conclusions

1. Camera compensation works for panning, with known failures (letterbox, zoom, occlusion).
2. The amount of motion separates falls from the rest but not walk from sit.
3. Direction, especially downward motion, adds a new and independent signal.
4. Strong overlap between classes suggests a limited ceiling for these features. Notebook 3 tests this."""),
]

NB3 = [
("md", """# 3. Traditional machine learning

**Goal.** Tune Random Forest, SVM and XGBoost on the optical-flow features, explain the overfitting seen in the original notebook, and find the useful features.

**Protocol.** Only the 350 training clips are used here. All scores come from 5-fold cross-validation in which **all clips of a film stay in one fold**. Imputation, scaling and feature selection are inside the pipeline and are refitted in every fold. The test set appears only in notebook 5.

The results are produced by `python -m src.training.train_ml`; this notebook reads and interprets them."""),
("code", SETUP + "\nfrom src.models.traditional_ml import build_models\nfrom src.utils.metrics import load_json"),
("md", "## 3.1 The original models, validated fairly\n\nThe original notebook used random folds. Clips of one film are often consecutive cuts of the same scene, so random folds put near-copies on both sides."),
("code", '''legacy = pd.read_csv(RESULTS / "ml_legacy_cv.csv")
legacy.pivot(index="model", columns="folds", values="test_macro_f1")[["random", "grouped"]].round(3).add_suffix(" folds, macro F1")'''),
("md", "Keeping films together lowers every score by 0.03–0.06. The random-fold estimates were slightly optimistic. Grouped folds are used from here on."),
("md", "## 3.2 Hyperparameter search"),
("code", '''pipes = build_models(cfg["seed"])
for name, (pipe, grid) in pipes.items():
    print(name, "| steps:", [s for s, _ in pipe.steps], "| grid:", {k.split("__")[1]: v for k, v in grid.items()})
tuning = pd.read_csv(RESULTS / "ml_tuning.csv")
tuning[["model", "features", "n_configs", "cv_macro_f1", "cv_macro_f1_std", "cv_accuracy", "train_macro_f1"]].round(3)'''),
("code", 'for name, info in load_json(RESULTS / "ml_selected.json").items():\n    print(f"{name:13s} features={info[\'features\']}  {info[\'params\']}")'),
("md", """**The extended features help every model**: macro F1 rises by 0.07 (SVM), 0.09 (Random Forest) and 0.12 (XGBoost). Tuning alone adds only 0.00–0.04 on the base features, so the limit was the features, not the settings.

The fold-to-fold SD (about 0.09) is larger than the differences between the three tuned models, so cross-validation does not show a clear winner among them. The scores are also slightly optimistic because the best of several configurations is reported."""),
("md", "## 3.3 Why does the Random Forest overfit?\n\nIn the original notebook the forest had 100% training accuracy but only 0.41–0.44 in cross-validation. Two explanations are tested: the trees are too deep, or there is too little data."),
("code", 'viz.overfitting(cfg, pd.read_csv(RESULTS / "ml_overfitting.csv"), pd.read_csv(RESULTS / "ml_sample_size.csv")); plt.show()'),
("md", """* **Tree depth (left).** Shallow trees close the gap by making the training score worse, not by making the held-out score better. Held-out F1 peaks around depth 8, where the training score is already 1.0. Fully grown trees memorise the training set by design, so a training accuracy of 1.0 is normal for a Random Forest and is not itself the problem.
* **Amount of data (right).** Held-out F1 grows from 0.35 with 70 clips to 0.41 with 280 and is still rising slowly.

**Conclusion.** The gap comes mainly from weak features and few independent films. Regularisation does not remove it; better features do (3.2), and more data would help a little."""),
("md", "## 3.4 Which motion features matter?\n\nPermutation importance: shuffle one feature in the held-out fold and measure how much macro F1 drops."),
("code", 'imp = pd.read_csv(RESULTS / "ml_feature_importance.csv")\nviz.importance(cfg, imp); plt.show()'),
("md", """`direction_down` and `vertical_motion_quarter2` (vertical motion early in the clip) are among the top features of all three models, followed by how motion ends (`actor_speed_quarter4`) and where it happens. The top features are mostly the new ones. Camera and overall speed matter little.

Individual drops are small (at most 0.04) and vary between folds, because correlated features can replace each other. The ranking is a tendency, not an exact order.

## Conclusions

1. With film-grouped validation the tuned models reach a macro F1 of 0.43–0.47, clearly above chance (0.20) but far from reliable.
2. *Where, when and in which direction* people move is more useful than *how much* they move.
3. The overfitting is caused by the data and features more than by the model settings."""),
]

NOTEBOOKS = {
    "01_dataset_exploration": NB1,
    "02_optical_flow_features": NB2,
    "03_traditional_machine_learning": NB3,
}

NB4 = [
("md", """# 4. Deep learning

**Goal.** Train two kinds of networks that learn from the frames themselves, and find out which design choices matter.

| Model | How it sees a clip | Pretraining |
|---|---|---|
| **CNN + LSTM** | ResNet18 (or MobileNetV2) describes each of 16 frames, an LSTM reads the 16 descriptions in order | ImageNet (photos) |
| **R3D-18** | 3D convolutions cover space and time together, 16 frames | Kinetics-400 (action videos) |
| **Small 3D CNN** | four 3D convolution blocks, 1.2 M parameters | none |

**Protocol.** Only the 350 training clips are used. The small heads on frozen CNN features are compared with film-grouped 5-fold cross-validation. The end-to-end networks are too expensive for that and use fold 0 as the validation set (271 training and 79 validation clips). Training uses cross-entropy, augmentation (temporal jitter, flip, crop, brightness), dropout, weight decay, learning-rate reduction on plateau, early stopping, and restores the epoch with the best validation macro F1.

The results come from `python -m src.training.train_dl`; this notebook reads the logs."""),
("code", SETUP + '''
import torch
from src.models.cnn_lstm import CNNLSTM
from src.models.cnn3d import R3D18, Small3DCNN
from src.utils.metrics import load_json

study = pd.read_csv(RESULTS / "dl_head_study.csv")'''),
("md", "## 4.1 The networks\n\nA forward pass with a random clip checks the shapes: (batch, 16 frames, 3 channels, height, width) in, five scores out."),
("code", '''rows = []
for name, net, size in (("CNN+LSTM (ResNet18)", CNNLSTM(5, pretrained=False, trainable="last"), 224),
                        ("R3D-18", R3D18(5, pretrained=False, trainable="last"), 112), ("Small 3D CNN", Small3DCNN(5), 112)):
    with torch.no_grad():
        out = net.eval()(torch.rand(1, 16, 3, size, size))
    rows.append({"model": name, "input": f"16 x {size} x {size}", "output": tuple(out.shape),
                 "parameters (M)": sum(p.numel() for p in net.parameters()) / 1e6,
                 "trainable with the last stage unfrozen (M)": sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6})
pd.DataFrame(rows).round(2)'''),
("md", "## 4.2 Optimizer and learning rate\n\nFrozen ResNet18 + LSTM, nine combinations, five folds each."),
("code", "viz.optimizer_grid(cfg, study); plt.show()"),
("code", '''runs = {label: [load_json(RESULTS / "dl_heads" / f"adam_lr{key}_fold{f}.json")["history"] for f in range(5)]
        for label, key in (("1e-2", "0.01"), ("1e-3", "0.001"), ("1e-4", "0.0001"))}
viz.convergence(cfg, runs); plt.show()'''),
("md", """* **Eight of the nine combinations are equivalent** within the fold-to-fold noise (0.54–0.60, SD about 0.06). Only SGD with 1e-4 fails (0.30): its steps are so small that it has not converged after 60 epochs.
* **The learning rate controls speed, not quality.** With Adam, 1e-2 and 1e-3 reach their lowest validation loss after 3–5 epochs and then overfit quickly. 1e-4 needs about 40 epochs to reach the same loss.
* SGD with 1e-2 has the highest mean (0.600) and is therefore used for the frozen model. The advantage over Adam is not meaningful."""),
("md", "## 4.3 Batch size, regularization, capacity and clip length\n\nOne setting is changed at a time, starting from Adam, 1e-3, batch 16, dropout 0.5, hidden size 128, 16 frames."),
("code", '''names = {"adam_lr0.001": "reference", "batch8": "batch size 8", "batch32": "batch size 32", "no_dropout": "no dropout",
         "no_augmentation": "no augmentation", "hidden64": "hidden size 64", "hidden256": "hidden size 256",
         "frames8": "8 frames", "frames32": "32 frames", "mobilenet_lstm": "MobileNetV2 backbone"}
study.set_index("name").loc[list(names), ["cv_macro_f1", "cv_macro_f1_std", "train_macro_f1", "best_epoch"]].rename(index=names).round(3)'''),
("md", """No change moves the score by more than 0.025, less than half of the fold-to-fold SD. Removing dropout or augmentation gives the lowest values (0.553 and 0.557), as expected on a small dataset, but the effect is weak. The frozen features set the limit, not the head."""),
("md", "## 4.4 Does the LSTM use the order of the frames?\n\nThree controls answer this. If the LSTM learns movement over time, it should beat a model that sees the same frames in random order, and one that only averages them."),
("code", "viz.ablation(cfg, study); plt.show()"),
("md", """**No.** With ResNet18 the LSTM scores 0.576 with the correct order and 0.577 with shuffled frames. Averaging the frames, which cannot see order at all, is at least as good (0.611). MobileNetV2 shows the same pattern. Even a single frame reaches 0.53–0.57.

On frozen ImageNet features, the CNN + LSTM therefore recognises activities mainly from **appearance** (scene, posture, clothing) and not from motion. Several frames help a little because they give more views, not because of their order."""),
("md", "## 4.5 End-to-end networks: how much of the pretrained network should be trained?"),
("code", '''rows = []
for path in sorted((RESULTS / "dl_networks").glob("*_seed42.json")):
    r = load_json(path)
    rows.append({"configuration": r["name"], "trainable (M)": r["trainable_parameters"] / 1e6, "val macro F1": r["val"]["macro_f1"],
                 "val accuracy": r["val"]["accuracy"], "train macro F1": r["train_at_best"]["macro_f1"],
                 "best epoch": r["best_epoch"], "epochs": r["epochs_run"], "minutes": r["train_seconds"] / 60})
networks = pd.DataFrame(rows).sort_values("val macro F1", ascending=False).reset_index(drop=True)
networks.round(3)'''),
("md", "@@NB4_NETWORKS@@"),
("md", "## 4.6 Learning curves of the selected networks"),
("code", '''selected = load_json(RESULTS / "dl_selected.json")
viz.learning_curves(cfg, {n: load_json(RESULTS / "dl_networks" / f"{i['run']}_seed42.json") for n, i in selected.items()}); plt.show()'''),
("md", "@@NB4_CURVES@@"),
]

NB5 = [
("md", """# 5. Final comparison

**Goal.** Compare all models on the 150 official test clips and answer the research questions.

Every model and setting was fixed before this step, using training and validation data only. The scores come from `python -m src.training.evaluate`. The main models were trained with three seeds; tables show the mean and standard deviation (SD). Confusion matrices and error lists use the first seed (42), which was fixed in advance."""),
("code", SETUP + '''
from src.utils.metrics import load_json
table = pd.read_csv(RESULTS / "final_comparison.csv")
details = load_json(RESULTS / "final_details.json")
significance = load_json(RESULTS / "significance.json")
predictions = pd.read_csv(RESULTS / "test_predictions.csv")'''),
("md", "## 5.1 Reproducing the original baseline\n\nThe original configurations, retrained on the re-extracted 27 features, against the scores stored in the original notebook."),
("code", '''old = pd.DataFrame({"model": ["RandomForest", "SVM", "XGBoost"], "original accuracy": [.573, .533, .560], "original macro F1": [.567, .524, .557]})
old.merge(pd.read_csv(RESULTS / "legacy_baseline_test.csv").rename(columns={"accuracy": "reproduced accuracy", "macro_f1": "reproduced macro F1"}), on="model").round(3)'''),
("md", "@@NB5_LEGACY@@"),
("md", "## 5.2 All models on the test set"),
("code", '''view = table[["model", "accuracy_seed_mean", "macro_f1_seed_mean", "macro_f1_seed_std", "fall_recall_seed_mean", "val_macro_f1", "accuracy",
              "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "macro_f1_ci_low", "macro_f1_ci_high", "fall_recall"]]
view.set_index("model").T.round(3)'''),
("code", "viz.model_comparison(cfg, table); plt.show()"),
("md", "@@NB5_COMPARISON@@"),
("code", '''print("selected on validation data:", significance["selected_by_validation"])
pd.DataFrame(significance["mcnemar"]).T.rename(columns={"only_a": "only selected model right", "only_b": "only other model right"}).round(4)'''),
("md", "@@NB5_SIGNIFICANCE@@"),
("md", "## 5.3 Performance per activity"),
("code", "viz.per_class(cfg, details); plt.show()"),
("code", "viz.confusion_matrices(cfg, details); plt.show()"),
("md", "@@NB5_CLASSES@@"),
("code", 'for m in (significance["best_traditional_by_validation"], significance["selected_by_validation"]):\n    print(m); print(details[m]["report"])'),
("md", "## 5.4 Error analysis of the selected model"),
("code", '''best = significance["selected_by_validation"]
errors = predictions[predictions["label"] != predictions[best]]
print(len(errors), "errors of", len(predictions))
display(errors.groupby(["label", best]).size().sort_values(ascending=False).rename("clips").head(8).to_frame())
viz.error_examples(cfg, errors.nlargest(8, f"{best} confidence"), best); plt.show()'''),
("code", '''ok = predictions["label"] == predictions[best]
pd.concat({c: ok.groupby(predictions[c]).agg(["mean", "size"]) for c in ("quality", "camera")}).rename(columns={"mean": "accuracy", "size": "clips"}).round(2)'''),
("md", "@@NB5_ERRORS@@"),
("md", "## 5.5 Do the end-to-end networks use the order of frames?\n\nThe trained networks are given the validation clips with frames in normal, reversed and random order. A model that uses movement should lose accuracy."),
("code", 'pd.read_csv(RESULTS / "temporal_order_probe.csv").groupby("model", sort=False)[["normal", "reversed", "shuffled"]].mean().round(3)'),
("md", "@@NB5_ORDER@@"),
("md", "## 5.6 Computational cost"),
("code", "viz.cost(cfg, table); plt.show()"),
("md", "@@NB5_COST@@"),
("md", "@@NB5_ANSWERS@@"),
]
NOTEBOOKS.update({"04_deep_learning": NB4, "05_final_comparison": NB5})
