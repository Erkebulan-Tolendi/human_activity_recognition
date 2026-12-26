"""Final research report. Tables are filled from experiments/results, figures from experiments/figures."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.docx_tools import bullets, caption, figure, new_document, para, table  # noqa: E402
from scripts.report_results import write_results  # noqa: E402
from src.utils.metrics import load_json  # noqa: E402

RES, FIG = ROOT / "experiments/results", ROOT / "experiments/figures"
doc = new_document()
fig_no = 0


def fig(name, text, width=16.4):
    global fig_no
    fig_no += 1
    figure(doc, FIG / f"{name}.png", f"Figure {fig_no}. {text}", width)


tab_no = 0


def tab(title, header, rows, widths, bold_rows=()):
    global tab_no
    tab_no += 1
    caption(doc, f"Table {tab_no}. {title}", keep_next=True)
    table(doc, header, rows, widths, bold_rows=bold_rows)


H1 = lambda t: doc.add_heading(t, 1)
H2 = lambda t: doc.add_heading(t, 2)
P = lambda t: para(doc, t)
B = lambda items: bullets(doc, items)

doc.add_paragraph("Human Activity Recognition from Video Using Machine Learning and Deep Learning", style="Title")
P("Final research report, Machine Learning 2. Topic №2: Human Activity Recognition from Video\n"
  "Maratuly Yersultan (group leader), Tolendi Erkebulan")

results = write_results(RES)          # texts and tables that depend on the test results
H2("Abstract")
P(results["abstract"])

H1("1. Introduction")
P("Recognising what a person does in a video is useful for fall detection in elderly care, for security and for sports analysis. "
  "It is harder than recognising objects in photos, because an activity is defined by change over time. A single frame of a person "
  "in the air can belong to a jump or a fall. Videos also contain camera motion, cuts, occlusion and compression noise.")
P("This project compares two ways to solve the task. Traditional machine learning uses features designed by hand, here statistics of "
  "optical flow. Deep learning learns its features from the frames. We study five activities, walking, running, sitting down, jumping "
  "and falling, on a public dataset, and ask not only which approach is better but also why.")
H1("2. Problem statement")
P("Given a clip of a few seconds, predict one of five labels: walk, run, sit, jump or fall_floor. Every clip has exactly one label. "
  "The training set is small (350 clips), which makes overfitting the central difficulty. Errors are not equally serious: in a care "
  "setting, a missed fall is worse than a walk mistaken for a run. We therefore report the recall for falls next to accuracy and macro F1.")
H1("3. Research objectives and hypothesis")
B(["Build a clean, reproducible pipeline from raw video to evaluation.",
   "Improve the optical-flow baseline and explain its overfitting.",
   "Train a CNN + LSTM and 3D CNNs, and measure the effect of optimizer, learning rate, regularization and transfer learning.",
   "Compare all models on the same official test set, including their cost and errors."])
P("**Hypothesis.** Deep models that learn spatial and temporal representations from video recognise activities better than traditional "
  "models based on handcrafted optical-flow features.")
H1("4. Related methodology")
P("**Optical flow** estimates the displacement of each pixel between two frames. We use the dense method of Farnebäck [2]. "
  "**Random Forest** [3], **SVM** [4] and **XGBoost** [5] are strong classifiers for small tables of features.")
P("**CNN + LSTM.** Donahue et al. [6] describe each frame with a 2D CNN and pass the sequence to an LSTM [7]. We use ResNet18 [8] and "
  "MobileNetV2 [9] as the CNN. **3D CNNs** convolve over time as well as space, so they can respond to motion directly [10]. "
  "R3D-18 is the 18-layer 3D residual network studied by Tran et al. [11]. Its weights were pretrained on Kinetics-400, a large "
  "collection of human action videos [12].")
H1("5. Dataset description")
P("HMDB51 [1] contains 51 action classes and about 6,800 clips from films and web videos. We use five classes and the official split 1. "
  "The videos come from the Hugging Face repository MichiganNLP/hmdb and the split metadata from Sina272/hmdb51-v3. We compared the "
  "metadata with the split files of the dataset authors, and they agree for all 500 clips.")
tab("Dataset", ["Class", "Training", "Test", "Source films (train / test)", "Median duration"],
    [["walk", 70, 30, "41 / 18", "2.7 s"], ["run", 70, 30, "33 / 16", "2.0 s"], ["sit", 70, 30, "39 / 14", "2.6 s"],
     ["jump", 70, 30, "26 / 7", "1.7 s"], ["fall_floor", 70, 30, "26 / 11", "1.7 s"], ["Total", 350, 150, "", ""]],
    [3, 2.4, 2, 5, 3.4], bold_rows=(5,))
P("The **target variable** is the activity label. No clip, and no combination of film and class, appears in both sets. However, 30 films "
  "appear in both sets with different activities, so remembering the look of a film misleads a model on the test set.")
H1("6. Exploratory data analysis")
fig("eda_sample_frames", "One training clip per activity at five moments. Scenes are dark, people are far away or hidden, and the camera moves.", 13)
P("**Structure.** Classes are balanced. All clips run at 30 frames per second and are 240 pixels high, with widths from 304 to 592 pixels. "
  "Clips have 22 to 340 frames (median 62). Walking and sitting clips are longer than jumps and falls, which are single events.")
fig("eda_stream_properties", "Duration by activity, number of frames per clip and frame width.")
fig("eda_class_quality", "Class balance (left) and video quality by class (right). 95% of the jump clips are tagged as bad quality.", 14.5)
P("**A possible shortcut.** Quality is tied to the class: 95% of the jump clips have the tag “bad”, against 8% of the walk clips. We trained "
  "a small Random Forest on recording properties only (duration, width, quality and camera tags). With film-grouped cross-validation it "
  "reaches a macro F1 of 0.41, twice the chance level of 0.20, without any information about movement. Scores on this dataset therefore "
  "partly reflect how clips were recorded. Our models do not receive these properties as inputs, but networks can see image quality.")
P("**Motion.** Falls show the strongest motion (median actor speed 0.84 px/frame, against 0.49 for run, 0.46 for jump and 0.32 for walk and "
  "sit), but the distributions overlap. The direction of motion separates other classes: 18–19% of the motion points down in sit and fall "
  "clips, and 10–11% in the other three.")
fig("eda_motion_magnitude", "Camera speed, actor speed and moving area by activity (training clips).")
fig("eda_feature_distributions", "Direction and position of motion by activity. Downward motion separates sit and fall from the rest.")
fig("eda_correlation", "Spearman correlation of motion features. The amount-of-motion features form one block; direction, position and timing are nearly independent of it.", 12.5)
H1("7. Data preprocessing")
B(["Every video is decoded once, from start to end. The original notebook jumped to frames by number, which can be inexact in compressed video.",
   "For the networks, 32 evenly spaced frames per clip are stored; 16 of them are used at a time. Frames are resized to 4:3 so that wide clips are not cut, then cropped to 224×224 (2D CNN) or 112×112 (3D CNN) and normalised with the statistics of the pretraining dataset.",
   "Training augmentation: random choice of frames within 16 time segments, horizontal flip, random crop, brightness and contrast.",
   "For the traditional models, imputation, scaling and feature selection are part of the pipeline and are fitted on the training folds only."])
H1("8. Feature engineering")
P("Optical flow is computed for 16 frame pairs per clip at 160×120 pixels. The median flow vector approximates the camera motion and is "
  "subtracted, which leaves the motion of the actor.")
fig("eda_optical_flow", "Optical flow before and after camera compensation. Panning is removed in the walk and jump clips, but black letterbox bars receive false motion.")
tab("Feature sets", ["Set", "Features", "Content"],
    [["Base (original)", "27", "Mean, SD and maximum of total speed, camera speed, actor speed, moving area, vertical motion and speed spread; actor speed in a 3×3 grid"],
     ["Added", "24", "Direction histogram (8), actor speed and vertical motion per quarter of the clip (8), position, spread and timing of the motion (8)"]],
    [3.2, 2, 11])
H1("9. Traditional machine learning methodology")
P("Random Forest, SVM with an RBF kernel, and XGBoost are tuned with a grid search of 32 to 60 configurations per feature set. The score is "
  "the macro F1 of 5-fold cross-validation in which all clips of a film stay in the same fold. This matters because clips of one film are "
  "often cut from the same scene. With the random folds of the original notebook, the same models score 0.03–0.06 higher.")
H1("10. Deep learning methodology")
P("**CNN + LSTM.** ResNet18, pretrained on ImageNet, turns each of 16 frames into a vector of 512 numbers. An LSTM with 128 units reads the 16 "
  "vectors, and a linear layer turns its last state into five class scores. Three variants are compared: frozen CNN, fine-tuned CNN, and the "
  "same network trained from random weights.")
P("**3D CNN.** R3D-18, pretrained on Kinetics-400, receives 16 frames of 112×112 pixels; its classifier is replaced. We compare a frozen "
  "network, fine-tuning of the last stage and fine-tuning of all layers. For the first two, the output of the frozen stages is computed once "
  "for a clean view and six augmented views of each clip. A small 3D CNN with 1.2 million parameters is trained from scratch as a control "
  "without transfer learning.")
P("**Training.** Cross-entropy loss, gradient clipping, weight decay 1e-4, dropout 0.5, learning rate halved when the validation loss stops "
  "improving, and early stopping. The weights with the best validation macro F1 are kept. Batch-normalisation statistics of pretrained "
  "networks stay fixed, because batches of 8 clips are too small to estimate them.")
H1("11. Experimental setup")
env = load_json(RES / "environment.json")
P(f"Hardware: Apple M1 Pro with 16 GB of memory. Software: Python {env['python']}, PyTorch {env['torch']}, scikit-learn {env['scikit-learn']}, "
  f"XGBoost {env['xgboost']}, OpenCV {env['opencv']}.")
P("**Protocol.** The 350 training clips are divided into five film-grouped folds. Traditional models and the small heads on frozen features "
  "use all five folds. End-to-end networks use fold 0 for validation (271 training and 79 validation clips) because of their cost. One "
  "configuration per model family is chosen on validation data and trained with seeds 42, 43 and 44. After that, the 150 test clips are "
  "evaluated. The final traditional models are refitted on all 350 clips; the networks need fold 0 for early stopping and see 271.")
H1("12. Hyperparameter optimization")
H2("12.1 Traditional models")
t = pd.read_csv(RES / "ml_tuning.csv")
tab("Best cross-validation result per model and feature set (macro F1)", ["Model", "Features", "Configurations", "CV macro F1", "SD over folds", "Training F1"],
    [[r.model, r.features, r.n_configs, f"{r.cv_macro_f1:.3f}", f"{r.cv_macro_f1_std:.3f}", f"{r.train_macro_f1:.2f}"] for r in t.itertuples()],
    [3.4, 2.5, 3, 2.6, 2.6, 2.4])
P("The added features improve every model, by 0.07 (SVM) to 0.12 (XGBoost). Tuning on the original features adds 0.04 at most.")
fig("ml_overfitting", "Random Forest: effect of tree depth and amount of data.", 14.5)
P("**Overfitting of the Random Forest.** The original notebook reported a training accuracy of 1.0 and a cross-validation accuracy of about "
  "0.42. Limiting the depth lowers the training score but does not raise the score on held-out films. Fully grown trees always memorise "
  "their training set, so the perfect training score is not itself the problem. The gap comes from weak features and few independent films.")
fig("ml_importance", "Permutation importance on held-out films.")
P("Downward motion, vertical motion in the second quarter and actor speed in the last quarter matter for all three models. "
  "The direction, place and timing of motion are more useful than its amount.")
H2("12.2 Optimizer and learning rate")
fig("dl_optimizer_grid", "Frozen CNN + LSTM: macro F1 for three optimizers and three learning rates, film-grouped 5-fold cross-validation.", 9)
fig("dl_convergence", "Adam: average loss over five folds for three learning rates. Curves end when the first fold stops.", 14.5)
P("Eight of nine combinations lie between 0.54 and 0.60, within the noise between folds. SGD with 1e-4 fails (0.30) because it has not converged "
  "after 60 epochs. With Adam, 1e-2 and 1e-3 reach the lowest validation loss after 3–5 epochs and then overfit; 1e-4 reaches the same loss after "
  "about 40 epochs. For this head, the learning rate decides how fast the model learns, not how good it becomes.")
s = pd.read_csv(RES / "dl_head_study.csv").set_index("name")
names = {"adam_lr0.001": "Reference (Adam, 1e-3, batch 16, dropout 0.5)", "batch8": "Batch size 8", "batch32": "Batch size 32",
         "no_dropout": "No dropout", "no_augmentation": "No augmentation", "hidden64": "64 LSTM units", "hidden256": "256 LSTM units",
         "frames8": "8 frames", "frames32": "32 frames", "mobilenet_lstm": "MobileNetV2 instead of ResNet18"}
tab("One change at a time, frozen CNN + LSTM", ["Setting", "CV macro F1", "SD over folds"],
    [[v, f"{s.cv_macro_f1[k]:.3f}", f"{s.cv_macro_f1_std[k]:.3f}"] for k, v in names.items()], [8.5, 3, 3])
P("No change moves the score by more than 0.025, less than half of the variation between folds.")
H2("12.3 Fine-tuning")
tab("End-to-end networks on the validation fold, seed 42", *results["networks_table"])
for x in results["networks_text"]:
    P(x)
fig("dl_learning_curves", "Learning curves of the selected networks.")
H1("13. Evaluation metrics")
P("With five balanced classes, **accuracy** is the share of correct clips, and chance is 0.20. **Precision** is the share of correct predictions of a "
  "class, and **recall** the share of its clips that are found. **Macro F1** averages the F1 scores of the classes with equal weight and is our main "
  "metric. **Weighted F1** weights them by class size; the test classes are equal in size, so it equals macro F1 here. **Fall recall** is the share of falls that "
  "are detected.")
P("The test set has 150 clips. We give 95% bootstrap intervals that resample whole films, because clips of one film are not independent. "
  "Two models are compared with the exact McNemar test [13], which looks at the clips that only one of them classifies correctly. "
  "This test treats clips as independent, so its p-values are somewhat optimistic.")
H1("14. Experimental results")
for kind, *args in results["results"]:
    {"p": P, "fig": fig, "tab": tab, "h2": H2, "b": B}[kind](*args)
H1("15. Model comparison")
for kind, *args in results["comparison"]:
    {"p": P, "fig": fig, "tab": tab, "h2": H2, "b": B}[kind](*args)
H1("16. Discussion")
for kind, *args in results["discussion"]:
    {"p": P, "fig": fig, "tab": tab, "h2": H2, "b": B}[kind](*args)
H1("17. Limitations")
B(results["limitations"])
H1("18. Conclusion")
for x in results["conclusion"]:
    P(x)
H1("19. References")
for i, r in enumerate([
    "Kuehne, H., Jhuang, H., Garrote, E., Poggio, T., Serre, T. (2011). HMDB: A large video database for human motion recognition. ICCV, 2556–2563. https://doi.org/10.1109/ICCV.2011.6126543",
    "Farnebäck, G. (2003). Two-frame motion estimation based on polynomial expansion. SCIA, LNCS, 363–370. https://doi.org/10.1007/3-540-45103-X_50",
    "Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324",
    "Cortes, C., Vapnik, V. (1995). Support-vector networks. Machine Learning, 20, 273–297. https://doi.org/10.1007/BF00994018",
    "Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. https://arxiv.org/abs/1603.02754",
    "Donahue, J., et al. (2015). Long-term recurrent convolutional networks for visual recognition and description. https://arxiv.org/abs/1411.4389",
    "Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9, 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735",
    "He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep residual learning for image recognition. https://arxiv.org/abs/1512.03385",
    "Sandler, M., et al. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. https://arxiv.org/abs/1801.04381",
    "Tran, D., et al. (2015). Learning spatiotemporal features with 3D convolutional networks. https://arxiv.org/abs/1412.0767",
    "Tran, D., et al. (2018). A closer look at spatiotemporal convolutions for action recognition. https://arxiv.org/abs/1711.11248",
    "Kay, W., et al. (2017). The Kinetics human action video dataset. https://arxiv.org/abs/1705.06950",
    "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12, 153–157. https://doi.org/10.1007/BF02295996"], 1):
    p = para(doc, f"[{i}] {r}")
    p.paragraph_format.space_after = 0
doc.save(ROOT / "reports" / "final_report.docx")
print("reports/final_report.docx")
