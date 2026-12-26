"""Stage 2 project proposal: goals, targets and plan only. It must not contain results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.docx_tools import bullets, new_document, para, table  # noqa: E402

doc = new_document(margin_cm=2, body_pt=10.5)
doc.add_paragraph("Human Activity Recognition from Video Using Machine Learning and Deep Learning", style="Title")
para(doc, "Machine Learning 2, final project, Stage 2 (topic definition). Topic №2: Human Activity Recognition from Video\n"
          "Group leader: Maratuly Yersultan. Member: Tolendi Erkebulan")

doc.add_heading("1. Project idea and research problem", 1)
para(doc, "We want to build a system that watches a short video clip and says which of five activities a person is doing: "
          "walking, running, sitting down, jumping or falling. Such a system is useful for fall detection in elderly care, "
          "for security and for sports analysis. The difficulty is that an activity is movement over time: one frame of a "
          "person in the air may be a jump or a fall. Real videos add camera motion, cuts, occlusion and low resolution.")
doc.add_heading("2. Objectives, questions and hypothesis", 1)
bullets(doc, [
    "Build a baseline from handcrafted optical-flow features with Random Forest, SVM and XGBoost.",
    "Build two kinds of deep models: a CNN + LSTM and a 3D CNN.",
    "Compare all models on the same official test set and explain their errors.",
    "Study the effect of optimizer, learning rate, batch size, regularization and transfer learning."])
para(doc, "**Research questions.** Do learned features outperform optical-flow features? Which activities are hardest to "
          "tell apart? Does the order of frames matter to the models? What does each approach cost to train and run?")
para(doc, "**Hypothesis.** Deep models that learn spatial and temporal representations from video recognize activities better "
          "than traditional models based on handcrafted optical-flow features, especially for similar classes such as "
          "walking and running. This is a hypothesis to be tested, not an assumed result.")
doc.add_heading("3. Dataset and target variable", 1)
para(doc, "We use **HMDB51** (Kuehne et al., 2011): 51 action classes, about 6,800 short clips from films and web videos, "
          "CC BY 4.0. We take the classes walk, run, sit, jump and fall_floor and the official split 1, which gives 70 training "
          "and 30 test clips per class (350 / 150). The **target variable** is the activity label with five values. The inputs "
          "are optical-flow features (speed, camera motion, direction, location of motion) for the traditional models and 16 "
          "frames per clip for the deep models. Validation data are taken from the training part only, and clips of one film "
          "stay together, so that no information leaks between the sets.")
para(doc, "**Exploratory analysis:** class balance, duration, frame count, FPS and resolution, sample frames, optical-flow "
          "visualization, motion magnitude by class, feature distributions and correlations.")
doc.add_heading("4. Models and approaches", 1)
table(doc, ["Approach", "Models", "Purpose"], [
    ["Traditional ML", "Optical-flow features + Random Forest, SVM (RBF), XGBoost", "Reference result without deep learning"],
    ["CNN + LSTM", "ImageNet-pretrained ResNet18 or MobileNetV2 per frame, then an LSTM; CNN frozen and fine-tuned",
     "Appearance first, then change over time"],
    ["3D CNN", "R3D-18 pretrained on Kinetics-400, fine-tuned; a small 3D CNN trained from scratch",
     "Motion and appearance learned together; effect of transfer learning"]], [3, 8.2, 5.8])
doc.add_heading("5. Target metric values", 1)
table(doc, ["Metric (official test set)", "Target", "Why"], [
    ["Accuracy", "> 85%", "Overall quality on five balanced classes"],
    ["Macro F1-score", "> 0.80", "Every class counts equally"],
    ["Recall for fall_floor", "> 0.85", "A missed fall is the most harmful error"],
    ["Gain of the best deep model over the best ML model", "≥ 5–10 points", "Practical test of the hypothesis"]], [7, 3, 7])
doc.add_heading("6. Experimental methodology", 1)
bullets(doc, [
    "**Selection on training data only.** Hyperparameters are chosen by cross-validation or a validation fold. The test set is used once, at the end.",
    "**Traditional ML:** imputation, scaling and feature selection inside a pipeline; grid search; feature importance.",
    "**Deep learning:** cross-entropy loss; Adam, SGD and RMSprop; learning rates 1e-2, 1e-3 and 1e-4; dropout, augmentation, early stopping, learning-rate scheduling and checkpoints; fixed seeds.",
    "**Evaluation:** accuracy, precision, recall, macro and weighted F1, per-class F1, fall recall, confusion matrices, training and inference time."])
doc.add_heading("7. Expected outcomes", 1)
para(doc, "We expect the pretrained models to reach the targets and the 3D CNN to benefit most from motion. We expect most "
          "remaining errors between walking and running and between sitting and falling. The main risk is the small training "
          "set (350 clips), which we address with transfer learning and regularization. The result will be a reproducible code "
          "base, a comparison table, an error analysis and a final report.")
doc.add_heading("8. Work plan and responsibilities", 1)
table(doc, ["Step", "Work", "Responsible"], [
    ["1", "Data collection, checks and preprocessing; exploratory analysis; optical flow", "Maratuly Yersultan"],
    ["2", "Handcrafted features; Random Forest, SVM, XGBoost; comparison of ML and DL", "Maratuly Yersultan"],
    ["3", "CNN + LSTM and 3D CNN models", "Tolendi Erkebulan"],
    ["4", "Optimizer and learning-rate experiments; error analysis", "Tolendi Erkebulan"],
    ["5", "Final comparison, conclusions, report and presentation", "Both"]], [1.5, 11, 4.5])
out = Path(__file__).resolve().parents[1] / "reports" / "project_proposal.docx"
doc.save(out)
print(out)
