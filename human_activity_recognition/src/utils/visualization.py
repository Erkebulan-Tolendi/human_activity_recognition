"""Every figure of the project. Each function saves a PNG to experiments/figures and returns the figure."""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from src.data.preprocessing import read_all_frames
from src.features.optical_flow import compensate_camera, farneback, flow_to_rgb
from src.utils.config import ROOT

CLASS_COLORS = {"walk": "#257de0", "run": "#f47230", "sit": "#00b894", "jump": "#f2a600", "fall_floor": "#ee7fac"}
FAMILY_COLORS = {"Traditional ML": "#257de0", "CNN + LSTM": "#f47230", "3D CNN": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#257de0", "#0c3566"])
DIV = LinearSegmentedColormap.from_list("div", ["#257de0", "#f0f0f0", "#ec4647"])

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10.5,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": MUTED,
    "axes.edgecolor": "#bbbbbb", "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "lines.linewidth": 2})


def save(fig, cfg, name):
    fig.savefig(cfg["paths"]["figures"] / f"{name}.png", facecolor="white")
    return fig


def _heatmap(data, ax, **kw):
    sns.heatmap(data, ax=ax, linewidths=1.5, linecolor="white", **kw)
    ax.tick_params(length=0)
    ax.grid(False)


def _label_bars(ax, bars, values, fmt="{:.2f}", pad=0.01):
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + pad, fmt.format(v), ha="center", va="bottom", fontsize=9)


# --------------------------------------------------------------------------------------------- EDA
def class_and_quality(cfg, df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    counts = df.groupby(["label", "split"]).size().unstack().loc[cfg["classes"]]
    x = np.arange(len(counts))
    for k, (s, c) in enumerate((("train", "#257de0"), ("test", "#f47230"))):
        b = axes[0].bar(x + (k - .5) * .38, counts[s], .36, color=c, label=s)
        _label_bars(axes[0], b, counts[s], "{:.0f}", 1)
    axes[0].set(title="Clips per class and split", xlabel="Activity", ylabel="Number of clips")
    axes[0].set_xticks(x, counts.index)
    axes[0].legend(ncols=2, loc="upper right", bbox_to_anchor=(1, 1.15))
    q = pd.crosstab(df["label"], df["quality"], normalize="index").loc[cfg["classes"], ["bad", "medium", "good"]] * 100
    left = np.zeros(len(q))
    for col, c in zip(q, ("#0c3566", "#257de0", "#a9cbf3")):
        axes[1].barh(q.index, q[col], left=left, color=c, label=col, edgecolor="white", linewidth=2, height=.65)
        for i, v in enumerate(q[col]):
            if v > 8:
                axes[1].text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                             color=INK if col == "good" else "white")
        left += q[col].values
    axes[1].invert_yaxis()
    axes[1].grid(False)
    axes[1].set(title="Video quality tag by class", xlabel="Share of clips (%)", ylabel="")
    axes[1].legend(title="", ncols=3, loc="upper center", bbox_to_anchor=(.5, -.18))
    fig.tight_layout()
    return save(fig, cfg, "eda_class_quality")


def _box(ax, data, col, order, points=True):
    sns.boxplot(data=data, x="label", y=col, order=order, hue="label", palette=CLASS_COLORS, legend=False,
                ax=ax, width=.55, fliersize=0, linewidth=1.2)
    if points:
        sns.stripplot(data=data, x="label", y=col, order=order, color=INK, alpha=.25, size=2.5, ax=ax)


def stream_properties(cfg, df):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    _box(axes[0], df, "duration", cfg["classes"])
    axes[0].set(title="Clip duration", xlabel="Activity", ylabel="Seconds")
    axes[1].hist(df["frames"], bins=np.arange(20, 350, 10), color="#257de0", edgecolor="white")
    axes[1].axvline(df["frames"].median(), color=INK, lw=1.2, ls="--")
    axes[1].text(df["frames"].median() + 5, axes[1].get_ylim()[1] * .93, f"median {df['frames'].median():.0f}", fontsize=9)
    axes[1].set(title="Frames per clip", xlabel="Number of frames", ylabel="Number of clips")
    w = df["width"].astype(int).value_counts().sort_index()
    b = axes[2].bar(w.index.astype(str), w.values, color="#257de0", width=.7)
    _label_bars(axes[2], b, w.values, "{:.0f}", 1)
    axes[2].set(title="Frame width (height is always 240 px)", xlabel="Width (px)", ylabel="Number of clips")
    axes[2].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return save(fig, cfg, "eda_stream_properties")


def sample_frames(cfg, df, seed=3):
    fig, axes = plt.subplots(len(cfg["classes"]), 5, figsize=(12, 9.2))
    train = df[df["split"] == "train"]
    for i, c in enumerate(cfg["classes"]):
        frames = read_all_frames(ROOT / train[train["label"] == c].sample(1, random_state=seed)["path"].iloc[0])
        for j, frac in enumerate((0, .25, .5, .75, 1)):
            ax = axes[i, j]
            ax.imshow(cv2.cvtColor(cv2.resize(frames[int(frac * (len(frames) - 1))], (320, 240)), cv2.COLOR_BGR2RGB))
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            sns.despine(ax=ax, left=True, bottom=True)
            if i == 0:
                ax.set_title(f"{frac:.0%} of clip", loc="center", fontsize=10, fontweight="normal")
        axes[i, 0].set_ylabel(c, fontsize=11, color=INK)
    fig.suptitle("Representative training clips, five moments each", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, cfg, "eda_sample_frames")


def flow_examples(cfg, df, seed=3):
    """Frame, raw flow and camera-compensated flow at the moment of strongest actor motion."""
    train = df[(df["split"] == "train") & (df["camera"] == "moving")]
    fig, axes = plt.subplots(3, len(cfg["classes"]), figsize=(13, 6.4))
    for j, c in enumerate(cfg["classes"]):
        frames = read_all_frames(ROOT / train[train["label"] == c].sample(1, random_state=seed)["path"].iloc[0])
        grays = [cv2.cvtColor(cv2.resize(f, (320, 240)), cv2.COLOR_BGR2GRAY) for f in frames]
        flows = {s: farneback(grays[s], grays[s + 1]) for s in np.linspace(0, len(frames) - 2, 8).astype(int)}
        best = max(flows, key=lambda s: np.linalg.norm(compensate_camera(flows[s])[1], axis=2).mean())
        camera, res = compensate_camera(flows[best])
        rgb = cv2.cvtColor(cv2.resize(frames[best], (320, 240)), cv2.COLOR_BGR2RGB)
        for i, img in enumerate((rgb, flow_to_rgb(flows[best]), flow_to_rgb(res))):
            axes[i, j].imshow(img)
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([]), axes[i, j].grid(False)
            sns.despine(ax=axes[i, j], left=True, bottom=True)
        axes[0, j].set_title(c, loc="center")
        axes[2, j].set_xlabel(f"camera speed {np.linalg.norm(camera):.1f} px/frame", fontsize=9)
    for i, t in enumerate(("Frame", "Raw flow", "After subtracting\ncamera motion")):
        axes[i, 0].set_ylabel(t, color=INK)
    fig.suptitle("Optical flow before and after camera compensation (hue = direction, brightness = speed)",
                 x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, cfg, "eda_optical_flow")


FEATURE_LABELS = {
    "camera_speed_mean": ("Camera speed", "px / frame"), "actor_speed_mean": ("Actor speed", "px / frame"),
    "moving_area_mean": ("Moving area", "share of frame"), "direction_down": ("Downward motion", "share of motion"),
    "centroid_y_change": ("Vertical shift of motion centre", "share of height (+ = down)"),
    "motion_height": ("Vertical extent of motion", "share of height"),
    "centroid_x_range": ("Horizontal travel of motion centre", "share of width")}


def feature_distributions(cfg, df, X, names, file, ncols=3, clip=.99):
    m = (df["split"] == "train").values
    data = X[m].assign(label=df.loc[m, "label"].values)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows), squeeze=False)
    for ax, n in zip(axes.ravel(), names):
        title, unit = FEATURE_LABELS.get(n, (n, "value"))
        _box(ax, data, n, cfg["classes"])
        lo, hi = data[n].quantile([1 - clip, clip])
        ax.set_ylim(lo - .05 * (hi - lo), hi + .05 * (hi - lo))     # hides the most extreme 1 % at each end
        ax.set(title=title, xlabel="", ylabel=unit)
    fig.tight_layout()
    return save(fig, cfg, file)


def correlation(cfg, df, X, names):
    corr = X.loc[(df["split"] == "train").values, names].corr("spearman")
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    _heatmap(corr, ax, cmap=DIV, vmin=-1, vmax=1, square=True, annot=corr.round(1) + 0.0, fmt=".1f",
             annot_kws={"size": 7}, cbar_kws={"label": "Spearman correlation", "shrink": .7})
    ax.set_title("Correlation between motion features (training clips)")
    return save(fig, cfg, "eda_correlation")


def class_profiles(cfg, df, X, names):
    m = (df["split"] == "train").values
    z = (X[m] - X[m].mean()) / X[m].std()
    prof = z[names].groupby(df.loc[m, "label"].values).mean().loc[cfg["classes"]].T
    fig, ax = plt.subplots(figsize=(7, .33 * len(names) + 1.3))
    _heatmap(prof, ax, cmap=DIV, center=0, vmin=-1, vmax=1, annot=prof.round(1) + 0.0, fmt=".1f", annot_kws={"size": 9},
             cbar_kws={"label": "Standard deviations from the overall mean"})
    ax.set(title="Average motion profile of each activity", xlabel="Activity", ylabel="")
    return save(fig, cfg, "eda_class_profiles")


# ---------------------------------------------------------------------------------- traditional ML
def overfitting(cfg, depth, size):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    x = depth["max_depth"].fillna("none").astype(str)
    for ax, xs, d, xl, t in ((axes[0], x, depth.rename(columns={"test_macro_f1": "cv_macro_f1"}), "Maximum tree depth",
                              "Tree depth"), (axes[1], size["clips"], size, "Training clips", "Amount of data")):
        ax.plot(xs, d["train_macro_f1"], "o-", color="#257de0", label="training clips")
        ax.plot(xs, d["cv_macro_f1"], "o-", color="#f47230", label="held-out films")
        ax.axhline(.2, color=MUTED, lw=1, ls=":")
        ax.set(title=f"Random Forest: {t.lower()}", xlabel=xl, ylim=(0, 1.05))
    axes[0].text(0, .215, "chance", fontsize=9, color=MUTED)
    axes[0].set_ylabel("Macro F1")
    axes[1].legend(loc="center right")
    fig.tight_layout()
    return save(fig, cfg, "ml_overfitting")


def importance(cfg, imp, top=12):
    models = ["RandomForest", "SVM", "XGBoost"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharex=True)
    for ax, m in zip(axes, models):
        d = imp[imp["model"] == m].nlargest(top, "mean")[::-1]
        ax.barh(d["feature"], d["mean"], color="#257de0", height=.65)
        ax.errorbar(d["mean"], d["feature"], xerr=d["std"], fmt="none", ecolor=MUTED, lw=1)
        ax.set(title=m, xlabel="Drop in macro F1 when shuffled")
        ax.grid(axis="y", visible=False), ax.grid(axis="x", visible=True)
    fig.suptitle("Permutation importance on held-out films (bars: mean, lines: SD over folds)", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, cfg, "ml_importance")


# ----------------------------------------------------------------------------------- deep learning
def optimizer_grid(cfg, study):
    d = study[study["name"].str.contains("_lr")]
    g = d.pivot(index="optimizer", columns="lr", values="cv_macro_f1").loc[["adam", "sgd", "rmsprop"], [1e-4, 1e-3, 1e-2]]
    s = d.pivot(index="optimizer", columns="lr", values="cv_macro_f1_std").loc[g.index, g.columns]
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    text = g.map("{:.3f}".format) + "\n± " + s.map("{:.3f}".format)
    _heatmap(g, ax, cmap=SEQ, annot=text, fmt="", vmin=.2, vmax=.8, cbar_kws={"label": "CV macro F1"})
    ax.set_yticklabels(["Adam", "SGD + momentum", "RMSprop"], rotation=0)
    ax.set_xticklabels(["1e-4", "1e-3", "1e-2"])
    ax.set(title="CNN+LSTM: optimizer and learning rate", xlabel="Learning rate", ylabel="")
    return save(fig, cfg, "dl_optimizer_grid")


def convergence(cfg, runs_by_lr, title="Adam: learning rate and convergence"):
    """runs_by_lr: label -> list of histories. Curves average the folds still training at that epoch
    and stop when fewer than all folds remain, so that no curve mixes different fold subsets."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for (lab, hs), c in zip(runs_by_lr.items(), ("#257de0", "#f47230", "#00b894")):
        n = min(len(h) for h in hs)
        for ax, k in zip(axes, ("train_loss", "val_loss")):
            ax.plot(range(1, n + 1), np.mean([[e[k] for e in h[:n]] for h in hs], 0), color=c, label=lab)
    for ax, t in zip(axes, ("Training loss", "Validation loss")):
        ax.set(title=f"{title}: {t.lower()}" if ax is axes[0] else t, xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].legend(title="Learning rate")
    fig.tight_layout()
    return save(fig, cfg, "dl_convergence")


def ablation(cfg, study):
    order = [("Single middle frame", "single_frame"), ("Mean of 16 frames", "mean_pooling"),
             ("LSTM, shuffled frames", "shuffled_frames"), ("LSTM, correct order", None)]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    y = np.arange(len(order))
    for k, (b, pre, base, c) in enumerate((("ResNet18", "", "adam_lr0.001", "#257de0"),
                                           ("MobileNetV2", "mobilenet_", "mobilenet_lstm", "#f47230"))):
        rows = [study.set_index("name").loc[(pre + n) if n else base] for _, n in order]
        v, s = [r["cv_macro_f1"] for r in rows], [r["cv_macro_f1_std"] for r in rows]
        pos = y + (k - .5) * .38
        ax.barh(pos, v, .35, color=c, label=b)
        ax.errorbar(v, pos, xerr=s, fmt="none", ecolor=MUTED, lw=1)
        for p, val, sd in zip(pos, v, s):
            ax.text(val + sd + .008, p, f"{val:.2f}", va="center", fontsize=9)
    ax.set_yticks(y, [o[0] for o in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False), ax.grid(axis="x", visible=True)
    ax.axvline(.2, color=MUTED, lw=1, ls=":")
    ax.set(title="What does the LSTM add on frozen frame features?", xlabel="Grouped 5-fold CV macro F1 (lines: SD over folds)", xlim=(0, .8))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncols=2)
    return save(fig, cfg, "dl_temporal_ablation")


def learning_curves(cfg, runs):
    fig, axes = plt.subplots(2, len(runs), figsize=(3.4 * len(runs), 6), sharey="row", squeeze=False)
    for j, (name, r) in enumerate(runs.items()):
        h = pd.DataFrame(r["history"])
        for i, m in enumerate(("loss", "accuracy")):
            axes[i, j].plot(h["epoch"], h[f"train_{m}"], color="#257de0", label="training")
            axes[i, j].plot(h["epoch"], h[f"val_{m}"], color="#f47230", label="validation")
            axes[i, j].axvline(r["best_epoch"], color=MUTED, lw=1, ls="--")
        axes[0, j].set_title(name.replace(" (", "\n("), fontsize=11)
        axes[1, j].set_xlabel("Epoch")
        axes[0, j].set_ylim(0, 2.5)
    axes[0, 0].set_ylabel("Cross-entropy loss")
    axes[1, 0].set_ylabel("Accuracy")
    axes[0, 0].legend()
    fig.suptitle("Learning curves, seed 42 (dashed line: restored epoch)", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, cfg, "dl_learning_curves")


# --------------------------------------------------------------------------------------- comparison
def model_comparison(cfg, table):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    y = np.arange(len(table))
    for ax, (k, t) in zip(axes, (("accuracy", "Accuracy"), ("macro_f1", "Macro F1"), ("fall_recall", "Fall recall"))):
        ax.barh(y, table[f"{k}_seed_mean"], color=table["family"].map(FAMILY_COLORS), height=.62)
        ax.errorbar(table[f"{k}_seed_mean"], y, xerr=table[f"{k}_seed_std"], fmt="none", ecolor=INK, lw=1.2, capsize=3)
        for i, (v, s) in enumerate(zip(table[f"{k}_seed_mean"], table[f"{k}_seed_std"])):
            ax.text(v + s + .015, i, f"{v:.2f}", va="center", fontsize=9.5)
        ax.axvline(.2, color=MUTED, lw=1, ls=":")
        ax.set(title=t, xlim=(0, 1.08), xlabel="Test score")
        ax.grid(axis="y", visible=False), ax.grid(axis="x", visible=True)
    axes[0].set_yticks(y, table["model"])
    axes[0].invert_yaxis()
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()], FAMILY_COLORS,
               ncols=3, loc="lower center", bbox_to_anchor=(.5, -.06))
    fig.suptitle("Official test set, mean of three seeds (lines: SD over seeds; dotted: chance)", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, cfg, "final_comparison")


def per_class(cfg, details):
    d = pd.DataFrame({m: v["per_class_f1_seed_mean"] for m, v in details.items()}).T[cfg["classes"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    _heatmap(d, ax, cmap=SEQ, vmin=.2, vmax=1, annot=True, fmt=".2f", cbar_kws={"label": "Test F1 (mean of 3 seeds)"})
    ax.set(title="F1 score per activity", xlabel="Activity", ylabel="")
    return save(fig, cfg, "final_per_class")


def confusion_matrices(cfg, details, names=None, file="final_confusion"):
    names = names or list(details)
    ncols = min(4, len(names))
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.7 * ncols, 3.7 * nrows), squeeze=False)
    short = [c.replace("fall_floor", "fall") for c in cfg["classes"]]
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    for i, (ax, n) in enumerate(zip(axes.ravel(), names)):
        cm = pd.DataFrame(details[n]["confusion_matrix"], short, short)
        _heatmap(cm, ax, cmap=SEQ, vmin=0, vmax=30, annot=True, fmt="d", cbar=False, square=True)
        ax.set_title(n, fontsize=11)
        ax.set(xlabel="Predicted", ylabel="True" if i % ncols == 0 else "")
        ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return save(fig, cfg, file)


def cost(cfg, table):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    y = np.arange(len(table))
    for ax, k, t in ((axes[0], "train_seconds", "Training time, one run (s, log scale)"),
                     (axes[1], "latency_ms", "Video file to prediction (ms per clip)")):
        ax.barh(y, table[k], color=table["family"].map(FAMILY_COLORS), height=.62)
        for i, v in enumerate(table[k]):
            ax.text(v * (1.12 if ax is axes[0] else 1) + (0 if ax is axes[0] else table[k].max() * .015), i,
                    f"{v:.2g}" if v < 10 else f"{v:.0f}", va="center", fontsize=9.5)
        ax.set(xlabel=t)
        ax.grid(axis="y", visible=False), ax.grid(axis="x", visible=True)
    axes[0].set_xscale("log")
    axes[0].set_xlim(right=table["train_seconds"].max() * 4)
    axes[0].set_yticks(y, table["model"])
    axes[0].invert_yaxis()
    axes[0].set_title("Computational cost")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()], FAMILY_COLORS,
               ncols=3, loc="lower center", bbox_to_anchor=(.5, -.07))
    fig.tight_layout()
    return save(fig, cfg, "final_cost")


def error_examples(cfg, errors, model):
    """Middle frames of the most confident mistakes; ``errors`` rows come from test_predictions.csv."""
    n = len(errors)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.1 * ((n + 1) // 2), 5.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), errors.iterrows()):
        frames = read_all_frames(ROOT / r["path"])
        ax.imshow(cv2.cvtColor(cv2.resize(frames[len(frames) // 2], (320, 240)), cv2.COLOR_BGR2RGB))
        ax.set_title(f"true: {r['label']}\npredicted: {r[model]} ({r[f'{model} confidence']:.0%})", fontsize=9.5,
                     fontweight="normal")
    fig.suptitle(f"Most confident test errors of {model}", x=.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return save(fig, cfg, "final_error_examples")
