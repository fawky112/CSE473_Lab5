"""Generate labeled moon data, train two classifiers, and save the comparison."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


CLASS_NAMES = ("Red", "Blue")
CLASS_COLORS = ("#be2538", "#2457bc")
CLASSES = np.arange(len(CLASS_NAMES))
LAYOUT = ((0.0, 0.0, 1), (10.0, 3.0, -1))
RADIUS = 10.0
SPLITS = ("Train", "Validation", "Test")
SPLIT_COLORS = ("#1765a1", "#c54932")


def moon_points(rng, count, center_x, center_y, orientation):
    """Sample a thick half-ring with uniform density per unit area."""
    theta = rng.uniform(0, np.pi, count)
    radius = np.sqrt(rng.uniform((0.8 * RADIUS) ** 2, (1.2 * RADIUS) ** 2, count))
    x = center_x + radius * np.cos(theta)
    y = center_y + orientation * radius * np.sin(theta)
    return np.column_stack((x, y))


def make_dataset(counts, seed):
    rng = np.random.default_rng(seed)
    points = np.vstack([
        moon_points(rng, count, *geometry) for count, geometry in zip(counts, LAYOUT)
    ])
    labels = np.repeat(CLASSES, counts)
    split_labels = np.empty(labels.size, dtype="<U10")
    # Split each class separately so small and imbalanced classes reach every split.
    for label in CLASSES:
        indices = rng.permutation(np.flatnonzero(labels == label))
        holdout = max(1, round(len(indices) * 0.20))
        split_labels[indices[:holdout]] = "Test"
        split_labels[indices[holdout:2 * holdout]] = "Validation"
        split_labels[indices[2 * holdout:]] = "Train"
    return points, labels, split_labels


def save_dataset(points, labels, split_labels, path):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("point_id", "x1", "x2", "label", "class_name", "split"))
        for number, ((x, y), label, split) in enumerate(zip(points, labels, split_labels)):
            writer.writerow((number, x, y, label, CLASS_NAMES[label], split))


def make_mlnn(seed, training_size):
    # A tanh network learns curved boundaries between the moon bands.
    return MLPClassifier(
        hidden_layer_sizes=(24, 16),
        activation="tanh",
        solver="adam",
        batch_size=min(64, training_size),
        learning_rate_init=0.01,
        random_state=np.random.RandomState(seed),
    )


def new_history():
    return {split: {"loss": [], "error": []} for split in ("Train", "Validation")}


def is_best_epoch(history):
    losses = history["Validation"]["loss"]
    return len(losses) == 1 or losses[-1] < min(losses[:-1])


def train_probabilistic(model, features, labels, epochs):
    history = new_history()
    best = None
    for _ in range(epochs):
        model.partial_fit(features["Train"], labels["Train"], classes=CLASSES)
        for split in history:
            probabilities = model.predict_proba(features[split])
            history[split]["loss"].append(float(log_loss(labels[split], probabilities, labels=CLASSES)))
            predicted = model.predict(features[split])
            history[split]["error"].append(float((predicted != labels[split]).mean()))
        if is_best_epoch(history):
            best = deepcopy(model)
    return best, history


def linear_and_mlnn(features, labels, epochs, seed):
    # Logistic regression on the original two standardized coordinates is linear.
    linear = SGDClassifier(
        loss="log_loss", alpha=1e-4, learning_rate="constant", eta0=0.01,
        random_state=np.random.RandomState(seed),
    )
    nonlinear = make_mlnn(seed, len(labels["Train"]))
    models = []
    for name, model in (("Linear logistic", linear), ("MLNN", nonlinear)):
        best, history = train_probabilistic(model, features, labels, epochs)
        models.append((name, "Cross-entropy", best, history))
    return models


def plot_limits(points):
    left, bottom = points.min(axis=0)
    right, top = points.max(axis=0)
    return (left - 1.5, right + 1.5), (bottom - 1.5, top + 1.5)


def scatter_classes(ax, points, labels, size, outlined=False):
    for label, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        selected = points[labels == label]
        ax.scatter(
            selected[:, 0], selected[:, 1], s=size, c=color, label=name,
            alpha=0.85, linewidths=0.45 if outlined else 0,
            edgecolors="white" if outlined else "none", zorder=3,
        )


def setup_space_axis(ax, limits, title):
    ax.set(xlim=limits[0], ylim=limits[1], xlabel="$x_1$", ylabel="$x_2$", title=title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.16)


def save_figure(fig, path, legend_columns):
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=legend_columns, frameon=False)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(path, dpi=230, facecolor="white")
    plt.close(fig)


def plot_dataset(points, labels, split_labels, output):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    limits = plot_limits(points)
    for ax, split in zip(axes, SPLITS):
        take = split_labels == split
        scatter_classes(ax, points[take], labels[take], size=6)
        setup_space_axis(ax, limits, f"{split} · {take.sum():,} points")
    save_figure(fig, output / "dataset.png", len(CLASSES))


def plot_curves(models, output):
    fig, axes = plt.subplots(len(models), 2, figsize=(9.2, 5.4), squeeze=False)
    for row, (name, loss_name, _, history) in enumerate(models):
        best_epoch = int(np.argmin(history["Validation"]["loss"])) + 1
        for col, (key, description) in enumerate((("loss", loss_name), ("error", "Error rate (%)"))):
            ax = axes[row, col]
            for split, color, line in zip(history, SPLIT_COLORS, ("-", "--")):
                values = np.asarray(history[split][key])
                if key == "error":
                    values = 100 * values
                ax.plot(np.arange(1, len(values) + 1), values, color=color, ls=line, lw=1.55, label=split)
            ax.axvline(best_epoch, ls=":", color="0.35", lw=1.15, label="Selected epoch")
            ax.set(xlabel="Epoch", ylabel=description, title=f"{name} · {description}")
            ax.grid(alpha=0.22)
    save_figure(fig, output / "learning_curves.png", 3)


def plot_boundaries(models, points, labels, split_labels, scaler, output):
    fig, axes = plt.subplots(1, len(models), figsize=(9.4, 3.8), squeeze=False)
    limits = plot_limits(points)
    xx, yy = np.meshgrid(np.linspace(*limits[0], 290), np.linspace(*limits[1], 220))
    grid = scaler.transform(np.column_stack((xx.ravel(), yy.ravel())))
    test = split_labels == "Test"
    levels = np.arange(len(CLASSES) + 1) - 0.5
    cmap = ListedColormap(CLASS_COLORS)
    for ax, (name, _, model, _) in zip(axes[0], models):
        regions = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, regions, levels=levels, cmap=cmap, alpha=0.18)
        if np.unique(regions).size > 1:
            ax.contour(xx, yy, regions, levels=levels[1:-1], colors="#303030", linewidths=0.85)
        scatter_classes(ax, points[test], labels[test], size=17, outlined=True)
        setup_space_axis(ax, limits, name)
    save_figure(fig, output / "decision_boundaries.png", len(CLASSES))


def write_summary(models, features, labels, args, counts):
    summary = {
        "seed": args.seed,
        "epochs": args.epochs,
        "class_counts": dict(zip(CLASS_NAMES, counts)),
        "split_counts": {
            split: {name: int(np.count_nonzero(labels[split] == label))
                    for label, name in enumerate(CLASS_NAMES)}
            for split in SPLITS
        },
        "models": {},
    }
    for name, loss_name, model, history in models:
        best = int(np.argmin(history["Validation"]["loss"]))
        accuracy = {split: float((model.predict(features[split]) == labels[split]).mean()) for split in SPLITS}
        predictions = model.predict(features["Test"])
        summary["models"][name] = {
            "loss": loss_name,
            "selected_epoch": best + 1,
            "validation_loss": history["Validation"]["loss"][best],
            "accuracy": accuracy,
            "test_confusion_matrix": confusion_matrix(labels["Test"], predictions, labels=CLASSES).tolist(),
        }
        print(f"{name}: selected epoch {best + 1}, test accuracy {accuracy['Test']:.2%}")
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


def point_count(value):
    count = int(value)
    if count < 5:
        raise argparse.ArgumentTypeError("each class needs at least 5 points")
    return count


def positive_epoch_count(value):
    epochs = int(value)
    if epochs < 1:
        raise argparse.ArgumentTypeError("epochs must be positive")
    return epochs


def random_seed(value):
    seed = int(value)
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError("seed must be an integer from 0 to 4294967295")
    return seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n1", type=point_count, default=600, help="red points (default: 600)")
    parser.add_argument("--n2", type=point_count, default=600, help="blue points (default: 600)")
    parser.add_argument("--epochs", type=positive_epoch_count, default=100)
    parser.add_argument("--seed", type=random_seed, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    counts = (args.n1, args.n2)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    points, classes, splits = make_dataset(counts, args.seed)
    save_dataset(points, classes, splits, args.output_dir / "dataset.csv")
    plot_dataset(points, classes, splits, args.output_dir)

    raw = {split: points[splits == split] for split in SPLITS}
    labels = {split: classes[splits == split] for split in SPLITS}
    # Compute normalization parameters on training points only.
    scaler = StandardScaler().fit(raw["Train"])
    features = {split: scaler.transform(raw[split]) for split in SPLITS}
    with threadpool_limits(limits=1, user_api="blas"):
        models = linear_and_mlnn(features, labels, args.epochs, args.seed)
        plot_boundaries(models, points, classes, splits, scaler, args.output_dir)
        write_summary(models, features, labels, args, counts)
    plot_curves(models, args.output_dir)
    print(f"Saved results in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
