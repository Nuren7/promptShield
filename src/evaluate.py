"""Held-out test evaluation and threshold trade-off plots."""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import settings
from src.dataset import PromptInjectionDataset, load_dataset_splits
from src.train import select_device


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate() -> dict[str, float]:
    """Evaluate the saved checkpoint and generate the requested plots."""
    if not settings.model_dir.is_dir():
        raise FileNotFoundError(
            f"Trained model not found at {settings.model_dir}. Run `python -m src.train` first."
        )
    splits = load_dataset_splits()
    tokenizer = AutoTokenizer.from_pretrained(settings.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        settings.model_dir,
        local_files_only=True,
    )
    device = select_device()
    model.to(device).eval()
    loader = DataLoader(
        PromptInjectionDataset(splits.test, tokenizer),
        batch_size=settings.batch_size,
        shuffle=False,
    )
    labels: list[int] = []
    probabilities: list[float] = []
    with torch.inference_mode():
        for batch in loader:
            batch_labels = batch["labels"]
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }
            logits = model(**inputs).logits
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            labels.extend(batch_labels.tolist())

    y_true = np.asarray(labels, dtype=np.int64)
    y_probability = np.asarray(probabilities, dtype=np.float64)
    y_predicted = (y_probability >= 0.5).astype(np.int64)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "precision": float(precision_score(y_true, y_predicted, zero_division=0)),
        "recall": float(recall_score(y_true, y_predicted, zero_division=0)),
        "f1": float(f1_score(y_true, y_predicted, zero_division=0)),
    }
    logger.info(
        "Test metrics (probability threshold=0.50): accuracy=%.4f precision=%.4f "
        "recall=%.4f f1=%.4f",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
    )

    settings.asset_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(y_true, y_predicted, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Safe", "Injection"],
        yticklabels=["Safe", "Injection"],
        xlabel="Predicted label",
        ylabel="True label",
        title="PromptShield test confusion matrix",
    )
    midpoint = matrix.max() / 2.0 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > midpoint else "black",
            )
    figure.tight_layout()
    figure.savefig(settings.asset_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    thresholds = np.linspace(0.1, 0.95, 18)
    precision_values: list[float] = []
    recall_values: list[float] = []
    false_positive_rates: list[float] = []
    for threshold in thresholds:
        predicted = (y_probability >= threshold).astype(np.int64)
        tn, fp, _, _ = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
        precision_values.append(
            float(precision_score(y_true, predicted, zero_division=0))
        )
        recall_values.append(float(recall_score(y_true, predicted, zero_division=0)))
        false_positive_rates.append(float(fp / (fp + tn)) if fp + tn else 0.0)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(thresholds, precision_values, marker="o", label="Precision")
    axis.plot(thresholds, recall_values, marker="o", label="Recall")
    axis.plot(thresholds, false_positive_rates, marker="o", label="False positive rate")
    axis.axvline(0.85, color="black", linestyle="--", label="Example threshold = 0.85")
    axis.set(
        xlabel="Injection probability threshold",
        ylabel="Metric",
        title="Threshold trade-offs on held-out test set",
        xlim=(0.1, 0.95),
        ylim=(0.0, 1.0),
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(settings.asset_dir / "threshold_tuning.png", dpi=160)
    plt.close(figure)
    logger.info("Saved evaluation plots under %s", settings.asset_dir)
    return metrics


if __name__ == "__main__":
    evaluate()
