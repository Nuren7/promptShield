"""Explicit PyTorch training loop for PromptShield."""

import logging
import random
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup

from src.config import settings
from src.dataset import PromptInjectionDataset, load_dataset_splits


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def select_device() -> torch.device:
    """Choose the best supported local training device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    predictions: list[int] = []
    labels_all: list[int] = []
    context = torch.enable_grad() if training else torch.inference_mode()

    with context:
        for batch in loader:
            labels = batch["labels"].to(device)
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += float(loss.item()) * labels.size(0)
            predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())
            labels_all.extend(labels.detach().cpu().tolist())

    if not labels_all:
        raise ValueError("Cannot run an epoch with an empty data loader.")
    return total_loss / len(labels_all), float(accuracy_score(labels_all, predictions))


def train() -> None:
    """Train and save the checkpoint with the lowest validation loss."""
    random.seed(settings.seed)
    np.random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.seed)

    device = select_device()
    logger.info("Training on %s", device)
    splits = load_dataset_splits()
    tokenizer = AutoTokenizer.from_pretrained(settings.model_name)
    train_data = PromptInjectionDataset(splits.train, tokenizer)
    validation_data = PromptInjectionDataset(splits.validation, tokenizer)
    train_loader = DataLoader(
        train_data,
        batch_size=settings.batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        settings.model_name,
        num_labels=2,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    total_steps = len(train_loader) * settings.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(0, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )
    criterion = torch.nn.CrossEntropyLoss()
    best_validation_loss = float("inf")

    for epoch in range(1, settings.epochs + 1):
        train_loss, train_accuracy = _run_epoch(
            model, train_loader, device, criterion, optimizer, scheduler
        )
        validation_loss, validation_accuracy = _run_epoch(
            model, validation_loader, device, criterion
        )
        logger.info(
            "Epoch %d/%d - train loss %.4f, accuracy %.4f - "
            "validation loss %.4f, accuracy %.4f",
            epoch,
            settings.epochs,
            train_loss,
            train_accuracy,
            validation_loss,
            validation_accuracy,
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            settings.model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(settings.model_dir)
            tokenizer.save_pretrained(settings.model_dir)
            logger.info("Saved best checkpoint to %s", settings.model_dir)


if __name__ == "__main__":
    train()
