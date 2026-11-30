"""Hugging Face data loading, stratified splitting, and tokenized dataset."""

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from datasets import Dataset as HFDataset
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.config import settings


@dataclass(frozen=True)
class DatasetSplits:
    """Canonical train, validation, and test records."""

    train: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    test: list[dict[str, Any]]


def _label_to_binary(value: Any) -> int:
    """Normalize common binary dataset label encodings to safe=0/injection=1."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        if value in (0, 1):
            return int(value)
    normalized = str(value).strip().lower()
    if normalized in {"0", "safe", "benign", "normal", "not_injection", "non-injection"}:
        return 0
    if normalized in {"1", "injection", "malicious", "jailbreak", "attack"}:
        return 1
    raise ValueError(f"Unsupported binary label value: {value!r}")


def _to_records(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("The selected dataset split is empty.")
    text_fields = ("text", "prompt", "sentence", "content")
    first = rows[0]
    text_field = next((name for name in text_fields if name in first), None)
    if text_field is None or "label" not in first:
        raise ValueError(
            "Dataset must contain a prompt/text field and a binary 'label' field."
        )

    records: list[dict[str, Any]] = []
    for row in rows:
        text = row.get(text_field)
        if not isinstance(text, str) or not text.strip():
            continue
        records.append({"text": text.strip(), "label": _label_to_binary(row["label"])})
    if len({record["label"] for record in records}) != 2:
        raise ValueError("The dataset must contain examples for both binary classes.")
    return records


def load_dataset_splits(
    dataset_name: str = settings.dataset_name,
    seed: int = settings.seed,
) -> DatasetSplits:
    """Load a compatible HF dataset and stratify it 80/10/10 with scikit-learn."""
    loaded = load_dataset(dataset_name)
    if isinstance(loaded, HFDataset):
        source = loaded
    elif "train" in loaded:
        source = loaded["train"]
    else:
        source = loaded[next(iter(loaded.keys()))]

    records = _to_records(source.to_list())
    indices = list(range(len(records)))
    labels = [record["label"] for record in records]
    train_indices, remainder_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )
    remainder_labels = [labels[index] for index in remainder_indices]
    validation_indices, test_indices = train_test_split(
        remainder_indices,
        test_size=0.5,
        random_state=seed,
        stratify=remainder_labels,
    )
    return DatasetSplits(
        train=[records[index] for index in train_indices],
        validation=[records[index] for index in validation_indices],
        test=[records[index] for index in test_indices],
    )


class PromptInjectionDataset(Dataset[dict[str, torch.Tensor]]):
    """Tokenize prompts into model-ready fixed-length tensors."""

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = settings.max_length,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        encoded = self.tokenizer(
            record["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "labels": torch.tensor(record["label"], dtype=torch.long),
        }
