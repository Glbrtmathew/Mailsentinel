"""BERT / DistilBERT contextual phishing text classifier using PyTorch & Transformers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.classification.evaluator import (
    bootstrap_f1_ci,
    compute_metrics,
    measure_inference_latency,
    save_model_metadata,
)
from src.config import BERT_MODEL_NAME, MODELS_DIR, RANDOM_SEED


class _EmailTextDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int] | None,
        tokenizer: Any,
        max_length: int = 128,
    ) -> None:
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
        return item


class BertPhishingModel:
    """Fine-tuned Transformer classifier for contextual phishing and BEC detection."""

    model_name = "bert"
    model_version = "1.0.0"

    def __init__(
        self,
        pretrained_name: str = BERT_MODEL_NAME,
        max_length: int = 128,
        device: str | None = None,
    ) -> None:
        self.pretrained_name = pretrained_name
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(pretrained_name, num_labels=2)
        self.model.to(self.device)

    def _collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc

    def fit(
        self,
        train_texts: list[str],
        train_labels: np.ndarray | list[int],
        epochs: int = 2,
        batch_size: int = 16,
        learning_rate: float = 3e-5,
        val_texts: list[str] | None = None,
        val_labels: np.ndarray | list[int] | None = None,
    ) -> list[dict[str, float]]:
        """Fine-tune the transformer classifier and return per-epoch training history."""
        torch.manual_seed(RANDOM_SEED)
        ds = _EmailTextDataset(list(train_texts), list(map(int, train_labels)), self.tokenizer, self.max_length)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=self._collate_fn)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        total_steps = max(1, len(loader) * epochs)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps,
        )

        history: list[dict[str, float]] = []
        for epoch in range(1, epochs + 1):
            self.model.train()
            running_loss = 0.0
            for batch in loader:
                optimizer.zero_grad()
                inputs = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**inputs)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.item())

            epoch_stat: dict[str, float] = {
                "epoch": float(epoch),
                "train_loss": running_loss / max(1, len(loader)),
            }
            if val_texts is not None and val_labels is not None:
                val_probs = self.predict_proba(val_texts, batch_size=batch_size * 2)
                val_preds = (val_probs >= 0.5).astype(int)
                val_metrics = compute_metrics(np.asarray(val_labels), val_preds, val_probs)
                epoch_stat["val_f1"] = val_metrics["f1"]
                epoch_stat["val_roc_auc"] = val_metrics["roc_auc"]
            history.append(epoch_stat)
        return history

    def predict_proba(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Predict phishing probability for each email text."""
        if not texts:
            return np.array([], dtype=np.float32)
        self.model.eval()
        ds = _EmailTextDataset(list(texts), None, self.tokenizer, self.max_length)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=self._collate_fn)
        probs: list[np.ndarray] = []
        with torch.inference_mode():
            for batch in loader:
                inputs = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
                logits = self.model(**inputs).logits
                batch_probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                probs.append(batch_probs)
        return np.concatenate(probs, axis=0)

    def predict(self, texts: list[str], threshold: float = 0.5, batch_size: int = 32) -> np.ndarray:
        return (self.predict_proba(texts, batch_size=batch_size) >= threshold).astype(int)

    def evaluate(
        self,
        test_texts: list[str],
        y_test: np.ndarray,
        threshold: float = 0.5,
        save_metadata: bool = True,
    ) -> dict[str, Any]:
        probs = self.predict_proba(test_texts)
        preds = (probs >= threshold).astype(int)
        n_bench = min(32, len(test_texts))
        latency = measure_inference_latency(
            lambda x: self.predict_proba(x, batch_size=16),
            test_texts[:n_bench],
            n_bench,
        )
        metrics = compute_metrics(y_test, preds, probs, latency_ms_per_email=latency)
        ci_low, ci_high = bootstrap_f1_ci(np.asarray(y_test), preds, n_bootstrap=100)
        metrics["f1_ci_95"] = [round(ci_low, 4), round(ci_high, 4)]

        if save_metadata:
            save_model_metadata(
                model_name=self.model_name,
                model_version=self.model_version,
                params={
                    "pretrained_name": self.pretrained_name,
                    "max_length": self.max_length,
                    "device": self.device,
                },
                metrics=metrics,
            )
        return {"model_name": self.model_name, "model_version": self.model_version, "metrics": metrics}

    def save(self, directory: str | Path | None = None) -> Path:
        target = Path(directory) if directory else MODELS_DIR / "bert_phishing"
        target.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(target)
        self.tokenizer.save_pretrained(target)
        return target

    @classmethod
    def load(
        cls,
        directory: str | Path | None = None,
        max_length: int = 128,
        device: str | None = None,
    ) -> "BertPhishingModel":
        target = Path(directory) if directory else MODELS_DIR / "bert_phishing"
        instance = cls.__new__(cls)
        instance.pretrained_name = str(target)
        instance.max_length = max_length
        instance.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        instance.tokenizer = AutoTokenizer.from_pretrained(target)
        instance.model = AutoModelForSequenceClassification.from_pretrained(target)
        instance.model.to(instance.device)
        return instance
