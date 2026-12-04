"""Training loop for the polyphonic LSTM."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from src.training.polyphonic_metrics import (
    PolyphonicLoss,
    polyphonic_metrics,
)


class PolyphonicTrainer:
    def __init__(
        self,
        model,
        train_loader,
        validation_loader,
        normalizer,
        checkpoint_dir="checkpoints_polyphonic_exp03",
        learning_rate=1e-3,
        patience=5,
        min_delta=1e-4,
        device=None,
    ):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.normalizer = normalizer

        self.criterion = PolyphonicLoss(
            positive_weight=8.0,
            count_weight=1.0,
            max_notes=7,
        ).to(self.device)

        self.optimizer = Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        )

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.patience = patience
        self.min_delta = min_delta
        self.best_validation_loss = float("inf")
        self.epochs_without_improvement = 0
        self.history = []

        self.history_path = self.checkpoint_dir / "training_history.csv"
        self.best_path = self.checkpoint_dir / "best_model.pth"
        self.last_path = self.checkpoint_dir / "last_checkpoint.pth"

        self.deadline = None
        self.time_limit_reached = False

    def _time_expired(self):
        if self.deadline is None:
            return False

        if time.monotonic() >= self.deadline:
            self.time_limit_reached = True
            return True

        return False

    def _move_batch(self, batch):
        x, y = batch

        x = {
            key: value.to(self.device)
            for key, value in x.items()
        }

        y = {
            key: value.to(self.device)
            for key, value in y.items()
        }

        return x, y

    def _run_epoch(self, loader, training):
        self.model.train(training)

        totals = {
            "total": 0.0,
            "pitch": 0.0,
            "count": 0.0,
            "duration": 0.0,
            "velocity": 0.0,
            "step": 0.0,
        }

        metric_totals = {
            "pitch_precision": 0.0,
            "pitch_recall": 0.0,
            "pitch_f1": 0.0,
            "pitch_exact_match": 0.0,
            "note_count_accuracy": 0.0,
            "note_count_mae": 0.0,
        }

        sample_count = 0
        context = torch.enable_grad() if training else torch.no_grad()

        with context:
            progress = tqdm(loader, leave=False)

            for batch in progress:
                if self._time_expired():
                    break

                x, y = self._move_batch(batch)
                batch_size = y["pitches"].size(0)

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                predictions = self.model(x)
                losses = self.criterion(predictions, y)

                if training:
                    losses["total"].backward()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=1.0,
                    )

                    self.optimizer.step()

                metrics = polyphonic_metrics(predictions, y)

                for key in totals:
                    totals[key] += losses[key].item() * batch_size

                for key in metric_totals:
                    metric_totals[key] += metrics[key] * batch_size

                sample_count += batch_size

                progress.set_postfix(
                    loss=f"{losses['total'].item():.3f}"
                )

                if self._time_expired():
                    break

        if self.time_limit_reached:
            return None

        if sample_count == 0:
            raise ValueError("DataLoader is empty.")

        results = {
            key: value / sample_count
            for key, value in totals.items()
        }

        results.update({
            key: value / sample_count
            for key, value in metric_totals.items()
        })

        return results

    def _save_checkpoint(self, path, epoch):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_validation_loss": self.best_validation_loss,
                "epochs_without_improvement": self.epochs_without_improvement,
                "history": self.history,
                "normalizer": {
                    "step_mean": self.normalizer.step_mean,
                    "step_std": self.normalizer.step_std,
                    "duration_mean": self.normalizer.duration_mean,
                    "duration_std": self.normalizer.duration_std,
                },
            },
            path,
        )

    def load_checkpoint(self, path=None):
        path = Path(path) if path else self.last_path

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        self.best_validation_loss = checkpoint["best_validation_loss"]

        self.epochs_without_improvement = checkpoint[
            "epochs_without_improvement"
        ]

        self.history = checkpoint["history"]

        saved_normalizer = checkpoint["normalizer"]

        for key, value in saved_normalizer.items():
            setattr(self.normalizer, key, value)

        self.normalizer.fitted = True

        return checkpoint["epoch"]

    def _save_history(self):
        if not self.history:
            return

        fieldnames = list(self.history[0].keys())

        with self.history_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

    def fit(self, epochs=30, resume=False, time_limit_seconds=None):
        start_epoch = 1
        start_time = time.monotonic()

        if time_limit_seconds is not None:
            self.deadline = start_time + time_limit_seconds

        self.time_limit_reached = False

        if resume:
            start_epoch = self.load_checkpoint() + 1

        for epoch in range(start_epoch, epochs + 1):
            if self._time_expired():
                break

            print(f"\nEpoch {epoch}/{epochs}")

            train_results = self._run_epoch(
                self.train_loader,
                training=True,
            )

            if train_results is None or self._time_expired():
                self._save_checkpoint(self.last_path, epoch - 1)
                print("Time limit reached. Latest checkpoint saved.")
                break

            validation_results = self._run_epoch(
                self.validation_loader,
                training=False,
            )

            if validation_results is None or self._time_expired():
                self._save_checkpoint(self.last_path, epoch - 1)
                print("Time limit reached. Latest checkpoint saved.")
                break

            self.scheduler.step(validation_results["total"])

            row = {"epoch": epoch}

            row.update({
                f"train_{key}": value
                for key, value in train_results.items()
            })

            row.update({
                f"validation_{key}": value
                for key, value in validation_results.items()
            })

            row["learning_rate"] = self.optimizer.param_groups[0]["lr"]

            self.history.append(row)
            self._save_history()

            print(
                f"Train Loss: {train_results['total']:.4f} | "
                f"Validation Loss: {validation_results['total']:.4f}"
            )

            print(
                f"Pitch F1: {validation_results['pitch_f1']:.4f} | "
                f"Precision: {validation_results['pitch_precision']:.4f} | "
                f"Recall: {validation_results['pitch_recall']:.4f}"
            )

            print(
                f"Note Count Accuracy: "
                f"{validation_results['note_count_accuracy']:.4f} | "
                f"Note Count MAE: "
                f"{validation_results['note_count_mae']:.4f}"
            )

            improved = (
                validation_results["total"]
                < self.best_validation_loss - self.min_delta
            )

            if improved:
                self.best_validation_loss = validation_results["total"]
                self.epochs_without_improvement = 0

                self._save_checkpoint(self.best_path, epoch)

                print("Best model checkpoint saved.")
            else:
                self.epochs_without_improvement += 1

            self._save_checkpoint(self.last_path, epoch)

            if self.epochs_without_improvement >= self.patience:
                print("Early stopping.")
                break

        elapsed = time.monotonic() - start_time

        print(f"\nTraining time: {elapsed / 60:.1f} minutes")

        if self.time_limit_reached:
            print("Training stopped at the time limit.")

        return self.history
