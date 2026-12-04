
import csv
import os

import torch
import torch.nn as nn

from tqdm import tqdm

from src.training.metrics import MusicMetrics


class MusicTrainer:
    """Training and validation manager for the MusicLSTM model."""

    def __init__(
        self,
        model,
        train_loader,
        validation_loader,
        device,
        learning_rate=1e-3,
        checkpoint_dir="checkpoints",
        gradient_clip=1.0,
        patience=5,
        min_delta=1e-4,
    ):
        self.model = model
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.device = device
        self.gradient_clip = gradient_clip

        self.pitch_criterion = nn.CrossEntropyLoss()
        self.continuous_criterion = nn.MSELoss()

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
        )

        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.checkpoint_path = os.path.join(
            self.checkpoint_dir, "best_model.pth"
        )

        self.latest_checkpoint_path = os.path.join(
            self.checkpoint_dir, "last_checkpoint.pth"
        )

        self.csv_path = os.path.join(
            self.checkpoint_dir, "training_history.csv"
        )

        self.best_validation_loss = float("inf")
        self.patience = patience
        self.min_delta = min_delta
        self.epochs_without_improvement = 0
        self.history = []

    def _run_epoch(self, loader, training):
        self.model.train(training)

        metrics = MusicMetrics()
        total_loss = 0.0
        total_samples = 0

        progress = tqdm(
            loader,
            desc="Training" if training else "Validation",
            leave=False,
        )

        context = torch.enable_grad() if training else torch.no_grad()

        with context:
            for x, y in progress:
                pitch = x["pitch"].to(self.device, non_blocking=True)
                continuous = x["continuous"].to(
                    self.device, non_blocking=True
                )

                pitch_target = y["pitch"].to(
                    self.device, non_blocking=True
                )
                continuous_target = y["continuous"].to(
                    self.device, non_blocking=True
                )

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                pitch_logits, continuous_pred = self.model(
                    pitch, continuous
                )

                pitch_loss = self.pitch_criterion(
                    pitch_logits, pitch_target
                )

                continuous_loss = self.continuous_criterion(
                    continuous_pred, continuous_target
                )

                loss = pitch_loss + continuous_loss

                if training:
                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clip,
                    )

                    self.optimizer.step()

                batch_size = pitch_target.size(0)

                total_loss += loss.item() * batch_size
                total_samples += batch_size

                metrics.update(
                    pitch_logits,
                    continuous_pred,
                    pitch_target,
                    continuous_target,
                    pitch_loss,
                )

                progress.set_postfix(loss=f"{loss.item():.4f}")

        if total_samples == 0:
            raise ValueError("DataLoader is empty.")

        results = metrics.compute()
        results["total_loss"] = total_loss / total_samples

        return results

    def train_epoch(self):
        return self._run_epoch(self.train_loader, training=True)

    def validate(self):
        return self._run_epoch(self.validation_loader, training=False)

    def save_checkpoint(self, epoch, path=None):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_validation_loss": self.best_validation_loss,
            "epochs_without_improvement": self.epochs_without_improvement,
            "history": self.history,
        }

        torch.save(checkpoint, path or self.checkpoint_path)

    def load_checkpoint(self, path=None):
        path = path or self.latest_checkpoint_path

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.best_validation_loss = checkpoint["best_validation_loss"]
        self.epochs_without_improvement = checkpoint[
            "epochs_without_improvement"
        ]
        self.history = checkpoint["history"]

        print(f"Checkpoint loaded: {path}")
        print(f"Resuming after epoch {checkpoint['epoch']}")

        return checkpoint["epoch"] + 1

    def _save_history_csv(self):
        fieldnames = [
            "epoch",
            "train_loss",
            "validation_loss",
            "pitch_accuracy",
            "pitch_loss",
            "continuous_mse",
            "continuous_mae",
            "learning_rate",
        ]

        with open(self.csv_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()

            for entry in self.history:
                writer.writerow({
                    "epoch": entry["epoch"],
                    "train_loss": entry["train"]["total_loss"],
                    "validation_loss": entry["validation"]["total_loss"],
                    "pitch_accuracy": entry["validation"]["pitch_accuracy"],
                    "pitch_loss": entry["validation"]["pitch_loss"],
                    "continuous_mse": entry["validation"]["continuous_mse"],
                    "continuous_mae": entry["validation"]["continuous_mae"],
                    "learning_rate": entry["learning_rate"],
                })

    def fit(self, epochs=30, resume=False):
        start_epoch = 1

        if resume:
            start_epoch = self.load_checkpoint()

        for epoch in range(start_epoch, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")

            train_metrics = self.train_epoch()
            validation_metrics = self.validate()

            self.scheduler.step(validation_metrics["total_loss"])

            learning_rate = self.optimizer.param_groups[0]["lr"]

            self.history.append({
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation_metrics,
                "learning_rate": learning_rate,
            })

            print(
                f"Train Loss: {train_metrics['total_loss']:.4f} | "
                f"Validation Loss: {validation_metrics['total_loss']:.4f}"
            )

            print(
                f"Pitch Accuracy: {validation_metrics['pitch_accuracy']:.4f} | "
                f"Continuous MAE: {validation_metrics['continuous_mae']:.4f}"
            )

            if (
                validation_metrics["total_loss"]
                < self.best_validation_loss - self.min_delta
            ):
                self.best_validation_loss = validation_metrics["total_loss"]
                self.epochs_without_improvement = 0
                self.save_checkpoint(epoch)
                print("Best model checkpoint saved.")
            else:
                self.epochs_without_improvement += 1

            self._save_history_csv()

            self.save_checkpoint(
                epoch,
                path=self.latest_checkpoint_path,
            )

            if self.device.type == "cuda":
                allocated = torch.cuda.memory_allocated(self.device) / 1024**2
                reserved = torch.cuda.memory_reserved(self.device) / 1024**2

                print(
                    f"GPU Memory: {allocated:.1f} MB allocated | "
                    f"{reserved:.1f} MB reserved"
                )

            if self.epochs_without_improvement >= self.patience:
                print("Early stopping triggered.")
                break

        return self.history
