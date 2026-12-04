"""Compare polyphonic checkpoints using the same validation samples."""

import csv
from pathlib import Path

import torch

from src.data.polyphonic_dataset import create_polyphonic_dataloaders
from src.models.polyphonic_lstm import PolyphonicLSTM
from src.training.polyphonic_metrics import PolyphonicLoss


DATA_DIR = "data/processed/maestro-v3.0.0-polyphonic"

CHECKPOINTS = {
    "exp04": "checkpoints_polyphonic_exp04/best_model.pth",
    "exp05": "checkpoints_polyphonic_exp05/best_model.pth",
}

THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def evaluate_checkpoint(name, checkpoint_path, loader, device):
    print(f"\nEvaluating {name}...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    normalizer = checkpoint["normalizer"]

    model = PolyphonicLSTM().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    criterion = PolyphonicLoss(
        positive_weight=8.0,
        count_weight=1.0,
        max_notes=7,
    ).to(device)

    totals = {
        threshold: {"tp": 0, "fp": 0, "fn": 0}
        for threshold in THRESHOLDS
    }

    total_loss = 0.0
    total_samples = 0

    with torch.inference_mode():
        for x, y in loader:
            x = {key: value.to(device) for key, value in x.items()}
            y = {key: value.to(device) for key, value in y.items()}

            predictions = model(x)
            losses = criterion(predictions, y)

            batch_size = y["pitches"].size(0)
            total_loss += losses["total"].item() * batch_size
            total_samples += batch_size

            probabilities = torch.sigmoid(
                predictions["pitch_logits"]
            )
            actual = y["pitches"] >= 0.5

            for threshold in THRESHOLDS:
                predicted = probabilities >= threshold

                totals[threshold]["tp"] += (
                    predicted & actual
                ).sum().item()

                totals[threshold]["fp"] += (
                    predicted & ~actual
                ).sum().item()

                totals[threshold]["fn"] += (
                    ~predicted & actual
                ).sum().item()

    results = []

    for threshold in THRESHOLDS:
        tp = totals[threshold]["tp"]
        fp = totals[threshold]["fp"]
        fn = totals[threshold]["fn"]

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        results.append({
            "model": name,
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    best = max(results, key=lambda item: item["f1"])
    fixed = next(item for item in results if item["threshold"] == 0.25)

    print(f"Validation Loss: {total_loss / total_samples:.4f}")
    print(
        f"Best threshold: {best['threshold']:.2f} | "
        f"P: {best['precision']:.4f} | "
        f"R: {best['recall']:.4f} | "
        f"F1: {best['f1']:.4f}"
    )
    print(
        f"Threshold 0.25 | "
        f"P: {fixed['precision']:.4f} | "
        f"R: {fixed['recall']:.4f} | "
        f"F1: {fixed['f1']:.4f}"
    )

    return results


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")
    print("Preparing common validation dataset...")

    _, validation_loader, _, _ = create_polyphonic_dataloaders(
        DATA_DIR,
        sequence_length=25,
        batch_size=32,
        num_workers=0,
        train_limit=1,
        validation_limit=20_000,
        test_limit=1,
    )

    all_results = []

    for name, path in CHECKPOINTS.items():
        if not Path(path).exists():
            raise FileNotFoundError(path)

        results = evaluate_checkpoint(
            name,
            path,
            validation_loader,
            device,
        )

        all_results.extend(results)

    output_path = Path("polyphonic_checkpoint_comparison.csv")

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "threshold",
                "precision",
                "recall",
                "f1",
            ],
        )
        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
