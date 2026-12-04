
"""Loss functions and metrics for polyphonic music prediction."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PolyphonicLoss(nn.Module):
    def __init__(
        self,
        pitch_weight: float = 1.0,
        duration_weight: float = 1.0,
        velocity_weight: float = 0.5,
        step_weight: float = 0.5,
        count_weight: float = 1.0,
        positive_weight: float = 8.0,
        max_notes: int = 7,
    ):
        super().__init__()

        self.pitch_weight = pitch_weight
        self.duration_weight = duration_weight
        self.velocity_weight = velocity_weight
        self.step_weight = step_weight
        self.count_weight = count_weight
        self.max_notes = max_notes

        self.pitch_loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(positive_weight)
        )

        self.count_loss = nn.CrossEntropyLoss()

    @staticmethod
    def masked_mse(prediction, target, mask):
        squared_error = (prediction - target).pow(2)
        mask = mask.float()

        return (squared_error * mask).sum() / mask.sum().clamp_min(1.0)

    def forward(self, predictions, targets):
        active = targets["pitches"] > 0

        pitch = self.pitch_loss(
            predictions["pitch_logits"],
            targets["pitches"],
        )

        # Number of active notes in each target event.
        actual_count = (
            targets["pitches"]
            .sum(dim=1)
            .long()
            .clamp(min=0, max=self.max_notes)
        )

        count = self.count_loss(
            predictions["note_count_logits"],
            actual_count,
        )

        duration = self.masked_mse(
            predictions["durations"],
            targets["durations"],
            active,
        )

        velocity = self.masked_mse(
            predictions["velocities"],
            targets["velocities"],
            active,
        )

        step = F.mse_loss(
            predictions["steps"],
            targets["steps"],
        )

        total = (
            self.pitch_weight * pitch
            + self.count_weight * count
            + self.duration_weight * duration
            + self.velocity_weight * velocity
            + self.step_weight * step
        )

        return {
            "total": total,
            "pitch": pitch.detach(),
            "count": count.detach(),
            "duration": duration.detach(),
            "velocity": velocity.detach(),
            "step": step.detach(),
        }


@torch.no_grad()
def polyphonic_metrics(predictions, targets):
    probabilities = torch.sigmoid(predictions["pitch_logits"])

    threshold = 0.1

    predicted_pitches = probabilities >= threshold
    actual_pitches = targets["pitches"] >= 0.5

    true_positive = (predicted_pitches & actual_pitches).sum().float()
    false_positive = (predicted_pitches & ~actual_pitches).sum().float()
    false_negative = (~predicted_pitches & actual_pitches).sum().float()

    precision = true_positive / (true_positive + false_positive).clamp_min(1)
    recall = true_positive / (true_positive + false_negative).clamp_min(1)

    f1 = (
        2 * precision * recall
        / (precision + recall).clamp_min(1e-8)
    )

    exact_match = (
        predicted_pitches == actual_pitches
    ).all(dim=1).float().mean()

    actual_count = targets["pitches"].sum(dim=1).long()
    predicted_count = predictions["note_count_logits"].argmax(dim=1)

    count_accuracy = (
        predicted_count == actual_count
    ).float().mean()

    count_mae = (
        predicted_count.float() - actual_count.float()
    ).abs().mean()

    return {
        "pitch_precision": precision.item(),
        "pitch_recall": recall.item(),
        "pitch_f1": f1.item(),
        "pitch_exact_match": exact_match.item(),
        "note_count_accuracy": count_accuracy.item(),
        "note_count_mae": count_mae.item(),
    }
