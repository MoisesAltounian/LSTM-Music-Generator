
import torch


class MusicMetrics:
    """Accumulates metrics for pitch classification and continuous prediction."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.total_samples = 0
        self.correct_pitches = 0
        self.pitch_loss_sum = 0.0
        self.continuous_squared_error = 0.0
        self.continuous_absolute_error = 0.0

    @torch.no_grad()
    def update(self, pitch_logits, continuous_pred, pitch_target,
               continuous_target, pitch_loss):
        batch_size = pitch_target.size(0)

        pitch_predictions = pitch_logits.argmax(dim=1)

        self.correct_pitches += (
            pitch_predictions == pitch_target
        ).sum().item()

        self.pitch_loss_sum += pitch_loss.item() * batch_size

        squared_error = (
            continuous_pred - continuous_target
        ).pow(2)

        absolute_error = (
            continuous_pred - continuous_target
        ).abs()

        self.continuous_squared_error += squared_error.sum().item()
        self.continuous_absolute_error += absolute_error.sum().item()

        self.total_samples += batch_size

    def compute(self):
        if self.total_samples == 0:
            raise ValueError("No samples were accumulated.")

        return {
            "pitch_accuracy": self.correct_pitches / self.total_samples,
            "pitch_loss": self.pitch_loss_sum / self.total_samples,
            "continuous_mse": (
                self.continuous_squared_error /
                (self.total_samples * 3)
            ),
            "continuous_mae": (
                self.continuous_absolute_error /
                (self.total_samples * 3)
            ),
        }
