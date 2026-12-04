
"""LSTM model for polyphonic next-onset prediction."""

import torch
import torch.nn as nn


class PolyphonicLSTM(nn.Module):
    def __init__(
        self,
        pitch_count: int = 88,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        max_notes: int = 7,
    ):
        super().__init__()

        input_size = pitch_count * 3 + 1

        self.max_notes = max_notes

        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
        )

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.shared = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.pitch_head = nn.Linear(128, pitch_count)
        self.note_count_head = nn.Linear(128, max_notes + 1)
        self.duration_head = nn.Linear(128, pitch_count)
        self.velocity_head = nn.Linear(128, pitch_count)
        self.step_head = nn.Linear(128, 1)

    def forward(self, x):
        features = torch.cat(
            [
                x["pitches"],
                x["durations"],
                x["velocities"],
                x["steps"],
            ],
            dim=-1,
        )

        projected = self.input_projection(features)
        recurrent, _ = self.lstm(projected)

        representation = self.shared(recurrent[:, -1])

        return {
            "pitch_logits": self.pitch_head(representation),
            "note_count_logits": self.note_count_head(representation),
            "durations": self.duration_head(representation),
            "velocities": self.velocity_head(representation),
            "steps": self.step_head(representation).squeeze(-1),
        }
