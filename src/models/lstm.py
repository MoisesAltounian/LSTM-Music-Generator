
import torch
import torch.nn as nn


class MusicLSTM(nn.Module):
    """
    LSTM for next-event music prediction.

    Predicts:
    - Pitch: categorical distribution over 88 MIDI pitches.
    - Step: normalized continuous value.
    - Duration: normalized continuous value.
    - Velocity: normalized continuous value.
    """

    def __init__(
        self,
        num_pitches: int = 88,
        pitch_embedding_dim: int = 32,
        continuous_features: int = 3,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.2,
        head_size: int = 128,
    ):
        super().__init__()

        self.pitch_embedding = nn.Embedding(
            num_embeddings=num_pitches,
            embedding_dim=pitch_embedding_dim,
        )

        input_size = pitch_embedding_dim + continuous_features

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.shared_head = nn.Sequential(
            nn.Linear(hidden_size, head_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.pitch_head = nn.Linear(head_size, num_pitches)
        self.continuous_head = nn.Linear(head_size, continuous_features)

    def forward(self, pitch, continuous):
        """
        Args:
            pitch: Tensor [batch, sequence_length]
            continuous: Tensor [batch, sequence_length, 3]

        Returns:
            pitch_logits: Tensor [batch, 88]
            continuous_prediction: Tensor [batch, 3]
        """

        pitch_embedded = self.pitch_embedding(pitch)

        x = torch.cat(
            [pitch_embedded, continuous],
            dim=-1,
        )

        lstm_output, _ = self.lstm(x)

        # Use the last time step to predict the next event.
        last_output = lstm_output[:, -1, :]

        shared = self.shared_head(last_output)

        pitch_logits = self.pitch_head(shared)
        continuous_prediction = self.continuous_head(shared)

        return pitch_logits, continuous_prediction
