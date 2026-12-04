"""Autoregressive MIDI generation using a trained MusicLSTM."""

import argparse
from pathlib import Path

import numpy as np
import pretty_midi
import torch

from src.data.normalization import MusicNormalizer
from src.models.lstm import MusicLSTM


def load_generator(checkpoint_path, train_path, device):
    """Load the trained model and recover training normalization statistics."""

    with np.load(train_path) as data:
        train_notes = data["notes"].astype(np.float32)

    normalizer = MusicNormalizer().fit(train_notes)

    model = MusicLSTM().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, normalizer


def select_seed(test_path, seed_index, sequence_length=25):
    """Select a real performance from the test split."""

    with np.load(test_path) as data:
        notes = data["notes"].astype(np.float32)
        offsets = data["offsets"]
        filenames = data["midi_filenames"]

    if seed_index < 0 or seed_index >= len(offsets) - 1:
        raise ValueError("Invalid seed index.")

    start = offsets[seed_index]
    end = offsets[seed_index + 1]
    performance = notes[start:end]

    if len(performance) <= sequence_length:
        raise ValueError("Selected performance is too short.")

    if np.any(performance[:, 0] < 21) or np.any(performance[:, 0] > 108):
        raise ValueError("Seed contains pitches outside the supported range.")

    return performance[:sequence_length].copy(), filenames[seed_index]


def generate_events(
    model,
    seed,
    normalizer,
    device,
    num_events=200,
    temperature=1.0,
):
    """Generate new events autoregressively from a real seed."""

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    normalized_seed = normalizer.transform(seed)

    pitch_window = torch.tensor(
        seed[:, 0] - 21,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    continuous_window = torch.tensor(
        normalized_seed[:, 1:],
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    generated = []

    with torch.no_grad():
        for _ in range(num_events):
            pitch_logits, continuous_prediction = model(
                pitch_window,
                continuous_window,
            )

            probabilities = torch.softmax(
                pitch_logits / temperature,
                dim=-1,
            )

            next_pitch = torch.multinomial(
                probabilities,
                num_samples=1,
            ).item()

            predicted_continuous = (
                continuous_prediction[0].cpu().numpy()
            )

            normalized_event = np.array(
                [[next_pitch + 21, *predicted_continuous]],
                dtype=np.float32,
            )

            raw_event = normalizer.inverse_transform(normalized_event)

            # Keep generated events within valid musical ranges.
            raw_event[0, 1] = max(0.0, raw_event[0, 1])
            raw_event[0, 2] = max(0.05, raw_event[0, 2])
            raw_event[0, 3] = np.clip(raw_event[0, 3], 0.01, 1.0)

            generated.append(raw_event[0].copy())

            # Re-normalize the generated event before feeding it back.
            normalized_next = normalizer.transform(raw_event)

            next_pitch_tensor = torch.tensor(
                [[next_pitch]],
                dtype=torch.long,
                device=device,
            )

            next_continuous_tensor = torch.tensor(
                normalized_next[:, 1:],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0)

            pitch_window = torch.cat(
                [pitch_window[:, 1:], next_pitch_tensor],
                dim=1,
            )

            continuous_window = torch.cat(
                [continuous_window[:, 1:], next_continuous_tensor],
                dim=1,
            )

    if generated:
        return np.asarray(generated, dtype=np.float32)

    return np.empty((0, 4), dtype=np.float32)


def save_midi(seed, generated, output_path):
    """Convert seed and generated events into a MIDI file."""

    all_events = np.concatenate([seed, generated], axis=0)

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0, name="Generated Piano")

    current_start = 0.0

    for index, event in enumerate(all_events):
        pitch = int(event[0])
        step = max(0.0, float(event[1]))
        duration = max(0.05, float(event[2]))
        velocity = int(np.clip(round(float(event[3]) * 127), 1, 127))

        if index > 0:
            current_start += step

        instrument.notes.append(
            pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=current_start,
                end=current_start + duration,
            )
        )

    midi.instruments.append(instrument)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(output_path))

    print(f"MIDI saved: {output_path}")
    print(f"Seed events: {len(seed)}")
    print(f"Generated events: {len(generated)}")
    print(f"Total events: {len(all_events)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints_experiment_01/best_model.pth"),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed/maestro-v3.0.0"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("samples/midi/generated_music.mid"),
    )
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--num-events", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    model, normalizer = load_generator(
        args.checkpoint,
        args.data_dir / "train.npz",
        device,
    )

    seed, filename = select_seed(
        args.data_dir / "test.npz",
        args.seed_index,
    )

    print(f"Seed performance: {filename}")

    generated = generate_events(
        model,
        seed,
        normalizer,
        device,
        num_events=args.num_events,
        temperature=args.temperature,
    )

    save_midi(seed, generated, args.output)


if __name__ == "__main__":
    main()
