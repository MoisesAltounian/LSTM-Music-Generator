"""Autoregressive MIDI generation using a trained PolyphonicLSTM."""

import argparse
from pathlib import Path

import numpy as np
import pretty_midi
import torch

from src.models.polyphonic_lstm import PolyphonicLSTM


SEQUENCE_LENGTH = 25
PITCH_MIN = 21
PITCH_COUNT = 88


def load_generator(checkpoint_path, device):
    """Load model and normalization statistics from its checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = PolyphonicLSTM().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    normalizer = checkpoint["normalizer"]

    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Best validation loss: {checkpoint['best_validation_loss']:.4f}")

    return model, normalizer


def select_seed(arrays_dir, seed_index, sequence_length=SEQUENCE_LENGTH):
    """Select a performance from the test split."""

    arrays_dir = Path(arrays_dir)

    pitches = np.load(arrays_dir / "test_pitches.npy", mmap_mode="r")
    durations = np.load(arrays_dir / "test_durations.npy", mmap_mode="r")
    velocities = np.load(arrays_dir / "test_velocities.npy", mmap_mode="r")
    steps = np.load(arrays_dir / "test_steps.npy", mmap_mode="r")
    offsets = np.load(arrays_dir / "test_offsets.npy", mmap_mode="r")
    filenames = np.load(
        arrays_dir / "test_midi_filenames.npy",
        allow_pickle=False,
    )

    if seed_index < 0 or seed_index >= len(offsets) - 1:
        raise ValueError("Invalid seed index.")

    start = int(offsets[seed_index])
    end = int(offsets[seed_index + 1])

    if end - start <= sequence_length:
        raise ValueError("Selected performance is too short.")

    seed = {
        "pitches": np.asarray(
            pitches[start:start + sequence_length],
            dtype=np.float32,
        ).copy(),
        "durations": np.asarray(
            durations[start:start + sequence_length],
            dtype=np.float32,
        ).copy(),
        "velocities": np.asarray(
            velocities[start:start + sequence_length],
            dtype=np.float32,
        ).copy(),
        "steps": np.asarray(
            steps[start:start + sequence_length],
            dtype=np.float32,
        ).copy(),
    }

    return seed, str(filenames[seed_index])


def normalize_seed(seed, normalizer):
    """Prepare seed features using checkpoint normalization."""

    active = seed["pitches"] > 0

    durations = (
        np.log1p(np.maximum(seed["durations"], 0))
        - normalizer["duration_mean"]
    ) / normalizer["duration_std"]

    durations[~active] = 0.0

    steps = (
        np.log1p(np.maximum(seed["steps"], 0))
        - normalizer["step_mean"]
    ) / normalizer["step_std"]

    return {
        "pitches": seed["pitches"].copy(),
        "durations": durations.astype(np.float32),
        "velocities": (
            seed["velocities"] / 255.0
        ).astype(np.float32),
        "steps": steps.astype(np.float32).reshape(-1, 1),
    }


def generate_events(
    model,
    seed,
    normalizer,
    device,
    num_events=200,
    temperature=1.0,
):
    """Generate polyphonic events autoregressively."""

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    window = normalize_seed(seed, normalizer)

    context = {
        key: torch.tensor(
            value,
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        for key, value in window.items()
    }

    generated = []

    with torch.inference_mode():
        for _ in range(num_events):
            predictions = model(context)

            # Predict how many notes should be present in this event.
            count_logits = predictions["note_count_logits"]
            note_count = int(count_logits.argmax(dim=-1).item())

            pitch_logits = predictions["pitch_logits"][0]
            pitch_logits = pitch_logits / temperature

            next_pitches = torch.zeros(
                PITCH_COUNT,
                dtype=torch.float32,
                device=device,
            )

            next_durations = torch.zeros_like(next_pitches)
            next_velocities = torch.zeros_like(next_pitches)

            if note_count > 0:
                selected = torch.topk(
                    pitch_logits,
                    k=min(note_count, PITCH_COUNT),
                ).indices

                next_pitches[selected] = 1.0

                next_durations[selected] = (
                    predictions["durations"][0, selected]
                )

                next_velocities[selected] = (
                    predictions["velocities"][0, selected]
                ).clamp(0.05, 1.0)

            normalized_step = predictions["steps"][0].reshape(1)

            step_log = (
                normalized_step.item() * normalizer["step_std"]
                + normalizer["step_mean"]
            )
            raw_step = float(np.expm1(step_log))
            raw_step = float(np.clip(raw_step, 0.03, 2.0))

            duration_log = (
                next_durations.detach().cpu().numpy()
                * normalizer["duration_std"]
                + normalizer["duration_mean"]
            )

            raw_durations = np.expm1(duration_log)
            raw_durations = np.clip(raw_durations, 0.05, 5.0)

            raw_velocities = (
                next_velocities.detach().cpu().numpy() * 127.0
            )
            raw_velocities = np.clip(raw_velocities, 1, 127)

            pitches_array = (
                next_pitches.detach().cpu().numpy()
            )

            generated.append({
                "pitches": pitches_array,
                "durations": raw_durations,
                "velocities": raw_velocities,
                "step": raw_step,
            })

            # Feed the predicted event back into the context.
            next_event = {
                "pitches": next_pitches.reshape(1, 1, -1),
                "durations": next_durations.reshape(1, 1, -1),
                "velocities": next_velocities.reshape(1, 1, -1),
                "steps": normalized_step.reshape(1, 1, 1),
            }

            context = {
                key: torch.cat(
                    [context[key][:, 1:], next_event[key]],
                    dim=1,
                )
                for key in context
            }

    return generated


def save_midi(seed, generated, output_path):
    """Save seed and generated polyphonic events as MIDI."""

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(
        program=0,
        name="Generated Polyphonic Piano",
    )

    current_time = 0.0

    # Add the original seed.
    for index in range(len(seed["pitches"])):
        if index > 0:
            current_time += max(0.0, float(seed["steps"][index]))

        active = np.flatnonzero(seed["pitches"][index] > 0)

        for pitch_index in active:
            pitch = int(pitch_index + PITCH_MIN)
            duration = max(
                0.05,
                float(seed["durations"][index, pitch_index]),
            )
            velocity = int(np.clip(
                round(float(seed["velocities"][index, pitch_index]) / 255 * 127),
                1,
                127,
            ))

            instrument.notes.append(
                pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=current_time,
                    end=current_time + duration,
                )
            )

    # Add generated events.
    for event in generated:
        current_time += event["step"]

        active = np.flatnonzero(event["pitches"] > 0)

        for pitch_index in active:
            pitch = int(pitch_index + PITCH_MIN)
            duration = float(event["durations"][pitch_index])
            velocity = int(event["velocities"][pitch_index])

            instrument.notes.append(
                pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=current_time,
                    end=current_time + duration,
                )
            )

    midi.instruments.append(instrument)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(output_path))

    generated_notes = sum(
        int(event["pitches"].sum()) for event in generated
    )

    print(f"\nMIDI saved: {output_path}")
    print(f"Seed events: {len(seed['pitches'])}")
    print(f"Generated events: {len(generated)}")
    print(f"Generated notes: {generated_notes}")
    print(f"Total MIDI notes: {len(instrument.notes)}")
    print(f"Duration: {midi.get_end_time():.2f} seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "checkpoints_polyphonic_exp04/best_model.pth"
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            "data/processed/maestro-v3.0.0-polyphonic/arrays"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "samples/midi/generated_polyphonic.mid"
        ),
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
        device,
    )

    seed, filename = select_seed(
        args.data_dir,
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
