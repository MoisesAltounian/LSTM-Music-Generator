from pathlib import Path

import numpy as np
import pretty_midi

from src.data.dataset import load_split
from src.data.preprocessing import extract_note_events, save_split


def test_extract_note_events_sorts_notes_and_preserves_chords(tmp_path: Path) -> None:
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes = [
        pretty_midi.Note(velocity=90, pitch=64, start=1.0, end=1.5),
        pretty_midi.Note(velocity=100, pitch=60, start=0.5, end=0.9),
        pretty_midi.Note(velocity=80, pitch=67, start=1.0, end=1.25),
    ]
    midi.instruments.append(instrument)
    midi_path = tmp_path / "example.mid"
    midi.write(str(midi_path))

    events = extract_note_events(midi_path)

    assert events.shape == (3, 4)
    assert events[:, 0].tolist() == [60.0, 64.0, 67.0]
    assert events[0, 1] == 0.0
    assert events[1, 1] == 0.5
    assert events[2, 1] == 0.0  # Simultaneous onset is a chord, not an invalid event.
    assert np.all(events[:, 2] > 0)
    assert np.all((events[:, 3] >= 0) & (events[:, 3] <= 1))


def test_save_and_load_split_keeps_performance_boundaries(tmp_path: Path) -> None:
    first = np.asarray([[60, 0.0, 0.5, 0.8], [62, 0.5, 0.25, 0.7]], dtype=np.float32)
    second = np.asarray([[48, 0.0, 1.0, 0.9]], dtype=np.float32)
    save_split("train", [first, second], ["first.mid", "second.mid"], tmp_path)

    loaded = load_split(tmp_path / "train.npz")

    assert len(loaded) == 2
    np.testing.assert_array_equal(loaded[0], first)
    np.testing.assert_array_equal(loaded[1], second)


def test_preprocess_dataset_respects_metadata_splits(tmp_path: Path) -> None:
    import pandas as pd

    from src.data.preprocessing import preprocess_dataset

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)
    instrument.notes.append(pretty_midi.Note(velocity=90, pitch=60, start=0.0, end=0.5))
    midi.instruments.append(instrument)
    midi.write(str(raw_dir / "piece.mid"))

    metadata_path = tmp_path / "maestro.csv"
    pd.DataFrame([
        {"midi_filename": "piece.mid", "split": "train", "canonical_composer": "Composer A", "canonical_title": "Piece A", "year": 2020, "duration": 1.0},
        {"midi_filename": "missing.mid", "split": "validation", "canonical_composer": "Composer B", "canonical_title": "Piece B", "year": 2021, "duration": 1.0},
    ]).to_csv(metadata_path, index=False)

    output_dir = tmp_path / "processed"
    preprocess_dataset(metadata_path, raw_dir, output_dir)

    train = load_split(output_dir / "train.npz")
    validation = load_split(output_dir / "validation.npz")
    manifest = pd.read_csv(output_dir / "manifest.csv")

    assert len(train) == 1
    assert train[0].shape == (1, 4)
    assert validation == []
    assert manifest.loc[manifest["split"] == "train", "status"].iloc[0] == "processed"
    assert manifest.loc[manifest["split"] == "validation", "status"].iloc[0] == "failed"
