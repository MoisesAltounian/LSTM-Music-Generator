# LSTM Music Generator

A deep learning project focused on symbolic music generation with recurrent neural networks. The project uses MIDI performances from the MAESTRO dataset to build a reproducible data-processing and model-training pipeline, with experiments in sequence modeling and automatic music generation.

> **Project status:** The repository is being rebuilt. The first development milestone focuses on reliable MIDI ingestion, event preprocessing, and the official dataset splits. Model architectures, training experiments, and generated examples will be added as they are implemented and evaluated.

## Overview

The goal is to train neural sequence models to learn patterns in piano performances and generate new musical passages. The initial modeling direction is an LSTM that predicts note events from preceding events. Later experiments may compare recurrent models with attention-based architectures.

### Planned capabilities

- Download and prepare the MIDI-only MAESTRO dataset.
- Preserve the dataset's official training, validation, and test partitions.
- Convert MIDI performances into chronological note-event sequences.
- Train and compare sequence models for symbolic music generation.
- Generate new note sequences and export them as MIDI.
- Render generated MIDI files to audio for listening and qualitative evaluation.
- Track experiments, metrics, and generated samples.

## Dataset

This project uses **MAESTRO v3.0.0**, a collection of aligned piano MIDI and audio performances. Only the MIDI archive and its metadata are required for the current symbolic modeling pipeline.

| Official split | Performances |
|---|---:|
| Training | 962 |
| Validation | 137 |
| Test | 177 |
| **Total** | **1,276** |

The official split is read from the dataset metadata. Performances are processed independently so that note sequences do not cross from one MIDI file into another.

**Dataset source:** [The MAESTRO Dataset](https://magenta.withgoogle.com/datasets/maestro)  
**Dataset license:** CC BY-NC-SA 4.0. Review the dataset terms before redistributing data or generated artifacts derived from it.

## Data representation

Each performance is converted into a sequence of note events with four features:

| Feature | Description |
|---|---|
| `pitch` | MIDI pitch number (0–127) |
| `step` | Time elapsed since the previous note onset, in seconds |
| `duration` | Note duration, in seconds |
| `velocity` | MIDI velocity normalized to the range [0, 1] |

Simultaneous note onsets are retained with a `step` of zero, allowing chords to be represented. Each performance remains a separate sequence in the processed dataset.

## Repository structure

```text
.
├── data/                    # Downloaded and processed data (not tracked)
├── notebooks/               # Notebook usage guidelines and future experiments
├── samples/                 # Selected generated MIDI/audio examples
├── src/
│   └── data/
│       ├── download.py       # MAESTRO MIDI and metadata download
│       ├── preprocessing.py  # MIDI-to-event preprocessing
│       └── dataset.py        # Processed split loading utilities
├── tests/                   # Data pipeline tests
├── requirements.txt
└── README.md
```

## Getting started

### 1. Clone the repository

```bash
git clone git@github.com:MoisesAltounian/lstm.git
cd lstm
```

### 2. Create an environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Download MAESTRO MIDI and metadata

```bash
python -m src.data.download
```

The MIDI-only archive is downloaded and extracted under `data/raw/`. The metadata CSV is stored alongside the extracted files. The full audio archive is not downloaded.

### 4. Preprocess the dataset

```bash
python -m src.data.preprocessing
```

For a quick smoke test, process at most five performances from each official split:

```bash
python -m src.data.preprocessing --max-files-per-split 5
```

Processed splits and a processing manifest are written to `data/processed/maestro-v3.0.0/`. The manifest records successfully processed files and any failures.

### 5. Run the tests

```bash
pytest
```

## Model development

The original notebook is being replaced by a modular workflow. The first model milestone will establish an LSTM baseline using the processed event sequences, with validation-based checkpoint selection and reproducible training settings. Additional architectures and experiments will be documented only after they have been implemented and evaluated.

## References

Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C.-Z. A., Dieleman, S., Elsen, E., Engel, J., & Eck, D. (2019). *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*. International Conference on Learning Representations. [Paper](https://openreview.net/forum?id=r1lYRjC9F7)

## Author

**Moises Altounian**  
Computer Engineering — University of Brasília (UnB)
