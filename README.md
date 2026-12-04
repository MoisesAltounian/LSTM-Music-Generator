<h1 align="center">LSTM Music Generator</h1>

A deep learning project for symbolic piano music generation using Long Short-Term Memory (LSTM) neural networks and MIDI performances from the MAESTRO dataset. The project implements a modular pipeline for MIDI preprocessing, sequence modeling, model training, evaluation, and autoregressive music generation.

## Overview

This project implements recurrent neural network architectures for symbolic piano music generation, leveraging LSTM-based sequence modeling to capture temporal dependencies and musical patterns in MIDI performances.

Two modeling approaches are explored:

- **Baseline LSTM:** predicts individual note events from preceding events, using pitch, timing, duration, and velocity features.
- **Polyphonic LSTM:** predicts groups of notes with approximately simultaneous onsets, allowing the representation of chords and multiple notes within a single event.

The pipeline preserves the official MAESTRO dataset partitions and processes each performance independently to prevent sequences from crossing MIDI file boundaries.

### Main features

- Automated download of the MIDI-only MAESTRO v3.0.0 dataset.
- Preservation of official training, validation, and test splits.
- MIDI preprocessing into chronological note-event sequences.
- Two event representations: individual notes and grouped polyphonic events.
- Modular LSTM architectures implemented with PyTorch.
- Training utilities with checkpointing, validation metrics, and early stopping.
- Comparison of polyphonic model checkpoints.
- Autoregressive generation of new MIDI sequences.
- MIDI export and audio rendering for qualitative evaluation.

## Dataset

This project uses **MAESTRO v3.0.0**, a collection of aligned piano MIDI and audio performances. The modeling pipeline uses MIDI files and dataset metadata; the full audio archive is not required.

The official dataset contains 1,276 performances:

| Official split | Performances |
|---|---:|
| Training | 962 |
| Validation | 137 |
| Test | 177 |
| **Total** | **1,276** |

The original partitions are preserved throughout preprocessing and model evaluation. Each MIDI performance is processed independently, ensuring that event sequences do not cross from one recording into another.

**Dataset source:** [The MAESTRO Dataset](https://magenta.withgoogle.com/datasets/maestro)

**Dataset license:** CC BY-NC-SA 4.0. Review the dataset terms before redistributing data or generated artifacts derived from it.

## Data representation

Two event representations were implemented and evaluated.

### Individual note events

The baseline pipeline represents each note as an event with four features:

| Feature | Description |
|---|---|
| `pitch` | MIDI pitch number |
| `step` | Time elapsed since the previous note onset, in seconds |
| `duration` | Note duration, in seconds |
| `velocity` | MIDI note velocity |

Simultaneous note onsets are represented by events with a zero time step. This representation provides a straightforward starting point for recurrent sequence modeling.

### Grouped polyphonic events

The polyphonic pipeline groups notes whose onset times fall within a 20 ms tolerance, measured from the first onset in each group.

Each event contains:

| Feature | Shape | Description |
|---|---|---|
| `pitches` | 88 | Multi-hot representation of active pitches |
| `durations` | 88 | Duration associated with each pitch |
| `velocities` | 88 | Velocity associated with each pitch |
| `step` | 1 | Time elapsed since the previous event |

The pitch range covers MIDI notes 21–108, corresponding to the standard 88-key piano range. Drum tracks and notes outside this range are excluded.

When repeated instances of the same pitch occur within a group, the longer note is retained.

The polyphonic dataset contains the following number of grouped events:

| Official split | Grouped events |
|---|---:|
| Training | 3,573,681 |
| Validation | 404,047 |
| Test | 456,055 |

Processed arrays are stored separately from the repository and loaded using memory mapping to reduce memory usage.

## Model architecture

### Baseline LSTM

The baseline model receives a sequence of individual note events and predicts the next event.

Its architecture uses:

- A pitch embedding layer.
- Concatenation of pitch embeddings with continuous event features.
- A two-layer LSTM with a hidden size of 256.
- Separate output heads for pitch and continuous features.

This model establishes the initial recurrent sequence modeling approach.

### Polyphonic LSTM

The polyphonic model predicts the next grouped note event using the preceding sequence of events.

The input contains 265 features per time step: 88 pitch values, 88 duration values, 88 velocity values, and one time-step value.

The architecture consists of:

| Component | Configuration |
|---|---|
| Input projection | Linear layer, 265 to 256, followed by ReLU |
| Recurrent network | Two-layer LSTM, hidden size 256 |
| Shared representation | Linear layer, 256 to 128, followed by ReLU and dropout |
| Pitch head | 88 output values |
| Note-count head | 8 output classes (0–7 notes) |
| Duration head | 88 output values |
| Velocity head | 88 output values |
| Time-step head | 1 output value |

The output heads predict:

- Which pitches are likely to be active in the next event.
- The predicted number of simultaneous notes.
- The duration and velocity of each predicted pitch.
- The time interval before the next event.

The model has approximately 1.2 million trainable parameters.

## Training and evaluation

The project includes reusable training components for both architectures, with checkpoint saving, validation monitoring, and early stopping.

The polyphonic experiments progressively investigated different event representations, loss configurations, and training data sizes.

### Polyphonic experiments

| Experiment | Main change |
|---|---|
| Exp01 | Initial polyphonic model using exact onset grouping |
| Exp02 | Increased positive-class weighting |
| Exp03 | Added a note-count prediction head |
| Exp04 | Introduced 20 ms onset grouping |
| Exp05 | Increased the training and validation subsets |
| Exp06 | Further increased the training subset and compared checkpoints using a common validation subset |

The final comparison evaluated Exp04, Exp05, and Exp06 using the same 20,000 validation samples and the same threshold sweep.

| Configuration | Exp04 | Exp05 | Exp06 |
|---|---:|---:|---:|
| Training subset | 50,000 | 100,000 | 150,000 |
| Validation subset | 20,000* | 20,000 | 20,000 |
| Batch size | 32 | 32 | 32 |
| Completed epochs | 14 | 10 | 9 |
| Best checkpoint epoch | — | — | 4 |

*Exp04 was originally trained using a 10,000-sample validation subset. Its checkpoint was subsequently evaluated on the common 20,000-sample comparison subset.*

### Validation checkpoint comparison

The best F1-score for each checkpoint was obtained at a pitch prediction threshold of 0.30.

| Metric | Exp04 | Exp05 | Exp06 |
|---|---:|---:|---:|
| Validation loss | 2.4427 | 2.3532 | **2.3250** |
| Best threshold | 0.30 | 0.30 | 0.30 |
| Precision | 0.0591 | 0.0564 | **0.0614** |
| Recall | 0.2583 | 0.2541 | **0.2802** |
| F1-score | 0.0962 | 0.0923 | **0.1007** |

Exp06 achieved the best validation results among the three checkpoints, with modest improvements in precision, recall, and F1-score. It was therefore selected as the primary polyphonic generation checkpoint.

These figures are validation results, not held-out test-set results. The Exp06 checkpoint was not separately evaluated on the held-out test subset.

### Historical test-set results (Exp04)

The original Exp04 checkpoint was evaluated on the held-out test subset using a pitch prediction threshold of 0.25.

| Metric | Result |
|---|---:|
| Precision | 0.0545 |
| Recall | 0.4892 |
| F1-score | 0.0980 |
| Exact match | 0.0011 |
| Note-count accuracy | 0.6376 |

These results indicate that the model identifies a portion of the expected pitches but produces many false-positive predictions. Exact event reconstruction remains particularly challenging.

The note-count accuracy should also be interpreted cautiously, since it does not necessarily indicate accurate chord reconstruction. These historical results belong to Exp04 and should not be interpreted as the test performance of the selected Exp06 checkpoint.

The selected Exp06 checkpoint and its training history are included in the repository.

## Generated results

The repository includes MIDI and audio samples produced during development.

| File | Description |
|---|---|
| `samples/midi/generated_music.mid` | MIDI output from the baseline generator |
| `samples/midi/generated_polyphonic.mid` | MIDI output from the Exp04 polyphonic generator |
| `samples/midi/generated_polyphonic_exp06.mid` | MIDI output from the selected Exp06 polyphonic generator |
| `samples/audio/generated_music.wav` | Audio rendering of the baseline MIDI output |

The Exp04 and Exp06 polyphonic samples were generated using the same seed performance, number of events, and temperature settings.

The Exp06 sample contains 200 generated events and 200 generated notes. Compared with Exp04, which collapsed into a single repeated pitch in the generated sequence, Exp06 exhibits greater pitch diversity. However, its output remains highly repetitive, with one pitch accounting for approximately 74% of the generated notes.

The generated sequences are produced autoregressively: each predicted event is incorporated into the input sequence used to predict the next event.

These samples demonstrate the complete inference and MIDI-export pipeline. However, they should be interpreted as experimental outputs rather than polished musical compositions.

## Limitations

- The models are trained on symbolic piano performances and do not directly generate audio waveforms.
- The polyphonic model has low pitch precision and very low exact-match performance.
- Chord reconstruction and simultaneous note prediction remain unreliable.
- Autoregressive generation can accumulate prediction errors and produce repetitive sequences.
- The polyphonic representation is limited to seven simultaneous notes per event.
- Training experiments used subsets of the available event sequences rather than the entire dataset.
- The generated samples have not undergone formal musical or perceptual evaluation.
- The project is an experimental implementation and is not intended to produce professional-quality compositions.

## Getting started

### Requirements

- Python 3.10 or newer
- PyTorch
- Dependencies listed in `requirements.txt`
- Optional CUDA-compatible NVIDIA GPU for accelerated inference and training

### 1. Clone the repository

```bash
git clone https://github.com/MoisesAltounian/LSTM-Music-Generator.git
cd LSTM-Music-Generator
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

The MIDI-only archive and metadata are downloaded under `data/raw/`.

### 4. Prepare the polyphonic dataset

Run the polyphonic preprocessing pipeline:

```bash
python -m src.data.polyphonic_preprocessing
```

For a quick smoke test, process at most five performances from each split:

```bash
python -m src.data.polyphonic_preprocessing --max-files-per-split 5
```

Convert the processed files into memory-mapped arrays:

```bash
python -m src.data.prepare_polyphonic_storage
```

The resulting arrays are stored under:

```text
data/processed/maestro-v3.0.0-polyphonic/arrays/
```

The full dataset should be prepared before running generation with the included checkpoint.

### 5. Generate a MIDI sequence

The repository includes the selected Exp06 checkpoint. After preparing the polyphonic dataset, run:

```bash
python -m src.generation.polyphonic_generator \
    --checkpoint checkpoints_polyphonic_exp06/best_model.pth \
    --seed-index 0 \
    --num-events 200 \
    --temperature 1.0 \
    --output samples/midi/generated_polyphonic_exp06.mid
```

Generation parameters can be customized:

```bash
python -m src.generation.polyphonic_generator \
    --checkpoint checkpoints_polyphonic_exp06/best_model.pth \
    --seed-index 0 \
    --num-events 200 \
    --temperature 1.0 \
    --output samples/midi/generated_polyphonic_exp06.mid
```

The generator automatically selects CUDA when available and falls back to CPU otherwise.

### 6. Run the tests

```bash
pytest
```

## Getting started

### Requirements

- Python 3.10 or newer
- PyTorch
- Dependencies listed in `requirements.txt`
- Optional CUDA-compatible NVIDIA GPU for accelerated inference and training

### 1. Clone the repository

```bash
git clone https://github.com/MoisesAltounian/LSTM-Music-Generator.git
cd LSTM-Music-Generator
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

The MIDI-only archive and metadata are downloaded under `data/raw/`.

### 4. Prepare the polyphonic dataset

Run the polyphonic preprocessing pipeline:

```bash
python -m src.data.polyphonic_preprocessing
```

For a quick smoke test, process at most five performances from each split:

```bash
python -m src.data.polyphonic_preprocessing --max-files-per-split 5
```

Convert the processed files into memory-mapped arrays:

```bash
python -m src.data.prepare_polyphonic_storage
```

The resulting arrays are stored under:

```text
data/processed/maestro-v3.0.0-polyphonic/arrays/
```

The full dataset should be prepared before running generation with the included checkpoint.

### 5. Generate a MIDI sequence

The repository includes the selected Exp06 checkpoint. After preparing the polyphonic dataset, run:

```bash
python -m src.generation.polyphonic_generator \
    --checkpoint checkpoints_polyphonic_exp06/best_model.pth \
    --seed-index 0 \
    --num-events 200 \
    --temperature 1.0 \
    --output samples/midi/generated_polyphonic_exp06.mid
```

Generation parameters can be customized:

```bash
python -m src.generation.polyphonic_generator \
    --checkpoint checkpoints_polyphonic_exp06/best_model.pth \
    --seed-index 0 \
    --num-events 200 \
    --temperature 1.0 \
    --output samples/midi/generated_polyphonic_exp06.mid
```

The generator automatically selects CUDA when available and falls back to CPU otherwise.

### 6. Run the tests

```bash
pytest
```

Raw MIDI files, processed datasets, and temporary training artifacts are excluded from version control.

## Future work

Potential improvements include:

- Better calibration of pitch predictions and chord-size estimation.
- More robust handling of repeated notes and autoregressive prediction collapse.
- Evaluation using additional musical structure and sequence-level metrics.
- Training on larger portions of the MAESTRO dataset.
- Experiments with attention-based architectures and alternative sequence models.
- More systematic qualitative evaluation of generated musical passages.

## References

Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C.-Z. A., Dieleman, S., Elsen, E., Engel, J., & Eck, D. (2019). *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset*. International Conference on Learning Representations.

## Author

- **Moises de Araújo Altounian**
- Computer Engineering — University of Brasília (UnB)
