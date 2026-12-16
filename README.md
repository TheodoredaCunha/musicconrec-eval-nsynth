# MusicConRec — NSynth Pitch Probing

Standalone Python version of `evaluate-musicconrec-on-nsynth.ipynb`. It trains
pitch-classification probes on frozen MusicConRec embeddings.

## Project structure

```text
nsynth_pitch_probe/
├── dataset/
│   ├── nsynth-train/          # You supply this
│   ├── nsynth-valid/          # You supply this
│   └── nsynth-test/           # You supply this
├── training_results/         # Created outputs and cached embeddings
├── src/
│   ├── dataset.py            # NSynth audio and labels
│   ├── models.py             # MusicConRec loader and configurable MLP
│   ├── features.py           # Frozen embedding extraction, caching, concatenation
│   ├── train.py              # Train, validate and test
│   ├── reporting.py          # Graphs, metrics, confusion matrices
│   └── main.py               # Experiment orchestration
├── tests/                    # Synthetic smoke tests
├── config.yaml               # Hyperparameters and checkpoint selection
├── train.py                  # Command-line entry point
└── requirements.txt
```

## 1. Add NSynth

Extract the NSynth **JSON/WAV** dataset splits into `dataset/`.

```text
dataset/
├── nsynth-train/
│   ├── examples.json
│   └── audio/
│       └── *.wav
├── nsynth-valid/
│   ├── examples.json
│   └── audio/
└── nsynth-test/
    ├── examples.json
    └── audio/
```

Archive wrapper paths such as `dataset/nsynth-train.jsonwav/nsynth-train/`
are also accepted. NSynth is not bundled in this download.

## 2. Install dependencies

Python 3.10–3.12 is recommended. Open a terminal in the extracted
`nsynth_pitch_probe` folder.

```bash
python -m venv .venv
```

Activate it (choose your operating system):

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For GPU training, install the matching CUDA-enabled PyTorch and TorchAudio
versions for your machine before the other requirements. Use the installation
selector at https://pytorch.org/get-started/locally/ . Both packages must have
compatible versions. The pipeline automatically uses CUDA if available; otherwise
CPU. Extraction over full NSynth may take substantial time and disk space.

If your MusicConRec repository requires authentication, run `hf auth login`
(or `huggingface-cli login` for older versions) or set the `HF_TOKEN` environment
variable. Never put your token into the YAML or commit it. The original notebook
uses `trust_remote_code=True`; only enable this for a model repository whose
Python code you trust. Pin `model.revision` to your checkpoint's commit for
reproducibility. Install any additional dependencies required by your custom
MusicConRec model if its loader reports missing imports.

## 3. Run experiments

The default run matches the original notebook (audio-only input, without
chord-beat checkpoint, 20 epochs):

```bash
python train.py
```

| Probe mode | Input | Architecture |
|---|---|---|
| `audio` | Audio embedding (128-D) | 128 → 64 → 112 |
| `audio_projected` | Concatenated audio + projected embedding (256-D) | 256 → 64 → 112 |

Both modes use ReLU, cross-entropy and Adam. They train independent classifiers.
Only the probe receives gradients.

```bash
# Experiment 1: audio only
python train.py --probe audio --variant without_chord_beat

# Audio-only using the with-chord-beat checkpoint
python train.py --probe audio --variant with_chord_beat

# Experiment 2: concatenated embeddings (requires projected output)
python train.py --probe audio_projected --variant with_chord_beat

# Run both probes on the SAME backbone for a controlled comparison
python train.py --probe both --variant with_chord_beat

# Quick initial check (still extracts the configured dataset splits)
python train.py --epochs 1 --probe audio

# Re-extract embeddings rather than reading/writing the feature cache
python train.py --no-cache
```

All settings can also be edited directly in `config.yaml` or overridden
with `--config path/to/your-config.yaml`. Dataset and results paths are relative
to that config file. Run `python train.py --help` for command-line arguments.

### MusicConRec settings

The notebook supplies these subfolders of `theodoredc/MusicConRec`:

- `without_chord_beat/reconstruction_best`
- `with_chord_beat/stage2_best`

The notebook confirms the `audio_embedding` output key, but does not establish
the name or availability of the projected output. The configuration assumes
`projected_embedding`. Change `model.projected_embedding_key` if your custom
model returns a differently named tensor. The program checks each tensor's
shape and stops with the available output keys if an embedding is missing.
It does not invent projected vectors or substitute audio vectors for them.

The original extraction function accepted `normalize=True` but did not
actually normalize the embeddings. Therefore, raw embeddings are used by
default. Set `model.normalize_embeddings: true` to apply L2 normalization
independently to each 128-dimensional component before concatenating.

### Data and training details

- Mono, 16 kHz, four seconds (truncate or zero-pad).
- MIDI pitch labels use the original notebook mapping `pitch - 9`, with
  112 output classes. The labels are checked before training.
- Default probe: 64 hidden units, 20 epochs, learning rate 0.001,
  weight decay 0.0001, batch size 32, seed 42.
- Each epoch reports train and validation loss/accuracy. Best validation
  accuracy selects the checkpoint (lower validation loss breaks ties).
  Test metrics and confusion matrices are computed after selection.
- With `--probe both`, the frozen model extracts both components in the
  same forward pass. Raw embeddings are kept on CPU and optionally cached
  under `training_results/feature_cache/`. Training does not run the
  audio encoder again each epoch.
- Cache keys include checkpoint, selected revision (where available),
  output keys, split metadata digest and preprocessing settings.
  Delete the cache or use `--no-cache` after changing WAV files without
  updating metadata, or replacing model weights/code under an unchanged revision.
  A later 256-D run may extract again if only audio embeddings were cached.
  Keep several hundred MB free for full-dataset features and more if running
  multiple checkpoints.

## 4. Results

Every run receives a timestamped directory, preventing previous runs from
being overwritten:

```text
training_results/
├── feature_cache/
└── with_chord_beat/
    └── <run_timestamp>/
        ├── config.yaml
        ├── summary.json
        ├── audio/
        │   ├── training_curves.png
        │   ├── confusion_matrix.png
        │   ├── confusion_matrix.csv
        │   ├── metrics.txt
        │   ├── metrics.json
        │   ├── history.json
        │   ├── history.csv
        │   └── probe_best.pt
        └── audio_projected/
            └── ... (same files)
```

The example above shows the output layout for a two-probe run. The files are
generated by training, not shipped as placeholder results.

- `training_curves.png`: training/validation loss and accuracy across epochs,
  with the best epoch marked.
- `confusion_matrix.png`: test sample counts, labeled with MIDI pitches.
  The CSV contains every configured pitch class.
- `metrics.txt`: best validation accuracy, test accuracy/loss, precision,
  recall, F1 scores, class support and run configuration.
- `metrics.json`, `history.json`, `history.csv`: machine-readable metrics
  and learning curves.
- `probe_best.pt`: best probe state dictionary and metadata for reconstruction.

To reload a saved probe:

```python
import torch
from src.models import PitchProbe

saved = torch.load("path/to/probe_best.pt", map_location="cpu", weights_only=True)
meta = saved["metadata"]
probe = PitchProbe(meta["input_dim"], meta["hidden_dim"], meta["num_classes"])
probe.load_state_dict(saved["probe_state_dict"])
probe.eval()
# Pass an embedding constructed in the same way as the training run.
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The synthetic smoke test uses short, generated WAV files and a dummy backbone,
so it checks the workflow without downloading MusicConRec or NSynth. It does
not estimate real NSynth accuracy. Real evaluation requires your dataset and
checkpoint, which are not included in the project.
