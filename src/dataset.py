"""NSynth JSON/WAV dataset and fixed-length audio preprocessing."""
import hashlib
import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset


def find_split(root, split):
    root = Path(root)
    name = f"nsynth-{split}"
    for path in (root / name, root / f"{name}.jsonwav" / name,
                 root / f"{name}.jsonwav"):
        if (path / "examples.json").is_file() and (path / "audio").is_dir():
            return path
    raise FileNotFoundError(
        f"Missing {name}: expected {root / name / 'examples.json'} "
        f"and {root / name / 'audio'}. See dataset/README.md."
    )


class NSynthDataset(Dataset):
    def __init__(self, root_dir, sample_rate=16000, duration=4.0):
        self.root_dir = Path(root_dir)
        self.audio_dir = self.root_dir / "audio"
        self.sample_rate = int(sample_rate)
        self.num_samples = int(self.sample_rate * duration)
        if self.sample_rate <= 0 or self.num_samples <= 0:
            raise ValueError("Sample rate and duration must be positive.")
        raw_metadata = (self.root_dir / "examples.json").read_bytes()
        self.metadata = json.loads(raw_metadata)
        self.metadata_hash = hashlib.sha256(raw_metadata).hexdigest()
        self.keys = list(self.metadata)
        if not self.keys:
            raise ValueError(f"Empty dataset split: {self.root_dir}")
        self.resamplers = {}

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        meta = self.metadata[key]
        # SoundFile reads WAV directly without depending on TorchCodec.
        samples, original_sr = sf.read(
            self.audio_dir / f"{key}.wav", dtype="float32", always_2d=True
        )
        waveform = torch.from_numpy(samples).mean(dim=1)
        if original_sr != self.sample_rate:
            if original_sr not in self.resamplers:
                self.resamplers[original_sr] = torchaudio.transforms.Resample(
                    original_sr, self.sample_rate
                )
            waveform = self.resamplers[original_sr](waveform)

        waveform = waveform[:self.num_samples]
        if waveform.numel() < self.num_samples:
            waveform = torch.nn.functional.pad(
                waveform, (0, self.num_samples - waveform.numel())
            )
        return {
            "audio": waveform,
            "pitch": torch.tensor(meta["pitch"], dtype=torch.long),
            "velocity": torch.tensor(meta["velocity"], dtype=torch.long),
            "instrument_family": torch.tensor(meta["instrument_family"], dtype=torch.long),
            "instrument": torch.tensor(meta["instrument"], dtype=torch.long),
            "note": key,
        }
