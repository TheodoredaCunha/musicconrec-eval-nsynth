"""CPU smoke test; no access to NSynth or Hugging Face is required."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

HAS_DEPS = all(importlib.util.find_spec(x) is not None
               for x in ("torch", "torchaudio", "soundfile", "tqdm"))


@unittest.skipUnless(HAS_DEPS, "Install the project's PyTorch/audio dependencies.")
class PipelineTest(unittest.TestCase):
    def test_two_probes(self):
        import numpy as np
        import soundfile as sf
        import torch
        import yaml
        from torch.utils.data import DataLoader
        from src.dataset import NSynthDataset
        from src.features import build_features, extract_split, get_embedding
        from src.train import train_probe

        class DummyEncoder(torch.nn.Module):
            def forward(self, x):
                value = x.mean(dim=2)
                return {"audio_embedding": value.repeat(1, 128),
                        "projected_embedding": (value + 0.1).repeat(1, 128)}

        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
        config["probe"].update(num_classes=3, epochs=1, batch_size=3)
        cpu = torch.device("cpu")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = DummyEncoder()
            parts = {}
            for split in ("train", "valid", "test"):
                folder = root / split
                (folder / "audio").mkdir(parents=True)
                meta = {}
                for i in range(6):
                    note = f"note-{i}"
                    meta[note] = dict(pitch=9 + i % 3, velocity=100,
                                      instrument_family=0, instrument=0)
                    sf.write(folder / "audio" / f"{note}.wav",
                             np.full(160, 0.1 * (i % 3), dtype=np.float32), 16000)
                (folder / "examples.json").write_text(json.dumps(meta))
                ds = NSynthDataset(folder, duration=0.02)
                self.assertEqual(ds[0]["audio"].shape, (320,))
                loader = DataLoader(ds, batch_size=3)
                kwargs = dict(backbone=model, loader=loader, split=split, config=config,
                              device=cpu, cache_dir=root / "cache", subfolder="dummy",
                              revision="v1", need_projected=True)
                parts[split] = extract_split(**kwargs)
                cached, labels = extract_split(**kwargs)
                self.assertTrue(torch.equal(cached["audio"], parts[split][0]["audio"]))
                self.assertTrue(torch.equal(labels, parts[split][1]))

            with self.assertRaises(KeyError):
                get_embedding({}, "projected_embedding", 2, 128)

            for mode, expected_dim in (("audio", 128), ("audio_projected", 256)):
                splits = {name: (build_features(emb, mode), labels)
                          for name, (emb, labels) in parts.items()}
                self.assertEqual(splits["train"][0].shape, (6, expected_dim))
                if mode == "audio_projected":
                    self.assertTrue(torch.equal(splits["train"][0][:, :128], parts["train"][0]["audio"]))
                    self.assertTrue(torch.equal(splits["train"][0][:, 128:], parts["train"][0]["projected"]))
                output = root / mode
                metrics = train_probe(mode, splits, config, cpu, output, {})
                self.assertEqual(metrics["input_dim"], expected_dim)
                self.assertTrue(0 <= metrics["test_accuracy"] <= 1)
                self.assertTrue((output / "probe_best.pt").is_file())
                self.assertTrue((output / "confusion_matrix.png").is_file())


if __name__ == "__main__":
    unittest.main()
