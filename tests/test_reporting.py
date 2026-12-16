import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src.reporting import save_results


class ReportingTest(unittest.TestCase):
    def test_files_and_accuracy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            history = [
                dict(epoch=1, train_loss=1.2, train_accuracy=0.5,
                     valid_loss=1.0, valid_accuracy=0.75),
                dict(epoch=2, train_loss=0.8, train_accuracy=0.75,
                     valid_loss=1.1, valid_accuracy=0.5),
            ]
            test = dict(labels=np.array([0, 1, 2, 2]),
                        predictions=np.array([0, 1, 1, 2]),
                        loss=0.6, accuracy=0.75)
            metadata = dict(feature_mode="audio", input_dim=128,
                            best_epoch=1, best_valid_accuracy=0.75)
            save_results(root, history, test, metadata, 9, 4)
            for name in ("training_curves.png", "confusion_matrix.png", "metrics.txt",
                         "metrics.json", "history.json", "history.csv", "confusion_matrix.csv"):
                self.assertGreater((root / name).stat().st_size, 0)
            self.assertEqual(json.loads((root / "metrics.json").read_text())["test_accuracy"], 0.75)
            self.assertIn("Test accuracy: 75.00%", (root / "metrics.txt").read_text())


if __name__ == "__main__":
    unittest.main()
