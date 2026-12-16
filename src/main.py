"""Command-line entry point for NSynth MusicConRec probing."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml


INSTRUMENT_FAMILIES = [
    "bass", "brass", "flute", "guitar", "keyboard", "mallet",
    "organ", "reed", "string", "synth_lead", "vocal",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument("--task", choices=["pitch", "instrument_family"])
    parser.add_argument("--probe", choices=["audio", "audio_projected", "both"])
    parser.add_argument("--variant", choices=["without_chord_beat", "with_chord_beat"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", help="Override device (auto, cpu, cuda, cuda:0, ...)")
    parser.add_argument("--no-cache", action="store_true", help="Re-extract all embeddings")
    return parser.parse_args()


def main():
    args = parse_args()
    import torch
    from torch.utils.data import DataLoader
    from .dataset import NSynthDataset, find_split
    from .features import extract_split, build_features
    from .models import load_musicconrec
    from .train import set_seed, train_probe

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    task = args.task or config.get("task", "pitch")
    if task not in ("pitch", "instrument_family"):
        raise ValueError(f"Unknown task: {task}")
    config["task"] = task
    if task == "instrument_family":
        config["probe"]["num_classes"] = len(INSTRUMENT_FAMILIES)
        config["probe"]["label_offset"] = 0
    else:
        config["probe"]["label_offset"] = int(config["probe"]["pitch_label_offset"])
    if args.probe is not None:
        config["probe"]["probe_inputs"] = args.probe
    if args.variant is not None:
        config["model"]["experiment_variant"] = args.variant
    if args.epochs is not None:
        config["probe"]["epochs"] = args.epochs
    if args.device is not None:
        config["device"] = args.device
    if args.no_cache:
        config["results"]["cache_features"] = False

    set_seed(int(config["seed"]))
    device_name = config.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    print(f"Device: {device}")

    data = config["dataset"]
    dataset_root = (config_path.parent / data["root"]).resolve()
    results_root = (config_path.parent / config["results"]["root"]).resolve()
    selection = config["probe"]["probe_inputs"]
    if selection not in ("audio", "audio_projected", "both"):
        raise ValueError(f"Unsupported probe mode: {selection}")
    modes = ["audio", "audio_projected"] if selection == "both" else [selection]

    datasets = {
        split: NSynthDataset(find_split(dataset_root, split),
                             data["sample_rate"], data["duration_seconds"])
        for split in ("train", "valid", "test")
    }
    print("Split sizes:", {name: len(ds) for name, ds in datasets.items()})

    backbone, subfolder, revision = load_musicconrec(config, device)
    print(f"Model: {config['model']['model_id']} / {subfolder}")
    parts = {}
    for split, dataset in datasets.items():
        loader = DataLoader(dataset, batch_size=int(data["batch_size"]),
                            shuffle=False, num_workers=int(data["num_workers"]),
                            pin_memory=device.type == "cuda")
        embeddings, cached_pitches = extract_split(
            backbone, loader, split, config, device,
            results_root / "feature_cache", subfolder, revision,
            need_projected="audio_projected" in modes,
            use_cache=config["results"]["cache_features"],
        )
        # Extraction and cache rows follow dataset.keys (shuffle=False).
        # Keep the cache format unchanged so pitch experiments are reusable.
        if task == "instrument_family":
            expected_pitches = torch.tensor(
                [dataset.metadata[key]["pitch"] for key in dataset.keys],
                dtype=torch.long,
            )
            if not torch.equal(cached_pitches, expected_pitches):
                raise ValueError(f"Mismatched cache labels for {split}; rerun with --no-cache.")
            targets = torch.tensor(
                [dataset.metadata[key]["instrument_family"] for key in dataset.keys],
                dtype=torch.long,
            )
        else:
            targets = cached_pitches
        parts[split] = (embeddings, targets)
    # No backbone parameters participate in probe training.
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    variant = config["model"]["experiment_variant"]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = results_root / task / variant / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    run_metadata = {
        "task": task,
        "class_names": INSTRUMENT_FAMILIES if task == "instrument_family" else [
            str(i) for i in range(
                config["probe"]["label_offset"],
                config["probe"]["label_offset"] + int(config["probe"]["num_classes"]),
            )
        ],
        "model_id": config["model"]["model_id"],
        "model_subfolder": subfolder,
        "model_revision": revision,
        "experiment_variant": variant,
        "device": str(device),
        "config": config,
        "run_id": run_id,
    }

    summary = {}
    for mode in modes:
        splits = {
            split: (build_features(embeddings, mode, config["model"]["normalize_embeddings"]), labels)
            for split, (embeddings, labels) in parts.items()
        }
        summary[mode] = train_probe(mode, splits, config, device,
                                    run_dir / mode, run_metadata)
        del splits

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"All results: {run_dir}")


if __name__ == "__main__":
    main()
