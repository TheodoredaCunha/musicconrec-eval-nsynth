"""Extract raw embedding tensors once and share them between probe experiments."""
import hashlib
import json
import os
from pathlib import Path
from collections.abc import Mapping

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm


def get_embedding(outputs, key, batch_size, dim):
    value = outputs.get(key) if isinstance(outputs, Mapping) else getattr(outputs, key, None)
    if value is None:
        keys = list(outputs.keys()) if hasattr(outputs, "keys") else []
        raise KeyError(
            f"MusicConRec did not return {key!r}. Output keys: {keys}. "
            "Check the embedding keys and model variant in config.yaml. "
            "For a checkpoint without projected embeddings, use --probe audio."
        )
    if not torch.is_tensor(value) or tuple(value.shape) != (batch_size, dim):
        raise ValueError(
            f"Expected {key!r} to have shape ({batch_size}, {dim}), "
            f"got {getattr(value, 'shape', type(value))}."
        )
    return value


def build_features(embeddings, mode, normalize=False):
    audio = embeddings["audio"]
    if normalize:
        audio = F.normalize(audio, p=2, dim=1)
    if mode == "audio":
        return audio
    if mode == "audio_projected":
        projected = embeddings["projected"]
        if normalize:
            projected = F.normalize(projected, p=2, dim=1)
        return torch.cat((audio, projected), dim=1)
    raise ValueError(f"Unknown probe mode: {mode}")


def extract_split(backbone, loader, split, config, device, cache_dir,
                  subfolder, revision, need_projected=False, use_cache=True):
    settings = config["model"]
    dim = int(settings["embedding_dim"])
    roles = {"audio": settings["audio_embedding_key"]}
    if need_projected:
        roles["projected"] = settings["projected_embedding_key"]

    ds = loader.dataset
    identity = {
        "schema": 1,
        "model": settings["model_id"],
        "subfolder": subfolder,
        "revision": revision,
        "dataset": str(ds.root_dir.resolve()),
        "metadata_sha256": ds.metadata_hash,
        "sample_rate": ds.sample_rate,
        "samples": ds.num_samples,
        "audio_key": settings["audio_embedding_key"],
        "projected_key": settings["projected_embedding_key"],
        "dim": dim,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    cache_file = Path(cache_dir) / f"{split}_{digest}.pt"

    if use_cache and cache_file.is_file():
        cached = torch.load(cache_file, map_location="cpu", weights_only=True)
        labels = cached["labels"]
        embeddings = cached["embeddings"]
        if (labels.shape == (len(ds),) and
                all(k in embeddings and embeddings[k].shape == (len(ds), dim)
                    for k in roles)):
            print(f"Using cached {split} embeddings: {cache_file.name}")
            return embeddings, labels

    batches = {role: [] for role in roles}
    pitch_batches = []
    backbone.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting {split}"):
            audio = batch["audio"].to(device, non_blocking=True).unsqueeze(1)
            outputs = backbone(audio)
            for role, key in roles.items():
                tensor = get_embedding(outputs, key, audio.shape[0], dim)
                batches[role].append(tensor.detach().to(device="cpu", dtype=torch.float32))
            pitch_batches.append(batch["pitch"].long().cpu())

    embeddings = {role: torch.cat(parts, dim=0) for role, parts in batches.items()}
    labels = torch.cat(pitch_batches)
    if use_cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        temp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        try:
            torch.save({"embeddings": embeddings, "labels": labels}, temp)
            temp.replace(cache_file)
        finally:
            temp.unlink(missing_ok=True)
    return embeddings, labels
