import json
import os
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import BaseDataset, imagenet_transforms
from model import EmbeddingNet
from utils import get_device


def load_model(checkpoint_path: str, device: torch.device, embedding_dim: int = 128):
    
    model = EmbeddingNet(embedding_dim=embedding_dim)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model_state = checkpoint.get("model_state_dict") or checkpoint.get("model_state")
    if model_state is None:
        raise KeyError("Checkpoint missing model_state_dict/model_state")

    model.load_state_dict(model_state)
    model.to(device)
    model.eval()
    return model, checkpoint


@torch.no_grad() # HELPS WITH MEMORY USAGE

def compute_embeddings(model, loader, device: torch.device):
    
    all_embeddings = []
    all_labels = []
    all_paths = []

    for batch in loader:
        if len(batch) == 2:
            images, labels = batch
            paths = None
        else:
            images, labels, paths = batch

        images = images.to(device, non_blocking=True)
        
        emb = model(images).detach().cpu()
        
        all_embeddings.append(emb)
        all_labels.append(labels.cpu())
        
        if paths is not None:
            all_paths.extend(list(paths))

    embeddings = torch.cat(all_embeddings, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    
    return embeddings, labels, all_paths


def save_split_embeddings(
    checkpoint_path: str,
    dataset_root: str,
    split: str = "test",
    batch_size: int = 64,
    save_dir: str = "embeddings",
    embedding_dim: int = 128,
    seed: int = 42,
    num_workers: int = 4,
):
    os.makedirs(save_dir, exist_ok=True)
    
    device = get_device()
    model, checkpoint = load_model(checkpoint_path, device=device, embedding_dim=embedding_dim)

    dataset = BaseDataset(dataset_root, split=split, transform=imagenet_transforms(train=False), seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    embeddings, labels, _ = compute_embeddings(model, loader, device)

    emb_path = os.path.join(save_dir, f"{split}_embeddings.npy")
    label_path = os.path.join(save_dir, f"{split}_labels.npy")
    
    np.save(emb_path, embeddings)
    np.save(label_path, labels)

    metadata = {
        "checkpoint": os.path.basename(checkpoint_path),
        "checkpoint_path": checkpoint_path,
        "split": split,
        "num_samples": int(len(labels)),
        "embedding_dim": int(embeddings.shape[1]),
    }
    if "config" in checkpoint:
        metadata["config"] = checkpoint["config"]

    meta_path = os.path.join(save_dir, f"{split}_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return emb_path, label_path, meta_path


def save_all_splits(
    checkpoint_path: str,
    dataset_root: str,
    batch_size: int = 64,
    save_dir: str = "embeddings",
    embedding_dim: int = 128,
    seed: int = 42,
    num_workers: int = 4,
):
    outputs = {}
    for split in ("train", "val", "test"):
        outputs[split] = save_split_embeddings(
            checkpoint_path=checkpoint_path,
            dataset_root=dataset_root,
            split=split,
            batch_size=batch_size,
            save_dir=save_dir,
            embedding_dim=embedding_dim,
            seed=seed,
            num_workers=num_workers,
        )
    return outputs


if __name__ == "__main__":
    CHECKPOINT = "weights/best.pth"
    DATASET_ROOT = "CaltechDataset"
    save_all_splits(CHECKPOINT, DATASET_ROOT)
