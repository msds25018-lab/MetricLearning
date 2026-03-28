# retrieval.py
import json
import os
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.manifold import TSNE

from utils import pairwise_distance, save_json


def recall_at_k(
    
    embeddings: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    ks: Sequence[int] = (1, 5, 10), # recal at k, where k = 1, 5 and 10, iteratively go through k
) -> Dict[int, float]:
    
    
    if not torch.is_tensor(embeddings):
        embeddings = torch.tensor(embeddings, dtype=torch.float32)
        
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels)

    embeddings = embeddings.float()
    
    labels = labels.view(-1)

    dist = pairwise_distance(embeddings, squared=False)
    
    n = embeddings.size(0)

    results: Dict[int, float] = {}
    for k in ks:
        
        correct = 0
        
        k_eff = min(int(k), max(1, n - 1))
        
        for i in range(n):
            row = dist[i].clone()
            row[i] = float("inf")
            nn_idx = torch.topk(row, k_eff, largest=False).indices
            if (labels[nn_idx] == labels[i]).any():
                correct += 1
        results[int(k)] = correct / float(n)
        
        
    return results


def plot_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str,
    save_path: str,
    perplexity: int = 30,
) -> None:
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    n = len(embeddings)
    perp = max(2, min(perplexity, max(2, n - 1)))

    tsne = TSNE(n_components=2, perplexity=perp, init="pca", random_state=42)
    reduced = tsne.fit_transform(embeddings)

    plt.figure(figsize=(10, 10))
    for label in np.unique(labels):
        mask = labels == label
        plt.scatter(reduced[mask, 0], reduced[mask, 1], s=12, label=str(label))
        
        
    plt.legend(markerscale=1.5, fontsize=8, ncol=2)
    
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    
    plt.close()


def _load_image(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


def show_retrieval(
    query_idx: int,
    embeddings: np.ndarray,
    images: Sequence[str | Image.Image],
    labels: np.ndarray,
    k: int = 5,
    save_path: str | None = None,
) -> Image.Image:
    
    query_emb = embeddings[query_idx:query_idx + 1]
    dists = np.linalg.norm(embeddings - query_emb, axis=1)
    dists[query_idx] = np.inf
    topk_idx = np.argsort(dists)[:k]

    query_label = labels[query_idx]
    selected = [query_idx] + list(topk_idx)

    loaded = [_load_image(images[i]) for i in selected]
    
    widths, heights = zip(*(img.size for img in loaded))
    
    margin_top = 22
    
    total_w = sum(widths)
    total_h = max(heights) + margin_top

    grid = Image.new("RGB", (total_w, total_h), color=(255, 255, 255))
    
    draw = ImageDraw.Draw(grid)
    
    font = ImageFont.load_default()

    x = 0
    for idx, img in zip(selected, loaded):
        
        grid.paste(img, (x, margin_top))
        
        is_correct = labels[idx] == query_label
        color = (0, 180, 0) if is_correct else (200, 0, 0)
        
        draw.rectangle([x, 0, x + img.width, margin_top - 1], fill=color)
        
        draw.text((x + 4, 4), f"{labels[idx]}", fill=(255, 255, 255), font=font)
        x += img.width

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        grid.save(save_path)

    return grid


def generate_retrieval_grids(
    embeddings: np.ndarray,
    labels: np.ndarray,
    image_paths: Sequence[str],
    mode: str,
    save_dir: str,
    num_queries: int = 10,
    k: int = 5,
) -> List[str]:
    
    
    os.makedirs(save_dir, exist_ok=True)
    
    rng = np.random.default_rng(42)
    
    
    indices = rng.choice(len(embeddings), size=min(num_queries, len(embeddings)), replace=False).tolist()

    saved = []
    
    for idx in indices:
        
        save_path = os.path.join(save_dir, f"retrieval_{mode}_{idx}.png")
        
        show_retrieval(idx, embeddings, image_paths, labels, k=k, save_path=save_path)
        saved.append(save_path)
        
    return saved


def save_recall_results(results_by_mode: Dict[str, Dict[int, float]], save_path: str) -> None:
    serializable = {mode: {str(k): float(v) for k, v in metrics.items()} for mode, metrics in results_by_mode.items()}
    save_json(save_path, serializable)
