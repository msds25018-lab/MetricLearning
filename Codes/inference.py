# inference file


import os
from typing import List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset import imagenet_transforms
from model import EmbeddingNet
from utils import get_device


INPUT_FOLDER = "input"


def select_model_checkpoint():
    
    print("\nSelect which model to use:") # used to give input options
    
    print("1. Contrastive (Exp-1)")
    print("2. Triplet (Exp-2)")
    print("3. Hard Negative (Exp-3)")

    choice = input("Enter choice (1/2/3): ").strip()

    mapping = { #  maps input to the experiemnt name
        "1": "runs/exp_contrastive/weights/best.pth",
        "2": "runs/exp_triplet/weights/best.pth",
        "3": "runs/exp_hard_negative/weights/best.pth",
    }

    if choice not in mapping: # simple input check
        raise ValueError("Invalid choice.")

    checkpoint_path = mapping[choice]
    print(f"\nUsing checkpoint: {checkpoint_path}\n")

    return checkpoint_path


def get_images_from_folder(folder_path: str) -> List[str]:
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")

    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    image_paths = []
    for file in os.listdir(folder_path):
        if file.lower().endswith(valid_exts):
            image_paths.append(os.path.join(folder_path, file))

    if len(image_paths) == 0:
        raise ValueError("No valid images found in folder!")

    return sorted(image_paths)


class InferenceImageDataset(Dataset):
    
    def __init__(self, image_paths: List[str]):
        self.image_paths = image_paths
        self.transform = imagenet_transforms(train=False)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        image = Image.open(path).convert("RGB")
        return self.transform(image), path


def load_model(checkpoint_path: str, device: torch.device, embedding_dim: int = 128): # checkpoint_path = which experiemnt
    model = EmbeddingNet(embedding_dim=embedding_dim)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    state = checkpoint.get("model_state_dict") or checkpoint.get("model_state")

    if state is None:
        raise KeyError("Checkpoint missing model weights")

    model.load_state_dict(state)
    model.to(device)
    model.eval()

    return model


@torch.no_grad() #implementing for gradients and memory save in pytorch when performing inference


def embed_images(
    checkpoint_path: str,
    image_paths: List[str],
    batch_size: int = 32,
    embedding_dim: int = 128,
    output_path: str = "embeddings/inference_embeddings.npy",
):
    device = get_device()
    model = load_model(checkpoint_path, device, embedding_dim=embedding_dim)

    dataset = InferenceImageDataset(image_paths)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    embeddings = []
    ordered_paths = []

    for images, paths in loader:
        images = images.to(device)
        emb = model(images).cpu()
        embeddings.append(emb)
        ordered_paths.extend(list(paths))

    embeddings = torch.cat(embeddings, dim=0).numpy()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, embeddings)

    return embeddings, ordered_paths


def main():
    checkpoint_path = select_model_checkpoint()
    image_paths = get_images_from_folder(INPUT_FOLDER)

    print(f"Found {len(image_paths)} images\n")

    embeddings, paths = embed_images(
        checkpoint_path=checkpoint_path,
        image_paths=image_paths,
    )

    print("Saved embeddings to: embeddings/inference_embeddings.npy")

    for path in paths:
        print(path)
    
    emb = np.load("embeddings/inference_embeddings.npy")

    print("Shape:", emb.shape)
    print("First embedding:", emb[0][:10])  # 0 to 10 values of embeddings, shows shape to see embeddings were geenrated correectly


if __name__ == "__main__":
    main()