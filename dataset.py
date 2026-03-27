import os
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp") 
#using all possible image extensions becasue even when the files were .jpg it gave errors like file format not supported
#and similar issues, but using all the extensions fixed it

def imagenet_transforms(train: bool = True): # since we are using a resnet50 model, imagenet_transforms are required to properly preprocess the images
    #transforms uses data augmentation methods, which are used below
    
    if train:
        return transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BILINEAR),
            transforms.RandomResizedCrop(224), # crops images to 224x224 pixels
            transforms.RandomHorizontalFlip(), #horizontally flip
            transforms.ToTensor(), # into pytorch tensor
            transforms.Normalize(mean=[0.485, 0.456, 0.406], #normalizing with standard mean and std arguements
                                 std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(256, interpolation=InterpolationMode.BILINEAR), #applies interpolation on missing pixels
        transforms.CenterCrop(224), 
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def _is_image_file(name: str) -> bool:
    return name.lower().endswith(IMG_EXTS)  # lowering all the extension characetrs to solve file format issues


def _scan_root(root: str) -> Tuple[List[Tuple[str, int]], Dict[str, int]]: 
    # this function is neccesary to convert the folde rnames into labels, since the labels are the subfolders in the dataset
    # different checks are implmented to make sure properl labels and images are detected
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset root not found: {root}") 

    samples: List[Tuple[str, int]] = []  # samples with integers
    label_map: Dict[str, int] = {} # labels mapping from folders data

    class_names = [d for d in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, d))]
    if not class_names:
        raise ValueError(f"No class folders found in: {root}")

    for idx, cls_name in enumerate(class_names):
        cls_path = os.path.join(root, cls_name)
        label_map[cls_name] = idx # this is the labels
        for fname in sorted(os.listdir(cls_path)):
            if _is_image_file(fname):  #function is used to ensure file extensions are read correctly
                samples.append((os.path.join(cls_path, fname), idx))

    if not samples:
        raise ValueError(f"No image files found in: {root}")

    return samples, label_map #


def build_splits(
    dataset_root: str,
    seed: int = 42, # this seed is used for randomizer and image randomization
    split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15), # tuple of split percentages/ratios for easier usage
):
    if len(split_ratios) != 3:
        raise ValueError("split_ratios must contain train/val/test ratios") # at times val loss was zero, this is to make sure the data is split properly

    total = sum(split_ratios)
    '''
    if total <= 0:
        raise ValueError("split_ratios must sum to a positive value") # 
    '''

    train_r, val_r, test_r = (r / total for r in split_ratios) # splitting according to ratios

    samples, label_map = _scan_root(dataset_root) # obtaining samples and labels from dataset
    
    rng = random.Random(seed) #used for image shuffling

    by_class: Dict[int, List[str]] = defaultdict(list)
    for path, label in samples:
        by_class[label].append(path)


# below are creation of split lists
    train_split: List[Tuple[str, int]] = [] 
    val_split: List[Tuple[str, int]] = []
    test_split: List[Tuple[str, int]] = []

# the checks below are to ensure no problems 

    for label, paths in by_class.items():
        paths = list(paths)
        rng.shuffle(paths) # rng from above used here

        n = len(paths)
        n_train = max(1, int(n * train_r))
        n_val = max(1, int(n * val_r)) if n >= 3 else 0

        if n_train + n_val >= n:
            n_train = max(1, min(n - 2, n_train)) if n >= 3 else max(1, n_train)
            n_val = max(1, min(n - n_train - 1, n_val)) if n >= 3 else 0

        train_split.extend((p, label) for p in paths[:n_train])
        val_split.extend((p, label) for p in paths[n_train:n_train + n_val])
        test_split.extend((p, label) for p in paths[n_train + n_val:])

    if not val_split:
        val_split = train_split[: max(1, len(train_split) // 10)]
    if not test_split:
        test_split = train_split[-max(1, len(train_split) // 10):]

    return {"train": train_split, "val": val_split, "test": test_split, "label_map": label_map} # splitted data with respective labels

