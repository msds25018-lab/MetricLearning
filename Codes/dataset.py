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


def _coerce_samples( # ensures samples are usable without any issues
    data: Union[str, Sequence[Tuple[str, int]], Sequence[Dict[str, Any]]],
    split: str = "train", # using training spllit to make samples to form the base dataset later
    seed: int = 42, 
):
    if isinstance(data, str):
        
        splits = build_splits(data, seed=seed)
        return splits[split], splits["label_map"]

    samples: List[Tuple[str, int]] = []
    
    for item in data:
        
        if isinstance(item, dict):
            path = item.get("path") or item.get("image_path")
            label = item.get("label")
            
        else:
            path, label = item
            
        if path is None or label is None:
            
            raise ValueError("Each sample must contain a valid path and label") # unneeded but somehow fixed error of duplicate samples
        
        samples.append((str(path), int(label)))

    return samples, {}


class BaseDataset(Dataset): # this forms a  usable dataste on which the further 3 dataset (contrastive, triplet, and triplehard) is formed
    # the function utilizes everything from above
    def __init__(
        self,
        data: Union[str, Sequence[Tuple[str, int]], Sequence[Dict[str, Any]]],
        split: str = "train", # training split utilized
        transform=None,
        seed: int = 42,
    ):
        self.samples, self.label_map = _coerce_samples(data, split=split, seed=seed)
        self.transform = transform
        self.seed = seed

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)



'''
class LabeledImageDataset(BaseDataset):
    p
'''


class ContrastiveDataset(Dataset):
    # will return 1 for similar classes and 0 for non sim ilar or different images
    # creates postive and negative pairs
    def __init__(
        self,
        data: Union[str, Sequence[Tuple[str, int]], Sequence[Dict[str, Any]]],
        split: str = "train",
        transform=None,
        seed: int = 42,
        same_prob: float = 0.5,
    ):
        self.samples, self.label_map = _coerce_samples(data, split=split, seed=seed)
        self.transform = transform
        self.seed = seed
        self.same_prob = same_prob

        self.label_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, (_, label) in enumerate(self.samples):
            self.label_to_indices[label].append(idx)

        if len(self.samples) < 2:
            raise ValueError("ContrastiveDataset requires at least 2 samples")
        if len(self.label_to_indices) < 2:
            raise ValueError("ContrastiveDataset requires at least 2 classes")

        self.pairs = self._make_pairs()

    def _make_pairs(self):
        rng = random.Random(self.seed)
        labels = list(self.label_to_indices.keys())

        total_pairs = max(2, len(self.samples) * 2)
        n_same = total_pairs // 2
        n_diff = total_pairs - n_same

        positive_labels = [l for l, idxs in self.label_to_indices.items() if len(idxs) >= 2]
        if not positive_labels:
            positive_labels = labels

        pairs = []
        for _ in range(n_same):
            label = rng.choice(positive_labels)
            idxs = self.label_to_indices[label]
            if len(idxs) >= 2:
                i1, i2 = rng.sample(idxs, 2)
            else:
                i1 = i2 = rng.choice(idxs)
            pairs.append((i1, i2, 1))

        for _ in range(n_diff):
            label1, label2 = rng.sample(labels, 2)
            i1 = rng.choice(self.label_to_indices[label1])
            i2 = rng.choice(self.label_to_indices[label2])
            pairs.append((i1, i2, 0))

        rng.shuffle(pairs)
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i1, i2, target = self.pairs[idx]
        p1, _ = self.samples[i1]
        p2, _ = self.samples[i2]

        img1 = Image.open(p1).convert("RGB")
        img2 = Image.open(p2).convert("RGB")

        if self.transform is not None:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, torch.tensor(target, dtype=torch.float32)


class TripletDataset(Dataset):
    # uses anchor with negative and positive pairs to create a dataset
    def __init__(
        self,
        data: Union[str, Sequence[Tuple[str, int]], Sequence[Dict[str, Any]]],
        split: str = "train",
        transform=None,
        seed: int = 42,
    ):
        self.samples, self.label_map = _coerce_samples(data, split=split, seed=seed)
        self.transform = transform
        self.seed = seed

        self.label_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, (_, label) in enumerate(self.samples):
            self.label_to_indices[label].append(idx)

        if len(self.label_to_indices) < 2:
            raise ValueError("TripletDataset requires at least two classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rng = random.Random(self.seed + idx)
        anchor_path, label = self.samples[idx]

        same_class_indices = self.label_to_indices[label]
        if len(same_class_indices) >= 2:
            pos_idx = idx
            while pos_idx == idx:
                pos_idx = rng.choice(same_class_indices)
        else:
            pos_idx = idx

        other_labels = [l for l in self.label_to_indices.keys() if l != label]
        neg_label = rng.choice(other_labels)
        neg_idx = rng.choice(self.label_to_indices[neg_label])

        pos_path, _ = self.samples[pos_idx]
        neg_path, _ = self.samples[neg_idx]

        anchor = Image.open(anchor_path).convert("RGB")
        positive = Image.open(pos_path).convert("RGB")
        negative = Image.open(neg_path).convert("RGB")

        if self.transform is not None:
            anchor = self.transform(anchor)
            positive = self.transform(positive)
            negative = self.transform(negative)

        return anchor, positive, negative


class BatchBalancer(Sampler):
    # mainly used to ensure no single class dominates in most cases
    # this leads to a better t-SNE graph too
    def __init__(
        self,
        labels: Sequence[int],
        p_classes: int,
        k_samples: int,
        seed: int = 42,
        batches_per_epoch: Optional[int] = None,
    ):
        self.labels = list(labels)
        self.p_classes = int(p_classes)
        self.k_samples = int(k_samples)
        self.seed = int(seed)

        self.labels_set = sorted(set(self.labels))
        if len(self.labels_set) < self.p_classes:
            raise ValueError("p_classes cannot exceed the number of unique labels")

        self.label_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, label in enumerate(self.labels):
            self.label_to_indices[label].append(idx)

        self.batch_size = self.p_classes * self.k_samples
        self.batches_per_epoch = int(batches_per_epoch) if batches_per_epoch is not None else max(1, len(self.labels) // self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed)
        for _ in range(self.batches_per_epoch):
            classes = rng.sample(self.labels_set, self.p_classes)
            batch = []
            for cls in classes:
                indices = self.label_to_indices[cls]
                if len(indices) >= self.k_samples:
                    batch.extend(rng.sample(indices, self.k_samples))
                else:
                    batch.extend(rng.choices(indices, k=self.k_samples))
            yield batch

    def __len__(self):
        return self.batches_per_epoch
