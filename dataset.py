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
