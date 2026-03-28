import json
import os
import random
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = False) -> None: # used to determine seed and help with gpu suage
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic: # CUDA checks
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device: Optional[str] = None) -> torch.device: # ensure gpu is being used, withotu gpu the training was too slow
    if device is not None:
        return torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(batch: Any, device: torch.device): # utilizes gpu for the tensors
    
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(x, device) for x in batch)
    
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    
    
    return batch


def save_checkpoint(state: Dict[str, Any], path: str) -> None: # make directory to save checkpoints and point the checkpoints during runtime towards this dfirectory to be saved
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint( # a hard coded  checkpouit loader with checks to ensure to error occurs during runtime
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: Optional[str | torch.device] = None,
) -> Dict[str, Any]:
    
    checkpoint = torch.load(path, map_location=map_location)

    model_state = checkpoint.get("model_state_dict") or checkpoint.get("model_state")
    
    if model_state is None:
        raise KeyError("Checkpoint missing model_state_dict/model_state")
    
    model.load_state_dict(model_state)

    if optimizer is not None: # optimizer checks to ensure run
        opt_state = checkpoint.get("optimizer_state_dict") or checkpoint.get("optimizer_state")
        
        if opt_state is not None: #nested if
            optimizer.load_state_dict(opt_state)

    if scheduler is not None: # no shceduler workarounds
        sch_state = checkpoint.get("scheduler_state_dict") or checkpoint.get("scheduler_state")
        
        if sch_state is not None: #njested if
            scheduler.load_state_dict(sch_state)

    return checkpoint


class EarlyStopping: # since pytorch doesnt have early stopping built in we use a helper function

    def __init__(self, patience: int = 2, mode: str = "max", delta: float = 0.0):
        
        self.patience = int(patience)
        self.mode = mode
        self.delta = float(delta)
        self.best = None
        self.counter = 0

        if mode not in {"max", "min"}:
            raise ValueError("mode must be 'max' or 'min'")

    def is_improved(self, metric: float) -> bool:
        
        if self.best is None:
            return True
        
        if self.mode == "max":
            return metric > self.best + self.delta
        
        
        return metric < self.best - self.delta #is_improved function end

    def step(self, metric: float) -> bool:
        
        if self.is_improved(metric):
            self.best = metric # metric here used will be validation loss, or loss in general
            self.counter = 0
            return False

        self.counter += 1
        return self.counter >= self.patience


def pairwise_distance(embeddings: torch.Tensor, squared: bool = False, eps: float = 1e-12) -> torch.Tensor: 
    # pariwise distance for similarity, sperate implementation for less messy
    
    dist = torch.cdist(embeddings, embeddings, p=2)
    if squared:
        dist = dist.pow(2)
    return dist.clamp_min(eps)


def save_json(path: str, data: Dict[str, Any]) -> None: # saves json of label_map
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
