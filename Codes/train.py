import gc
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import (
    BatchBalancer,
    BaseDataset,
    ContrastiveDataset,
    TripletDataset,
    build_splits,
    imagenet_transforms,
)
from loss import ContrastiveLoss, TripletLoss, batch_hard_mining
from model import EmbeddingNet
from retrieval import generate_retrieval_grids, plot_tsne, recall_at_k, save_recall_results
from save_embeddings import compute_embeddings, save_all_splits
from utils import EarlyStopping, get_device, save_checkpoint, save_json, set_seed

#--- Above has all the other python files and neccessary training and evaluation metric generation libraries imported

@dataclass  # the main files replace some of the conigurations below if stated, voerall this was still sued to prevent errors
class TrainConfig:
    dataset_root: str
    experiment_name: str
    mode: str  # this represents which experiment to use
    seed: int = 42
    batch_size: int = 32
    epochs: int = 10
    lr: float = 1e-3
    embedding_dim: int = 128
    patience: int = 2
    num_workers: int = 4
    weight_decay: float = 0.0
    p_classes: int = 8
    k_samples: int = 4
    margin_contrastive: float = 1.0
    margin_triplet: float = 0.2
    device: Optional[str] = None
    resume_checkpoint: Optional[str] = None
    save_every: int = 1


def _ensure_dirs(run_dir: str): # used to ensure directories so it doesnt casue any oissues during training
    weights_dir = os.path.join(run_dir, "weights")
    graphs_dir = os.path.join(run_dir, "graphs")
    emb_dir = os.path.join(run_dir, "embeddings")
    for d in (run_dir, weights_dir, graphs_dir, emb_dir):
        os.makedirs(d, exist_ok=True)
    return weights_dir, graphs_dir, emb_dir


def _save_history_plot(values: List[float], title: str, ylabel: str, save_path: str): # a simple plotting fucntion for loss and recall graphs 
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(values) + 1), values)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def _get_loss_fn(config: TrainConfig): # gets loss according to the dataset or experiemnt
    if config.mode == "contrastive":
        return ContrastiveLoss(margin=config.margin_contrastive)
    return TripletLoss(margin=config.margin_triplet)


def _build_train_loader(config: TrainConfig, train_data): # utilizes all the required functions from files to prepare for training
    train_tf = imagenet_transforms(train=True)

    if config.mode == "contrastive":
        train_dataset = ContrastiveDataset(train_data, transform=train_tf, seed=config.seed)
        loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
        return loader, train_dataset.label_map

    if config.mode == "triplet_random":
        train_dataset = TripletDataset(train_data, transform=train_tf, seed=config.seed)
        loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )
        return loader, train_dataset.label_map

    base_dataset = BaseDataset(train_data, transform=train_tf, seed=config.seed)
    sampler = BatchBalancer(
        labels=[label for _, label in train_data],
        p_classes=config.p_classes,
        k_samples=config.k_samples,
        seed=config.seed,
    )
    loader = DataLoader(
        base_dataset,
        batch_sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, base_dataset.label_map


def _compute_eval_embeddings(model, loader, device): # used for embeddings evaluation
    model.eval()
    all_embeddings = []
    all_labels = []
    all_paths = []

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 2:
                imgs, labels = batch
                paths = None
            else:
                imgs, labels, paths = batch
            imgs = imgs.to(device, non_blocking=True)
            emb = model(imgs).detach().cpu()
            all_embeddings.append(emb)
            all_labels.append(labels.cpu())
            if paths is not None:
                all_paths.extend(list(paths))

    embeddings = torch.cat(all_embeddings, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    return embeddings, labels, all_paths


def run_experiment( #the main function of the file, hard coded features which ensures proper training
    dataset_root: str,
    mode: str,
    batch_size: int,
    epochs: int,
    lr: float,
    embedding_dim: int,
    patience: int,
    seed: int,
    device: Optional[str],
    run_dir: str,
    num_workers: int = 4,
    weight_decay: float = 0.0,
    p_classes: int = 8,
    k_samples: int = 4,
    margin_contrastive: float = 1.0,
    margin_triplet: float = 0.2,
    resume_checkpoint: Optional[str] = None,
    save_every: int = 1,
):
    config = TrainConfig(
        dataset_root=dataset_root,
        experiment_name=os.path.basename(run_dir.rstrip("/")),
        mode=mode,
        seed=seed,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        embedding_dim=embedding_dim,
        patience=patience,
        num_workers=num_workers,
        weight_decay=weight_decay,
        p_classes=p_classes,
        k_samples=k_samples,
        margin_contrastive=margin_contrastive,
        margin_triplet=margin_triplet,
        device=device,
        resume_checkpoint=resume_checkpoint,
        save_every=save_every,
    )

    set_seed(seed, deterministic=False)
    device_t = get_device(device)

    weights_dir, graphs_dir, emb_dir = _ensure_dirs(run_dir)

    with open(os.path.join(run_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2)

    splits = build_splits(dataset_root, seed=seed)
    train_data, val_data, test_data = splits["train"], splits["val"], splits["test"]

    with open(os.path.join(run_dir, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump(splits["label_map"], f, indent=2)

    train_loader, _ = _build_train_loader(config, train_data)
    eval_tf = imagenet_transforms(train=False)
    val_dataset = BaseDataset(val_data, transform=eval_tf, seed=seed)
    test_dataset = BaseDataset(test_data, transform=eval_tf, seed=seed)

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available())

    model = EmbeddingNet(embedding_dim=embedding_dim).to(device_t)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.5)
    scaler = GradScaler(enabled=(device_t.type == "cuda"))
    early_stopper = EarlyStopping(patience=patience, mode="max")

    loss_fn = _get_loss_fn(config)

    start_epoch = 1
    best_metric = -1.0
    if resume_checkpoint:
        
        ckpt = torch.load(resume_checkpoint, map_location=device_t)
        
        model_state = ckpt.get("model_state_dict") or ckpt.get("model_state")
        
        if model_state is None:
            raise KeyError("Resume checkpoint is missing model weights")
        
        model.load_state_dict(model_state)
        
        
        if "optimizer_state_dict" in ckpt or "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt.get("optimizer_state_dict") or ckpt.get("optimizer_state"))
        if "scheduler_state_dict" in ckpt or "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt.get("scheduler_state_dict") or ckpt.get("scheduler_state"))
            
            
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metric = float(ckpt.get("best_metric", -1.0))
        
        early_stopper.best = best_metric

    history = {"loss": [], "val_r1": [], "val_r5": [], "val_r10": []}
    log_path = os.path.join(run_dir, "train.log")
    stop_reason = None

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        num_steps = 0

        pbar = tqdm(train_loader, desc=f"{config.experiment_name} | Epoch {epoch}/{epochs}")
        for batch in pbar:
            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=(device_t.type == "cuda")): 
                #autocast is deprecated, but it works till now and with thelack of knowledge of any other alternative, autocast is used for now
                
                if mode == "contrastive":
                    img1, img2, target = batch
                    img1 = img1.to(device_t, non_blocking=True)
                    img2 = img2.to(device_t, non_blocking=True)
                    target = target.to(device_t, non_blocking=True)
                    
                    e1 = model(img1)
                    e2 = model(img2)
                    
                    loss = loss_fn(e1, e2, target)
                    
                elif mode == "triplet_random":
                    
                    anc, pos, neg = batch
                    anc = anc.to(device_t, non_blocking=True)
                    pos = pos.to(device_t, non_blocking=True)
                    neg = neg.to(device_t, non_blocking=True)
                    
                    a = model(anc)
                    p = model(pos)
                    n = model(neg)
                    
                    
                    loss = loss_fn(a, p, n)
                    
                else:
                    imgs, labels = batch
                    
                    imgs = imgs.to(device_t, non_blocking=True)
                    labels = labels.to(device_t, non_blocking=True)
                    emb = model(imgs)
                    
                    loss = batch_hard_mining(emb, labels, margin=config.margin_triplet) #called from loss.py

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.item())
            num_steps += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step() # scheduler exists
        
        avg_loss = total_loss / max(1, num_steps)
        history["loss"].append(avg_loss)

        val_emb, val_labels, _ = _compute_eval_embeddings(model, val_loader, device_t)
        recalls = recall_at_k(val_emb, val_labels, ks=(1, 5, 10)) # k for recalls
        
        history["val_r1"].append(recalls[1])
        history["val_r5"].append(recalls[5])
        history["val_r10"].append(recalls[10])

        line = f"Epoch {epoch:03d} | loss={avg_loss:.4f} | R@1={recalls[1]:.4f} | R@5={recalls[5]:.4f} | R@10={recalls[10]:.4f}"
        print(line)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        improved = recalls[1] > best_metric
        if improved:
            best_metric = recalls[1]
            early_stopper.best = best_metric

            best_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_metric": best_metric,
                "seed": seed,
                "config": asdict(config),
            }
            save_checkpoint(best_state, os.path.join(weights_dir, "best.pth"))

        if epoch % save_every == 0:
            epoch_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_metric": best_metric,
                "seed": seed,
                "config": asdict(config),
            }
            save_checkpoint(epoch_state, os.path.join(weights_dir, f"epoch_{epoch:03d}.pth"))

        if early_stopper.step(recalls[1]):
            stop_reason = f"Stopped early at epoch {epoch} after {patience} validation epochs without improvement."
            with open(os.path.join(run_dir, "stop_reason.txt"), "w", encoding="utf-8") as f:
                f.write(stop_reason)
            break

    last_state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_metric": best_metric,
        "seed": seed,
        "config": asdict(config),
    }
    save_checkpoint(last_state, os.path.join(weights_dir, "last.pth"))

    _save_history_plot(history["loss"], f"{config.experiment_name} Loss", "Loss", os.path.join(graphs_dir, "loss.png"))
    _save_history_plot(history["val_r1"], f"{config.experiment_name} Recall@1", "Recall@1", os.path.join(graphs_dir, "recall.png"))

    # Final evaluation on test split
    test_emb, test_labels, test_paths = _compute_eval_embeddings(model, test_loader, device_t)
    test_recalls = recall_at_k(test_emb, test_labels, ks=(1, 5, 10))

    save_recall_results({config.experiment_name: test_recalls}, os.path.join(graphs_dir, "recall_results.json"))
    with open(os.path.join(run_dir, "test_recall.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): float(v) for k, v in test_recalls.items()}, f, indent=2)

    plot_tsne(
        test_emb,
        test_labels,
        title=f"{config.experiment_name} t-SNE",
        save_path=os.path.join(graphs_dir, f"tsne_{mode}.png"),
    )

    generate_retrieval_grids(
        test_emb,
        test_labels,
        test_paths if test_paths else [path for path, _ in test_data],
        mode=mode,
        save_dir=graphs_dir,
        num_queries=10,
        k=5,
    )

    save_all_splits(
        checkpoint_path=os.path.join(weights_dir, "best.pth"),
        dataset_root=dataset_root,
        batch_size=batch_size,
        save_dir=emb_dir,
        embedding_dim=embedding_dim,
        seed=seed,
        num_workers=num_workers,
    )

    del model
    
    torch.cuda.empty_cache() # fix for pc crashing
    
    gc.collect()

    return {
        "history": history,
        "best_metric": best_metric,
        "test_recalls": test_recalls,
        "stop_reason": stop_reason,
        "run_dir": run_dir,
    }
