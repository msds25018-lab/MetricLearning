from train import run_experiment

DATASET_ROOT = "CaltechDataset"
RUN_DIR = "runs/exp_triplet_random"

BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-3
EMBEDDING_DIM = 128
PATIENCE = 10
SEED = 42
DEVICE = "cuda"

if __name__ == "__main__":
    run_experiment(
        dataset_root=DATASET_ROOT,
        mode="triplet_random",
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        lr=LR,
        embedding_dim=EMBEDDING_DIM,
        patience=PATIENCE,
        seed=SEED,
        device=DEVICE,
        run_dir=RUN_DIR,
    )
