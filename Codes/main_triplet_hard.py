from train import run_experiment

DATASET_ROOT = "CaltechDataset"
RUN_DIR = "runs/exp_triplet_hard"

BATCH_SIZE = 32
EPOCHS = 25
LR = 1e-3
EMBEDDING_DIM = 128
PATIENCE = 5
SEED = 42
DEVICE = "cuda"

# Batch-hard mining works best with a P x K batch; these are the defaults.
P_CLASSES = 8
K_SAMPLES = 4

if __name__ == "__main__":
    run_experiment(
        dataset_root=DATASET_ROOT,
        mode="triplet_hard",
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        lr=LR,
        embedding_dim=EMBEDDING_DIM,
        patience=PATIENCE,
        seed=SEED,
        device=DEVICE,
        run_dir=RUN_DIR,
        p_classes=P_CLASSES,
        k_samples=K_SAMPLES,
    )
