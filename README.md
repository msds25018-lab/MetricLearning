# Deep Metric Learning for Image Retrieval

This project trains an image embedding model so that pictures of the same class sit close together in embedding space and pictures of different classes sit far apart. The trained embeddings are then used for nearest-neighbour image retrieval.

It compares three training setups on the same backbone and data:

| Experiment | Loss | How pairs or triplets are chosen |
|---|---|---|
| Exp-1 | Contrastive loss (margin 1.0) | Random positive and negative pairs, 50/50 |
| Exp-2 | Triplet loss (margin 0.2) | Random anchor, positive and negative |
| Exp-3 | Triplet loss with batch-hard mining (margin 0.2) | Hardest positive and hardest negative inside each batch |

Course project, MS Data Science, Information Technology University (ITU), Lahore.

## Approach

**Model.** A ResNet-50 pretrained on ImageNet, with its classification layer removed. A linear projection maps the 2048-dimensional features to a 128-dimensional embedding, which is L2-normalised.

**Data.** An image dataset with one folder per class (the code expects a folder called `CaltechDataset`). Each class is split 70 / 15 / 15 into train, validation and test with a fixed seed (42). Training images use ImageNet-style augmentation (random resized crop to 224, horizontal flip, ImageNet normalisation). Validation and test images use a resize and centre crop.

**Batch-hard mining.** For Exp-3, a balanced batch sampler draws P = 8 classes and K = 4 images per class (batch of 32), so every anchor has both positives and negatives in the batch. For each anchor, the loss uses the farthest same-class image and the nearest different-class image.

**Training.** Adam (learning rate 1e-3), step learning-rate decay (halved every third of the run), up to 30 epochs, early stopping on validation Recall@1 (patience 10), mixed-precision training on GPU, and a checkpoint after every epoch plus the best and last model.

## Evaluation

- **Recall@K (K = 1, 5, 10):** for each test image, does at least one of its K nearest neighbours share its class? Measured on the validation set every epoch and on the test set at the end.
- **t-SNE plots** of the test embeddings, to see how well the classes separate.
- **Retrieval grids:** 10 random test queries with their top-5 neighbours, coloured green (same class) or red (different class).

## Results

Each run writes its test Recall@K to `runs/<experiment>/test_recall.json`, and its loss curve, Recall@1 curve, t-SNE plot and retrieval grids to the run's graphs folder.

<!--
Fill in from runs/<experiment>/test_recall.json, then delete these comment markers:

| Experiment | Recall@1 | Recall@5 | Recall@10 |
|---|---|---|---|
| Contrastive | | | |
| Triplet (random) | | | |
| Triplet (batch-hard) | | | |
-->

## Project structure

```
Codes/
  model.py                 ResNet-50 backbone + 128-d projection head
  dataset.py               Splits, augmentation, pair/triplet datasets, balanced batch sampler
  loss.py                  Contrastive loss, triplet loss, batch-hard mining
  train.py                 Training loop, early stopping, checkpoints, evaluation
  retrieval.py             Recall@K, t-SNE plots, retrieval grids
  save_embeddings.py       Saves embeddings for all splits from the best checkpoint
  main_contrastive.py      Runs Exp-1
  main_triplet_random.py   Runs Exp-2
  main_triplet_hard.py     Runs Exp-3
  inference.py             Embeds new images with a chosen trained model
  utils.py                 Seeding, device selection, distances, early stopping
```

## How to run

**1. Install the packages**

```
pip install numpy torch torchvision Pillow scikit-learn matplotlib tqdm
```

For GPU support, install the CUDA build of PyTorch:

```
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**2. Add the dataset.** Put the image dataset inside `Codes/` as `CaltechDataset/`, with one subfolder per class.

**3. Train.** From inside `Codes/`, run any of the three experiments:

```
python main_contrastive.py
python main_triplet_random.py
python main_triplet_hard.py
```

Outputs go to `runs/exp_contrastive`, `runs/exp_triplet_random` and `runs/exp_triplet_hard`.

**4. Inference on new images.** Put your images in `Codes/input/`, then run:

```
python inference.py
```

Choose the model (1, 2 or 3) when asked. The embeddings are saved to `embeddings/inference_embeddings.npy`.

## Tools

Python, PyTorch, torchvision, scikit-learn (t-SNE), NumPy, Matplotlib, Pillow
