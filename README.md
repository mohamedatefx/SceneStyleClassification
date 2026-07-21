# Indoor Scene Style Classification

A computer vision project classifying indoor scene images into 17 interior design style categories (e.g. `asian`, `boho`, `coastal`, `contemporary`, `farmhouse`, `industrial`, `minimalist`, `modern`, `scandinavian`, `victorian`, and others). Built for a Kaggle-style competition as part of CSE281 — Introduction to Artificial Intelligence, tackled as a team of 7.

## Approach

Several CNN and Transformer architectures were trained and compared, split across the main experiment set (in the course report) and bonus experiments (custom from-scratch builds):

| Model | Approach | Best Val Accuracy | Epochs |
|---|---|---|---|
| StyleCNN | Custom CNN baseline | 34.03% | 30 |
| ResNet | Transfer learning | 23.66% | 20 |
| DenseNet121 | Transfer learning | 34.94% | 30 |
| EfficientNet | Transfer learning | 20.55% | 15 |
| **ViT-B/16** | **Built from scratch + weight transplantation** | **42.35%** | — |
| **ConvNeXt-Large** | Transfer learning | **51.12%** | — |

> Numbers above are pulled directly from the project report. Two additional from-scratch builds — **ResNet-101** and **EfficientNet-B3** — are included in this repo (see `models/`) but their final accuracy isn't captured in the uploaded run logs (the ResNet-101 notebook run included here trained on CPU and didn't reach completion). If you have the actual final numbers for these two, they should replace this note.

## What's in this repo

- **`docs/Scene_Classification_Report.docx`** — the full competition report: data analysis/preprocessing, per-model methodology (StyleCNN, EfficientNet-B3, DenseNet121, ResNet), experimental results, discussion of overfitting/underfitting/augmentation effects, and bonus ViT + ConvNeXt experiments.
- **`models/vit_b16_from_scratch.py`** — Vision Transformer (ViT-B/16) implemented from scratch: patch embedding, multi-head self-attention, transformer encoder blocks, and a custom weight-transplantation routine that maps pretrained ImageNet weights from `torchvision`'s ViT-B/16 onto the hand-built architecture (backbone only — the 17-class head trains from random init).
- **`models/efficientnet_b3_from_scratch.py`** — EfficientNet-B3 implemented from scratch: MBConv blocks, squeeze-and-excitation, stochastic depth (DropPath), and safe pretrained-weight mapping by matching parameter shapes layer-by-layer. Includes class-balanced sampling (`WeightedRandomSampler`) to address dataset imbalance.
- **`models/resnet101_from_scratch.ipynb`** / **`resnet101_from_scratch_updated.ipynb`** — ResNet-101 built from scratch (custom `Bottleneck` blocks, manual conv/batchnorm/maxpool layers), with pretrained ImageNet weight loading.
- **`weights/efficientnet_b3_best_weights.zip`** — saved checkpoint (best validation weights) from the from-scratch EfficientNet-B3 run.

## Data Pipeline (common across all models)

- **Class balance handling:** stratified 80/20 train-validation split; some runs also use `WeightedRandomSampler` to counter class imbalance directly during training.
- **Data cleaning:** a validation pass checks every image for corruption, filters out grayscale/palette-mode images, and converts everything to RGB before training.
- **Augmentation (training only):** random horizontal flip, rotation, color jitter, random grayscale, random erasing, and (in later runs) `TrivialAugmentWide` for stronger automatic augmentation.
- **Transfer learning strategy:** backbones initialized from ImageNet-pretrained weights, with an initial frozen-backbone phase (classifier head only) followed by fine-tuning of deeper layers — used across ResNet, DenseNet, and EfficientNet.
- **Regularization:** dropout, weight decay, label smoothing, gradient clipping (ViT), and early stopping based on validation loss plateau.
- **Kaggle submission:** a dedicated test dataset loader handles corrupted/low-resolution images gracefully (replacing unreadable files with black placeholder tensors so the pipeline never crashes on bad test data) and outputs a `submission.csv`.

## Key Findings

- Transfer learning consistently outperformed the from-scratch baseline (StyleCNN), as expected — pretrained ImageNet features gave a strong head start.
- ConvNeXt-Large was the best performer overall (51.12%), attributed to its ability to capture nuanced interior-style differences that smaller models missed.
- The custom from-scratch ViT-B/16, despite having no library-level architecture support (self-implemented patch embedding, attention, and transformer blocks), reached competitive accuracy (42.35%) via careful weight transplantation from a pretrained backbone.
- Freezing the backbone initially and unfreezing for fine-tuning after the classifier head converged consistently improved results over training everything at once.
- Some indoor style categories share highly overlapping textures, colors, and furniture layouts (e.g. similar minimalist/scandinavian/contemporary looks), which was the main source of remaining classification error.

## Tech Stack

- **Language:** Python
- **Framework:** PyTorch, torchvision
- **Key libraries:** scikit-learn (metrics, stratified split), PIL (image validation), matplotlib (training curves, confusion matrices), pandas (submission generation)

## Getting Started

1. Install dependencies:
   ```bash
   pip install torch torchvision pillow pandas matplotlib scikit-learn numpy
   ```
2. Update the dataset paths at the top of each script/notebook (`data_dir`, `Class_Mapping_Path`, `test_data_path`) to point to your local copy of the dataset.
3. Run any model script/notebook directly — each is self-contained (data loading → model definition → training loop → Kaggle submission → confusion matrix).

## Notes for whoever picks this up next

- The two ResNet-101 notebooks look like iterative attempts at the same experiment — `resnet101_from_scratch_updated.ipynb` includes more infrastructure (EMA, Mixup/CutMix, TTA prediction, warmup scheduler) but its included run log stops partway through model setup. Worth re-running end-to-end on GPU before citing a final number.
- If final accuracy figures for the from-scratch ResNet-101 and EfficientNet-B3 exist elsewhere (e.g. a Kaggle leaderboard screenshot or a later report revision), add them to the results table above.
