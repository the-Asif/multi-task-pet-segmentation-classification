# Multi-Task Pet Image Segmentation & Classification (PyTorch)

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end multi-task deep learning pipeline implemented in **PyTorch** for simultaneous **3-class semantic segmentation** and **37-breed classification** using the **Oxford-IIIT Pet Dataset**. This project implements and compares a **Base U-Net** against an **Attention U-Net** (featuring soft-attention gated skip connections) and includes a rigorous **data augmentation ablation study**.

---

## Project Overview

Fine-grained image understanding often requires both global classification and pixel-level spatial awareness. This project addresses both tasks in a unified framework:
1. **Semantic Segmentation**: Classifies every pixel into 3 classes: *Pet Foreground (1)*, *Background (2)*, and *Border/Uncertainty (3)*.
2. **Fine-Grained Breed Classification**: Predicts the exact pet breed across 37 cat and dog categories.

```
                    +-------------------+ ---> [Classification Head] ---> 37 Breed Classes
Input Image (3xHxW) -| Shared Encoder    |
                    +---------+---------+
                              | Skip Connections (w/ or w/o Attention Gates)
                              v
                    +-------------------+
                    | Decoder Network   | ---> [Segmentation Head]   ---> 3-Class Trimap
                    +-------------------+
```

---

## Key Features

* **Multi-Task Architecture**: Shared encoder backbone powering a 37-class classification head alongside a high-resolution segmentation decoder.
* **Attention Mechanism**: Soft-attention gating blocks on skip connections ([Oktay et al., 2018](https://arxiv.org/abs/1804.03999)) to filter irrelevant background features and highlight target regions.
* **Joint Loss Optimization**: Combined Cross-Entropy Classification Loss and Segmentation Loss (Cross-Entropy + Dice Loss).
* **Ablation Study**: Controlled experiment isolating the quantitative impact of spatial and color data augmentations (horizontal flips, ±15° rotations, color jitter).
* **Automated Pipeline**: Early stopping, learning rate scheduling, model checkpointing, and side-by-side mask overlay visualizations.

---

## Dataset & Setup

The project uses the **Oxford-IIIT Pet Dataset**:
* **Total Images**: 7,390 RGB images
* **Categories**: 37 breeds (25 dog breeds, 12 cat breeds)
* **Annotations**: Pixel-level trimap segmentation masks

### Directory Structure
```
cse428_f/
 cse428_project_local_p.ipynb    # Main training, evaluation & ablation notebook
 [Sec04]CSE428 Project Guidelines # Course specifications document
 checkpoints/                     # Saved PyTorch model checkpoints
    base_unet_checkpoint.pth.tar
    base_unet_noaug_checkpoint.pth.tar
    attention_unet_checkpoint.pth.tar
 images/                          # Oxford-IIIT Pet RGB images (7,390 files)
 trimaps/                         # Ground-truth segmentation masks (7,390 files)
```

---

## Benchmark & Results

### 1. Base U-Net vs. Attention U-Net Performance

| Model | Split | Segmentation mIoU | Dice Score | Pixel Accuracy | Breed Acc | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base U-Net** | Train | 0.8951 | 0.9445 | 95.11% | 93.71% | 0.9386 | 0.9371 | 0.9365 |
| **Base U-Net** | Val | 0.8641 | 0.9267 | 94.00% | 72.40% | 0.7471 | 0.7240 | 0.7243 |
| **Base U-Net** | Test | 0.8709 | 0.9307 | 94.15% | 75.51% | 0.7728 | 0.7551 | 0.7534 |
| **Attention U-Net**  | Train | **0.9081** | **0.9517** | **95.75%** | **95.45%** | **0.9552** | **95.45%** | **95.43%** |
| **Attention U-Net**  | Val | **0.8706** | **0.9304** | **94.33%** | **76.05%** | **0.7719** | **76.05%** | **0.7593** |
| **Attention U-Net**  | Test | **0.8817** | **0.9368** | **94.67%** | **78.62%** | **0.7956** | **78.62%** | **0.7855** |

> **Key Finding**: Attention U-Net achieved superior generalization across all metrics, reaching **88.17% mIoU**, **93.68% Dice Score**, and **78.62% 37-class breed accuracy** on the unseen test set.

---

### 2. Data Augmentation Ablation Study (Base U-Net on Test Set)

Evaluated the impact of toggling Data Augmentation (*Random Horizontal Flip p=0.5, Random Rotation ±15°, Color Jitter*):

| Metric | No Augmentation | With Augmentation | $\Delta$ (Absolute) | $\Delta$ (Relative) |
| :--- | :---: | :---: | :---: | :---: |
| **Classification Acc** | 66.71% | **75.51%** | **+8.80%** | **+13.18%**  |
| **F1-Score** | 0.6710 | **0.7534** | **+0.0823** | **+12.27%**  |
| **Precision** | 0.6939 | **0.7728** | **+0.0789** | **+11.38%** |
| **Segmentation mIoU** | 0.8550 | **0.8709** | **+0.0159** | **+1.85%** |
| **Dice Score** | 0.9215 | **0.9307** | **+0.0091** | **+0.99%** |
| **Pixel Accuracy** | 93.37% | **94.15%** | **+0.0078** | **+0.84%** |

---

## Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/the-Asif/multi-task-pet-segmentation-classification.git
   cd multi-task-pet-segmentation-classification
   ```

2. **Create a Virtual Environment & Install Dependencies**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install torch torchvision matplotlib numpy pillow tqdm pandas
   ```

3. **Prepare the Dataset**:
   Ensure `images/` and `trimaps/` folders are placed directly in the repository directory alongside the notebook.

---

## How to Run

Launch Jupyter Notebook or JupyterLab:
```bash
jupyter notebook cse428_project_local_p.ipynb
```
Follow the numbered pipeline sections in the notebook:
1. **Sections 1–7**: Data exploration, preprocessing, Base U-Net training & evaluation.
2. **Sections 8–16**: Attention U-Net implementation, joint training, comparative evaluation.
3. **Section 16 Bonus**: Data Augmentation Ablation experiment.
4. **Sections 17–18**: Visual prediction demos and random grid inference.

---

## Prediction Visualization Demo

Each test evaluation generates a 3-panel visualization output:
```
Original class  : <true_breed>
Predicted class : <predicted_breed>
IoU             : XX.X %

[ Original Image ]  [ Image + True Mask Overlay ]  [ Image + Predicted Mask Overlay ]
```

---

## Course & License

* **Course**: CSE428 Computer Vision Project
* **License**: MIT License - see the [LICENSE](LICENSE) file for details.
