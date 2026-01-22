# Generative Image Modeling with Least Squares GAN (LSGAN)

This repository contains an implementation of an **unconditional Least Squares Generative Adversarial Network (LSGAN)** using **PyTorch**. The project focuses on generating realistic images by learning the underlying data distribution and evaluating generative quality using **Fréchet Inception Distance (FID)**.

Two datasets are used to analyze training stability and dataset complexity:
- **FashionMNIST** (grayscale images)
- **Microsoft Fluent UI Emoji dataset** (RGB images)

---

## Overview

The project implements a full **GAN training pipeline from scratch**, including:
- Generator and Discriminator architectures
- Least Squares adversarial loss (MSE)
- Custom training loop
- Periodic model checkpointing
- Quantitative evaluation using FID

---

## Datasets

### 1. FashionMNIST
- Grayscale images (28×28)
- Padded to **32×32** to simplify architecture design
- Loaded via `torchvision.datasets.FashionMNIST`

### 2. Emoji Dataset (RGB)
- Source: HuggingFace  
  `Norod78/microsoft-fluentui-emoji-512-whitebg`
- Images resized to **32×32**
- Normalized to **[-1, 1]**
- Loaded via `datasets.load_dataset`

---

## Model Architecture

### Generator
- Input: Random noise vector (latent space)
- Architecture:
  - Transposed convolution layers
  - Batch normalization
  - ReLU activations
- Output:
  - Sigmoid activation for grayscale images
  - Tanh activation for RGB images

### Discriminator
- Input: 32×32 images
- Architecture:
  - Convolutional layers
  - Batch normalization
  - LeakyReLU (negative slope = 0.2)
- Output: Single scalar prediction (real vs fake)

---

## Weight Initialization

All convolutional, transposed convolutional, linear, and batch normalization layers are initialized using:

- **Normal distribution**
  - Mean = 0
  - Standard deviation = 0.02

---

## Training Configuration

- **Framework:** PyTorch 2.x
- **Optimizer:** Adam
  - Generator LR: 0.0002
  - Discriminator LR: 0.0001
- **Loss Function:** Mean Squared Error (Least Squares GAN)
- **Batch Size:** 32
- **Epochs:** 41
- **Device:** CPU or CUDA (auto-detected)

---

## Training Procedure

For each batch:
1. Generate fake images from random noise
2. Train the discriminator on real and fake images
3. Train the generator to fool the discriminator
4. Save generated samples at fixed intervals

Model weights are saved at the end of each epoch.

---

## Evaluation with FID

Generative quality is evaluated using **Fréchet Inception Distance (FID)**.

- A pre-trained **InceptionV3** network is used as a feature extractor
- Feature distributions of real and generated images are compared
- FID is computed after each epoch using a full pass over the dataset

Lower FID scores indicate better generative performance.

---

## Results

### Final FID Scores

| Dataset | Final FID |
|------|-----------|
| FashionMNIST | **17.10** |
| Emoji Dataset (RGB) | **132.71** |

- FashionMNIST converges faster due to lower visual complexity
- The emoji dataset presents a significantly harder generative task

---
