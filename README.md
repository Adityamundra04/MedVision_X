Project Overview

This project builds an AI system to detect Pneumonia from chest X-ray images using deep learning.
The pipeline progressively improves the model from a baseline CNN to a CNN-Transformer hybrid architecture, and includes model explainability using Grad-CAM.

The goal is to build a production-ready medical image classification pipeline including:

Data preprocessing

Model training

Transfer learning

Hybrid deep learning architecture

Explainability

Final inference pipeline

Project Pipeline

The project is organized into 7 stages, each implemented in a notebook.

1. Data Loading and Preprocessing

File:
01_data_loading_and_preprocessing.ipynb

Main tasks:

Load Chest X-Ray dataset

Data augmentation

Normalization

DataLoader pipeline

Visualize training samples

Techniques used:

PyTorch ImageFolder

Data augmentation:

Random horizontal flip

Random rotation

Image normalization (ImageNet stats)

Image size used:

224 x 224

Batch size:

64
2. Baseline CNN Model

File:
02_cnn_baseline_model.ipynb

A simple CNN is implemented to create a baseline benchmark model.

Architecture:

Conv2D → ReLU → MaxPool
Conv2D → ReLU → MaxPool
Conv2D → ReLU → MaxPool
Fully Connected Layers

Loss Function:

BCEWithLogitsLoss

Optimizer:

Adam

Purpose:

Establish baseline performance

Understand training dynamics

3. Transfer Learning (ResNet18)

File:

03_transfer_learning.ipynb

A pretrained ResNet18 model is used to improve performance.

Steps:

Load pretrained ResNet18

Freeze backbone layers

Replace final classification head

New classifier:

Linear(512 → 128)
ReLU
Dropout(0.5)
Linear(128 → 1)

Advantages:

Faster training

Better feature extraction

Reduced overfitting

4. CNN + Transformer Hybrid Model

File:

04_cnn_transformer_model.ipynb

A hybrid architecture combining:

CNN (feature extractor)
+
Transformer Encoder (global context learning)

Pipeline:

Input Image
     ↓
CNN Backbone (ResNet18)
     ↓
Feature Map → Flatten to tokens
     ↓
Transformer Encoder
     ↓
Classification Head

Transformer components:

Multi-Head Attention

Feed Forward Network

Layer Normalization

Residual connections

Purpose:

Capture global spatial relationships

Improve medical image understanding

5. Grad-CAM Explainability

File:

05_gradcam_explainability.ipynb

Grad-CAM is used to visualize which regions of the X-ray influenced the prediction.

Steps:

Forward pass

Compute gradients

Weight feature maps

Generate heatmap

Output:

Original X-ray
+
Activation Heatmap

Purpose:

Interpret model predictions

Increase trust in medical AI systems

6. Optimization and Final Model

File:

06_optimization_and_final_model.ipynb

Training improvements include:

Optimizer:

Adam

Learning Rate:

1e-4

Regularization:

Weight decay = 1e-5

Learning rate scheduler:

ReduceLROnPlateau

The best model is saved as:

models_saved/final_best_model.pth
7. Inference and Deployment Pipeline

File:

07_inference_and_packaging.ipynb

Loads the trained model and performs prediction on new X-ray images.

Prediction function:

predict_image(model, image_path)

Output:

Label: PNEUMONIA / NORMAL
Confidence score

Also generates Grad-CAM visualization during inference.

Dataset

Dataset used:

Chest X-Ray Pneumonia Dataset

Structure:

data/
 ├── train/
 │    ├── NORMAL
 │    └── PNEUMONIA
 ├── val/
 │    ├── NORMAL
 │    └── PNEUMONIA
 └── test/
      ├── NORMAL
      └── PNEUMONIA
Tech Stack

Python

PyTorch

Torchvision

NumPy

OpenCV

Matplotlib

PIL

Model Features

 CNN baseline model
 Transfer learning with ResNet
 CNN + Transformer hybrid architecture
 Grad-CAM explainability
 Training optimization
 Inference pipeline