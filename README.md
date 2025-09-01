# VAE Faces

A Variational Autoencoder (VAE) implementation for generating and manipulating face images using PyTorch. This project implements a deep convolutional VAE that can generate face images in 256x256 resolution.

## Project Structure

```
├── main.py           # Main script for running inference
├── vae.py           # VAE model implementation
├── requirements.txt  # Project dependencies
└── vae_model_weights.pkl  # Trained model weights
```

## Features

- Deep Convolutional VAE architecture
- Image generation in 256x256 resolution
- Latent space dimension of 10 for face representation
- Reproducible results with seed setting

## Requirements

Main dependencies:
- Python 3.11+
- PyTorch
- torchvision
- matplotlib
- numpy

## Installation

1. Create a conda environment (recommended):
```bash
conda create -n vae_faces python=3.11
conda activate vae_faces
```

2. Install the required packages:
```bash
conda install pytorch torchvision matplotlib numpy
```

## Usage

To generate face images using the pre-trained model:

```python
python main.py
```

This will:
1. Load the pre-trained VAE model
2. Generate 8 random face images
3. Display them in a 4x2 grid

## Model Architecture

The VAE consists of:

### Encoder
- 5 convolutional layers with ReLU activation
- Input: 256x256x3 RGB images
- Output: Latent space vectors (mean and variance) of dimension 10

### Decoder
- 5 transposed convolutional layers
- Input: Latent vectors of dimension 10
- Output: 256x256x3 RGB images
- Final Sigmoid activation for pixel values

## License

[Add your chosen license here]

## Acknowledgments

[Add any acknowledgments, data sources, or references here]
