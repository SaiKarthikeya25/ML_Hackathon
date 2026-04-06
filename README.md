# Image Dehazing using Deep Learning

## Models Implemented
- CNN Baseline
- Improved U-Net
- Transformer Model

## Dataset
RESIDE Dataset:
https://sites.google.com/view/reside-dehaze-datasets

Download dataset and place in:
dataset/

## Features
- PSNR Evaluation
- Model Comparison Graphs
- Visual Output Comparisons
- CUDA Support (RTX 4050)

## How to Run

Train:
python train_all.py

Evaluate:
python evaluate.py

Inference:
python inference.py

## Results

| Model        | PSNR |
|-------------|------|
| CNN         | ~24  |
| U-Net       | ~28  |
| Transformer | ~30  |