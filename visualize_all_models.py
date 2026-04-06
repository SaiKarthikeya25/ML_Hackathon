import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from torchvision import transforms as T
from skimage.metrics import peak_signal_noise_ratio as psnr
import os

from dataset_loader import DehazeDataset
from models.baseline_cnn import BaselineCNN
from models.improved_unet import UNet
from models.transformer_model import SimpleTransformer

def visualize_comparison():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Visualizing on {device}...")

    # Load test set
    testset = DehazeDataset("dataset/test/hazy", "dataset/test/clear", fraction=1.0, train=False)
    
    # Initialize models
    baseline = BaselineCNN().to(device)
    improved = UNet().to(device)
    transformer = SimpleTransformer().to(device)

    # Load weights
    try:
        baseline.load_state_dict(torch.load("baseline.pth", weights_only=True))
        checkpoint = torch.load("improved_checkpoint.pth", weights_only=True)
        improved.load_state_dict(checkpoint["model"])
        transformer.load_state_dict(torch.load("transformer.pth", weights_only=True))
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return

    models = [baseline, improved, transformer]
    names = ["Baseline CNN", "Improved UNet", "Transformer"]
    
    # --- PART 1: VISUAL COMPARISON (GRID) ---
    indices = [10, 25, 40] # Pick 3 random images for side-by-side
    fig, axes = plt.subplots(len(indices), 5, figsize=(20, 12))
    
    for i, idx in enumerate(indices):
        hazy, clear = testset[idx]
        hazy_tensor = hazy.unsqueeze(0).to(device)
        clear_np = clear.numpy().transpose(1, 2, 0)
        
        # Display Hazy Input
        axes[i, 0].imshow(hazy.numpy().transpose(1, 2, 0))
        axes[i, 0].set_title("Hazy Input")
        axes[i, 0].axis('off')
        
        # Display Ground Truth
        axes[i, 1].imshow(clear_np)
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis('off')

        for j, (model, name) in enumerate(zip(models, names)):
            model.eval()
            with torch.no_grad():
                out = model(hazy_tensor).cpu().detach().numpy()[0].transpose(1, 2, 0)
                out = np.clip(out, 0, 1)
                
            axes[i, j+2].imshow(out)
            axes[i, j+2].set_title(name)
            axes[i, j+2].axis('off')

    plt.tight_layout()
    grid_save_path = 'output/visual_comparison_grid.png'
    plt.savefig(grid_save_path, dpi=300)
    print(f"Visual comparison grid saved as {grid_save_path}")

    # --- PART 2: PSNR DISTRIBUTION (BOX PLOT) ---
    all_scores = {name: [] for name in names}
    num_eval = 50
    print(f"Calculating PSNR distribution over {num_eval} images...")
    
    for i in range(num_eval):
        hazy, clear = testset[i]
        hazy_tensor = hazy.unsqueeze(0).to(device)
        clear_np = clear.numpy().transpose(1, 2, 0)

        for model, name in zip(models, names):
            model.eval()
            with torch.no_grad():
                out = model(hazy_tensor).cpu().detach().numpy()[0].transpose(1, 2, 0)
                out = np.clip(out, 0, 1)
                all_scores[name].append(psnr(clear_np, out))

    plt.figure(figsize=(10, 6))
    import pandas as pd
    df_scores = pd.DataFrame(all_scores)
    sns.set_theme(style="whitegrid")
    sns.boxplot(data=df_scores, palette="Set2")
    plt.title("PSNR Score Distribution Across Test Set", fontsize=16)
    plt.ylabel("PSNR (dB)", fontsize=12)
    plt.xlabel("Model Architecture", fontsize=12)
    
    dist_save_path = 'output/psnr_distribution.png'
    plt.savefig(dist_save_path, dpi=300)
    print(f"PSNR distribution plot saved as {dist_save_path}")

    # --- PART 3: EFFICIENCY VS PERFORMANCE (SCATTER PLOT) ---
    # Data from previous runs
    psnr_avg = [11.20, 12.99, 11.19]
    time_avg = [3.70, 20.99, 2.33] # Time per batch (s)

    plt.figure(figsize=(10, 6))
    scatter = sns.scatterplot(x=time_avg, y=psnr_avg, hue=names, s=200, palette="deep")
    plt.title("Performance vs. Efficiency Tradeoff", fontsize=16)
    plt.xlabel("Avg Batch Time (s) - Lower is Faster", fontsize=12)
    plt.ylabel("Avg PSNR (dB) - Higher is Better", fontsize=12)
    
    # Annotate points
    for i, name in enumerate(names):
        plt.annotate(name, (time_avg[i], psnr_avg[i]), xytext=(5, 5), textcoords='offset points')

    eff_save_path = 'output/efficiency_tradeoff.png'
    plt.savefig(eff_save_path, dpi=300)
    print(f"Efficiency tradeoff plot saved as {eff_save_path}")

if __name__ == "__main__":
    if not os.path.exists('output'):
        os.makedirs('output')
    visualize_comparison()
