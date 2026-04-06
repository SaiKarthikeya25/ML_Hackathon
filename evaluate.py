import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from dataset_loader import DehazeDataset
from models.baseline_cnn import BaselineCNN
from models.improved_unet import UNet
from models.transformer_model import SimpleTransformer

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on {device}...")

    # Load test set (evaluate first 100 for speed, or remove limit for full)
    testset = DehazeDataset("dataset/test/hazy","dataset/test/clear", fraction=1.0, train=False)

    # Initialize models
    baseline = BaselineCNN().to(device)
    improved = UNet().to(device)
    transformer = SimpleTransformer().to(device)

    # Load weights
    try:
        baseline.load_state_dict(torch.load("baseline.pth", weights_only=True))
        print("Loaded Baseline weights.")
    except Exception as e:
        print(f"Could not load baseline.pth: {e}")

    try:
        checkpoint = torch.load("improved_checkpoint.pth", weights_only=True)
        improved.load_state_dict(checkpoint["model"])
        print("Loaded Improved UNet weights.")
    except Exception as e:
        print(f"Could not load improved_checkpoint.pth: {e}")

    try:
        transformer.load_state_dict(torch.load("transformer.pth", weights_only=True))
        print("Loaded Transformer weights.")
    except Exception as e:
        print(f"Could not load transformer.pth: {e}")

    models = [baseline, improved, transformer]
    names = ["Baseline CNN", "Improved UNet", "Transformer"]
    scores = {name: [] for name in names}

    # Evaluate
    for i, (hazy, clear) in enumerate(testset):
        if i >= 50: break # Small sample for quick result
        
        hazy_tensor = hazy.unsqueeze(0).to(device)
        clear_np = clear.numpy().transpose(1, 2, 0)

        for model, name in zip(models, names):
            model.eval()
            with torch.no_grad():
                out = model(hazy_tensor).cpu().detach().numpy()[0].transpose(1, 2, 0)
                out = np.clip(out, 0, 1) # Ensure valid image range
                scores[name].append(psnr(clear_np, out))
        
        if (i+1) % 10 == 0:
            print(f"Processed {i+1} images...")

    print("\n--- FINAL RESULTS ---")
    for name in names:
        if len(scores[name]) > 0:
            avg_psnr = np.mean(scores[name])
            print(f"{name} Average PSNR: {avg_psnr:.2f} dB")

if __name__ == '__main__':
    evaluate()
