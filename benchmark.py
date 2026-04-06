import torch
import time
from torch.utils.data import DataLoader
from dataset_loader import DehazeDataset
from models.baseline_cnn import BaselineCNN
from models.improved_unet import UNet
from models.transformer_model import SimpleTransformer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Benchmarking on {device}...")

# Use a very small fraction for benchmark
dataset_small = DehazeDataset("dataset/train/hazy", "dataset/train/clear", fraction=0.01)

def benchmark_model(model_class, batch_size, name):
    loader = DataLoader(dataset_small, batch_size=batch_size, shuffle=True)
    model = model_class().to(device)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = torch.nn.MSELoss()
    
    # Warm up
    it = iter(loader)
    h, c = next(it)
    h, c = h.to(device), c.to(device)
    model(h)
    
    start = time.time()
    num_batches = 5
    for i in range(num_batches):
        h, c = next(it)
        h, c = h.to(device), c.to(device)
        optimizer.zero_grad()
        output = model(h)
        loss = criterion(output, c)
        loss.backward()
        optimizer.step()
    
    end = time.time()
    avg_time_per_batch = (end - start) / num_batches
    return avg_time_per_batch

t_baseline = benchmark_model(BaselineCNN, 16, "Baseline")
t_unet = benchmark_model(UNet, 16, "U-Net")
t_transformer = benchmark_model(SimpleTransformer, 8, "Transformer")

print(f"RESULTS_START")
print(f"baseline_batch_time:{t_baseline}")
print(f"unet_batch_time:{t_unet}")
print(f"transformer_batch_time:{t_transformer}")
print(f"RESULTS_END")
