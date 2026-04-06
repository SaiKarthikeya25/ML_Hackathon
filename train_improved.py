import torch
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
import os

from dataset_loader import DehazeDataset
from models.improved_unet import UNet

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Speed Boost: Optimized settings for RTX 4050
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    dataset = DehazeDataset("dataset/train/hazy", "dataset/train/clear", fraction=0.002, train=True)
    
    # Speed Boost: Reduced batch size to 4 for 512x512 resolution
    loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=4, pin_memory=True)

    model = UNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 5
    start_epoch = 0

    # 🔥 Always start from scratch to use new architecture
    if os.path.exists("improved_checkpoint.pth"):
        os.remove("improved_checkpoint.pth")

    for epoch in range(start_epoch, epochs):
        model.train()
        loop = tqdm(loader)

        for hazy, clear in loop:
            hazy, clear = hazy.to(device), clear.to(device)

            output = model(hazy)
            loss = criterion(output, clear)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loop.set_description(f"Epoch [{epoch+1}/{epochs}]")
            loop.set_postfix(loss=loss.item())

        # 🔥 Save checkpoint after each epoch
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict()
        }, "improved_checkpoint.pth")

    print("Training completed.")

if __name__ == '__main__':
    train()
