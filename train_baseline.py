import torch
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm

from dataset_loader import DehazeDataset
from models.baseline_cnn import BaselineCNN

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Speed Boost: Optimized settings for RTX 4050
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    dataset = DehazeDataset("dataset/train/hazy","dataset/train/clear", fraction=0.1)
    
    # Speed Boost: Added num_workers and pin_memory
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)

    model = BaselineCNN().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 5

    for epoch in range(epochs):
        loop = tqdm(loader)

        for hazy, clear in loop:
            hazy, clear = hazy.to(device), clear.to(device)

            output = model(hazy)
            loss = criterion(output, clear)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loop.set_description(f"Epoch {epoch+1}")
            loop.set_postfix(loss=loss.item())

    torch.save(model.state_dict(), "baseline.pth")

if __name__ == '__main__':
    train()
