import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as F

class DehazeDataset(Dataset):
    def __init__(self, hazy_dir, clear_dir, fraction=0.3, train=True):
        self.hazy_dir = hazy_dir
        self.clear_dir = clear_dir
        self.files = os.listdir(hazy_dir)
        self.train = train
        
        # Use only a fraction of the dataset
        if fraction < 1.0:
            limit = int(len(self.files) * fraction)
            self.files = self.files[:limit]

    def __len__(self):
        return len(self.files)

    def transform(self, hazy, clear):
        # Resize both
        hazy = F.resize(hazy, (512, 512))
        clear = F.resize(clear, (512, 512))

        if self.train:
            # Random horizontal flip
            if random.random() > 0.5:
                hazy = F.hflip(hazy)
                clear = F.hflip(clear)

            # Random rotation
            angle = random.uniform(-10, 10)
            hazy = F.rotate(hazy, angle)
            clear = F.rotate(clear, angle)

            # Color jitter (only on hazy, or both? Usually only hazy or both identically)
            # To keep it simple and aligned, we can skip jitter or apply it to both
            # If we apply jitter to both, they stay aligned in terms of structure
            # but their colors change identically.
            # Brightness/contrast jitter can be applied to both.
            if random.random() > 0.5:
                brightness = random.uniform(0.8, 1.2)
                contrast = random.uniform(0.8, 1.2)
                hazy = F.adjust_brightness(hazy, brightness)
                clear = F.adjust_brightness(clear, brightness)
                hazy = F.adjust_contrast(hazy, contrast)
                clear = F.adjust_contrast(clear, contrast)

        # ToTensor
        hazy = F.to_tensor(hazy)
        clear = F.to_tensor(clear)

        return hazy, clear

    def __getitem__(self, idx):
        hazy_name = self.files[idx]
        hazy = Image.open(os.path.join(self.hazy_dir, hazy_name)).convert("RGB")

        clear_name = hazy_name.split("_")[0] + ".png"
        clear = Image.open(os.path.join(self.clear_dir, clear_name)).convert("RGB")

        return self.transform(hazy, clear)
