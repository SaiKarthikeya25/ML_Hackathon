import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np
import os
from models.improved_unet import UNet

def dehaze_single_image(image_path, model_path="improved_checkpoint.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load the model
    model = UNet().to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # 2. Load and preprocess image
    input_image = Image.open(image_path).convert("RGB")
    original_size = input_image.size
    
    transform = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor()
    ])
    
    input_tensor = transform(input_image).unsqueeze(0).to(device)

    # 3. Run Dehazing
    with torch.no_grad():
        output_tensor = model(input_tensor)
    
    # 4. Post-process and Save
    output_image = output_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
    output_image = np.clip(output_image * 255, 0, 255).astype(np.uint8)
    
    # Resize back to original size
    res = Image.fromarray(output_image).resize(original_size, Image.LANCZOS)
    
    save_path = "dehazed_output.png"
    res.save(save_path)
    print(f"Success! Dehazed image saved as: {save_path}")

if __name__ == "__main__":
    # You can change 'input.jpg' to the path of the image you download
    img_name = "input.jpg"
    if os.path.exists(img_name):
        dehaze_single_image(img_name)
    else:
        print(f"Error: Please place a hazy image named '{img_name}' in the project folder.")
