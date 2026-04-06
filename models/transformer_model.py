import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleTransformer(nn.Module):
    def __init__(self, patch_size=16, d_model=256, nhead=8, num_layers=4):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model

        # Linear projection to turn patches into embeddings
        self.patch_to_embedding = nn.Linear(3 * patch_size * patch_size, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True,
            dim_feedforward=512
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Linear projection to turn embeddings back into patches
        self.embedding_to_patch = nn.Linear(d_model, 3 * patch_size * patch_size)

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.patch_size

        # 1. Break image into patches: (B, C, H/P, P, W/P, P)
        x = x.unfold(2, p, p).unfold(3, p, p)
        # 2. Reshape to: (B, NumPatches, PatchFlattened)
        x = x.permute(0, 2, 3, 1, 4, 5).contiguous()
        x = x.view(b, -1, c * p * p)

        # 3. Project to Transformer dimension
        x = self.patch_to_embedding(x)

        # 4. Apply Transformer
        x = self.transformer(x)

        # 5. Project back to Patch dimension
        x = self.embedding_to_patch(x)

        # 6. Reconstruct image: (B, C, H, W)
        x = x.view(b, h // p, w // p, c, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(b, c, h, w)

        return x
