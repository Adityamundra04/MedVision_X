import torch
import torch.nn as nn
from torchvision import models


# -----------------------------
# Transformer Encoder Block
# -----------------------------
class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim)
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_output))

        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))

        return x


# -----------------------------
# CNN + Transformer Model
# -----------------------------
class CNNTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        # CNN backbone (ResNet18)
        cnn = models.resnet18(pretrained=True)
        self.cnn = nn.Sequential(*list(cnn.children())[:-2])

        for param in self.cnn.parameters():
            param.requires_grad = False

        # Projection + Transformer
        self.projection = nn.Linear(512, 256)

        self.transformer = TransformerEncoder(
            embed_dim=256,
            num_heads=4,
            ff_dim=512
        )

        # Classifier
        self.classifier = nn.Linear(256, 1)

    def forward(self, x):
        x = self.cnn(x)          # (B, 512, 7, 7)
        x = x.flatten(2)         # (B, 512, 49)
        x = x.permute(0, 2, 1)   # (B, 49, 512)
        x = self.projection(x)   # (B, 49, 256)
        x = self.transformer(x) # (B, 49, 256)
        x = x.mean(dim=1)       # (B, 256)
        x = self.classifier(x)  # (B, 1)
        return x
