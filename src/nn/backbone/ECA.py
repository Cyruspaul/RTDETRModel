import math
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ['ECAModule']


class ECAModule(nn.Module):
    """Efficient Channel Attention Module"""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        # Adaptive kernel size for 1D conv (k = 2*floor(log2(C)/gamma) + b, forced to be odd)
        k_size = int(abs((math.log2(channels) + b) / gamma))
        k_size = k_size if k_size % 2 else k_size + 1  # Ensure odd kernel size

        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # Squeeze spatial dimensions to (1,1)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=k_size,
            padding=(k_size // 2),  # Same padding to preserve channel dimension
            bias=False
        )
        self.sigmoid = nn.Sigmoid()  # Excite: scale channels with attention weights

    def forward(self, x):
        # x: (B, C, H, W)
        b, c, h, w = x.shape

        # Squeeze: global average pooling -> (B, C, 1, 1)
        y = self.avg_pool(x)  # (B, C, 1, 1)

        # Reshape for 1D conv: (B, 1, C)
        y = y.squeeze(-1).transpose(-1, -2)  # (B, 1, C)

        # Excitation: 1D conv to learn channel attention
        y = self.conv(y)  # (B, 1, C)

        # Reshape back and apply sigmoid: (B, C, 1, 1)
        y = y.transpose(-1, -2).unsqueeze(-1)  # (B, C, 1, 1)
        y = self.sigmoid(y)  # Attention weights

        # Scale input by attention weights
        return x * y.expand_as(x)  # (B, C, H, W)