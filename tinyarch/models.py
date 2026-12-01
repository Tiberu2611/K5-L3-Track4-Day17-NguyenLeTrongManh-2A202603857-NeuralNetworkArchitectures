"""Bước 3 · các kiến trúc khác để thử thay CNN: RNN/LSTM/GRU (đọc ảnh từng hàng), CNN + attention, ViT, Mamba.
Cùng cỡ ~13-25k tham số. raw_mlp và cnn ở tinyarch/raw.py, tinyarch/conv.py.

Image models read x as 1x28x28. Sequence models read the image row by row: 28 steps x 28 pixels
("đọc từng hàng, trả lời ở hàng cuối"), so they must carry what they saw in a state.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import TransformerBlock
from .mamba import MambaBlock
from .raw import RawMLP
from .conv import CNN


def conv_stem(c1=16, c2=32):
    """28x28 -> 7x7 feature map with c2 channels."""
    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))


class CNNAttention(nn.Module):
    """Same conv stem, then ONE self-attention block over the 7x7 = 49 positions."""
    def __init__(self, c=32):
        super().__init__()
        self.stem = conv_stem(16, c)
        self.pos = nn.Parameter(torch.zeros(1, 49, c))
        self.block = TransformerBlock(c, heads=2)
        self.norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, 10)

    def forward(self, x):
        t = self.stem(x).flatten(2).transpose(1, 2) + self.pos    # (B, 49, c)
        return self.head(self.norm(self.block(t)).mean(1))


class TinyViT(nn.Module):
    """Patches 4x4 -> 49 tokens, no convolution after the patch embedding."""
    def __init__(self, dim=32, depth=2, patch=4):
        super().__init__()
        self.embed = nn.Conv2d(1, dim, patch, stride=patch)       # = linear projection of each patch
        n = (28 // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads=2) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.norm(self.blocks(t)).mean(1))


def rows(x):
    """1x28x28 image -> sequence of 28 rows, each a 28-vector."""
    return x.squeeze(1)


class RowRNN(nn.Module):
    def __init__(self, cell="lstm", hidden=64):
        super().__init__()
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(28, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x):
        out, _ = self.rnn(rows(x))
        return self.head(out[:, -1])                              # answer after the last row


class RowMamba(nn.Module):
    def __init__(self, dim=32, depth=2, d_state=8):
        super().__init__()
        self.inp = nn.Linear(28, dim)
        self.blocks = nn.ModuleList([MambaBlock(dim, d_state) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        h = self.inp(rows(x))
        for n, b in zip(self.norms, self.blocks):
            h = h + b(n(h))                                       # residual, pre-norm
        return self.head(h[:, -1])


class RowTransformer(nn.Module):
    """Rows as tokens with a causal mask would be fairer; this one sees all rows at once."""
    def __init__(self, dim=32, depth=2):
        super().__init__()
        self.inp = nn.Linear(28, dim)
        self.pos = nn.Parameter(torch.randn(1, 28, dim) * 0.02)
        self.blocks = nn.Sequential(*[TransformerBlock(dim, heads=2) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.inp(rows(x)) + self.pos)).mean(1))


class CompactCNN(nn.Sequential):
    """Một conv 7×7 tạo bản đồ 13×13 trước khi pooling."""
    def __init__(self, channels=16, pool_stride=3):
        grid = (13 - 4) // pool_stride + 1
        super().__init__(
            nn.Conv2d(1, channels, kernel_size=7, stride=2, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=4, stride=pool_stride),
            nn.Flatten(),
            nn.Linear(channels * grid * grid, 10),
        )


class SingleConvCNN(nn.Module):
    """One learned digit template per class; take its strongest spatial response."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 10, kernel_size=9)

    def forward(self, x):
        x = F.avg_pool2d(x, 2)             # 28×28 -> 14×14
        return self.conv(x).amax((-2, -1))  # (B, 10, 6, 6) -> (B, 10)


class OneWeightCNN(nn.Module):
    """A learned ink gain and a fixed seven-segment digit decoder."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1, bias=False)
        nn.init.ones_(self.conv.weight)
        # Bits from least significant: top, upper right, lower right, bottom,
        # lower left, upper left, middle (standard seven-segment notation).
        self.register_buffer("digit_masks", torch.tensor(
            [63, 6, 91, 79, 102, 109, 125, 7, 127, 111], dtype=torch.uint8))

    def forward(self, x):
        from .data import MEAN, STD
        grid = F.adaptive_avg_pool2d(x * STD + MEAN, (7, 5))
        ink = self.conv(grid).squeeze(1)
        segments = torch.stack([
            ink[:, 0:2, 1:4].amax((1, 2)), ink[:, 1:3, 3:5].amax((1, 2)),
            ink[:, 4:6, 3:5].amax((1, 2)), ink[:, 5:7, 1:4].amax((1, 2)),
            ink[:, 4:6, 0:2].amax((1, 2)), ink[:, 1:3, 0:2].amax((1, 2)),
            ink[:, 3, 1:4].amax(1),
        ], dim=1)
        bits = torch.arange(7, device=x.device, dtype=torch.uint8)
        templates = ((self.digit_masks[:, None] >> bits) & 1).to(x.dtype)
        return -(segments[:, None] - templates).square().sum(-1)


MODELS = {
    "one_weight": lambda **k: OneWeightCNN(),
    "single_conv": lambda **k: SingleConvCNN(),
    "cnn_1k": lambda **k: CompactCNN(channels=7, pool_stride=4),
    "compact_cnn": lambda **k: CompactCNN(),
    "raw_mlp": lambda **k: RawMLP(),
    "cnn": lambda **k: CNN(**k),
    "cnn_attn": lambda **k: CNNAttention(),
    "vit": lambda **k: TinyViT(),
    "rnn": lambda **k: RowRNN("rnn", 96),
    "lstm": lambda **k: RowRNN("lstm", 64),
    "gru": lambda **k: RowRNN("gru", 72),
    "mamba": lambda **k: RowMamba(),
    "row_tf": lambda **k: RowTransformer(),
}

FAMILY = {"raw_mlp": "MLP", "cnn": "CNN", "compact_cnn": "CNN", "cnn_1k": "CNN", "cnn_attn": "CNN+attention", "vit": "Transformer",
          "rnn": "recurrence", "lstm": "recurrence", "gru": "recurrence", "mamba": "state-space",
          "row_tf": "Transformer", "single_conv": "CNN", "one_weight": "CNN"}


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
