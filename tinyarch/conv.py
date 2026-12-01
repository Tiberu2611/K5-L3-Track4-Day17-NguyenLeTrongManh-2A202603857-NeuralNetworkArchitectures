"""Bước 2 · Tự viết convolution, rồi ráp một CNN nhỏ.

TODO-2: conv2d() bằng unfold + nhân ma trận. Đây chính là "weight sharing": CÙNG một kernel
nhân với MỌI ô 3x3 của ảnh.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv2d(x, w, b, padding=1):
    """x: (B, C_in, H, W); w: (C_out, C_in, k, k); b: (C_out,). Stride 1.
    Trả về (B, C_out, H_out, W_out), giống hệt F.conv2d(x, w, b, padding=padding).

    Các bước:
      1. cols = F.unfold(x, k, padding=padding)   -> (B, C_in*k*k, L): mỗi cột là một ô k x k
      2. out  = w.reshape(C_out, -1) @ cols + b[:, None]   -> (B, C_out, L)  (b thành (C_out, 1) để cộng theo cột)
      3. reshape về (B, C_out, H_out, W_out), với H_out = H + 2*padding - k + 1
    """
    batch, _, height, width = x.shape
    channels, _, kernel_h, kernel_w = w.shape
    cols = F.unfold(x, (kernel_h, kernel_w), padding=padding)
    out = w.reshape(channels, -1) @ cols + b[:, None]
    out_h = height + 2 * padding - kernel_h + 1
    out_w = width + 2 * padding - kernel_w + 1
    return out.reshape(batch, channels, out_h, out_w)


class MyConv2d(nn.Module):
    """Lớp conv dùng conv2d() của bạn."""
    def __init__(self, c_in, c_out, k=3, padding=1):
        super().__init__()
        self.w = nn.Parameter(torch.randn(c_out, c_in, k, k) * math.sqrt(2 / (c_in * k * k)))
        self.b = nn.Parameter(torch.zeros(c_out))
        self.padding = padding

    def forward(self, x):
        return conv2d(x, self.w, self.b, self.padding)


class CNN(nn.Module):
    """CNN của bạn, có vài núm vặn để cải tiến ở Bước 3 (đổi MỘT núm mỗi lần).

    width   số kênh conv đầu (conv sau = 2 x width)
    head    "flatten": giữ VỊ TRÍ của đặc trưng · "gap": lấy trung bình toàn ảnh (quên vị trí)
    bn      thêm BatchNorm sau mỗi conv
    dropout xác suất dropout trước lớp cuối
    depth   1: một conv và pool 4x4; 2: hai conv và pool 2x2 như baseline
    """
    def __init__(self, width=8, head="flatten", bn=False, dropout=0.0, depth=2):
        super().__init__()
        if depth not in (1, 2):
            raise ValueError("depth phải là 1 hoặc 2")
        c1, c2 = width, 2 * width
        norm = (lambda c: nn.BatchNorm2d(c)) if bn else (lambda c: nn.Identity())
        if depth == 1:
            self.features = nn.Sequential(
                MyConv2d(1, c1), norm(c1), nn.ReLU(), nn.MaxPool2d(4))  # 28 -> 7
            channels = c1
        else:
            self.features = nn.Sequential(
                MyConv2d(1, c1), norm(c1), nn.ReLU(), nn.MaxPool2d(2),  # 28 -> 14
                MyConv2d(c1, c2), norm(c2), nn.ReLU(), nn.MaxPool2d(2)) # 14 -> 7
            channels = c2
        self.head_kind = head
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(channels * 49 if head == "flatten" else channels, 10)

    def forward(self, x):
        f = self.features(x)                                    # (B, channels, 7, 7)
        f = f.flatten(1) if self.head_kind == "flatten" else f.mean((2, 3))
        return self.head(self.drop(f))
