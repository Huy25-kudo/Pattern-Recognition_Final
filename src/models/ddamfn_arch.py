"""
[THÀNH VIÊN 3] Cài đặt kiến trúc DDAMFN (Dual-Direction Attention Mixed Feature Network)
bằng PyTorch thuần, tối ưu cho ảnh khuôn mặt đã căn chỉnh kích thước 112x112.

Kiến trúc gồm 2 thành phần chính:
1. MixedFeatureNet (Backbone): Sử dụng các khối Mixed Depthwise Convolution (MDConv)
   kết hợp nhiều kích thước kernel (3x3, 5x5, 7x7) để trích xuất đồng thời chi tiết
   vùng mắt nhỏ và cấu trúc tổng thể khuôn mặt với số tham số gọn nhẹ (~2M params).
2. Dual-Direction Attention Head (CoordAttHead): Tách attention theo 2 phương trực giao
   (ngang X và dọc Y) giúp mạng định vị chính xác vùng mắt (trên) và vùng miệng (dưới)
   trên ảnh khuôn mặt đã căn chỉnh nằm ngang.

# TODO: [THÀNH VIÊN 3] Bạn có thể tùy chỉnh số lượng đầu chú ý (`num_head`),
# tỷ lệ `dropout`, hoặc load trọng số pretrained FER để fine-tune tăng độ chính xác.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    """Khối cơ bản Conv2d + BatchNorm2d + PReLU/SiLU."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
    ) -> None:
        padding = (kernel_size - 1) // 2
        layers: List[nn.Module] = [
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.PReLU(out_ch))
        super().__init__(*layers)


def _split_channels(total_ch: int, num_groups: int) -> List[int]:
    """Chia số kênh đều cho các nhánh kernel khác nhau trong MDConv."""
    base = total_ch // num_groups
    splits = [base] * num_groups
    splits[0] += total_ch - sum(splits)
    return splits


class MixedDepthwiseConv2d(nn.Module):
    """
    Mixed Depthwise Convolution (MDConv):
    Chia các kênh thành nhiều nhóm nhỏ và áp dụng song song các kernel đa tỉ lệ
    (vd: 3x3, 5x5, 7x7) rồi nối lại.
    """

    def __init__(
        self,
        channels: int,
        kernel_sizes: Sequence[int] = (3, 5, 7),
        stride: int = 1,
    ) -> None:
        super().__init__()
        self.splits = _split_channels(channels, len(kernel_sizes))
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(
                    ch,
                    ch,
                    kernel_size=k,
                    stride=stride,
                    padding=(k - 1) // 2,
                    groups=ch,
                    bias=False,
                )
                for ch, k in zip(self.splits, kernel_sizes)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        chunks = torch.split(x, self.splits, dim=1)
        out = [branch(chunk) for branch, chunk in zip(self.branches, chunks)]
        return torch.cat(out, dim=1)


class MixedBottleneck(nn.Module):
    """Khối Inverted Residual Bottleneck sử dụng Mixed Depthwise Convolution."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        expand_ch: int,
        stride: int = 1,
        kernel_sizes: Sequence[int] = (3, 5),
    ) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            ConvBNAct(in_ch, expand_ch, kernel_size=1, stride=1, act=True),
            MixedDepthwiseConv2d(expand_ch, kernel_sizes=kernel_sizes, stride=stride),
            nn.BatchNorm2d(expand_ch),
            nn.PReLU(expand_ch),
            ConvBNAct(expand_ch, out_ch, kernel_size=1, stride=1, act=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


class MixedFeatureNet(nn.Module):
    """
    Backbone trích xuất đặc trưng khuôn mặt từ ảnh 112x112 -> feature map (B, 512, 7, 7).
    """

    def __init__(self, out_channels: int = 512) -> None:
        super().__init__()
        # Stem: 112x112 -> 56x56
        self.stem = nn.Sequential(
            ConvBNAct(3, 64, kernel_size=3, stride=2, act=True),
            ConvBNAct(64, 64, kernel_size=3, stride=1, groups=64, act=True),
        )

        # Stage 1: 56x56 -> 28x28
        self.stage1 = nn.Sequential(
            MixedBottleneck(64, 64, expand_ch=128, stride=2, kernel_sizes=(3, 5)),
            MixedBottleneck(64, 64, expand_ch=128, stride=1, kernel_sizes=(3, 5)),
            MixedBottleneck(64, 64, expand_ch=128, stride=1, kernel_sizes=(3, 5)),
        )

        # Stage 2: 28x28 -> 14x14
        self.stage2 = nn.Sequential(
            MixedBottleneck(64, 128, expand_ch=256, stride=2, kernel_sizes=(3, 5, 7)),
            MixedBottleneck(128, 128, expand_ch=256, stride=1, kernel_sizes=(3, 5, 7)),
            MixedBottleneck(128, 128, expand_ch=256, stride=1, kernel_sizes=(3, 5, 7)),
            MixedBottleneck(128, 128, expand_ch=256, stride=1, kernel_sizes=(3, 5, 7)),
        )

        # Stage 3: 14x14 -> 7x7
        self.stage3 = nn.Sequential(
            MixedBottleneck(128, 256, expand_ch=512, stride=2, kernel_sizes=(3, 5, 7)),
            MixedBottleneck(256, 256, expand_ch=512, stride=1, kernel_sizes=(3, 5, 7)),
            ConvBNAct(256, out_channels, kernel_size=1, stride=1, act=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return x  # (B, 512, 7, 7)


class DualDirectionAttentionHead(nn.Module):
    """
    Đầu chú ý hai chiều (Dual-Direction / Coordinate Attention Head).

    Phân tách pooling theo trục tung (H) và trục hoành (W), giúp bảo toàn tọa độ
    không gian của mắt và miệng trên ảnh khuôn mặt đã căn chỉnh.
    """

    def __init__(self, channels: int = 512, reduction: int = 16) -> None:
        super().__init__()
        mid_ch = max(16, channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.conv_reduce = nn.Sequential(
            nn.Conv2d(channels, mid_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.Hardswish(inplace=True),
        )
        self.conv_h = nn.Conv2d(mid_ch, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid_ch, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        x_h = self.pool_h(x)                  # (B, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)      # (B, C, H+W, 1)
        y = self.conv_reduce(y)

        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)         # (B, mid_ch, 1, W)

        att_h = torch.sigmoid(self.conv_h(y_h))  # (B, C, H, 1)
        att_w = torch.sigmoid(self.conv_w(y_w))  # (B, C, 1, W)
        att_map = att_h * att_w                  # (B, C, H, W)

        attended = x * att_map
        return attended, att_map


class AttentionLoss(nn.Module):
    """
    Hàm mất mát đa dạng hóa Attention (Attention Diversity Loss) cho DDAMFN.

    Khuyến khích các đầu chú ý (`num_head >= 2`) tập trung vào những vùng khuôn mặt
    khác nhau (ví dụ: Head 1 tập trung vào mí mắt, Head 2 tập trung vào miệng ngáp),
    tránh hiện tượng các head học trùng lặp nhau.
    """

    def __init__(self, margin: float = 0.2) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, head_vectors: List[torch.Tensor]) -> torch.Tensor:
        if len(head_vectors) < 2:
            return head_vectors[0].new_tensor(0.0)

        # Chuẩn hóa L2 từng vector đặc trưng của mỗi head: (B, C)
        normed = [F.normalize(vec, p=2, dim=1) for vec in head_vectors]
        pair_losses: List[torch.Tensor] = []

        for i in range(len(normed)):
            for j in range(i + 1, len(normed)):
                # Phạt nếu độ tương đồng cosine giữa 2 head vượt quá margin
                cos_sim = (normed[i] * normed[j]).sum(dim=1)
                pair_losses.append(F.relu(cos_sim - self.margin).mean())

        return torch.stack(pair_losses).mean()


class DDAMFN(nn.Module):
    """
    Dual-Direction Attention Mixed Feature Network (DDAMFN) cho nhận diện buồn ngủ.

    Đầu vào: Tensor ảnh khuôn mặt căn chỉnh (B, 3, 112, 112).
    Đầu ra:
        - Mặc định (`return_attention=False`): logits shape (B, num_classes).
        - Khi huấn luyện với AttentionLoss (`return_attention=True`):
          tuple (logits, head_vectors) để kết hợp CrossEntropyLoss + lambda * AttentionLoss.
    """

    def __init__(
        self,
        num_classes: int = 2,
        num_head: int = 2,
        dropout: float = 0.2,
        pretrained_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_head = num_head
        feature_dim = 512

        self.backbone = MixedFeatureNet(out_channels=feature_dim)
        self.attention_heads = nn.ModuleList(
            [DualDirectionAttentionHead(channels=feature_dim) for _ in range(num_head)]
        )
        # Global Depthwise Conv (7x7 -> 1x1) bảo toàn trọng số từng vùng không gian
        self.gdconv = nn.Sequential(
            nn.Conv2d(
                feature_dim,
                feature_dim,
                kernel_size=7,
                stride=1,
                padding=0,
                groups=feature_dim,
                bias=False,
            ),
            nn.BatchNorm2d(feature_dim),
        )
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)

        self._init_weights()

        if pretrained_path is not None:
            self.load_pretrained(pretrained_path)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def load_pretrained(
        self,
        weights_path: Union[str, Path],
        strict: bool = False,
    ) -> Tuple[List[str], List[str]]:
        """
        Tùy chọn nạp trọng số pretrained (hỗ trợ transfer learning: tự động bỏ qua
        các lớp có kích thước không khớp như tầng classifier cuối).
        """
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file pretrained weights: {path}")

        checkpoint = torch.load(path, map_location="cpu")
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("model_state_dict")
                or checkpoint.get("state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint

        model_dict = self.state_dict()
        compatible_dict = {
            k: v
            for k, v in state_dict.items()
            if k in model_dict and model_dict[k].shape == v.shape
        }
        missing, unexpected = self.load_state_dict(compatible_dict, strict=strict)
        return missing, unexpected

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        feat_map = self.backbone(x)  # (B, 512, 7, 7)

        attended_maps: List[torch.Tensor] = []
        head_vectors: List[torch.Tensor] = []
        for head in self.attention_heads:
            attended, _ = head(feat_map)
            attended_maps.append(attended)
            head_vectors.append(F.adaptive_avg_pool2d(attended, 1).flatten(1))

        # Hợp nhất các bản đồ đặc trưng sau Dual-Direction Attention
        fused_map = torch.stack(attended_maps, dim=0).mean(dim=0)

        # Dùng GDConv nếu kích thước đúng 7x7 (ảnh 112x112), fallback AdaptiveAvgPool nếu khác
        if fused_map.shape[-2:] == (7, 7):
            pooled = self.gdconv(fused_map).flatten(1)
        else:
            pooled = F.adaptive_avg_pool2d(fused_map, 1).flatten(1)

        logits = self.classifier(self.dropout(pooled))
        if return_attention:
            return logits, head_vectors
        return logits
