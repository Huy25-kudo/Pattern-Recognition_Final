"""
[THÀNH VIÊN 3] Kiến trúc DDAMFN (Dual-Direction Attention Mixed Feature Network) bằng PyTorch.

Cài đặt bám sát bản chính thức DDAMFN++ (Zhang et al., Electronics 2023,
https://github.com/SainingZhang/DDAMFN) để có thể nạp trực tiếp trọng số pretrained
(MixedFeatureNet pretrained MS-Celeb-1M rồi huấn luyện nhận diện biểu cảm trên AffectNet / RAF-DB).

Kiến trúc gồm 2 thành phần chính:
1. MixedFeatureNet (Backbone, ~3.2M tham số): các khối Mixed Depthwise Convolution (MDConv)
   với nhiều kích thước kernel (3x3 → 9x9) + Coordinate Attention bên trong mỗi khối, cho ra
   feature map (B, 512, 7, 7) từ ảnh khuôn mặt căn chỉnh 112x112.
2. Dual-Direction Attention (DDA) heads: mỗi head dùng 2 depthwise conv dạng dải (1x7 và 7x1)
   để mã hóa ngữ cảnh theo phương dọc và phương ngang, sinh attention map (B, 512, 7, 7).
   Các head được hợp nhất bằng phép max theo từng phần tử, nhân với feature map, rồi đi qua
   Global Depthwise Conv 7x7 (GDConv) và tầng Linear phân loại.

Tên các module (`features`, `cat_head{i}`, `Linear`, `fc`) giữ đúng như bản gốc để
state_dict của checkpoint chính thức nạp được trực tiếp qua `load_pretrained()`.

# TODO: [THÀNH VIÊN 3] Có thể tùy chỉnh số đầu chú ý (`num_head`), tỷ lệ `dropout`,
# hoặc đổi file pretrained (AffectNet-8 / RAF-DB) để fine-tune.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Các khối cơ bản của MixedFeatureNet
# ==============================================================================
class ConvBlock(nn.Module):
    """Conv2d + BatchNorm2d + PReLU."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel: Tuple[int, int] = (1, 1),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_c, out_c, kernel_size=kernel, groups=groups, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_c)
        self.prelu = nn.PReLU(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.bn(self.conv(x)))


class LinearBlock(nn.Module):
    """Conv2d + BatchNorm2d (không có hàm kích hoạt)."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel: Tuple[int, int] = (1, 1),
        stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_c, out_c, kernel_size=kernel, groups=groups, stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class HSwish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.relu6(x + 3.0) / 6.0


class CoordAtt(nn.Module):
    """Coordinate Attention (Hou et al., 2021) dùng bên trong các khối của backbone."""

    def __init__(self, inp: int, oup: int, groups: int = 32) -> None:
        super().__init__()
        mip = max(8, inp // groups)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mip)
        self.conv2 = nn.Conv2d(mip, oup, kernel_size=1)
        self.conv3 = nn.Conv2d(mip, oup, kernel_size=1)
        self.act = HSwish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = F.adaptive_avg_pool2d(x, (h, 1))                        # (B, C, H, 1)
        x_w = F.adaptive_avg_pool2d(x, (1, w)).permute(0, 1, 3, 2)    # (B, C, W, 1)
        y = self.act(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        a_h = self.conv2(y_h).sigmoid()                               # (B, C, H, 1)
        a_w = self.conv3(y_w.permute(0, 1, 3, 2)).sigmoid()           # (B, C, 1, W)
        return x * a_h * a_w


class MDConv(nn.Module):
    """Mixed Depthwise Convolution: chia kênh thành nhóm, mỗi nhóm dùng 1 kích thước kernel."""

    def __init__(
        self,
        channels: int,
        kernel_size: Sequence[int],
        split_out_channels: Sequence[int],
        stride: Tuple[int, int],
    ) -> None:
        super().__init__()
        if sum(split_out_channels) != channels:
            raise ValueError("split_out_channels phải có tổng bằng channels")
        self.split_channels = list(split_out_channels)
        self.mixed_depthwise_conv = nn.ModuleList(
            [
                nn.Conv2d(ch, ch, k, stride=stride, padding=k // 2, groups=ch, bias=False)
                for ch, k in zip(self.split_channels, kernel_size)
            ]
        )
        # Bản gốc khai báo bn/prelu nhưng không dùng trong forward; giữ lại để khớp state_dict.
        self.bn = nn.BatchNorm2d(channels)
        self.prelu = nn.PReLU(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.mixed_depthwise_conv) == 1:
            return self.mixed_depthwise_conv[0](x)
        chunks = torch.split(x, self.split_channels, dim=1)
        return torch.cat([conv(t) for conv, t in zip(self.mixed_depthwise_conv, chunks)], dim=1)


class MixDepthWise(nn.Module):
    """Inverted bottleneck: 1x1 expand → MDConv → Coordinate Attention → 1x1 project."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        residual: bool = False,
        stride: Tuple[int, int] = (2, 2),
        groups: int = 1,
        kernel_size: Sequence[int] = (3, 5, 7),
        split_out_channels: Sequence[int] = (64, 32, 32),
    ) -> None:
        super().__init__()
        self.conv = ConvBlock(in_c, groups)
        self.conv_dw = MDConv(groups, kernel_size, split_out_channels, stride)
        self.CA = CoordAtt(groups, groups)
        self.project = LinearBlock(groups, out_c)
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.project(self.CA(self.conv_dw(self.conv(x))))
        return x + out if self.residual else out


class MixResidual(nn.Module):
    def __init__(
        self,
        c: int,
        num_block: int,
        groups: int,
        kernel_size: Sequence[int],
        split_out_channels: Sequence[int],
    ) -> None:
        super().__init__()
        self.model = nn.Sequential(
            *[
                MixDepthWise(
                    c, c, residual=True, stride=(1, 1), groups=groups,
                    kernel_size=kernel_size, split_out_channels=split_out_channels,
                )
                for _ in range(num_block)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_mixed_feature_net() -> nn.Sequential:
    """
    Backbone MixedFeatureNet (phần trích đặc trưng, bỏ tầng embedding cuối như bản gốc):
    (B, 3, 112, 112) -> (B, 512, 7, 7).
    """
    return nn.Sequential(
        ConvBlock(3, 64, kernel=(3, 3), stride=(2, 2), padding=(1, 1)),               # 0: 56x56
        ConvBlock(64, 64, kernel=(3, 3), stride=(1, 1), padding=(1, 1), groups=64),   # 1
        MixDepthWise(64, 64, stride=(2, 2), groups=128,
                     kernel_size=[3, 5, 7], split_out_channels=[64, 32, 32]),          # 2: 28x28
        MixResidual(64, num_block=9, groups=128,
                    kernel_size=[3, 5], split_out_channels=[96, 32]),                  # 3
        MixDepthWise(64, 128, stride=(2, 2), groups=256,
                     kernel_size=[3, 5, 7], split_out_channels=[128, 64, 64]),         # 4: 14x14
        MixResidual(128, num_block=16, groups=256,
                    kernel_size=[3, 5], split_out_channels=[192, 64]),                 # 5
        MixDepthWise(128, 256, stride=(2, 2), groups=1024,
                     kernel_size=[3, 5, 7, 9], split_out_channels=[256, 256, 256, 256]),  # 6: 7x7
        MixResidual(256, num_block=6, groups=512,
                    kernel_size=[3, 5, 7], split_out_channels=[172, 170, 170]),        # 7
        ConvBlock(256, 512),                                                           # 8
    )


# ==============================================================================
# 2. Dual-Direction Attention head
# ==============================================================================
class DualDirectionAttention(nn.Module):
    """
    Dual-Direction Attention: thay pooling trung bình của Coordinate Attention bằng 2 depthwise
    conv dạng dải 1x7 (gộp theo phương ngang) và 7x1 (gộp theo phương dọc), giúp mạng học
    trọng số riêng cho từng vị trí — ví dụ hàng chứa mắt và hàng chứa miệng.
    """

    def __init__(self, channels: int = 512, groups: int = 32, spatial: int = 7) -> None:
        super().__init__()
        self.Linear_h = LinearBlock(channels, channels, kernel=(1, spatial), groups=channels)
        self.Linear_w = LinearBlock(channels, channels, kernel=(spatial, 1), groups=channels)
        mip = max(8, channels // groups)
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mip)
        self.conv2 = nn.Conv2d(mip, channels, kernel_size=1)
        self.conv3 = nn.Conv2d(mip, channels, kernel_size=1)
        self.relu = HSwish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        x_h = self.Linear_h(x)                         # (B, C, H, 1)
        x_w = self.Linear_w(x).permute(0, 1, 3, 2)     # (B, C, W, 1)
        y = self.relu(self.bn1(self.conv1(torch.cat([x_h, x_w], dim=2))))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        a_h = self.conv2(y_h).sigmoid()                          # (B, C, H, 1)
        a_w = self.conv3(y_w.permute(0, 1, 3, 2)).sigmoid()      # (B, C, 1, W)
        return a_h * a_w                                         # attention map (B, C, H, W)


class DDAHead(nn.Module):
    def __init__(self, channels: int = 512) -> None:
        super().__init__()
        self.CoordAtt = DualDirectionAttention(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.CoordAtt(x)


class AttentionLoss(nn.Module):
    """
    Attention loss của DDAMFN: khuyến khích các head chú ý vào những vùng khác nhau
    bằng cách nghịch đảo trung bình MSE giữa các cặp attention map
    (MSE càng lớn — các head càng khác nhau — thì loss càng nhỏ).
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, heads: List[torch.Tensor]) -> torch.Tensor:
        if len(heads) < 2:
            return heads[0].new_tensor(0.0)
        mses = [
            F.mse_loss(heads[i].float(), heads[j].float())
            for i in range(len(heads))
            for j in range(i + 1, len(heads))
        ]
        return len(mses) / (torch.stack(mses).sum() + self.eps)


# ==============================================================================
# 3. DDAMFN
# ==============================================================================
class DDAMFN(nn.Module):
    """
    Dual-Direction Attention Mixed Feature Network cho nhận diện buồn ngủ.

    Đầu vào: Tensor ảnh khuôn mặt căn chỉnh (B, 3, 112, 112), chuẩn hóa ImageNet.
    Đầu ra:
        - Mặc định (`return_attention=False`): logits (B, num_classes).
        - `return_attention=True`: (logits, list attention map của từng head) để tính
          CrossEntropyLoss + lambda * AttentionLoss khi huấn luyện.
    """

    def __init__(
        self,
        num_classes: int = 2,
        num_head: int = 2,
        dropout: float = 0.2,
        pretrained_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        if num_head < 1:
            raise ValueError("num_head phải >= 1")
        self.num_classes = num_classes
        self.num_head = num_head
        feature_dim = 512

        self.features = build_mixed_feature_net()
        for i in range(num_head):
            setattr(self, f"cat_head{i}", DDAHead(feature_dim))
        # Global Depthwise Conv 7x7 -> 1x1 (giữ trọng số riêng cho từng vị trí không gian)
        self.Linear = LinearBlock(feature_dim, feature_dim, kernel=(7, 7), groups=feature_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(feature_dim, num_classes)

        self._init_weights()
        if pretrained_path is not None:
            self.load_pretrained(pretrained_path)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def heads(self) -> List[nn.Module]:
        return [getattr(self, f"cat_head{i}") for i in range(self.num_head)]

    def head_parameters(self) -> List[nn.Parameter]:
        """Tham số tầng phân loại (khởi tạo mới khi fine-tune) — dùng learning rate cao hơn."""
        return list(self.fc.parameters())

    def load_pretrained(
        self,
        weights_path: Union[str, Path],
        strict: bool = False,
    ) -> Tuple[List[str], List[str]]:
        """
        Nạp trọng số pretrained (checkpoint DDAMFN++ chính thức hoặc checkpoint của dự án).
        Các tensor không khớp kích thước (vd: tầng `fc` 7/8 lớp biểu cảm) được bỏ qua.
        """
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file pretrained weights: {path}")

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = checkpoint
        if isinstance(checkpoint, dict):
            for key in ("model_state_dict", "state_dict"):
                if key in checkpoint:
                    state_dict = checkpoint[key]
                    break
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}

        model_dict = self.state_dict()
        compatible = {
            k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape
        }
        if not compatible:
            raise RuntimeError(f"File {path} không chứa trọng số tương thích với DDAMFN")
        missing, unexpected = self.load_state_dict(compatible, strict=strict)
        return list(missing), list(unexpected)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        feat = self.features(x)                     # (B, 512, 7, 7)
        if feat.shape[-2:] != (7, 7):
            raise ValueError(
                f"DDAMFN yêu cầu ảnh đầu vào 112x112 (feature map 7x7), nhận được {tuple(x.shape[-2:])}"
            )
        heads = [head(feat) for head in self.heads]
        att = heads[0]
        for h in heads[1:]:
            att = torch.maximum(att, h)

        pooled = self.Linear(feat * att).flatten(1)  # (B, 512)
        logits = self.fc(self.dropout(pooled))
        if return_attention:
            return logits, heads
        return logits

    @torch.no_grad()
    def fuse_for_inference(self) -> "DDAMFN":
        """Gộp Conv2d + BatchNorm2d (chỉ dùng cho suy luận; KHÔNG lưu state_dict sau khi gộp)."""
        from torch.nn.utils.fusion import fuse_conv_bn_eval

        self.eval()
        for module in self.modules():
            if isinstance(module, (ConvBlock, LinearBlock)) and isinstance(module.bn, nn.BatchNorm2d):
                module.conv = fuse_conv_bn_eval(module.conv, module.bn)
                module.bn = nn.Identity()
        return self


class DDAMFNInferenceRunner:
    """
    Bộ chạy suy luận tối ưu cho Web App (batch 1, ảnh 112x112).

    MixedFeatureNet có ~1300 phép toán nhỏ mỗi lần forward nên bị giới hạn bởi overhead phía CPU.
    Runner gộp Conv+BN và trên GPU ghi lại toàn bộ forward thành CUDA Graph (giảm từ ~25 ms
    xuống ~3 ms/frame). Tự động quay về chế độ eager nếu không ghi được graph.
    """

    def __init__(self, model: DDAMFN, device: torch.device, use_cuda_graph: bool = True) -> None:
        import copy
        import threading

        self.device = torch.device(device)
        self.model = copy.deepcopy(model).to(self.device).fuse_for_inference()
        self._lock = threading.Lock()
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        if use_cuda_graph and self.device.type == "cuda":
            try:
                self._capture_graph()
            except Exception:  # noqa: BLE001 — graph capture không khả dụng: dùng eager
                self._graph = None

    @torch.no_grad()
    def _capture_graph(self) -> None:
        self._static_x = torch.zeros(1, 3, 112, 112, device=self.device)
        stream = torch.cuda.Stream(self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.model(self._static_x)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._static_y = self.model(self._static_x)
        self._graph = graph

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Trả về logits (B, num_classes) trên CPU-or-device của mô hình."""
        x = x.to(self.device, non_blocking=True)
        if self._graph is not None and tuple(x.shape) == (1, 3, 112, 112):
            with self._lock:  # bộ đệm tĩnh của CUDA Graph không an toàn đa luồng
                self._static_x.copy_(x)
                self._graph.replay()
                return self._static_y.clone()
        return self.model(x)
