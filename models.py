import os
import math
import time
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FAMILY_NAMES = ["SINGLE_CARRIER", "FSK/MSK", "OFDM", "ANALOG/OTHER"]
NUM_CLASSES = 4

RADIOML_CLASSES = [
    "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
    "16APSK", "32APSK", "64APSK", "128APSK", "16QAM", "32QAM", "64QAM",
    "128QAM", "256QAM", "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC",
    "FM", "GMSK", "OQPSK",
]

STUDY_B_REGISTRY = {
    "M6: CV_MuSeRFNet (Hybrid)": {
        "short": "M6",
        "kind": "muserfnet",
        "ckpt": "best_cv_muserfnet_4cls_13k.pt",
        "params": 1898330,
        "has_denoiser": True,
        "color": "#00D4FF",
        "tagline": "Flagship gradient-decoupled hybrid (CGELU U-Net+TF + CV-MuSeNet + Clean C2R Bridge)",
    },
    "M5: AdaptedCVMuSeNet2D": {
        "short": "M5",
        "kind": "cvmusenet",
        "ckpt": "best_cvmusenet_2d_4cls_13k.pt",
        "params": 1851720,
        "has_denoiser": False,
        "color": "#CC79A7",
        "tagline": "2-task sensing-only complex residual CNN (adapted from Shin & Vuran, 2025)",
    },
    "M4: Real-GELU (Log-SNR)": {
        "short": "M4",
        "kind": "real",
        "ckpt": "best_real_rfnet_4cls_13k.pt",
        "params": 1901294,
        "has_denoiser": True,
        "color": "#FF6B35",
        "tagline": "Parameter-matched real-valued U-Net+Transformer twin (fastest GPU latency)",
    },
    "M3: CV-CGELU (Log-SNR)": {
        "short": "M3",
        "kind": "cv_cgelu",
        "ckpt": "best_cv_rfnet_4cls_13k_cgelu.pt",
        "params": 1875706,
        "has_denoiser": True,
        "color": "#00C896",
        "tagline": "Shared-backbone CV_RFNet with CGELU and 79-ch z/|z| phase-diff bridge",
    },
    "M2: CV-ModReLU (Log-SNR)": {
        "short": "M2",
        "kind": "cv_modrelu",
        "ckpt": "best_cv_rfnet_4cls_13k_logsnr.pt",
        "params": 1876570,
        "has_denoiser": True,
        "color": "#56B4E9",
        "tagline": "Shared-backbone CV_RFNet with ModReLU activation + Log-SNR objective",
    },
    "M1: CV-ModReLU (L1+FT)": {
        "short": "M1",
        "kind": "cv_modrelu",
        "ckpt": "best_cv_rfnet_4cls_13k_ft.pt",
        "params": 1876570,
        "has_denoiser": True,
        "color": "#F59E0B",
        "tagline": "Initial L1 complex-spectrum baseline + 6-epoch fine-tuning",
    },
}


# ==============================================================================
# 1. SHARED COMPLEX BUILDING BLOCKS
# ==============================================================================

class ComplexConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True):
        super().__init__()
        self.conv_r = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=bias)
        self.conv_i = nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        xr, xi = z.real, z.imag
        return torch.complex(
            (self.conv_r(xr) - self.conv_i(xi)).float(),
            (self.conv_r(xi) + self.conv_i(xr)).float(),
        )


class ComplexRMSNorm(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt((z.real ** 2 + z.imag ** 2).mean(dim=1, keepdim=True) + self.eps)
        return (z / rms) * self.weight


class ComplexBatchNorm2d(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        super().__init__()
        self.bn_r = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)
        self.bn_i = nn.BatchNorm2d(num_features, eps=eps, momentum=momentum)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.complex(self.bn_r(z.real.float()), self.bn_i(z.imag.float()))


class ModReLU(nn.Module):
    def __init__(self, num_channels: int):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, num_channels, 1, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        mag = torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-8)
        scale = F.relu(mag + self.bias) / mag
        return torch.complex(z.real * scale, z.imag * scale)


class CGELU(nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.complex(F.gelu(z.real), F.gelu(z.imag))


class CReLU(nn.Module):
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.complex(F.relu(z.real), F.relu(z.imag))


class ComplexResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, act_type: str = "modrelu"):
        super().__init__()
        self.conv1 = ComplexConv2d(in_ch, out_ch, 3, stride, 1)
        self.norm1 = ComplexRMSNorm(out_ch)
        self.act1 = ModReLU(out_ch) if act_type == "modrelu" else CGELU()
        self.conv2 = ComplexConv2d(out_ch, out_ch, 3, 1, 1)
        self.norm2 = ComplexRMSNorm(out_ch)
        self.act2 = ModReLU(out_ch) if act_type == "modrelu" else CGELU()
        self.skip = (
            ComplexConv2d(in_ch, out_ch, 1, stride, 0, bias=False)
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1(self.conv1(z)))
        h = self.norm2(self.conv2(h))
        return self.act2(h + self.skip(z))


class CVMuSeResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ComplexConv2d(in_ch, out_ch, 3, stride, 1)
        self.bn1 = ComplexBatchNorm2d(out_ch)
        self.act1 = CReLU()
        self.conv2 = ComplexConv2d(out_ch, out_ch, 3, 1, 1)
        self.bn2 = ComplexBatchNorm2d(out_ch)
        self.act2 = CReLU()
        self.skip = (
            nn.Sequential(
                ComplexConv2d(in_ch, out_ch, 1, stride, 0, bias=False),
                ComplexBatchNorm2d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.bn1(self.conv1(z)))
        h = self.bn2(self.conv2(h))
        return self.act2(h + self.skip(z))


def complex_upsample(z: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    return torch.complex(
        F.interpolate(z.real, size=size, mode="bilinear", align_corners=False),
        F.interpolate(z.imag, size=size, mode="bilinear", align_corners=False),
    )


class ComplexLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc_r = nn.Linear(in_features, out_features)
        self.fc_i = nn.Linear(in_features, out_features)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.complex(
            (self.fc_r(z.real) - self.fc_i(z.imag)).float(),
            (self.fc_r(z.imag) + self.fc_i(z.real)).float(),
        )


class ComplexMultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = ComplexLinear(dim, dim)
        self.k_proj = ComplexLinear(dim, dim)
        self.v_proj = ComplexLinear(dim, dim)
        self.o_proj = ComplexLinear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        B, N, D = z.shape
        H, Hd = self.num_heads, self.head_dim
        q = self.q_proj(z).view(B, N, H, Hd).transpose(1, 2)
        k = self.k_proj(z).view(B, N, H, Hd).transpose(1, 2)
        v = self.v_proj(z).view(B, N, H, Hd).transpose(1, 2)
        scores = (
            torch.matmul(q.real, k.real.transpose(-2, -1))
            + torch.matmul(q.imag, k.imag.transpose(-2, -1))
        ) * self.scale
        attn = self.drop(F.softmax(scores, dim=-1))
        out = torch.complex(
            torch.matmul(attn, v.real).float(),
            torch.matmul(attn, v.imag).float(),
        )
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, N, D))


class ComplexTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: int = 2, dropout: float = 0.1):
        super().__init__()
        self.attn = ComplexMultiHeadAttention(dim, num_heads, dropout)
        self.fc1 = ComplexLinear(dim, dim * mlp_ratio)
        self.fc2 = ComplexLinear(dim * mlp_ratio, dim)
        self.eps = 1e-6

    def _rms_norm(self, z: torch.Tensor) -> torch.Tensor:
        return z / torch.sqrt((z.real ** 2 + z.imag ** 2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z + self.attn(self._rms_norm(z))
        h = self.fc1(self._rms_norm(z))
        h = torch.complex(F.gelu(h.real), F.gelu(h.imag))
        return z + self.fc2(h)


# ==============================================================================
# 2. STUDY B MODELS (M1-M6) — CPU & CUDA COMPATIBLE
# ==============================================================================

class CV_RFNet(nn.Module):
    def __init__(self, num_classes=4, base_ch=24, num_heads=4, tf_layers=2, act_type="modrelu"):
        super().__init__()
        self.enc1 = ComplexResBlock(1, base_ch, 1, act_type)
        self.enc2 = ComplexResBlock(base_ch, base_ch * 2, 2, act_type)
        self.enc3 = ComplexResBlock(base_ch * 2, base_ch * 4, 2, act_type)
        self.enc4 = ComplexResBlock(base_ch * 4, base_ch * 4, 2, act_type)

        bottleneck_dim = base_ch * 4
        self.tf_blocks = nn.ModuleList(
            [ComplexTransformerBlock(bottleneck_dim, num_heads) for _ in range(tf_layers)]
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 32 * 17, bottleneck_dim) * 0.02)

        self.dec3 = ComplexResBlock(base_ch * 8, base_ch * 4, 1, act_type)
        self.dec2 = ComplexResBlock(base_ch * 6, base_ch * 2, 1, act_type)
        self.dec1 = ComplexResBlock(base_ch * 3, base_ch, 1, act_type)
        self.denoise_head = ComplexConv2d(base_ch, 1, 1, 1, 0)

        c2r_ch, seg_ch = base_ch * 3 + 7, base_ch * 2
        self.seg_in = nn.Sequential(
            nn.Conv2d(c2r_ch, seg_ch, 3, padding=1), nn.GroupNorm(4, seg_ch), nn.GELU()
        )
        self.seg_res = nn.Sequential(
            nn.Conv2d(seg_ch, seg_ch, 3, padding=1), nn.GroupNorm(4, seg_ch), nn.GELU(),
            nn.Conv2d(seg_ch, seg_ch, 3, padding=1), nn.GroupNorm(4, seg_ch),
        )
        self.seg_out = nn.Conv2d(seg_ch, num_classes, 1)
        self.cls_head = nn.Sequential(
            nn.Linear(c2r_ch + num_classes, base_ch * 2), nn.GELU(), nn.Linear(base_ch * 2, num_classes)
        )

    def _denoised_phase_features(self, z: torch.Tensor) -> torch.Tensor:
        mag = torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-8)
        u = z / mag
        dt = u[:, :, :, 1:] * u[:, :, :, :-1].conj()
        df = u[:, :, 1:, :] * u[:, :, :-1, :].conj()
        return torch.cat([
            z.real, z.imag, torch.log1p(mag),
            F.pad(dt.real, (0, 1, 0, 0)), F.pad(dt.imag, (0, 1, 0, 0)),
            F.pad(df.real, (0, 0, 0, 1)), F.pad(df.imag, (0, 0, 0, 1)),
        ], dim=1)

    def forward(self, x_noisy: torch.Tensor) -> Dict[str, torch.Tensor]:
        s1 = self.enc1(x_noisy)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.enc4(s3)
        B, C, Fp, Tp = b.shape
        tokens = b.flatten(2).transpose(1, 2) + torch.complex(self.pos_emb, torch.zeros_like(self.pos_emb))
        for blk in self.tf_blocks:
            tokens = blk(tokens)
        b = tokens.transpose(1, 2).view(B, C, Fp, Tp)
        d3 = self.dec3(torch.cat([complex_upsample(b, s3.shape[-2:]), s3], dim=1))
        d2 = self.dec2(torch.cat([complex_upsample(d3, s2.shape[-2:]), s2], dim=1))
        d1 = self.dec1(torch.cat([complex_upsample(d2, s1.shape[-2:]), s1], dim=1))
        x_denoised = x_noisy - self.denoise_head(d1)
        mag_d1 = torch.sqrt(d1.real ** 2 + d1.imag ** 2 + 1e-8)
        feat_real = torch.cat(
            [d1.real, d1.imag, torch.log1p(mag_d1), self._denoised_phase_features(x_denoised)], dim=1
        )
        h_seg = self.seg_in(feat_real)
        seg_logits = self.seg_out(F.gelu(h_seg + self.seg_res(h_seg)))
        cls_logits = self.cls_head(
            torch.cat([feat_real.mean(dim=(-2, -1)), seg_logits.amax(dim=(-2, -1))], dim=1)
        )
        return {
            "x_denoised": x_denoised.to(torch.complex64),
            "cls_logits": cls_logits.float(),
            "seg_logits": seg_logits.float(),
        }


class RMSNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, num_channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x / torch.sqrt((x ** 2).mean(dim=1, keepdim=True) + self.eps)) * self.weight


class RealResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=True)
        self.norm1 = RMSNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=True)
        self.norm2 = RMSNorm2d(out_ch)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, stride, 0, bias=False)
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        return F.gelu(self.norm2(self.conv2(h)) + self.skip(x))


class RealMultiHeadAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        H, Hd = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, N, H, Hd).transpose(1, 2)
        k = self.k_proj(x).view(B, N, H, Hd).transpose(1, 2)
        v = self.v_proj(x).view(B, N, H, Hd).transpose(1, 2)
        attn = self.drop(F.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1))
        return self.o_proj(torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D))


class RealTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, mlp_ratio: int = 2, dropout: float = 0.1):
        super().__init__()
        self.attn = RealMultiHeadAttention(dim, num_heads, dropout)
        self.fc1 = nn.Linear(dim, dim * mlp_ratio)
        self.fc2 = nn.Linear(dim * mlp_ratio, dim)
        self.eps = 1e-6

    def _rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        return x / torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self._rms_norm(x))
        return x + self.fc2(F.gelu(self.fc1(self._rms_norm(x))))


class Real_RFNet(nn.Module):
    def __init__(self, num_classes=4, base_ch=34, seg_ch=56, num_heads=4, tf_layers=2):
        super().__init__()
        self.enc1 = RealResBlock(2, base_ch, 1)
        self.enc2 = RealResBlock(base_ch, base_ch * 2, 2)
        self.enc3 = RealResBlock(base_ch * 2, base_ch * 4, 2)
        self.enc4 = RealResBlock(base_ch * 4, base_ch * 4, 2)
        bottleneck_dim = base_ch * 4
        self.tf_blocks = nn.ModuleList(
            [RealTransformerBlock(bottleneck_dim, num_heads) for _ in range(tf_layers)]
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 32 * 17, bottleneck_dim) * 0.02)
        self.dec3 = RealResBlock(base_ch * 8, base_ch * 4)
        self.dec2 = RealResBlock(base_ch * 6, base_ch * 2)
        self.dec1 = RealResBlock(base_ch * 3, base_ch)
        self.denoise_head = nn.Conv2d(base_ch, 2, 1, padding=0)
        feat_ch = base_ch + 3
        self.seg_in = nn.Sequential(
            nn.Conv2d(feat_ch, seg_ch, 3, padding=1), nn.GroupNorm(4, seg_ch), nn.GELU()
        )
        self.seg_res = nn.Sequential(
            nn.Conv2d(seg_ch, seg_ch, 3, padding=1), nn.GroupNorm(4, seg_ch), nn.GELU(),
            nn.Conv2d(seg_ch, seg_ch, 3, padding=1), nn.GroupNorm(4, seg_ch),
        )
        self.seg_out = nn.Conv2d(seg_ch, num_classes, 1)
        self.cls_head = nn.Sequential(
            nn.Linear(feat_ch + num_classes, base_ch * 2), nn.GELU(), nn.Linear(base_ch * 2, num_classes)
        )

    def forward(self, x_noisy: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_2ch = torch.cat([x_noisy.real, x_noisy.imag], dim=1).float()
        s1 = self.enc1(x_2ch)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.enc4(s3)
        B, C, Fp, Tp = b.shape
        tokens = b.flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.tf_blocks:
            tokens = blk(tokens)
        b = tokens.transpose(1, 2).view(B, C, Fp, Tp)
        d3 = self.dec3(torch.cat([F.interpolate(b, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=s1.shape[-2:], mode="bilinear", align_corners=False), s1], dim=1))
        x_den_2ch = x_2ch - self.denoise_head(d1)
        mag = torch.sqrt(x_den_2ch[:, 0:1] ** 2 + x_den_2ch[:, 1:2] ** 2 + 1e-8)
        feat_real = torch.cat([d1, x_den_2ch, torch.log1p(mag)], dim=1)
        h_seg = self.seg_in(feat_real)
        seg_logits = self.seg_out(F.gelu(h_seg + self.seg_res(h_seg)))
        cls_logits = self.cls_head(
            torch.cat([feat_real.mean(dim=(-2, -1)), seg_logits.amax(dim=(-2, -1))], dim=1)
        )
        x_den = torch.complex(x_den_2ch[:, 0:1].float(), x_den_2ch[:, 1:2].float())
        return {"x_denoised": x_den, "cls_logits": cls_logits.float(), "seg_logits": seg_logits.float()}


class AdaptedCVMuSeNet2D(nn.Module):
    def __init__(self, num_classes: int = 4, base_ch: int = 32):
        super().__init__()
        stem_cfgs = [
            (1, base_ch, 1),
            (base_ch, base_ch, 1),
            (base_ch, base_ch, 1),
            (base_ch, base_ch * 2, 2),
            (base_ch * 2, base_ch * 2, 1),
            (base_ch * 2, base_ch * 2, 1),
            (base_ch * 2, base_ch * 3, 2),
        ]
        stem_layers = []
        for ic, oc, st in stem_cfgs:
            stem_layers += [ComplexConv2d(ic, oc, 3, st, 1), ComplexBatchNorm2d(oc), CReLU()]
        self.stem = nn.Sequential(*stem_layers)

        c3 = base_ch * 3
        self.res_blocks = nn.Sequential(
            CVMuSeResBlock(c3, c3, 1),
            CVMuSeResBlock(c3, c3, 1),
            CVMuSeResBlock(c3, c3, 1),
            CVMuSeResBlock(c3, c3, 1),
        )
        feat_ch = c3 * 3
        self.seg_head = nn.Sequential(
            nn.Conv2d(feat_ch, base_ch * 2, 3, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch * 2, num_classes, 1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(feat_ch + num_classes, base_ch * 2),
            nn.ReLU(inplace=True),
            nn.Linear(base_ch * 2, num_classes),
        )

    def forward(self, x_noisy: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.res_blocks(self.stem(x_noisy))
        h_r = F.interpolate(h.real, size=x_noisy.shape[-2:], mode="bilinear", align_corners=False)
        h_i = F.interpolate(h.imag, size=x_noisy.shape[-2:], mode="bilinear", align_corners=False)
        mag = torch.sqrt(h_r ** 2 + h_i ** 2 + 1e-8)
        feat_real = torch.cat([h_r, h_i, mag], dim=1)
        seg_logits = self.seg_head(feat_real)
        cls_logits = self.cls_head(
            torch.cat([feat_real.mean(dim=(-2, -1)), seg_logits.amax(dim=(-2, -1))], dim=1)
        )
        return {
            "x_denoised": x_noisy.to(torch.complex64),
            "cls_logits": cls_logits.float(),
            "seg_logits": seg_logits.float(),
        }


class CV_MuSeRFNet(nn.Module):
    def __init__(self, num_classes=4, den_ch=16, muse_ch=24, num_heads=4, tf_layers=2):
        super().__init__()
        self.enc1 = ComplexResBlock(1, den_ch, 1, "cgelu")
        self.enc2 = ComplexResBlock(den_ch, den_ch * 2, 2, "cgelu")
        self.enc3 = ComplexResBlock(den_ch * 2, den_ch * 4, 2, "cgelu")
        self.enc4 = ComplexResBlock(den_ch * 4, den_ch * 4, 2, "cgelu")

        bottleneck_dim = den_ch * 4
        self.tf_blocks = nn.ModuleList(
            [ComplexTransformerBlock(bottleneck_dim, num_heads) for _ in range(tf_layers)]
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 32 * 17, bottleneck_dim) * 0.02)

        self.dec3 = ComplexResBlock(den_ch * 8, den_ch * 4, 1, "cgelu")
        self.dec2 = ComplexResBlock(den_ch * 6, den_ch * 2, 1, "cgelu")
        self.dec1 = ComplexResBlock(den_ch * 3, den_ch, 1, "cgelu")
        self.denoise_head = ComplexConv2d(den_ch, 1, 1, 1, 0)

        stem_cfgs = [
            (2, muse_ch, 1),
            (muse_ch, muse_ch, 1),
            (muse_ch, muse_ch, 1),
            (muse_ch, muse_ch * 2, 2),
            (muse_ch * 2, muse_ch * 2, 1),
            (muse_ch * 2, muse_ch * 2, 1),
            (muse_ch * 2, muse_ch * 3, 2),
        ]
        stem_layers = []
        for ic, oc, st in stem_cfgs:
            stem_layers += [ComplexConv2d(ic, oc, 3, st, 1), ComplexBatchNorm2d(oc), CReLU()]
        self.muse_stem = nn.Sequential(*stem_layers)

        c3 = muse_ch * 3
        self.muse_res = nn.Sequential(
            CVMuSeResBlock(c3, c3, 1),
            CVMuSeResBlock(c3, c3, 1),
            CVMuSeResBlock(c3, c3, 1),
            CVMuSeResBlock(c3, c3, 1),
        )

        feat_ch = c3 * 3 + den_ch * 3
        seg_ch = muse_ch * 2
        self.seg_head = nn.Sequential(
            nn.Conv2d(feat_ch, seg_ch, 3, padding=1),
            nn.BatchNorm2d(seg_ch),
            nn.GELU(),
            nn.Conv2d(seg_ch, seg_ch, 3, padding=1),
            nn.BatchNorm2d(seg_ch),
            nn.GELU(),
            nn.Conv2d(seg_ch, num_classes, 1),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(feat_ch + num_classes, seg_ch),
            nn.GELU(),
            nn.Linear(seg_ch, num_classes),
        )

    def forward(self, x_noisy: torch.Tensor) -> Dict[str, torch.Tensor]:
        s1 = self.enc1(x_noisy)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.enc4(s3)
        B, C, Fp, Tp = b.shape
        tokens = b.flatten(2).transpose(1, 2) + torch.complex(self.pos_emb, torch.zeros_like(self.pos_emb))
        for blk in self.tf_blocks:
            tokens = blk(tokens)
        b = tokens.transpose(1, 2).view(B, C, Fp, Tp)
        d3 = self.dec3(torch.cat([complex_upsample(b, s3.shape[-2:]), s3], dim=1))
        d2 = self.dec2(torch.cat([complex_upsample(d3, s2.shape[-2:]), s2], dim=1))
        d1 = self.dec1(torch.cat([complex_upsample(d2, s1.shape[-2:]), s1], dim=1))
        x_denoised = x_noisy - self.denoise_head(d1)

        x_sense_in = torch.cat([x_noisy, x_denoised.detach()], dim=1)
        h_muse = self.muse_res(self.muse_stem(x_sense_in))
        h_up = complex_upsample(h_muse, x_noisy.shape[-2:])

        mag_h = torch.sqrt(h_up.real ** 2 + h_up.imag ** 2 + 1e-8)
        d1_det = d1.detach()
        mag_d1 = torch.sqrt(d1_det.real ** 2 + d1_det.imag ** 2 + 1e-8)
        feat_real = torch.cat(
            [h_up.real, h_up.imag, mag_h, d1_det.real, d1_det.imag, torch.log1p(mag_d1)], dim=1
        )
        seg_logits = self.seg_head(feat_real)
        cls_logits = self.cls_head(
            torch.cat([feat_real.mean(dim=(-2, -1)), seg_logits.amax(dim=(-2, -1))], dim=1)
        )
        return {
            "x_denoised": x_denoised.to(torch.complex64),
            "cls_logits": cls_logits.float(),
            "seg_logits": seg_logits.float(),
        }


def build_study_b_model(model_label: str, device: torch.device) -> nn.Module:
    kind = STUDY_B_REGISTRY[model_label]["kind"]
    if kind == "muserfnet":
        m = CV_MuSeRFNet(num_classes=NUM_CLASSES, den_ch=16, muse_ch=24, num_heads=4, tf_layers=2)
    elif kind == "cvmusenet":
        m = AdaptedCVMuSeNet2D(num_classes=NUM_CLASSES, base_ch=32)
    elif kind == "real":
        m = Real_RFNet(num_classes=NUM_CLASSES, base_ch=34, seg_ch=56, num_heads=4, tf_layers=2)
    elif kind == "cv_cgelu":
        m = CV_RFNet(num_classes=NUM_CLASSES, base_ch=24, num_heads=4, tf_layers=2, act_type="cgelu")
    else:
        m = CV_RFNet(num_classes=NUM_CLASSES, base_ch=24, num_heads=4, tf_layers=2, act_type="modrelu")
    return m.to(device).eval()


def load_study_b_checkpoint(model_label: str, ckpt_dir: str, device: torch.device) -> Tuple[Optional[nn.Module], bool, str]:
    """Returns (model_or_None, is_live_weights, path_checked)."""
    fname = STUDY_B_REGISTRY[model_label]["ckpt"]
    fpath = os.path.join(ckpt_dir, fname)
    if not os.path.isfile(fpath):
        return None, False, fpath
    model = build_study_b_model(model_label, device)
    state = torch.load(fpath, map_location=device, weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # Strip DataParallel 'module.' prefix if present
    clean_state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
    model.load_state_dict(clean_state, strict=True)
    model.eval()
    return model, True, fpath


@torch.no_grad()
def run_study_b_live(model: nn.Module, x_noisy_np: np.ndarray, device: torch.device) -> Tuple[dict, float]:
    """Runs live PyTorch inference on a single (256, 129) complex64 spectrogram."""
    x_t = torch.from_numpy(x_noisy_np.astype(np.complex64))[None, None, :, :].to(device)
    t0 = time.perf_counter()
    if device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x_t)
        torch.cuda.synchronize()
    else:
        out = model(x_t)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "x_denoised": out["x_denoised"][0, 0].detach().cpu().numpy(),
        "seg_probs": torch.sigmoid(out["seg_logits"])[0].detach().cpu().numpy(),
        "cls_probs": torch.sigmoid(out["cls_logits"])[0].detach().cpu().numpy(),
    }, latency_ms
