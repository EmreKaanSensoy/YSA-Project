"""ISKELET — sifirdan CNN (baseline, B6/B7).

Mimari (formda sabitlenmis): 5 evrisim blogu
    Conv2d 3x3 + BatchNorm + ReLU + MaxPool
    kanallar: 3 -> 32 -> 64 -> 128 -> 256 -> 256
    + GlobalAveragePooling + Dropout(0.4) + Linear(256 -> 7)
Hedef parametre sayisi: ~0,98M (raporda dogrulanmali).

Planlanan API
-------------
    class ScratchCNN(nn.Module):
        def __init__(self, n_classes=7, blocks=(32,64,128,256,256), dropout=0.4)
        def forward(self, x) -> Tensor
        @property
        def gradcam_target_layer(self) -> nn.Module   # son evrisim blogu (B10)

    count_parameters(model) -> int
"""
from __future__ import annotations

raise NotImplementedError("scratch_cnn.py henuz yazilmadi.")
