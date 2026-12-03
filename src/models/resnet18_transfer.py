"""ISKELET — ResNet-18 transfer ogrenme (B6).

Uc varyant (B9-1 deneyi tam olarak bunlari karsilastirir):
    frozen   : tum omurga donuk, yalniz fc egitilir
    partial  : stem + layer1 + layer2 donuk; layer3, layer4, fc egitilir  (ONERILEN)
    full     : her sey egitilir

Gerekce (formdan): erken katmanlar genel kenar/doku ozelliklerini tasir,
dermoskopiye ozgu yuksek seviye ozellikler icin layer3-4 acilir.

Planlanan API
-------------
    build_resnet18(n_classes=7, mode="partial", pretrained=True) -> nn.Module
    freeze_stages(model, stages: list[str]) -> None
    trainable_parameter_report(model) -> dict   # rapora yazilacak egitilebilir/toplam
    gradcam_target_layer(model) -> nn.Module    # layer4 (B10)
"""
from __future__ import annotations

raise NotImplementedError("resnet18_transfer.py henuz yazilmadi.")
