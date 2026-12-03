"""Sıfırdan CNN — temel karşılaştırma (baseline), Emre / İş Bölümü §4.

Mimari (öneri formu B6 ve İş Bölümü'nde sabitlenmiş)
---------------------------------------------------
5 blok:  [Conv2d 3x3 (padding=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2)]
kanallar: 3 -> 32 -> 64 -> 128 -> 256 -> 256
ardından: GlobalAveragePooling -> Dropout(0.4) -> Linear(256 -> 7)

224 piksellik girdi beş MaxPool'dan sonra 7x7'ye iner (224 / 2^5 = 7).
Parametre sayısı ~0,98M; kesin değer ``count_parameters()`` ile alınır ve
AYNEN rapora yazılır (İş Bölümü: "Bu sayı aynen rapora yazılır").

Model sözleşmesi (iki model dosyası da uyar)
-------------------------------------------
* ``build_model(cfg) -> nn.Module``
* girdi 3x224x224, çıktı 7 logit (softmax DEĞİL; kayıp fonksiyonu
  CrossEntropyLoss logit bekler)
* ``gradcam_target_layer(model)`` -> son evrişim bloğu (Esra Grad-CAM'de
  bu katmanı kullanır)

Kullanım
--------
    python -m src.models.scratch_cnn --self-test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config
else:
    from ..config import get, load_config


class ConvBlock(nn.Module):
    """Conv3x3(padding=1) -> BatchNorm -> ReLU -> MaxPool2."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.bn(self.conv(x))))


class ScratchCNN(nn.Module):
    """Sıfırdan eğitilen 5 bloklu CNN (baseline)."""

    def __init__(
        self,
        n_classes: int = 7,
        blocks: tuple[int, ...] = (32, 64, 128, 256, 256),
        dropout: float = 0.4,
        in_ch: int = 3,
    ) -> None:
        super().__init__()
        self.block_channels = tuple(blocks)

        layers = []
        prev = in_ch
        for out_ch in blocks:
            layers.append(ConvBlock(prev, out_ch))
            prev = out_ch
        self.features = nn.Sequential(*layers)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(prev, n_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x).flatten(1)
        x = self.dropout(x)
        return self.classifier(x)  # 7 logit, softmax YOK

    @property
    def gradcam_target_layer(self) -> nn.Module:
        """Son evrişim bloğu (Grad-CAM hedefi)."""
        return self.features[-1]


# --------------------------------------------------------------------------- #
# Model sözleşmesi
# --------------------------------------------------------------------------- #
def build_model(cfg: dict) -> nn.Module:
    """Yapılandırmadan sıfırdan CNN kurar (sözleşme girişi)."""
    classes = get(cfg, "data.classes", [])
    n_classes = len(classes) if classes else 7
    blocks = tuple(get(cfg, "models.scratch_cnn.blocks", [32, 64, 128, 256, 256]))
    dropout = float(get(cfg, "models.scratch_cnn.dropout", 0.4))
    return ScratchCNN(n_classes=n_classes, blocks=blocks, dropout=dropout)


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Grad-CAM hedef katmanı (sözleşme girişi)."""
    inner = getattr(model, "module", model)  # DataParallel sarmaliysa
    return inner.gradcam_target_layer


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    params = model.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def parameter_report(model: nn.Module) -> dict[str, int | float]:
    total = count_parameters(model)
    trainable = count_parameters(model, trainable_only=True)
    return {
        "total": total,
        "trainable": trainable,
        "total_millions": round(total / 1e6, 4),
    }


# --------------------------------------------------------------------------- #
def self_test() -> int:
    cfg = load_config()
    model = build_model(cfg)

    print("=== 1) parametre sayisi ===")
    rep = parameter_report(model)
    print(f"  toplam     : {rep['total']:,}")
    print(f"  egitilebilir: {rep['trainable']:,}")
    print(f"  milyon     : {rep['total_millions']} M   (hedef ~0,98M)")
    assert 0.95e6 <= rep["total"] <= 1.02e6, f"parametre sayisi beklenen aralikta degil: {rep['total']}"
    assert rep["total"] == rep["trainable"], "sifirdan modelde tum parametreler egitilebilir olmali"

    print("\n=== 2) cikti bicimi ===")
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    print(f"  girdi : {tuple(x.shape)}")
    print(f"  cikti : {tuple(y.shape)}  (batch, 7 logit)")
    print(f"  deger araligi: [{float(y.min()):.3f}, {float(y.max()):.3f}]")
    assert y.shape == (2, 7), y.shape
    sm = y.softmax(dim=1).sum(dim=1)
    assert torch.allclose(sm, torch.ones(2), atol=1e-5), "softmax toplami 1 degil"
    assert not torch.allclose(y.sum(dim=1), torch.ones(2), atol=1e-3), (
        "cikti zaten olasilik gibi gorunuyor - logit dondurulmeli, softmax uygulanmamali"
    )

    print("\n=== 3) blok cikisinda uzamsal boyut (7x7 olmali) ===")
    with torch.no_grad():
        feats = model.features(x)
    print(f"  features cikisi: {tuple(feats.shape)}")
    assert feats.shape[1:] == (256, 7, 7), feats.shape

    print("\n=== 4) blok blok kanal/boyut izi ===")
    h = x
    with torch.no_grad():
        for i, blk in enumerate(model.features, 1):
            h = blk(h)
            print(f"  blok {i}: {tuple(h.shape[1:])}")

    print("\n=== 5) Grad-CAM hedef katmani ===")
    layer = gradcam_target_layer(model)
    print(f"  tur: {type(layer).__name__}")
    print(f"  son conv kanal sayisi: {layer.conv.out_channels}")
    assert layer is model.features[-1], "hedef katman son evrisim blogu degil"

    print("\n=== 6) geri yayilim calisiyor mu ===")
    model.train()
    out = model(torch.randn(2, 3, 224, 224))
    loss = nn.CrossEntropyLoss()(out, torch.tensor([0, 4]))
    loss.backward()
    n_grad = sum(1 for p in model.parameters() if p.grad is not None)
    print(f"  kayip: {loss.detach().item():.4f}   gradyan alan tensor: {n_grad}/{len(list(model.parameters()))}")
    assert n_grad == len(list(model.parameters())), "bazi parametreler gradyan almadi"

    print("\n=== 7) sozlesme: build_model(cfg) ===")
    print(f"  build_model(cfg) -> {type(build_model(cfg)).__name__}")

    print(f"\nRAPORA YAZILACAK PARAMETRE SAYISI: {rep['total']:,} ({rep['total_millions']} M)")
    print("\nTUM TESTLER GECTI")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Sifirdan CNN (baseline).")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--summary", action="store_true", help="yalniz parametre ozetini bas")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.summary:
        rep = parameter_report(build_model(load_config()))
        print(f"toplam {rep['total']:,} ({rep['total_millions']} M), egitilebilir {rep['trainable']:,}")
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
