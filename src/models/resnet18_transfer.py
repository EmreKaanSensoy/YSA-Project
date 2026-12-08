"""ResNet-18 transfer öğrenme modeli (B6 / B9-1).

Üç dondurma (freezing) modu desteklenir:
    frozen  : tüm omurga donuk, yalnız ``fc`` eğitilir.
    partial : ``stem`` (conv1, bn1), ``layer1`` ve ``layer2`` donuk;
              ``layer3``, ``layer4`` ve ``fc`` eğitilir (önerilen / varsayılan).
    full    : hiçbir katman donuk değil, tüm ağ ince ayara (fine-tuning) açıktır.

Donuk katmanlardaki ``BatchNorm2d`` katmanları ``model.train()`` çağrılsa bile
``eval()`` modunda tutulur; böylece ImageNet ``running_mean`` / ``running_var``
istatistikleri bozulmaz.

Model sözleşmesi
----------------
* ``build_model(cfg, mode=None) -> nn.Module``
* girdi 3x224x224, çıktı 7 logit (softmax DEĞİL)
* ``gradcam_target_layer(model) -> nn.Module`` (``model.layer4``)

Kullanım
--------
    python -m src.models.resnet18_transfer --self-test
    python -m src.models.resnet18_transfer --summary
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config
else:
    from ..config import get, load_config


VALID_MODES = ("frozen", "partial", "full")
ALL_BACKBONE_STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")


def _stage_modules(backbone: nn.Module, stage: str) -> list[nn.Module]:
    """Bir aşama adını ResNet-18 alt modüllerine eşler."""
    if stage == "stem":
        return [backbone.conv1, backbone.bn1]
    if stage in ("layer1", "layer2", "layer3", "layer4", "fc"):
        return [getattr(backbone, stage)]
    raise ValueError(f"Gecersiz ResNet-18 asamasi: {stage!r}")


class ResNet18Transfer(nn.Module):
    """Donuk katmanlarda BatchNorm istatistiklerini koruyan ResNet-18 sarmalayıcısı."""

    def __init__(
        self,
        n_classes: int = 7,
        pretrained: bool = True,
        frozen_stages: Iterable[str] = (),
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, n_classes)

        self.backbone = backbone
        self.frozen_stages: tuple[str, ...] = ()
        if frozen_stages:
            freeze_stages(self, list(frozen_stages))

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            backbone = self.__dict__.get("_modules", {}).get("backbone")
            if backbone is not None and hasattr(backbone, name):
                return getattr(backbone, name)
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def train(self, mode: bool = True) -> "ResNet18Transfer":
        super().train(mode)
        if mode and self.frozen_stages:
            for stage in self.frozen_stages:
                for mod in _stage_modules(self.backbone, stage):
                    for sub in mod.modules():
                        if isinstance(sub, nn.BatchNorm2d):
                            sub.eval()
        return self


def freeze_stages(model: nn.Module, stages: list[str]) -> None:
    """Belirtilen aşamaların parametrelerini dondurur ve BN katmanlarını eval() yapar."""
    inner = getattr(model, "module", model)
    backbone = getattr(inner, "backbone", inner)
    stage_tuple = tuple(stages)

    for stage in stage_tuple:
        for mod in _stage_modules(backbone, stage):
            for p in mod.parameters():
                p.requires_grad = False
            for sub in mod.modules():
                if isinstance(sub, nn.BatchNorm2d):
                    sub.eval()

    if hasattr(inner, "frozen_stages"):
        existing = list(getattr(inner, "frozen_stages", ()))
        for s in stage_tuple:
            if s not in existing:
                existing.append(s)
        inner.frozen_stages = tuple(existing)


def build_resnet18(
    n_classes: int = 7,
    mode: str = "partial",
    pretrained: bool = True,
    frozen_stages: Iterable[str] | None = None,
) -> nn.Module:
    """ResNet-18 transfer öğrenme modelini istenen dondurma modunda kurar."""
    if mode not in VALID_MODES:
        raise ValueError(f"Gecersiz mode={mode!r}. Gecerli secenekler: {VALID_MODES}")

    if mode == "frozen":
        stages: tuple[str, ...] = ALL_BACKBONE_STAGES
    elif mode == "partial":
        if frozen_stages is None:
            cfg = load_config()
            stages = tuple(get(cfg, "models.resnet18.frozen_stages", ["stem", "layer1", "layer2"]))
        else:
            stages = tuple(frozen_stages)
    else:  # full
        stages = ()

    return ResNet18Transfer(
        n_classes=n_classes,
        pretrained=pretrained,
        frozen_stages=stages,
    )


def build_model(cfg: dict[str, Any], mode: str | None = None) -> nn.Module:
    """Yapılandırmadan ResNet-18 kurar (ortak model sözleşmesi girişi)."""
    classes = get(cfg, "data.classes", [])
    n_classes = len(classes) if classes else 7
    effective_mode = mode if mode is not None else "partial"
    pretrained = bool(get(cfg, "models.resnet18.pretrained", True))
    frozen_stages = get(cfg, "models.resnet18.frozen_stages", ["stem", "layer1", "layer2"])
    return build_resnet18(
        n_classes=n_classes,
        mode=effective_mode,
        pretrained=pretrained,
        frozen_stages=frozen_stages if effective_mode == "partial" else None,
    )


def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """Grad-CAM hedef katmanı (DataParallel sarmalı varsa açar)."""
    inner = getattr(model, "module", model)
    return inner.layer4


def trainable_parameter_report(model: nn.Module) -> dict[str, int | float]:
    """Eğitilebilir ve toplam parametre sayılarıyla oranını döndürür."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "trainable": trainable,
        "total": total,
        "ratio": round(trainable / total, 6) if total > 0 else 0.0,
    }


def print_mode_parameter_table(pretrained: bool = False) -> None:
    """Üç dondurma modu için parametre özet tablosunu yazdırır."""
    cfg = load_config()
    classes = get(cfg, "data.classes", [])
    n_classes = len(classes) if classes else 7
    frozen_stages = get(cfg, "models.resnet18.frozen_stages", ["stem", "layer1", "layer2"])

    print("| Mod | Eğitilebilir | Toplam | Oran |")
    print("|---|---:|---:|---:|")
    for mode in VALID_MODES:
        m = build_resnet18(
            n_classes=n_classes,
            mode=mode,
            pretrained=pretrained,
            frozen_stages=frozen_stages if mode == "partial" else None,
        )
        rep = trainable_parameter_report(m)
        print(
            f"| {mode} | {rep['trainable']:,} | {rep['total']:,} | {rep['ratio'] * 100:.2f}% |"
        )


# --------------------------------------------------------------------------- #
def self_test() -> int:
    cfg = load_config()
    use_pretrained = bool(get(cfg, "models.resnet18.pretrained", True))

    if use_pretrained:
        try:
            _ = build_model(cfg, mode="partial")
        except Exception as exc:
            warnings.warn(
                f"On egitimli agirliklar indirilemedi ({exc}); pretrained=False ile devam ediliyor.",
                UserWarning,
            )
            print(f"[UYARI] Internet/agirlik erisimi yok, pretrained=False ile test ediliyor: {exc}")
            use_pretrained = False

    print("=== 1) uc mod icin parametre tablosu ===")
    print_mode_parameter_table(pretrained=use_pretrained)

    x = torch.randn(2, 3, 224, 224)
    for mode in VALID_MODES:
        print(f"\n=== 2) mod={mode} kontrolleri ===")
        m = build_resnet18(n_classes=7, mode=mode, pretrained=use_pretrained)

        # Cikti sekli ve logit kontrolu
        m.eval()
        with torch.no_grad():
            y = m(x)
        assert y.shape == (2, 7), f"beklenmeyen cikti sekli: {y.shape}"
        assert not torch.allclose(y.sum(dim=1), torch.ones(2), atol=1e-3), "cikti logit olmali"

        # gradcam_target_layer kontrolu
        layer = gradcam_target_layer(m)
        assert layer is m.layer4, "gradcam_target_layer layer4 dondurmeli"

        # Donuk parametre ve BN eval kontrolu
        m.train()
        for stage in m.frozen_stages:
            for mod in _stage_modules(m.backbone, stage):
                for p in mod.parameters():
                    assert not p.requires_grad, f"{mode}/{stage} parametresi donuk degil"
                for sub in mod.modules():
                    if isinstance(sub, nn.BatchNorm2d):
                        assert not sub.training, f"{mode}/{stage} BN eval() modunda kalmali"

        # Optimizer adimi sonrasi donuk BN running_mean degismemeli
        if m.frozen_stages:
            bn_before = m.bn1.running_mean.clone()
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
            out = m(torch.randn(2, 3, 224, 224))
            loss = nn.CrossEntropyLoss()(out, torch.tensor([0, 4]))
            loss.backward()
            opt.step()
            assert torch.equal(bn_before, m.bn1.running_mean), (
                f"{mode}: donuk bn1.running_mean optimizer adimi sonrasi degisti!"
            )

        rep = trainable_parameter_report(m)
        print(
            f"  cikti={tuple(y.shape)}, egitilebilir={rep['trainable']:,}/{rep['total']:,}, "
            f"hedef_katman=layer4, donuk_BN=OK"
        )

    print("\n=== 3) sozlesme: build_model(cfg, mode=...) ===")
    cfg_test = dict(cfg)
    cfg_test["models"] = dict(cfg["models"])
    cfg_test["models"]["resnet18"] = dict(cfg["models"]["resnet18"], pretrained=use_pretrained)
    m_contract = build_model(cfg_test, mode="partial")
    assert isinstance(m_contract, ResNet18Transfer)
    print(f"  build_model(cfg, mode='partial') -> {type(m_contract).__name__}")

    print("\nTUM TESTLER GECTI")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ResNet-18 transfer ogrenme modeli (B6).")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--summary", action="store_true", help="uc mod icin parametre tablosunu bas")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.summary:
        print_mode_parameter_table(pretrained=False)
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
