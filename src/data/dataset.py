"""PyTorch Dataset / DataLoader katmanı (Emre, İş Bölümü §1).

Sözleşme (iki kişi de buna dayanıyor)
------------------------------------
* ``HAM10000Dataset.__getitem__`` -> ``(tensor, label, image_id)``.
  ``image_id`` Esra'nın Grad-CAM ve BER kayıtları için zorunludur, çünkü
  ``reports/ber.csv`` satırları image_id ile eşlenir.
* Sınıf sırası her yerde ``configs/default.yaml -> data.classes`` ile sabit:
  ``[akiec, bcc, bkl, df, mel, nv, vasc]``; ``mel`` indeksi 4.
* Etiket, bölme CSV'sindeki ``dx_idx`` sütunundan okunur (make_splits.py üretir).
* Görüntüler ``data/interim/ham10000_224`` önbelleğinden gelir (preprocess.py).
* Sınıf ağırlıkları ``data/splits/split_lesion_seed42.json`` içindeki
  ``class_weights_train`` alanından okunur; kodda sabit yazılmaz.

Veri artırma (yalnız train)
---------------------------
``augment.enabled`` true ise RandomHorizontalFlip(0.5), RandomVerticalFlip(0.5),
RandomRotation(20), ColorJitter(0.1, 0.1, 0.1, 0.05). Her durumda ToTensor +
ImageNet Normalize. Doğrulama ve testte artırma YOK.

SINIRLILIK NOTU (rapor §7'ye girecek): RandomRotation(20) döndürdüğü görüntünün
köşelerinde siyah üçgenler bırakır. Bu, çalışmanın ölçtüğü kenar artefaktlarına
(vinyet) benzeyen yapay bir sinyaldir. Artırma yalnız eğitimde uygulandığı için
test ölçümlerini doğrudan kirletmez, ama modelin "koyu köşe" ile ilişki kurmayı
öğrenmesine yol açabilir; Sınırlılıklar bölümünde açıkça yazılacak.

Kullanım
--------
    python -m src.data.dataset --self-test
    python -m src.data.dataset --self-test --cache-dir <sahte-onbellek>
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config, resolve
else:
    from ..config import get, load_config, resolve

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------------------- #
class HAM10000Dataset(Dataset):
    """Önbelleklenmiş 224x224 görüntüler üzerinden tek bir bölmeyi sunar."""

    def __init__(
        self,
        split_csv: str | Path,
        cache_dir: str | Path,
        split: str,
        transform: Any = None,
        ext: str = "jpg",
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split 'train', 'val' veya 'test' olmali, verilen: {split}")

        self.cache_dir = Path(cache_dir)
        self.split = split
        self.transform = transform
        self.ext = ext

        df = pd.read_csv(split_csv)
        for col in ("image_id", "dx_idx", "split"):
            if col not in df.columns:
                raise ValueError(f"Bolme CSV'sinde '{col}' sutunu yok: {split_csv}")
        df = df[df["split"] == split].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"'{split}' bolmesi bos: {split_csv}")

        self.image_ids: list[str] = df["image_id"].tolist()
        self.labels: list[int] = df["dx_idx"].astype(int).tolist()
        self.dx: list[str] = df["dx"].tolist() if "dx" in df.columns else []

        if not self.cache_dir.is_dir():
            raise FileNotFoundError(
                f"Onbellek dizini yok: {self.cache_dir}\n"
                "Once: python -m src.data.preprocess"
            )

    def __len__(self) -> int:
        return len(self.image_ids)

    def path_for(self, image_id: str) -> Path:
        return self.cache_dir / f"{image_id}.{self.ext}"

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        image_id = self.image_ids[index]
        label = self.labels[index]
        path = self.path_for(image_id)
        try:
            with Image.open(path) as im:
                img = im.convert("RGB")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Onbellekte goruntu yok: {path}\n"
                "Once: python -m src.data.preprocess"
            ) from exc

        if self.transform is not None:
            img = self.transform(img)
        return img, label, image_id

    def class_counts(self, n_classes: int) -> list[int]:
        counts = [0] * n_classes
        for y in self.labels:
            counts[y] += 1
        return counts


# --------------------------------------------------------------------------- #
def build_transforms(cfg: dict, train: bool) -> transforms.Compose:
    """Artırma yalnız train ve ``augment.enabled`` true ise uygulanır."""
    mean = get(cfg, "preprocess.mean", [0.485, 0.456, 0.406])
    std = get(cfg, "preprocess.std", [0.229, 0.224, 0.225])

    ops: list[Any] = []
    if train and bool(get(cfg, "augment.enabled", True)):
        cj = get(cfg, "augment.color_jitter", {}) or {}
        ops += [
            transforms.RandomHorizontalFlip(p=float(get(cfg, "augment.hflip_p", 0.5))),
            transforms.RandomVerticalFlip(p=float(get(cfg, "augment.vflip_p", 0.5))),
            # NOT: donus kosede siyah ucgen birakir -> Sinirliliklar bolumu
            transforms.RandomRotation(degrees=float(get(cfg, "augment.rotation_deg", 20))),
            transforms.ColorJitter(
                brightness=float(cj.get("brightness", 0.1)),
                contrast=float(cj.get("contrast", 0.1)),
                saturation=float(cj.get("saturation", 0.1)),
                hue=float(cj.get("hue", 0.05)),
            ),
        ]
    ops += [transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)]
    return transforms.Compose(ops)


def split_paths(cfg: dict, split_seed: int | None = None) -> tuple[Path, Path]:
    """Bölme CSV'si ve JSON özetinin yollarını döndürür."""
    seed = split_seed if split_seed is not None else int(get(cfg, "split.seed", 42))
    splits_dir = resolve(get(cfg, "data.splits_dir", "data/splits"))
    csv_path = splits_dir / f"split_lesion_seed{seed}.csv"
    json_path = csv_path.with_suffix(".json")
    return csv_path, json_path


def load_class_weights(cfg: dict, split_seed: int | None = None) -> torch.Tensor:
    """make_splits.py'nin yazdığı JSON'dan sınıf ağırlıklarını okur.

    Ağırlıklar kodda sabit yazılmaz; sıra ``data.classes`` ile aynıdır.
    """
    classes = get(cfg, "data.classes", [])
    _, json_path = split_paths(cfg, split_seed)
    if not json_path.exists():
        raise FileNotFoundError(
            f"Bolme ozeti yok: {json_path}\nOnce: python -m src.data.make_splits"
        )
    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    weights = summary.get("class_weights_train")
    if not weights:
        raise ValueError(f"'class_weights_train' alani yok: {json_path}")
    missing = [c for c in classes if c not in weights]
    if missing:
        raise ValueError(f"Agirliklarda eksik sinif(lar): {missing}")
    return torch.tensor([float(weights[c]) for c in classes], dtype=torch.float32)


def _worker_init_fn(worker_id: int) -> None:
    """Her worker'a türetilmiş ama belirlenimci bir tohum verir."""
    base = torch.initial_seed() % (2**31)
    seed = (base + worker_id) % (2**31)
    np.random.seed(seed)
    random.seed(seed)


def build_loaders(
    cfg: dict,
    seed: int,
    split_csv: str | Path | None = None,
    cache_dir: str | Path | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    augment: bool | None = None,
    splits: tuple[str, ...] = SPLITS,
    ext: str = "jpg",
) -> dict[str, Any]:
    """train/val/test DataLoader'larını ve yardımcı bilgileri döndürür.

    ``augment`` verilirse ``cfg['augment']['enabled']`` geçici olarak ezilir
    (Deney 3 / ``--no-augment`` için).
    """
    if augment is not None:
        cfg = json.loads(json.dumps({k: v for k, v in cfg.items() if k != "_config_path"}))
        cfg.setdefault("augment", {})["enabled"] = bool(augment)

    csv_default, _ = split_paths(cfg)
    csv_path = Path(split_csv) if split_csv else csv_default
    cache = Path(cache_dir) if cache_dir else resolve(
        get(cfg, "data.interim_dir", "data/interim/ham10000_224")
    )
    bs = int(batch_size if batch_size is not None else get(cfg, "train.batch_size", 32))
    nw = int(num_workers if num_workers is not None else get(cfg, "train.num_workers", 2))

    pin = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed)

    loaders: dict[str, Any] = {}
    datasets: dict[str, HAM10000Dataset] = {}
    for split in splits:
        is_train = split == "train"
        ds = HAM10000Dataset(
            split_csv=csv_path,
            cache_dir=cache,
            split=split,
            transform=build_transforms(cfg, train=is_train),
            ext=ext,
        )
        datasets[split] = ds
        loaders[split] = DataLoader(
            ds,
            batch_size=bs,
            shuffle=is_train,
            num_workers=nw,
            pin_memory=pin,
            drop_last=False,
            generator=generator if is_train else None,
            worker_init_fn=_worker_init_fn if nw > 0 else None,
            persistent_workers=nw > 0,
        )

    return {
        "loaders": loaders,
        "datasets": datasets,
        "class_weights": load_class_weights(cfg),
        "classes": get(cfg, "data.classes", []),
        "split_csv": str(csv_path),
        "cache_dir": str(cache),
        "batch_size": bs,
        "augment": bool(get(cfg, "augment.enabled", True)),
    }


# --------------------------------------------------------------------------- #
def self_test(cache_dir: str | None, split_csv: str | None, num_workers: int) -> int:
    cfg = load_config()
    classes = get(cfg, "data.classes", [])
    print("[self-test] sinif sirasi:", classes)
    print(f"[self-test] mel indeksi: {classes.index('mel')} (4 olmali)")
    assert classes.index("mel") == 4, "mel indeksi 4 degil!"

    w = load_class_weights(cfg)
    print(f"[self-test] sinif agirliklari: {[round(float(x), 4) for x in w]}")
    assert len(w) == len(classes)

    print("\n[self-test] transform zincirleri:")
    for train in (True, False):
        names = [type(t).__name__ for t in build_transforms(cfg, train=train).transforms]
        print(f"  train={train}: {names}")
    tr_names = [type(t).__name__ for t in build_transforms(cfg, train=True).transforms]
    va_names = [type(t).__name__ for t in build_transforms(cfg, train=False).transforms]
    assert "RandomRotation" in tr_names, "train'de artirma yok"
    assert "RandomRotation" not in va_names, "val/test'te artirma VAR - hata"
    assert va_names == ["ToTensor", "Normalize"], va_names

    no_aug = [type(t).__name__ for t in build_transforms(
        {**cfg, "augment": {**(cfg.get("augment") or {}), "enabled": False}}, train=True
    ).transforms]
    print(f"  train, augment.enabled=False: {no_aug}")
    assert no_aug == ["ToTensor", "Normalize"], no_aug

    if not cache_dir:
        print("\n[self-test] --cache-dir verilmedi, DataLoader testi atlandi.")
        print("[self-test] TAMAM (sozlesme denetimleri gecti)")
        return 0

    print(f"\n[self-test] DataLoader testi (onbellek: {cache_dir})")
    bundle = build_loaders(
        cfg,
        seed=42,
        split_csv=split_csv,
        cache_dir=cache_dir,
        batch_size=4,
        num_workers=num_workers,
        splits=("test",),
    )
    loader = bundle["loaders"]["test"]
    x, y, ids = next(iter(loader))
    print(f"  batch: x={tuple(x.shape)} y={tuple(y.shape)} dtype={x.dtype}")
    print(f"  image_id ornegi: {list(ids)[:2]}")
    print(f"  deger araligi: [{float(x.min()):.3f}, {float(x.max()):.3f}] (normalize edilmis)")
    assert x.shape[1:] == (3, 224, 224), x.shape
    assert len(ids) == x.shape[0], "image_id sayisi batch ile uyusmuyor"
    assert isinstance(ids[0], str), "image_id string olmali"

    # Belirlenimcilik: ayni tohum -> ayni siralama
    b1 = build_loaders(cfg, 42, split_csv, cache_dir, 4, 0, splits=("test",))
    ids1 = [i for _, _, batch_ids in [next(iter(b1["loaders"]["test"]))] for i in batch_ids]
    b2 = build_loaders(cfg, 42, split_csv, cache_dir, 4, 0, splits=("test",))
    ids2 = [i for _, _, batch_ids in [next(iter(b2["loaders"]["test"]))] for i in batch_ids]
    assert ids1 == ids2, "ayni tohumla farkli siralama"
    print(f"  belirlenimcilik: ayni tohum -> ayni siralama [OK]")
    print("\n[self-test] TAMAM")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Dataset / DataLoader katmani.")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--cache-dir", default=None, help="DataLoader testi icin onbellek dizini")
    p.add_argument("--split-csv", default=None)
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args(argv)

    if args.self_test:
        return self_test(args.cache_dir, args.split_csv, args.workers)
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
