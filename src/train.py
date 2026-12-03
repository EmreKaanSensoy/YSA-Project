"""ISKELET — egitim dongusu (B6).

Tek bir giris noktasi, model/kayip/artirma secenekleri bayrakla degisir;
boylece B9'daki dort deney ayni kodla kosar.

Planlanan CLI
-------------
    python -m src.train --model resnet18 --mode partial --loss weighted_ce --seed 42
    python -m src.train --model scratch  --loss ce      --no-augment --seed 123

Sabitler (configs/default.yaml): AdamW(wd=1e-4), CosineAnnealingLR,
batch=32, max 30 epoch, early stopping val_macro_f1 patience=6,
lr 1e-3 (scratch) / 1e-4 (fine-tune), AMP acik.

Cikti: experiments/<run_id>/ icine
    config.yaml, metrics.json, history.csv, best.pth, log.txt
"""
from __future__ import annotations

raise NotImplementedError("train.py henuz yazilmadi.")
