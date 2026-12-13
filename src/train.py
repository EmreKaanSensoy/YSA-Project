"""Eğitim döngüsü (Emre, İş Bölümü §2).

Tek giriş noktası: B9'daki dört deneyin tamamı bu scriptle, yalnız bayrak
değiştirerek koşar. İkisi de bu scripti kullanır.

Komut satırı (İş Bölümü "Ortak kurallar")
-----------------------------------------
    --model {scratch, resnet18}
    --mode {frozen, partial, full}      (yalnız resnet18 için)
    --loss {weighted_ce, ce}
    --no-augment
    --seed N
    --config configs/default.yaml
    --out experiments/

``lr`` modele göre OTOMATİK seçilir: scratch 1e-3, resnet18 1e-4. Kodda
sabit yazılmaz, ``configs/default.yaml`` -> ``train.lr_scratch`` /
``train.lr_finetune`` okunur.

Koşu klasörü
------------
``experiments/<run_id>/`` ; ``run_id`` = ``{model}[_{mode}]_{loss}_{aug|noaug}_s{seed}``
örn. ``resnet18_partial_wce_aug_s42`` , ``scratch_wce_aug_s123``

    config.yaml    bu koşunun son hâli (bayraklar uygulanmış)
    history.csv    epoch, train_loss, val_loss, val_macro_f1, lr
    best.pth       en iyi val Makro-F1 anındaki ağırlıklar
    last.pth       --resume için: model + optimizer + scheduler + scaler + epoch
    log.txt        ekrana basılan her şey

``best.pth`` / ``last.pth`` git'e girmez (.gitignore); ortak Drive'da tutulur.

Örnekler
--------
    python -m src.train --model scratch  --loss weighted_ce --seed 42
    python -m src.train --model resnet18 --mode partial --loss weighted_ce --seed 42
    python -m src.train --model resnet18 --mode partial --loss ce --seed 42
    python -m src.train --model resnet18 --mode partial --loss weighted_ce --no-augment --seed 42
    python -m src.train --model resnet18 --mode partial --epochs 1        # duman testi
    python -m src.train --model resnet18 --mode partial --seed 42 --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.config import get, load_config, resolve
    from src.data.dataset import build_loaders
    from src.models.resnet18_transfer import build_model as build_resnet18
    from src.models.scratch_cnn import build_model as build_scratch
    from src.models.scratch_cnn import count_parameters
    from src.utils.metrics import compute_metrics
    from src.utils.seed import set_seed
else:
    from .config import get, load_config, resolve
    from .data.dataset import build_loaders
    from .models.resnet18_transfer import build_model as build_resnet18
    from .models.scratch_cnn import build_model as build_scratch
    from .models.scratch_cnn import count_parameters
    from .utils.metrics import compute_metrics
    from .utils.seed import set_seed

try:
    if sys.stdout.isatty():
        sys.stdout.reconfigure(errors="replace")
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass

LOSS_SHORT = {"weighted_ce": "wce", "ce": "ce"}
HISTORY_COLS = ("epoch", "train_loss", "val_loss", "val_macro_f1", "lr", "seconds")


# --------------------------------------------------------------------------- #
class Tee:
    """Ekrana basılanı aynı anda log.txt'ye yazar.

    Her yazımda stdout DA flush edilir. Colab'da eğitim bir alt süreçte
    koşuyor ve çıktısı bir boruya yazılıyor; boru tty olmadığı için Python
    8 KB'lık blok tamponu kullanır. Flush edilmezse epoch satırları koşu
    bitene kadar görünmez ve eğitim donmuş gibi durur.
    """

    def __init__(self, path: Path) -> None:
        self.file = open(path, "a", encoding="utf-8")

    def write(self, text: str) -> None:
        sys.__stdout__.write(text)
        sys.__stdout__.flush()
        self.file.write(text)
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def log(msg: str = "", tee: Tee | None = None) -> None:
    line = msg + "\n"
    if tee:
        tee.write(line)
    else:
        sys.stdout.write(line)
        sys.stdout.flush()


# --------------------------------------------------------------------------- #
def make_run_id(model: str, mode: str | None, loss: str, augment: bool, seed: int) -> str:
    """{model}[_{mode}]_{loss}_{aug|noaug}_s{seed}"""
    parts = [model]
    if model == "resnet18" and mode:
        parts.append(mode)
    parts.append(LOSS_SHORT.get(loss, loss))
    parts.append("aug" if augment else "noaug")
    parts.append(f"s{seed}")
    return "_".join(parts)


def build_model(cfg: dict, model_name: str, mode: str | None) -> nn.Module:
    """Model sözleşmesi: build_model(cfg) -> nn.Module, çıktı 7 logit."""
    if model_name == "scratch":
        return build_scratch(cfg)
    if model_name == "resnet18":
        return build_resnet18(cfg, mode=mode)
    raise SystemExit(f"Bilinmeyen model: {model_name}")


def select_lr(cfg: dict, model_name: str) -> float:
    """lr modele göre otomatik: scratch 1e-3, resnet18 (fine-tune) 1e-4."""
    if model_name == "scratch":
        return float(get(cfg, "train.lr_scratch", 1e-3))
    return float(get(cfg, "train.lr_finetune", 1e-4))


def apply_overrides(cfg: dict, args: argparse.Namespace) -> dict:
    """Bayrakları yapılandırmaya işler; tek doğruluk kaynağı yine cfg kalır."""
    cfg = json.loads(json.dumps({k: v for k, v in cfg.items() if k != "_config_path"}))
    cfg.setdefault("train", {})
    cfg.setdefault("augment", {})
    cfg.setdefault("models", {})

    cfg["train"]["loss"] = args.loss
    cfg["augment"]["enabled"] = not args.no_augment
    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = int(args.batch_size)
    if args.model == "resnet18":
        cfg["models"].setdefault("resnet18", {})["mode"] = args.mode
    cfg["train"]["lr"] = select_lr(cfg, args.model)
    cfg["train"]["seed"] = int(args.seed)
    cfg["train"]["model"] = args.model
    return cfg


# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    classes: list[str],
    amp: bool,
    max_batches: int | None = None,
) -> tuple[dict[str, Any], float]:
    """Bir bölmede kayıp ve metrikleri hesaplar. y_prob SOFTMAX'lı verilir."""
    model.eval()
    total_loss, n_seen = 0.0, 0
    all_true: list[int] = []
    all_pred: list[int] = []
    all_prob: list[np.ndarray] = []

    for i, (x, y, _ids) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += float(loss.detach()) * x.size(0)
        n_seen += x.size(0)
        # ROC-AUC softmax olasilik bekler (Esra'nin notu); logit verilirse hata
        probs = torch.softmax(logits.float(), dim=1)
        all_prob.append(probs.cpu().numpy())
        all_pred.extend(logits.argmax(dim=1).cpu().tolist())
        all_true.extend(y.cpu().tolist())

    avg_loss = total_loss / max(1, n_seen)
    metrics = compute_metrics(all_true, all_pred, np.concatenate(all_prob), classes)
    return metrics, avg_loss


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    amp: bool,
    max_batches: int | None = None,
) -> float:
    model.train()  # resnet18_transfer.train() donuk BN'leri eval'de tutar
    total_loss, n_seen = 0.0, 0

    for i, (x, y, _ids) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += float(loss.detach()) * x.size(0)
        n_seen += x.size(0)

    return total_loss / max(1, n_seen)


# --------------------------------------------------------------------------- #
def write_history(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(HISTORY_COLS))
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    best_score: float,
    bad_epochs: int,
    history: list[dict[str, Any]],
    meta: dict[str, Any],
    done: bool = False,
) -> None:
    state: dict[str, Any] = {
        "model": model.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
        "bad_epochs": bad_epochs,
        "history": history,
        "meta": meta,
        "done": done,
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
        state["scheduler"] = scheduler.state_dict() if scheduler is not None else None
        state["scaler"] = scaler.state_dict() if scaler is not None else None
    tmp = path.with_suffix(".pth.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HAM10000 egitim dongusu.")
    p.add_argument("--model", choices=["scratch", "resnet18"], required=True)
    p.add_argument("--mode", choices=["frozen", "partial", "full"], default="partial",
                   help="yalniz resnet18 icin")
    p.add_argument("--loss", choices=["weighted_ce", "ce"], default=None)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None, help="varsayilan: experiments/")
    p.add_argument("--epochs", type=int, default=None, help="duman testi icin: --epochs 1")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--resume", action="store_true", help="last.pth'ten devam et")
    p.add_argument("--restart", action="store_true",
                   help="varsa onceki checkpoint'i yok sayip bastan egit "
                        "(ayar degisikliginden sonra gerekir)")
    p.add_argument("--early-stopping", action="store_true",
                   help="erken durdurmayi ac (varsayilan: configs/default.yaml)")
    p.add_argument("--no-early-stopping", action="store_true",
                   help="erken durdurmayi kapat")
    p.add_argument("--max-batches", type=int, default=None,
                   help="hata ayiklama: epoch basina en fazla N batch")
    p.add_argument("--no-amp", action="store_true", help="AMP'yi kapat")
    p.add_argument("--device", default=None, help="cuda / cpu (varsayilan: otomatik)")
    args = p.parse_args(argv)

    base_cfg = load_config(args.config)
    if args.loss is None:
        args.loss = get(base_cfg, "train.loss", "weighted_ce")
    cfg = apply_overrides(base_cfg, args)

    classes = get(cfg, "data.classes", [])
    augment = bool(get(cfg, "augment.enabled", True))
    epochs = int(get(cfg, "train.epochs", 30))
    lr = float(get(cfg, "train.lr"))
    wd = float(get(cfg, "train.weight_decay", 1e-4))
    patience = int(get(cfg, "train.early_stopping.patience", 6))
    es_acik = bool(get(cfg, "train.early_stopping.enabled", False))
    if args.early_stopping:
        es_acik = True
    if args.no_early_stopping:
        es_acik = False
    cfg["train"]["early_stopping"]["enabled"] = es_acik

    run_id = make_run_id(args.model, args.mode, args.loss, augment, args.seed)
    out_root = resolve(args.out) if args.out else resolve("experiments")
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    tee = Tee(run_dir / "log.txt")
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp = bool(get(cfg, "train.amp", True)) and not args.no_amp and device.type == "cuda"

    set_seed(args.seed)

    log("=" * 70, tee)
    log(f"KOSU: {run_id}", tee)
    log("=" * 70, tee)
    log(f"  model      : {args.model}" + (f" ({args.mode})" if args.model == "resnet18" else ""), tee)
    log(f"  kayip      : {args.loss}", tee)
    log(f"  artirma    : {'var' if augment else 'yok'}", tee)
    log(f"  tohum      : {args.seed}   (bolme tohumu sabit: {get(cfg, 'split.seed', 42)})", tee)
    log(f"  cihaz      : {device}   AMP: {'acik' if amp else 'kapali'}", tee)
    log(f"  lr         : {lr}  (AdamW, wd={wd}, CosineAnnealingLR T_max={epochs})", tee)
    if es_acik:
        log(f"  epoch      : en fazla {epochs}, erken durdurma patience={patience} (val_macro_f1)", tee)
    else:
        log(f"  epoch      : {epochs} (erken durdurma KAPALI; kosinus programi tamamlanir,", tee)
        log(f"               en iyi dogrulama epoch'unun agirliklari best.pth'e yazilir)", tee)

    # --- veri --------------------------------------------------------------- #
    bundle = build_loaders(
        cfg,
        seed=args.seed,
        num_workers=args.workers,
        augment=augment,
        splits=("train", "val"),
    )
    loaders = bundle["loaders"]
    log(f"  egitim     : {len(bundle['datasets']['train'])} goruntu", tee)
    log(f"  dogrulama  : {len(bundle['datasets']['val'])} goruntu", tee)

    # --- model -------------------------------------------------------------- #
    model = build_model(cfg, args.model, args.mode).to(device)
    n_total = count_parameters(model)
    n_train = count_parameters(model, trainable_only=True)
    log(f"  parametre  : {n_train:,} egitilebilir / {n_total:,} toplam".replace(",", "."), tee)

    # --- kayip -------------------------------------------------------------- #
    if args.loss == "weighted_ce":
        weights = bundle["class_weights"].to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        log("  agirliklar : " + ", ".join(
            f"{c}={float(w):.3f}" for c, w in zip(classes, bundle["class_weights"])
        ), tee)
    else:
        criterion = nn.CrossEntropyLoss()

    # --- optimizasyon ------------------------------------------------------- #
    # Optimizer'a YALNIZ requires_grad=True olan parametreler verilir
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    # --- devam etme --------------------------------------------------------- #
    start_epoch = 1
    best_score = float("-inf")
    bad_epochs = 0
    history: list[dict[str, Any]] = []
    last_path = run_dir / "last.pth"

    if args.restart and last_path.exists():
        # Ayar degistikten sonra eski 'done' isareti kosuyu yanlislikla atlatir
        last_path.unlink()
        if (run_dir / "best.pth").exists():
            (run_dir / "best.pth").unlink()
        if (run_dir / "history.csv").exists():
            (run_dir / "history.csv").unlink()
        # Degerlendirme ciktilari da silinmeli: kalirlarsa evaluate.py onlari
        # yeni modelin sonucu sanabilir (artik bayatligi da tespit ediyor,
        # ama dosyayi hic birakmamak daha temiz).
        for ad in ("metrics_test.json", "predictions_test.csv", "confusion_test.png"):
            if (run_dir / ad).exists():
                (run_dir / ad).unlink()
        log("  --restart: onceki checkpoint, history ve degerlendirme "
            "ciktilari silindi, bastan egitiliyor", tee)

    if args.resume:
        if not last_path.exists():
            log(f"  ! --resume verildi ama {last_path.name} yok, bastan basliyor", tee)
        else:
            ckpt = torch.load(last_path, map_location=device, weights_only=False)
            # Tamamlanmis kosu yeniden egitilmez: Colab oturumu koptugunda ayni
            # hucre tekrar calistirilir; biten kosular aninda atlanmalidir.
            if ckpt.get("done"):
                n_ep = len(ckpt.get("history", []))
                log(f"  {run_id}: zaten tamamlanmis ({n_ep} epoch, "
                    f"en iyi val_macro_f1={float(ckpt['best_score']):.4f}), atlandi", tee)
                log(f"  Yeniden egitmek icin: {run_dir}/last.pth dosyasini silin", tee)
                tee.close()
                return 0
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if ckpt.get("scheduler"):
                scheduler.load_state_dict(ckpt["scheduler"])
            if ckpt.get("scaler"):
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_score = float(ckpt["best_score"])
            bad_epochs = int(ckpt.get("bad_epochs", 0))
            history = list(ckpt.get("history", []))
            log(f"  devam      : epoch {start_epoch}'ten, en iyi val_macro_f1={best_score:.4f}", tee)

    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    meta = {
        "run_id": run_id,
        "model": args.model,
        "mode": args.mode if args.model == "resnet18" else None,
        "loss": args.loss,
        "augment": augment,
        "seed": args.seed,
        "split_csv": bundle["split_csv"],
        "classes": classes,
        "n_params_total": n_total,
        "n_params_trainable": n_train,
    }

    # --- dongu -------------------------------------------------------------- #
    log("-" * 70, tee)
    stopped_early = False
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, loaders["train"], criterion, optimizer, scaler, device, amp, args.max_batches
        )
        val_metrics, val_loss = evaluate_split(
            model, loaders["val"], criterion, device, classes, amp, args.max_batches
        )
        scheduler.step()

        val_f1 = float(val_metrics["macro_f1"])
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "val_macro_f1": round(val_f1, 6),
                "lr": current_lr,
                "seconds": round(elapsed, 1),
            }
        )
        write_history(run_dir / "history.csv", history)

        improved = val_f1 > best_score
        if improved:
            best_score = val_f1
            bad_epochs = 0
            save_checkpoint(
                run_dir / "best.pth", model, None, None, None, epoch, best_score, bad_epochs,
                history, {**meta, "val_metrics": val_metrics},
            )
        else:
            bad_epochs += 1

        save_checkpoint(
            last_path, model, optimizer, scheduler, scaler, epoch, best_score, bad_epochs,
            history, meta,
        )

        mel_recall = val_metrics["per_class_recall"].get("mel", float("nan"))
        log(
            f"  epoch {epoch:>2}/{epochs}  "
            f"train {train_loss:.4f}  val {val_loss:.4f}  "
            f"macroF1 {val_f1:.4f}  melRec {mel_recall:.4f}  "
            f"lr {current_lr:.2e}  {elapsed:.0f}s"
            + ("  <- en iyi" if improved
               else (f"  ({bad_epochs}/{patience})" if es_acik
                     else f"  (plato {bad_epochs})")),
            tee,
        )

        if es_acik and bad_epochs >= patience:
            log(f"  erken durdurma: {patience} epoch boyunca val_macro_f1 iyilesmedi", tee)
            stopped_early = True
            break

    # Bitis isareti: --resume bu kosuyu bir daha egitmesin
    save_checkpoint(
        last_path, model, optimizer, scheduler, scaler, len(history) or start_epoch - 1,
        best_score, bad_epochs, history, meta, done=True,
    )

    log("-" * 70, tee)
    log(f"  en iyi val_macro_f1 : {best_score:.4f}", tee)
    log(f"  toplam epoch        : {len(history)}" + (" (erken durduruldu)" if stopped_early else ""), tee)
    log(f"  cikti               : {run_dir}", tee)
    log("", tee)
    log("Siradaki adim:", tee)
    log(f"  python -m src.evaluate --run {run_dir.as_posix()}", tee)
    tee.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
