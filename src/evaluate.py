"""Test kümesi değerlendirmesi ve çoklu tohum özeti (Emre, İş Bölümü §3).

İki kip
-------
``--run <klasor>``
    Tek koşuyu TEST kümesinde bir kez değerlendirir ve koşu klasörüne
    ``metrics_test.json``, ``predictions_test.csv``, ``confusion_test.png``
    yazar.

``--runs <k1> <k2> <k3> --aggregate``
    Tohumları Esra'nın ``metrics.aggregate_seeds`` fonksiyonuyla birleştirir ve
    bütün deneyleri ``reports/results_summary.md`` dosyasında tek tabloda
    toplar. Esra kendi deneylerinin tablolarını da bu scriptle üretir.

Neden ``best.pth`` (val) kullanılır, test'e göre seçim YAPILMAZ
--------------------------------------------------------------
Model seçimi (early stopping, en iyi epoch) yalnız DOĞRULAMA Makro-F1'ine
bakar. Test kümesi her koşu için bir kez görülür; test sonucuna bakıp
hiperparametre değiştirmek test kümesini doğrulama kümesine çevirir ve
bildirilen başarıyı iyimser yönde saptırır (İş Bölümü, "Ortak kurallar").

``predictions_test.csv`` neden önemli
-------------------------------------
Esra'nın Grad-CAM / BER döngüsü bu dosyadan ``image_id``, ``y_pred`` ve
``p_pred`` değerlerini okur; sütun adları ``reports/ber.csv`` ile uyumludur.

Kullanım
--------
    python -m src.evaluate --run experiments/scratch_wce_aug_s42
    python -m src.evaluate --runs experiments/scratch_wce_aug_s{42,123,2026} --aggregate
    python -m src.evaluate --aggregate --glob "experiments/*"
    python -m src.evaluate --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.config import get, load_config, resolve
    from src.data.dataset import build_loaders
    from src.train import build_model, make_run_id
    from src.utils.metrics import (
        DEFAULT_TABLE_METRICS,
        aggregate_seeds,
        compute_metrics,
        format_markdown_table,
        meets_targets,
    )
    from src.utils.seed import set_seed
else:
    from .config import get, load_config, resolve
    from .data.dataset import build_loaders
    from .train import build_model, make_run_id
    from .utils.metrics import (
        DEFAULT_TABLE_METRICS,
        aggregate_seeds,
        compute_metrics,
        format_markdown_table,
        meets_targets,
    )
    from .utils.seed import set_seed

try:
    if sys.stdout.isatty():
        sys.stdout.reconfigure(errors="replace")
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass

# Figurlerde kullanilan dogrulanmis palet (make_dataset_figures.py ile ayni)
C_BASE = "#257de0"
C_ACCENT = "#ec4647"
C_GRID = "#d8dee7"
C_TEXT = "#1f2733"


# --------------------------------------------------------------------------- #
# Yardimcilar
# --------------------------------------------------------------------------- #
def tr_num(value: float, digits: int = 3) -> str:
    """Turkce ondalik ayirici."""
    if value != value:  # NaN
        return "NaN"
    return f"{value:.{digits}f}".replace(".", ",")


def experiment_name(run_id: str) -> str:
    """run_id'den tohum ekini atar: scratch_wce_aug_s42 -> scratch_wce_aug."""
    parts = run_id.split("_")
    if parts and parts[-1].startswith("s") and parts[-1][1:].isdigit():
        return "_".join(parts[:-1])
    return run_id


def seed_of(run_id: str) -> int | None:
    parts = run_id.split("_")
    if parts and parts[-1].startswith("s") and parts[-1][1:].isdigit():
        return int(parts[-1][1:])
    return None


def _f(x: Any, basamak: int = 4) -> str:
    try:
        return f"{float(x):.{basamak}f}"
    except (TypeError, ValueError):
        return "?"


def agirlik_ozeti(state: dict[str, Any]) -> str:
    """Model agirliklarinin belirlenimci SHA-256 ozeti (ilk 16 karakter).

    Epoch ve skor karsilastirmasi tek basina yetmez: iki ayri egitim ayni
    epoch'ta ayni dogrulama skorunu verebilir. Agirliklarin kendisini
    ozetlemek bu tesaduf ihtimalini ortadan kaldirir.
    """
    h = hashlib.sha256()
    for ad in sorted(state.keys()):
        t = state[ad]
        h.update(ad.encode("utf-8"))
        try:
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        except AttributeError:  # tensor olmayan girisler
            h.update(repr(t).encode("utf-8"))
    return h.hexdigest()[:16]


def _bayat_mi(eski: dict[str, Any], ckpt: dict[str, Any]) -> bool:
    """Kayitli degerlendirme, elindeki checkpoint'e ait degilse True.

    Model yeniden egitildiginde (orn. ayar degisikligi sonrasi --restart)
    kosu klasorunde onceki turun metrics_test.json dosyasi kalir. Oncelikle
    agirlik ozeti karsilastirilir; eski dosyalarda bu alan bulunmadigindan
    yoksa en iyi epoch ve en iyi dogrulama skoruna bakilir.
    """
    ozet = eski.get("weights_sha256")
    if ozet:
        return ozet != agirlik_ozeti(ckpt["model"])
    try:
        ck_epoch = int(ckpt.get("epoch", -1))
        ck_skor = float(ckpt.get("best_score", float("nan")))
    except (TypeError, ValueError):
        return True
    if int(eski.get("best_epoch", -2)) != ck_epoch:
        return True
    try:
        es_skor = float(eski.get("best_val_macro_f1", float("nan")))
    except (TypeError, ValueError):
        return True
    if np.isnan(es_skor) != np.isnan(ck_skor):
        return True
    if np.isnan(es_skor):
        return False
    return abs(es_skor - ck_skor) > 1e-6


def load_run(run_dir: Path) -> dict[str, Any]:
    """Koşu klasöründen checkpoint ve meta bilgisini okur."""
    run_dir = Path(run_dir)
    best = run_dir / "best.pth"
    if not best.exists():
        raise SystemExit(
            f"best.pth yok: {best}\n"
            "Egitim tamamlanmamis ya da klasor yanlis. Ortak Drive'dan indirdiniz mi?"
        )
    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    meta = dict(ckpt.get("meta", {}))
    meta.setdefault("run_id", run_dir.name)
    return {"ckpt": ckpt, "meta": meta, "run_dir": run_dir}


# --------------------------------------------------------------------------- #
# Tek kosu degerlendirmesi
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_split(
    model: nn.Module, loader: Any, device: torch.device, amp: bool
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(image_id listesi, y_true, olasiliklar) dondurur. Olasiliklar SOFTMAX'li."""
    model.eval()
    ids: list[str] = []
    trues: list[int] = []
    probs: list[np.ndarray] = []

    for x, y, batch_ids in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(x)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        trues.extend(y.tolist())
        ids.extend(list(batch_ids))

    return ids, np.asarray(trues, dtype=int), np.concatenate(probs)


def plot_confusion(
    cm: np.ndarray, classes: list[str], out_path: Path, title: str
) -> None:
    """Köşegen mavi, köşegen dışı (hatalar) kırmızı rampada; renk satır içinde normalize.

    Tek rampa kullanılırsa büyük bir hata (örn. nv -> akiec %86) doğru tahminle
    aynı koyulukta görünür ve matris yanlış okunur. Doğru/yanlış ayrımı renge
    taşınınca hatalar bakışta ayırt edilir.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cmap_ok = LinearSegmentedColormap.from_list("dogru", ["#ffffff", C_BASE])
    cmap_err = LinearSegmentedColormap.from_list("hata", ["#ffffff", C_ACCENT])

    k = len(classes)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, np.maximum(row_sums, 1), dtype=float)

    rgba = np.zeros((k, k, 4))
    for i in range(k):
        for j in range(k):
            rgba[i, j] = (cmap_ok if i == j else cmap_err)(norm[i, j])

    fig, ax = plt.subplots(figsize=(7.6, 6.6), dpi=300)
    ax.imshow(rgba, interpolation="nearest")

    ax.set_xticks(range(k), classes)
    ax.set_yticks(range(k), classes)
    ax.set_xlabel("Tahmin edilen sinif", color=C_TEXT, labelpad=8)
    ax.set_ylabel("Gercek sinif", color=C_TEXT, labelpad=8)
    ax.set_title(title, color=C_TEXT, pad=14)

    for i in range(k):
        for j in range(k):
            n = int(cm[i, j])
            frac = norm[i, j]
            if n == 0:
                ax.text(j, i, "0", ha="center", va="center", fontsize=8, color="#9aa4b1")
                continue
            color = "#ffffff" if frac > 0.5 else C_TEXT
            ax.text(
                j, i, f"{n}\n{tr_num(100 * frac, 0)}%",
                ha="center", va="center", fontsize=8, color=color,
                linespacing=1.3, fontweight="bold" if i == j else "normal",
            )

    ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, k, 1), minor=True)
    ax.grid(which="minor", color=C_GRID, linewidth=0.6)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    sm_ok = ScalarMappable(norm=Normalize(0, 1), cmap=cmap_ok)
    sm_err = ScalarMappable(norm=Normalize(0, 1), cmap=cmap_err)
    for sm, label, frac_pos in ((sm_ok, "dogru (kosegen)", 0.56), (sm_err, "hata", 0.12)):
        cax = fig.add_axes((0.90, frac_pos, 0.022, 0.30))
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(label, color=C_TEXT, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)

    fig.text(
        0.46, 0.015,
        "Renk satir icinde normalize edilmistir (satir orani = o sinifin duyarliligi);\n"
        "hucrelerde ham sayi ve satir orani yazar.",
        ha="center", fontsize=8, color="#5b6676", linespacing=1.4,
    )
    fig.subplots_adjust(left=0.12, right=0.86, top=0.92, bottom=0.14)
    fig.savefig(out_path)
    plt.close(fig)


def evaluate_run(
    run_dir: Path,
    cfg: dict,
    device: torch.device,
    amp: bool,
    workers: int | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Tek koşuyu test kümesinde değerlendirir ve üç çıktı dosyasını yazar."""
    import pandas as pd

    info = load_run(run_dir)
    run_dir = info["run_dir"]
    meta = info["meta"]
    run_id = meta["run_id"]
    classes = list(meta.get("classes") or get(cfg, "data.classes", []))

    metrics_path = run_dir / "metrics_test.json"
    if metrics_path.exists() and not force:
        eski = json.loads(metrics_path.read_text(encoding="utf-8"))
        if _bayat_mi(eski, info["ckpt"]):
            # Model yeniden egitilmis ama eski degerlendirme dosyasi duruyor.
            # Bunu kullaniciya birakirsak (--force hatirlamak) yeni modelin
            # sonucu sanilarak eski sayilar raporlanir; sessiz ve tehlikeli.
            print(f"  {run_id}: metrics_test.json BAYAT "
                  f"(kayitli en iyi epoch {eski.get('best_epoch')} / "
                  f"{_f(eski.get('best_val_macro_f1'))}, checkpoint "
                  f"{info['ckpt'].get('epoch')} / "
                  f"{_f(info['ckpt'].get('best_score'))}) -> yeniden hesaplaniyor")
        else:
            print(f"  {run_id}: metrics_test.json guncel, okunuyor "
                  f"(--force ile yeniden hesaplanir)")
            return eski

    model_name = meta.get("model")
    mode = meta.get("mode")
    seed = int(meta.get("seed", get(cfg, "split.seed", 42)))
    if not model_name:
        raise SystemExit(
            f"{run_id}: checkpoint meta'sinda 'model' yok; bu kosu eski bir train.py ile uretilmis."
        )

    set_seed(seed)
    model = build_model(cfg, model_name, mode).to(device)
    model.load_state_dict(info["ckpt"]["model"])

    bundle = build_loaders(
        cfg, seed=seed, num_workers=workers, augment=False, splits=("test",)
    )
    loader = bundle["loaders"]["test"]

    ids, y_true, probs = predict_split(model, loader, device, amp)
    y_pred = probs.argmax(axis=1)

    metrics = compute_metrics(y_true, y_pred, probs, classes)
    targets = get(cfg, "eval.targets", None)
    hit = meets_targets(metrics, targets)

    # --- predictions_test.csv (Esra'nin BER dongusu bunu okur) -------------- #
    pred_df = pd.DataFrame({"image_id": ids, "y_true": y_true, "y_pred": y_pred})
    for k, cls in enumerate(classes):
        pred_df[f"p_{cls}"] = probs[:, k]
    pred_df.to_csv(run_dir / "predictions_test.csv", index=False)

    # --- metrics_test.json -------------------------------------------------- #
    record = {
        "run_id": run_id,
        "model": model_name,
        "mode": mode,
        "loss": meta.get("loss"),
        "augment": meta.get("augment"),
        "seed": seed,
        "split": "test",
        "n_images": int(len(ids)),
        "best_epoch": int(info["ckpt"].get("epoch", -1)),
        "best_val_macro_f1": float(info["ckpt"].get("best_score", float("nan"))),
        "weights_sha256": agirlik_ozeti(info["ckpt"]["model"]),
        "classes": classes,
        "targets": targets,
        "meets_targets": hit,
        **{k: v for k, v in metrics.items()},
    }
    metrics_path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # --- confusion_test.png ------------------------------------------------- #
    plot_confusion(
        np.asarray(metrics["confusion_matrix"], dtype=int),
        classes,
        run_dir / "confusion_test.png",
        f"Karmasiklik matrisi — {run_id} (test)",
    )

    # --- ekrana ------------------------------------------------------------- #
    print(f"  {run_id}  ({len(ids)} test goruntusu, en iyi epoch {record['best_epoch']})")
    for key in ("macro_f1", "balanced_accuracy", "accuracy", "roc_auc_ovr_macro"):
        mark = ""
        if key in hit:
            mark = "  [hedef OK]" if hit[key] else "  [hedef ALTINDA]"
        print(f"    {key:<20}: {tr_num(float(metrics[key]))}{mark}")
    mel = metrics["per_class_recall"].get("mel", float("nan"))
    mark = "  [hedef OK]" if hit.get("mel_recall") else "  [hedef ALTINDA]"
    print(f"    {'mel_recall':<20}: {tr_num(float(mel))}{mark}")
    print("    sinif duyarliliklari: " + ", ".join(
        f"{c}={tr_num(float(v), 2)}" for c, v in metrics["per_class_recall"].items()
    ))
    print(f"    yazildi: metrics_test.json, predictions_test.csv, confusion_test.png")
    return record


# --------------------------------------------------------------------------- #
# Coklu tohum ozeti
# --------------------------------------------------------------------------- #
def aggregate_runs(records: list[dict[str, Any]], cfg: dict, out_md: Path) -> dict[str, Any]:
    """Deney adina gore gruplar, aggregate_seeds uygular, tek tablo yazar."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        groups.setdefault(experiment_name(rec["run_id"]), []).append(rec)

    rows: dict[str, dict[str, Any]] = {}
    details: dict[str, Any] = {}
    for exp, recs in sorted(groups.items()):
        recs = sorted(recs, key=lambda r: int(r.get("seed", 0)))
        agg = aggregate_seeds(recs)
        seeds = [int(r.get("seed", -1)) for r in recs]
        label = f"{exp} (n={len(recs)})"
        rows[label] = agg
        details[exp] = {
            "seeds": seeds,
            "n_runs": len(recs),
            "aggregate": agg,
            "meets_targets": meets_targets(agg, get(cfg, "eval.targets", None)),
        }
        if len(recs) < 3:
            print(f"  ! {exp}: yalniz {len(recs)} tohum ({seeds}); rapor 3 tohum istiyor")

    table = format_markdown_table(rows, DEFAULT_TABLE_METRICS, get(cfg, "eval.targets", None))
    targets = get(cfg, "eval.targets", {}) or {}

    lines = [
        "# Sonuç özeti (test kümesi)",
        "",
        "Değerler 3 tohumun ortalaması ± standart sapması (ddof=1).",
        "`✓` işareti öneri formundaki hedefi karşılayan hücreleri gösterir: "
        + ", ".join(f"{k} ≥ {tr_num(float(v), 2)}" for k, v in targets.items())
        + ".",
        "",
        table,
        "",
        "## Koşu ayrıntıları",
        "",
        "| Deney | Tohumlar | En iyi epoch | val Makro-F1 |",
        "|---|---|---:|---:|",
    ]
    for exp, recs in sorted(groups.items()):
        for rec in sorted(recs, key=lambda r: int(r.get("seed", 0))):
            lines.append(
                f"| {rec['run_id']} | {rec.get('seed')} | {rec.get('best_epoch')} | "
                f"{tr_num(float(rec.get('best_val_macro_f1', float('nan'))))} |"
            )
    lines += [
        "",
        "Not: model seçimi yalnız doğrulama Makro-F1'ine göre yapıldı; test kümesi",
        "her koşu için bir kez görüldü (hiperparametre ayarında kullanılmadı).",
        "",
    ]

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n  yazildi: {out_md}")
    print("\n" + table)

    out_json = out_md.with_suffix(".json")
    out_json.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  yazildi: {out_json}")
    return details


# --------------------------------------------------------------------------- #
def self_test() -> int:
    """Veri/checkpoint gerektirmeyen kontroller."""
    print("=== 1) run_id ayristirma ===")
    cases = {
        "scratch_wce_aug_s42": ("scratch_wce_aug", 42),
        "resnet18_partial_wce_aug_s123": ("resnet18_partial_wce_aug", 123),
        "resnet18_frozen_ce_noaug_s2026": ("resnet18_frozen_ce_noaug", 2026),
    }
    for rid, (exp, sd) in cases.items():
        got = (experiment_name(rid), seed_of(rid))
        print(f"  {rid:<34} -> {got}")
        assert got == (exp, sd), f"{rid}: {got} != {(exp, sd)}"

    print("\n=== 2) make_run_id ile tutarlilik ===")
    for model, mode, loss, aug, sd in [
        ("scratch", None, "weighted_ce", True, 42),
        ("resnet18", "partial", "weighted_ce", True, 42),
        ("resnet18", "frozen", "ce", False, 2026),
    ]:
        rid = make_run_id(model, mode, loss, aug, sd)
        print(f"  {rid}")
        assert seed_of(rid) == sd
        assert experiment_name(rid) + f"_s{sd}" == rid

    print("\n=== 3) aggregate_runs: uydurma 3 tohum ===")
    cfg = load_config()
    classes = get(cfg, "data.classes", [])
    rng = np.random.default_rng(0)
    records = []
    for sd in (42, 123, 2026):
        n = 300
        y_true = rng.integers(0, len(classes), size=n)
        y_pred = y_true.copy()
        flip = rng.choice(n, size=40, replace=False)
        y_pred[flip] = (y_pred[flip] + 1) % len(classes)
        probs = np.zeros((n, len(classes)))
        probs[np.arange(n), y_pred] = 0.8
        probs += 0.2 / len(classes)
        probs /= probs.sum(axis=1, keepdims=True)
        m = compute_metrics(y_true, y_pred, probs, classes)
        records.append({
            "run_id": f"scratch_wce_aug_s{sd}", "seed": sd,
            "best_epoch": 12, "best_val_macro_f1": 0.7, **m,
        })
    out = Path(__file__).resolve().parents[1] / "reports" / "_selftest_results_summary.md"
    details = aggregate_runs(records, cfg, out)
    assert "scratch_wce_aug" in details
    assert details["scratch_wce_aug"]["seeds"] == [42, 123, 2026]
    assert out.exists() and out.with_suffix(".json").exists()
    out.unlink()
    out.with_suffix(".json").unlink()

    print("\n=== 4) karmasiklik matrisi figuru ===")
    cm = np.asarray(records[0]["confusion_matrix"], dtype=int)
    tmp = Path(__file__).resolve().parents[1] / "reports" / "_selftest_confusion.png"
    plot_confusion(cm, classes, tmp, "self-test")
    size = tmp.stat().st_size
    print(f"  uretildi: {tmp.name} ({size // 1024} KB)")
    assert size > 10_000
    tmp.unlink()

    print("\nTUM TESTLER GECTI")
    return 0


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Test degerlendirmesi ve tohum ozeti.")
    p.add_argument("--run", type=Path, action="append", default=None,
                   help="degerlendirilecek kosu klasoru (tekrarlanabilir)")
    p.add_argument("--runs", type=Path, nargs="+", default=None,
                   help="birden cok kosu klasoru")
    p.add_argument("--glob", default=None,
                   help="kosu klasorlerini desene gore bul, orn: 'experiments/*'")
    p.add_argument("--aggregate", action="store_true",
                   help="tohumlari birlestir ve reports/results_summary.md yaz")
    p.add_argument("--out", type=Path, default=None,
                   help="ozet dosyasi (varsayilan reports/results_summary.md)")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="metrics_test.json varsa yeniden hesapla")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()

    cfg = load_config(args.config)

    run_dirs: list[Path] = []
    for src in (args.run or [], args.runs or []):
        run_dirs.extend(Path(r) for r in src)
    if args.glob:
        root = resolve(".")
        run_dirs.extend(sorted(d for d in root.glob(args.glob) if (d / "best.pth").exists()))
    # yinelenenleri at, sirayi koru
    seen: set[Path] = set()
    run_dirs = [d for d in run_dirs if not (d in seen or seen.add(d))]

    if not run_dirs:
        p.error("en az bir kosu klasoru gerekli: --run / --runs / --glob")

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    amp = bool(get(cfg, "train.amp", True)) and not args.no_amp and device.type == "cuda"

    print("=" * 70)
    print(f"TEST DEGERLENDIRMESI — {len(run_dirs)} kosu, cihaz {device}")
    print("=" * 70)

    records: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        records.append(evaluate_run(run_dir, cfg, device, amp, args.workers, args.force))

    if args.aggregate:
        print("\n" + "=" * 70)
        print("TOHUM OZETI")
        print("=" * 70)
        out_md = resolve(args.out) if args.out else resolve("reports") / "results_summary.md"
        aggregate_runs(records, cfg, out_md)
    elif len(records) > 1:
        print("\nNot: --aggregate verilmedi, tohumlar birlestirilmedi.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
