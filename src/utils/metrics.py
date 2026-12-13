"""Değerlendirme metrikleri ve çoklu tohum (seed) özetleme (B8).

HAM10000 yüksek sınıf dengesizliği içerdiğinden yalnızca doğruluk (accuracy)
yanıltıcıdır; Makro-F1, Dengeli Doğruluk (Balanced Accuracy), Melanom Recall,
çok sınıflı ROC-AUC (OvR) ve karmaşıklık matrisi birlikte raporlanır.

Sınıf sırası config'ten (data.classes) okunur:
    [akiec, bcc, bkl, df, mel, nv, vasc]  ->  mel indeksi 4.

Kullanım
--------
    python -m src.utils.metrics --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config
else:
    from ..config import get, load_config

# format_markdown_table "✓" basar; Windows konsolu (cp1254) bunu kodlayamaz
# ve script UnicodeEncodeError ile coker. Diger modullerle ayni koruma.
try:
    if sys.stdout.isatty():
        sys.stdout.reconfigure(errors="replace")
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass


DEFAULT_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
DEFAULT_TARGETS = {
    "macro_f1": 0.72,
    "balanced_accuracy": 0.75,
    "mel_recall": 0.70,
}
DEFAULT_TABLE_METRICS = [
    "macro_f1",
    "balanced_accuracy",
    "mel_recall",
    "roc_auc_ovr_macro",
]
SCALAR_KEYS = (
    "macro_f1",
    "balanced_accuracy",
    "accuracy",
    "mel_recall",
    "roc_auc_ovr_macro",
)
PER_CLASS_KEYS = ("per_class_recall", "per_class_f1")


def _get_classes(classes: Sequence[str] | None) -> list[str]:
    if classes is not None:
        return list(classes)
    cfg = load_config()
    return list(get(cfg, "data.classes", DEFAULT_CLASSES))


def _get_targets(targets: dict[str, float] | None) -> dict[str, float]:
    if targets is not None:
        return {k: float(v) for k, v in targets.items()}
    cfg = load_config()
    raw = get(cfg, "eval.targets", DEFAULT_TARGETS)
    return {k: float(v) for k, v in raw.items()}


def compute_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: Sequence[Sequence[float]] | np.ndarray | None = None,
    classes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Tek bir değerlendirme kümesi için tüm sınıflandırma metriklerini hesaplar."""
    cls_list = _get_classes(classes)
    n_classes = len(cls_list)
    labels = list(range(n_classes))

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    macro_f1 = float(f1_score(yt, yp, average="macro", labels=labels, zero_division=0))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    acc = float(accuracy_score(yt, yp))

    rec_arr = recall_score(yt, yp, average=None, labels=labels, zero_division=0)
    f1_arr = f1_score(yt, yp, average=None, labels=labels, zero_division=0)

    per_class_recall = {c: float(v) for c, v in zip(cls_list, rec_arr)}
    per_class_f1 = {c: float(v) for c, v in zip(cls_list, f1_arr)}
    mel_recall = per_class_recall.get("mel", float("nan"))

    roc_auc = float("nan")
    if y_prob is not None:
        probs = np.asarray(y_prob, dtype=float)
        present = set(np.unique(yt).tolist())
        missing = [cls_list[i] for i in labels if i not in present]
        if missing:
            warnings.warn(
                f"ROC-AUC hesaplanamadi; y_true icinde eksik sinif(lar): {missing}",
                UserWarning,
                stacklevel=2,
            )
        else:
            try:
                roc_auc = float(
                    roc_auc_score(
                        yt,
                        probs,
                        multi_class="ovr",
                        average="macro",
                        labels=labels,
                    )
                )
            except ValueError as exc:
                warnings.warn(
                    f"ROC-AUC hesaplanirken hata olustu ({exc}); NaN donduruluyor.",
                    UserWarning,
                    stacklevel=2,
                )

    cm = confusion_matrix(yt, yp, labels=labels).tolist()

    return {
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "mel_recall": mel_recall,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "roc_auc_ovr_macro": roc_auc,
        "confusion_matrix": cm,
    }


def meets_targets(
    metrics: dict[str, Any],
    targets: dict[str, float] | None = None,
) -> dict[str, bool]:
    """Metriklerin eval.targets eşiklerini karşılayıp karşılamadığını döndürür."""
    tgt = _get_targets(targets)
    result: dict[str, bool] = {}
    for key, threshold in tgt.items():
        val = metrics.get(key)
        if isinstance(val, dict) and "mean" in val:
            val = val["mean"]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            result[key] = False
        else:
            result[key] = bool(float(val) >= threshold)
    return result


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return {"mean": float("nan"), "std": float("nan")}
    mean = float(np.mean(valid))
    std = float(np.std(valid, ddof=1)) if valid.size > 1 else 0.0
    return {"mean": mean, "std": std}


def aggregate_seeds(list_of_metric_dicts: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Birden çok seed sonucunu ortalama ± standart sapma (ddof=1) olarak birleştirir."""
    if not list_of_metric_dicts:
        raise ValueError("aggregate_seeds en az bir metrik sozlugu bekler.")

    agg: dict[str, Any] = {}
    for key in SCALAR_KEYS:
        if any(key in d for d in list_of_metric_dicts):
            vals = [float(d.get(key, float("nan"))) for d in list_of_metric_dicts]
            agg[key] = _mean_std(vals)

    for key in PER_CLASS_KEYS:
        if any(key in d and isinstance(d[key], dict) for d in list_of_metric_dicts):
            cls_names: list[str] = []
            for d in list_of_metric_dicts:
                sub = d.get(key)
                if isinstance(sub, dict):
                    for c in sub:
                        if c not in cls_names:
                            cls_names.append(c)
            agg[key] = {
                c: _mean_std(
                    [float(d.get(key, {}).get(c, float("nan"))) for d in list_of_metric_dicts]
                )
                for c in cls_names
            }

    return agg


def _fmt_tr(value: float, digits: int = 3) -> str:
    if math.isnan(value):
        return "NaN"
    return f"{value:.{digits}f}".replace(".", ",")


def format_markdown_table(
    rows: dict[str, dict[str, Any]],
    metrics: Sequence[str] | None = None,
    targets: dict[str, float] | None = None,
) -> str:
    """aggregate_seeds çıktılarını rapora hazır Markdown tablosuna dönüştürür.

    Hücre biçimi: ``0,734 ± 0,012`` (hedefi karşılayan hücrelerde ``✓``).
    """
    metric_cols = list(metrics) if metrics is not None else list(DEFAULT_TABLE_METRICS)
    tgt = _get_targets(targets)

    header = "| Model / Koşu | " + " | ".join(metric_cols) + " |"
    sep = "|---|" + "|".join(["---:"] * len(metric_cols)) + "|"
    lines = [header, sep]

    for run_name, agg in rows.items():
        cells: list[str] = []
        for m in metric_cols:
            entry = agg.get(m)
            if isinstance(entry, dict) and "mean" in entry:
                mean = float(entry["mean"])
                std = float(entry.get("std", 0.0))
                cell = f"{_fmt_tr(mean)} ± {_fmt_tr(std)}"
                if m in tgt and not math.isnan(mean) and mean >= tgt[m]:
                    cell += " ✓"
            elif isinstance(entry, (int, float)):
                val = float(entry)
                cell = _fmt_tr(val)
                if m in tgt and not math.isnan(val) and val >= tgt[m]:
                    cell += " ✓"
            else:
                cell = "—"
            cells.append(cell)
        lines.append(f"| {run_name} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
def self_test() -> int:
    cfg = load_config()
    classes = list(get(cfg, "data.classes", DEFAULT_CLASSES))
    n_classes = len(classes)

    print("=== 1) mukemmel tahmin testi (tum metrikler 1.0 olmali) ===")
    y_true = np.repeat(np.arange(n_classes), 10)
    y_pred = y_true.copy()
    y_prob = np.eye(n_classes)[y_true]
    m_perf = compute_metrics(y_true, y_pred, y_prob, classes=classes)
    for k in SCALAR_KEYS:
        print(f"  {k:20s}: {m_perf[k]:.4f}")
        assert math.isclose(m_perf[k], 1.0, abs_tol=1e-9), f"{k} != 1.0: {m_perf[k]}"
    assert all(math.isclose(v, 1.0, abs_tol=1e-9) for v in m_perf["per_class_recall"].values())
    assert all(math.isclose(v, 1.0, abs_tol=1e-9) for v in m_perf["per_class_f1"].values())
    # JSON serilestirme kontrolu
    json.dumps(m_perf)

    print("\n=== 2) meets_targets testi ===")
    t_res = meets_targets(m_perf)
    print(f"  hedef kontrolu: {t_res}")
    assert all(t_res.values()), f"mukemmel tahmin hedefleri gecemedi: {t_res}"

    print("\n=== 3) eksik sinifta ROC-AUC (NaN + uyari) ===")
    mask = y_true != 6  # vasc sinifini cikar
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m_miss = compute_metrics(y_true[mask], y_pred[mask], y_prob[mask], classes=classes)
    print(f"  roc_auc_ovr_macro: {m_miss['roc_auc_ovr_macro']}  (uyari sayisi: {len(w)})")
    assert math.isnan(m_miss["roc_auc_ovr_macro"]), "eksik sinifta ROC-AUC NaN olmali"
    assert len(w) >= 1, "eksik sinifta uyari uretilmeli"

    print("\n=== 4) aggregate_seeds + format_markdown_table testi ===")
    rng = np.random.default_rng(42)
    seed_results = []
    for _ in range(3):
        yp_noisy = y_true.copy()
        flip_idx = rng.choice(len(y_true), size=14, replace=False)
        yp_noisy[flip_idx] = (yp_noisy[flip_idx] + 1) % n_classes
        probs = np.full((len(y_true), n_classes), 0.05 / (n_classes - 1))
        probs[np.arange(len(y_true)), yp_noisy] = 0.95
        seed_results.append(compute_metrics(y_true, yp_noisy, probs, classes=classes))

    agg_noisy = aggregate_seeds(seed_results)
    agg_perf = aggregate_seeds([m_perf, m_perf, m_perf])
    assert "mean" in agg_noisy["macro_f1"] and "std" in agg_noisy["macro_f1"]
    assert "mel" in agg_noisy["per_class_recall"]

    table = format_markdown_table(
        {
            "resnet18_partial_wce_aug": agg_noisy,
            "ornek_mukemmel": agg_perf,
        }
    )
    print(table)
    assert "±" in table and "," in table and "✓" in table

    print("\nTUM TESTLER GECTI")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Degerlendirme metrikleri (B8).")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
