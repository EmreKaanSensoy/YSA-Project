"""ISKELET — degerlendirme metrikleri (B8).

Yuksek sinif dengesizligi nedeniyle accuracy tek basina raporlanmaz.

Planlanan API
-------------
    compute_metrics(y_true, y_pred, y_prob, classes) -> dict
        macro_f1, balanced_accuracy, accuracy,
        per_class_recall (ozellikle mel_recall), per_class_f1,
        roc_auc_ovr_macro, confusion_matrix

    meets_targets(metrics, targets) -> dict[str, bool]
        # eval.targets: macro_f1>=0.72, balanced_accuracy>=0.75, mel_recall>=0.70

    aggregate_seeds(list[dict]) -> dict      # ortalama +- std (seed 42/123/2026)
    format_markdown_table(metrics) -> str    # rapora dogrudan yapistirmak icin
"""
from __future__ import annotations

raise NotImplementedError("metrics.py henuz yazilmadi.")
