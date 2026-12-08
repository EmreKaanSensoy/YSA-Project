# Sonuç özeti (test kümesi)

Değerler 3 tohumun ortalaması ± standart sapması (ddof=1).
`✓` işareti öneri formundaki hedefi karşılayan hücreleri gösterir: macro_f1 ≥ 0,72, balanced_accuracy ≥ 0,75, mel_recall ≥ 0,70.

| Model / Koşu | macro_f1 | balanced_accuracy | mel_recall | roc_auc_ovr_macro |
|---|---:|---:|---:|---:|
| scratch_wce_aug (n=3) | 0,491 ± 0,017 | 0,558 ± 0,024 | 0,451 ± 0,030 | 0,920 ± 0,004 |

## Koşu ayrıntıları

| Deney | Tohumlar | En iyi epoch | val Makro-F1 |
|---|---|---:|---:|
| scratch_wce_aug_s42 | 42 | 26 | 0,505 |
| scratch_wce_aug_s123 | 123 | 23 | 0,510 |
| scratch_wce_aug_s2026 | 2026 | 27 | 0,516 |

Not: model seçimi yalnız doğrulama Makro-F1'ine göre yapıldı; test kümesi
her koşu için bir kez görüldü (hiperparametre ayarında kullanılmadı).
