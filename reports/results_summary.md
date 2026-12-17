# Sonuç özeti (test kümesi)

Değerler 3 tohumun ortalaması ± standart sapması (ddof=1).
`✓` işareti öneri formundaki hedefi karşılayan hücreleri gösterir: macro_f1 ≥ 0,72, balanced_accuracy ≥ 0,75, mel_recall ≥ 0,70.

| Model / Koşu | macro_f1 | balanced_accuracy | mel_recall | roc_auc_ovr_macro |
|---|---:|---:|---:|---:|
| resnet18_frozen_wce_aug (n=3) | 0,333 ± 0,007 | 0,472 ± 0,002 | 0,575 ± 0,063 | 0,837 ± 0,003 |
| resnet18_full_wce_aug (n=3) | 0,725 ± 0,014 ✓ | 0,696 ± 0,016 | 0,539 ± 0,026 | 0,965 ± 0,006 |
| resnet18_partial_ce_aug (n=3) | 0,696 ± 0,015 | 0,656 ± 0,005 | 0,453 ± 0,015 | 0,958 ± 0,006 |
| resnet18_partial_wce_aug (n=3) | 0,718 ± 0,024 | 0,691 ± 0,027 | 0,479 ± 0,051 | 0,958 ± 0,001 |
| resnet18_partial_wce_noaug (n=3) | 0,647 ± 0,008 | 0,621 ± 0,007 | 0,471 ± 0,069 | 0,952 ± 0,002 |
| scratch_wce_aug (n=3) | 0,491 ± 0,017 | 0,558 ± 0,024 | 0,451 ± 0,030 | 0,920 ± 0,004 |

## Koşu ayrıntıları

| Deney | Tohumlar | En iyi epoch | val Makro-F1 |
|---|---|---:|---:|
| resnet18_frozen_wce_aug_s42 | 42 | 29 | 0,311 |
| resnet18_frozen_wce_aug_s123 | 123 | 25 | 0,293 |
| resnet18_frozen_wce_aug_s2026 | 2026 | 24 | 0,326 |
| resnet18_full_wce_aug_s42 | 42 | 25 | 0,778 |
| resnet18_full_wce_aug_s123 | 123 | 30 | 0,765 |
| resnet18_full_wce_aug_s2026 | 2026 | 20 | 0,767 |
| resnet18_partial_ce_aug_s42 | 42 | 15 | 0,753 |
| resnet18_partial_ce_aug_s123 | 123 | 23 | 0,759 |
| resnet18_partial_ce_aug_s2026 | 2026 | 20 | 0,738 |
| resnet18_partial_wce_aug_s42 | 42 | 29 | 0,754 |
| resnet18_partial_wce_aug_s123 | 123 | 26 | 0,745 |
| resnet18_partial_wce_aug_s2026 | 2026 | 28 | 0,750 |
| resnet18_partial_wce_noaug_s42 | 42 | 9 | 0,709 |
| resnet18_partial_wce_noaug_s123 | 123 | 3 | 0,713 |
| resnet18_partial_wce_noaug_s2026 | 2026 | 30 | 0,723 |
| scratch_wce_aug_s42 | 42 | 26 | 0,505 |
| scratch_wce_aug_s123 | 123 | 23 | 0,510 |
| scratch_wce_aug_s2026 | 2026 | 27 | 0,516 |

Not: model seçimi yalnız doğrulama Makro-F1'ine göre yapıldı; test kümesi
her koşu için bir kez görüldü (hiperparametre ayarında kullanılmadı).
