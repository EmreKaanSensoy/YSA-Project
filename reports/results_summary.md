# Sonuç özeti (test kümesi)

Değerler 3 tohumun ortalaması ± standart sapması (ddof=1).
`✓` işareti öneri formundaki hedefi karşılayan hücreleri gösterir: macro_f1 ≥ 0,72, balanced_accuracy ≥ 0,75, mel_recall ≥ 0,70.

| Model / Koşu | macro_f1 | balanced_accuracy | mel_recall | roc_auc_ovr_macro |
|---|---:|---:|---:|---:|
| scratch_wce_aug (n=3) | 0,487 ± 0,027 | 0,533 ± 0,053 | 0,435 ± 0,066 | 0,915 ± 0,007 |

## Koşu ayrıntıları

| Deney | Tohumlar | En iyi epoch | val Makro-F1 |
|---|---|---:|---:|
| scratch_wce_aug_s42 | 42 | 26 | 0,505 |
| scratch_wce_aug_s123 | 123 | 13 | 0,493 |
| scratch_wce_aug_s2026 | 2026 | 11 | 0,491 |

Not: model seçimi yalnız doğrulama Makro-F1'ine göre yapıldı; test kümesi
her koşu için bir kez görüldü (hiperparametre ayarında kullanılmadı).
