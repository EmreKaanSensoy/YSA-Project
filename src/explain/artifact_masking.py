"""ISKELET — kisa yol ogrenme (artefakt maskeleme) deneyi, B9-4.

Tasarim
-------
1. Test kumesinden cetvel / murekkep isareti / yogun vinyet iceren 25-30
   ornek IKI ekip uyesi tarafindan BAGIMSIZ olarak isaretlenir
   (sablon: reports/artifact_labels_template.csv), sonra uzlasiyla secilir.
2. Her ornekte artefakt bolgesi maskelenir -> tahmin olasiligi ve Grad-CAM
   degisimi olculur.
3. KONTROL KOSULU: ayni buyuklukte RASTGELE bir bolge maskelenir.
   Maskelemenin etkisi ancak kontrol kosulundan belirgin sapiyorsa
   "kisa yol ogrenme" kaniti sayilir.

Olculen degerler: delta p(gercek sinif), delta tahmin edilen sinif,
delta border energy ratio, Grad-CAM tepe noktasinin kaymasi.

Not: ornek buyuklugu kucuktur; raporda istatistiksel sinirlilik belirtilir.

Planlanan API
-------------
    load_labels(csv) -> pd.DataFrame            # iki etiketleyici + uzlasi
    inter_rater_agreement(df) -> dict           # Cohen kappa
    apply_mask(image, polygon, fill="mean") -> np.ndarray
    random_control_mask(image, area_px, rng) -> np.ndarray
    run_experiment(model, samples, out_dir) -> pd.DataFrame
"""
from __future__ import annotations

raise NotImplementedError("artifact_masking.py henuz yazilmadi.")
