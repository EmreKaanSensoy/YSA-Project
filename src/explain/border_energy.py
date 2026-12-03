"""ISKELET — kenar enerjisi orani (border energy ratio), B10.

Tanim (formda sabit): kenar bolgesi = padding HARIC orijinal goruntu
alaninin dis %20'lik seridi. Oran:

    BER = (kenar seridindeki isi haritasi enerjisi) / (toplam enerji)

Yuksek BER, modelin lezyon merkezinden cok kenardaki artefaktlara
(vinyet, cetvel, murekkep) baktigini gosterir. Rastgele/beklenen taban
degerle karsilastirilmalidir: serit alan orani = 1 - 0.6^2 = 0.64 degil,
padding maskesine gore hesaplanir.

Planlanan API
-------------
    border_mask(h, w, valid_mask, ratio=0.20) -> np.ndarray[bool]
    border_energy_ratio(heatmap, border_mask) -> float
    summarize(ratios_by_group) -> dict    # dogru vs yanlis, mel vs nv
"""
from __future__ import annotations

raise NotImplementedError("border_energy.py henuz yazilmadi.")
