"""SIRADAKI ADIM — padding + 224x224 onbellegi (B5).

Amac
----
Orijinal 600x450 goruntuleri, en-boy oranini koruyarak KARE hale getirip
224x224'e olceklemek ve diske onbelleklemek. Boylece egitim sirasinda
I/O ve resize maliyeti ortadan kalkar (B11: Colab /content'e acma).

Neden en-boy korumali padding?
------------------------------
Dogrudan 224x224'e squeeze etmek goruntuyu yatayda sikistirir ve kenar
vinyetini deforme eder. Projenin ana sorusu modelin KENAR artefaktlarina
bakip bakmadigi oldugu icin kenar geometrisinin bozulmamasi gerekir
(B10'daki "border energy ratio" tanimi da buna dayanir).

Planlanan API
-------------
    pad_to_square(img: PIL.Image, mode: str = "reflect") -> PIL.Image
    build_cache(split_csv: Path, raw_dir: Path, out_dir: Path, size: int) -> dict
    main() -> int    # CLI: --split, --size, --workers, --force

CLI (planlanan)
---------------
    python -m src.data.preprocess --split data/splits/split_lesion_seed42.csv

Cikti: data/interim/ham10000_224/<image_id>.jpg  (+ cache_manifest.json)
"""
from __future__ import annotations

raise NotImplementedError(
    "preprocess.py henuz yazilmadi. Sirasi: download_ham10000 -> make_splits -> BURASI"
)
