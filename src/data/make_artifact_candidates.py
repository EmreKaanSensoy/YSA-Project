"""Ortak etiketleme için artefakt aday listesi (Emre, İş Bölümü §5).

Protokol (İş Bölümü, "Ortak görev: artefakt etiketleme protokolü")
------------------------------------------------------------------
1. Aday listesini Emre çıkarır: TEST kümesinden seed'li rastgele ~150 görüntü
   ``reports/artifact_candidates.csv`` dosyasına yazılır. İki kişi AYNI listeye
   bakar.
2. Herkes şablonu kopyalar (``artifact_labels_emre.csv``,
   ``artifact_labels_esra.csv``) ve her görüntü için ``has_ruler``,
   ``has_ink_marking``, ``has_dense_vignette`` alanlarını 0/1 doldurur.
3. Artefakt varsa kutusu 224x224 koordinatlarında yazılır
   (``artifact_bbox_x/y/w/h``). Vinyetin kutusu olmaz, yalnız etiketi işaretlenir.
4. Esra Cohen kappa'yı hesaplar, iki kişinin de "var" dediklerinden 25-30 örnek
   seçilir, anlaşmazlıklar birlikte çözülür.
5. Etiketleme modelin tahminlerine BAKILMADAN yapılır, tercihen eğitim bitmeden.

Neden ``dx`` sütunu aday listesinde YOK
---------------------------------------
Aday dosyası etiketleyicinin gördüğü tek şeydir. Tanıyı (``dx``) listede
göstermek, "melanom" yazan bir satırda insanın artefakt arama eşiğini
değiştirebilir ve κ'yı yapay olarak yükseltir. Tanı, analiz aşamasında
``image_id`` üzerinden bölme CSV'sinden birleştirilir — etiketleme sırasında
gerekli değildir. Aynı gerekçeyle model tahmini de yazılmaz (İş Bölümü §5).

Neden tabakalama yok
--------------------
İş Bölümü düz "seed'li rastgele" seçim diyor. Sınıfa göre tabakalamak
artefakt yaygınlığı tahminini bozar: amaç lezyon sınıflarını dengelemek değil,
test kümesindeki artefakt oranını yanlılık katmadan örneklemektir.
``--stratify`` yine de bir seçenek olarak duruyor, ama varsayılan değildir.

Kullanım
--------
    python -m src.data.make_artifact_candidates
    python -m src.data.make_artifact_candidates -n 150 --seed 42
    python -m src.data.make_artifact_candidates --emit-label-sheets
    python -m src.data.make_artifact_candidates --check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config, resolve
else:
    from ..config import get, load_config, resolve

try:
    if sys.stdout.isatty():
        sys.stdout.reconfigure(errors="replace")
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass

# Etiket şablonunun sütunları (reports/artifact_labels_template.csv ile aynı)
LABEL_COLS = (
    "image_id",
    "rater",
    "has_ruler",
    "has_ink_marking",
    "has_dense_vignette",
    "artifact_bbox_x",
    "artifact_bbox_y",
    "artifact_bbox_w",
    "artifact_bbox_h",
    "notes",
)
RATERS = ("emre", "esra")


def load_test_split(split_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(split_csv)
    for col in ("image_id", "split"):
        if col not in df.columns:
            raise SystemExit(f"Bolme CSV'sinde '{col}' sutunu yok: {split_csv}")
    test = df[df["split"] == "test"].reset_index(drop=True)
    if test.empty:
        raise SystemExit(f"Test bolmesi bos: {split_csv}")
    return test


def sample_candidates(
    test: pd.DataFrame, n: int, seed: int, stratify: bool = False
) -> pd.DataFrame:
    """Test kümesinden belirlenimci rastgele örnekleme."""
    n = min(n, len(test))
    rng = np.random.default_rng(seed)

    if not stratify:
        # image_id'ye gore siralayip sonra ornekle: bolme CSV'sinin satir sirasi
        # degisse bile ayni tohum ayni listeyi verir
        pool = test.sort_values("image_id").reset_index(drop=True)
        idx = rng.choice(len(pool), size=n, replace=False)
        picked = pool.iloc[np.sort(idx)].reset_index(drop=True)
    else:
        pool = test.sort_values("image_id").reset_index(drop=True)
        frac = n / len(pool)
        parts = []
        for _, grp in pool.groupby("dx", sort=True):
            k = max(1, int(round(len(grp) * frac)))
            sel = rng.choice(len(grp), size=min(k, len(grp)), replace=False)
            parts.append(grp.iloc[np.sort(sel)])
        picked = pd.concat(parts).sort_values("image_id").reset_index(drop=True)

    return picked


def build_candidate_frame(picked: pd.DataFrame, cache_dir: Path, ext: str = "jpg") -> pd.DataFrame:
    """Etiketleyicinin göreceği dosya. dx ve tahmin BİLEREK dışarıda bırakılır."""
    out = pd.DataFrame(
        {
            "sira": range(1, len(picked) + 1),
            "image_id": picked["image_id"].values,
            "cache_path": [f"{cache_dir.as_posix()}/{i}.{ext}" for i in picked["image_id"]],
        }
    )
    return out


def emit_label_sheets(candidates: pd.DataFrame, reports_dir: Path, force: bool) -> list[Path]:
    """Her etiketleyici için önceden satırlanmış BOŞ etiket dosyası üretir."""
    written = []
    for rater in RATERS:
        path = reports_dir / f"artifact_labels_{rater}.csv"
        if path.exists() and not force:
            print(f"  {path.name}: zaten var, dokunulmadi (--force ile uzerine yazilir)")
            continue
        sheet = pd.DataFrame({c: pd.Series(dtype="object") for c in LABEL_COLS})
        sheet["image_id"] = candidates["image_id"].values
        sheet["rater"] = rater
        for col in ("has_ruler", "has_ink_marking", "has_dense_vignette"):
            sheet[col] = ""  # 0/1 elle doldurulacak
        sheet.to_csv(path, index=False)
        written.append(path)
        print(f"  yazildi: {path.name} ({len(sheet)} satir, etiketler bos)")
    return written


def check_existing(path: Path, test: pd.DataFrame) -> int:
    df = pd.read_csv(path)
    print(f"[check] {path}")
    problems = []
    if "image_id" not in df.columns:
        problems.append("image_id sutunu yok")
    else:
        if df["image_id"].duplicated().any():
            problems.append(f"{int(df['image_id'].duplicated().sum())} yinelenen image_id")
        outside = set(df["image_id"]) - set(test["image_id"])
        if outside:
            problems.append(f"{len(outside)} aday TEST kumesinde degil: {sorted(outside)[:3]}")
    for leak in ("dx", "y_true", "y_pred", "label"):
        if leak in df.columns:
            problems.append(f"'{leak}' sutunu etiketleme yanliligi yaratir, kaldirilmali")

    if problems:
        print("  SORUN:")
        for p_ in problems:
            print(f"    - {p_}")
        return 1
    print(f"  TAMAM [OK] — {len(df)} aday, hepsi test kumesinden, tani sutunu yok")
    return 0


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    p = argparse.ArgumentParser(description="Artefakt aday listesi uret (ortak etiketleme).")
    p.add_argument("--split-csv", type=Path, default=None)
    p.add_argument("-n", "--n", type=int, default=int(get(cfg, "explain.artifact_candidates_n", 150)))
    p.add_argument("--seed", type=int, default=int(get(cfg, "explain.artifact_candidate_seed", 42)))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--stratify", action="store_true", help="sinifa gore tabakala (varsayilan DEGIL)")
    p.add_argument("--emit-label-sheets", action="store_true", help="iki etiketleyici icin bos dosya uret")
    p.add_argument("--check", action="store_true", help="mevcut aday dosyasini denetle")
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)

    split_seed = get(cfg, "split.seed", 42)
    split_csv = args.split_csv or resolve(
        get(cfg, "data.splits_dir", "data/splits")
    ) / f"split_lesion_seed{split_seed}.csv"
    if not Path(split_csv).exists():
        raise SystemExit(
            f"Bolme dosyasi yok: {split_csv}\nOnce: python -m src.data.make_splits"
        )

    reports_dir = resolve("reports")
    out_csv = resolve(args.out) if args.out else reports_dir / "artifact_candidates.csv"
    cache_dir = resolve(get(cfg, "data.interim_dir", "data/interim/ham10000_224"))

    test = load_test_split(Path(split_csv))

    if args.check:
        if not out_csv.exists():
            raise SystemExit(f"Aday dosyasi yok: {out_csv}")
        return check_existing(out_csv, test)

    if out_csv.exists() and not args.force:
        raise SystemExit(f"Zaten var: {out_csv}\n--force ile uzerine yazabilirsiniz.")

    print(f"[1/3] test kumesi okundu: {len(test)} goruntu ({split_csv})")
    picked = sample_candidates(test, args.n, args.seed, args.stratify)
    print(f"[2/3] {len(picked)} aday secildi (tohum={args.seed}, tabakalama={args.stratify})")

    candidates = build_candidate_frame(picked, cache_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(out_csv, index=False)
    print(f"      yazildi: {out_csv}")

    # Bilgi amacli: adaylarin sinif dagilimi (dosyaya YAZILMAZ, sadece ekrana)
    if "dx" in picked.columns:
        print("\n      adaylarin sinif dagilimi (yalniz bilgi, dosyada yok):")
        counts = picked["dx"].value_counts()
        for cls in get(cfg, "data.classes", []):
            n_c = int(counts.get(cls, 0))
            print(f"        {cls:<6} {n_c:>4}  ({100 * n_c / len(picked):5.1f}%)")

    if args.emit_label_sheets:
        print("\n[3/3] etiket dosyalari:")
        emit_label_sheets(candidates, reports_dir, args.force)
    else:
        print("\n[3/3] etiket dosyalari uretilmedi (--emit-label-sheets ile uretilir)")

    print("\nHATIRLATMA (protokol 5): uzlasi asamasina kadar birbirinizin")
    print("etiket dosyasina BAKMAYIN, yoksa kappa degeri anlamsiz olur.")
    print("Vinyetin kutusu yoktur; yalniz etiketi isaretlenir.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
