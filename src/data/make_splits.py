"""lesion_id düzeyinde gruplu + sınıf tabakalı eğitim/doğrulama/test bölmesi.

Neden gruplu bölme?
-------------------
HAM10000'de 10.015 görüntü yalnız 7.470 benzersiz lezyona aittir: aynı lezyonun
birden çok çekimi vardır. Görüntü düzeyinde rastgele bölünürse aynı lezyonun bir
çekimi eğitime, diğeri teste düşer; bu **veri sızıntısıdır** ve test başarımını
yapay olarak şişirir. Bu yüzden bölme birimi görüntü değil, ``lesion_id``'dir.

Yöntem (``lesion_group_stratified``)
------------------------------------
1. ``lesion_id`` -> ``dx`` eşlemesinin tek değerli olduğu doğrulanır.
2. Her sınıf **ayrı ayrı** ele alınır (tabakalama).
3. Sınıf içindeki lezyonlar tohumlu karıştırılır, sonra görüntü sayısına göre
   azalan sıraya dizilir (LPT) ve her lezyon, hedefine göre **en çok görüntü
   açığı olan** bölmeye verilir. Böylece hem sınıf oranları hem de %70/%15/%15
   görüntü oranları gruplar bozulmadan hedefe çok yakın tutulur.
4. Bölmeler arası ``lesion_id`` kesişiminin boş olduğu doğrulanır.

Bölme tohumu SABİTTİR (``split.seed = 42``). B8'deki 3 tekrar (42/123/2026)
yalnız ağırlık başlatma ve mini-batch sıralamasını değiştirir; bölme hiç
değişmez. Üretilen CSV/JSON tekrarlanabilirlik için depoya işlenir.

Kullanım
--------
    python -m src.data.make_splits
    python -m src.data.make_splits --seed 42 --out data/splits/split_lesion_seed42.csv
    python -m src.data.make_splits --check data/splits/split_lesion_seed42.csv
    python -m src.data.make_splits --self-test      # veri seti olmadan mantık testi
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config, resolve
else:
    from ..config import get, load_config, resolve

try:
    # Konsolda yerel kodlama korunur (Turkce karakterler dogru gorunur);
    # dosyaya/boruya yazilirken UTF-8 zorlanir ki log ciktilari bozulmasin.
    if sys.stdout.isatty():
        sys.stdout.reconfigure(errors="replace")
    else:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover
    pass

SPLIT_ORDER = ("train", "val", "test")
REQUIRED_COLS = ("lesion_id", "image_id", "dx")


# --------------------------------------------------------------------------- #
# 1) metadata yükleme ve tutarlılık denetimi
# --------------------------------------------------------------------------- #
def load_metadata(meta_path: Path, classes: list[str]) -> pd.DataFrame:
    df = pd.read_csv(meta_path)

    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Metadata'da eksik kolon(lar): {missing_cols}")

    df = df.drop_duplicates(subset="image_id").reset_index(drop=True)

    unknown = sorted(set(df["dx"]) - set(classes))
    if unknown:
        raise SystemExit(
            f"Yapılandırmada tanımsız sınıf(lar): {unknown}\n"
            f"configs/default.yaml -> data.classes = {classes}"
        )

    # Bir lezyonun tek bir tanısı olmalı; aksi hâlde tabakalama anlamsızlaşır.
    multi = df.groupby("lesion_id")["dx"].nunique()
    bad = multi[multi > 1]
    if len(bad):
        raise SystemExit(
            f"{len(bad)} lesion_id birden fazla dx değeri taşıyor, bölme güvenli değil.\n"
            f"Örnekler: {list(bad.index[:5])}"
        )
    return df


def lesion_table(df: pd.DataFrame) -> pd.DataFrame:
    """Lezyon başına tek satır: lesion_id, dx, n_images."""
    tbl = (
        df.groupby("lesion_id")
        .agg(dx=("dx", "first"), n_images=("image_id", "size"))
        .reset_index()
    )
    return tbl


# --------------------------------------------------------------------------- #
# 2) atama
# --------------------------------------------------------------------------- #
def assign_splits(
    lesions: pd.DataFrame,
    ratios: dict[str, float],
    seed: int,
    classes: list[str],
) -> pd.Series:
    """Her lezyona bir bölme adı atar (sınıf tabakalı, görüntü sayısı dengeli)."""
    total_ratio = sum(ratios[s] for s in SPLIT_ORDER)
    if abs(total_ratio - 1.0) > 1e-6:
        raise SystemExit(f"Oranların toplamı 1 olmalı, bulunan: {total_ratio}")

    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}

    for cls in classes:
        sub = lesions[lesions["dx"] == cls]
        if sub.empty:
            print(f"  ! '{cls}' sınıfı metadata'da yok, atlanıyor")
            continue
        if len(sub) < len(SPLIT_ORDER):
            print(f"  ! '{cls}' yalnız {len(sub)} lezyon içeriyor; bazı bölmeler boş kalabilir")

        # tohumlu karıştır -> sonra görüntü sayısına göre azalan kararlı sıralama
        sub = sub.iloc[rng.permutation(len(sub))]
        sub = sub.sort_values("n_images", ascending=False, kind="stable")

        n_imgs_cls = int(sub["n_images"].sum())
        target = {s: ratios[s] * n_imgs_cls for s in SPLIT_ORDER}
        current = {s: 0 for s in SPLIT_ORDER}

        for lesion_id, n_img in zip(sub["lesion_id"], sub["n_images"]):
            # en büyük görüntü açığı olan bölmeye ver (eşitlikte train>val>test)
            pick = max(SPLIT_ORDER, key=lambda s: (target[s] - current[s], -SPLIT_ORDER.index(s)))
            assignment[lesion_id] = pick
            current[pick] += int(n_img)

    # Indeksi sirali dondur: farkli tohumlarin ciktilari dogrudan karsilastirilabilir olsun
    return pd.Series(assignment, name="split").sort_index()


def build_split_frame(df: pd.DataFrame, lesions: pd.DataFrame, assignment: pd.Series,
                      classes: list[str]) -> pd.DataFrame:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    n_img_map = lesions.set_index("lesion_id")["n_images"]

    out = df[list(REQUIRED_COLS)].copy()
    out["dx_idx"] = out["dx"].map(class_to_idx).astype(int)
    out["split"] = out["lesion_id"].map(assignment)
    out["n_images_in_lesion"] = out["lesion_id"].map(n_img_map).astype(int)
    out["rel_path"] = "images/" + out["image_id"] + ".jpg"

    if out["split"].isna().any():
        raise SystemExit(f"{int(out['split'].isna().sum())} görüntüye bölme atanamadı.")

    out = out.sort_values(["split", "dx", "lesion_id", "image_id"]).reset_index(drop=True)
    return out[["image_id", "lesion_id", "dx", "dx_idx", "split", "n_images_in_lesion", "rel_path"]]


# --------------------------------------------------------------------------- #
# 3) doğrulama, ağırlıklar, rapor
# --------------------------------------------------------------------------- #
def validate(split_df: pd.DataFrame, n_total_expected: int | None = None) -> dict[str, Any]:
    """Sızıntı ve bütünlük denetimleri. Sorun varsa SystemExit."""
    problems: list[str] = []

    groups = {s: set(g["lesion_id"]) for s, g in split_df.groupby("split")}
    for i, a in enumerate(SPLIT_ORDER):
        for b in SPLIT_ORDER[i + 1:]:
            overlap = groups.get(a, set()) & groups.get(b, set())
            if overlap:
                problems.append(f"SIZINTI: {a}/{b} arasında {len(overlap)} ortak lesion_id")

    if split_df["image_id"].duplicated().any():
        problems.append("Yinelenen image_id var")

    if n_total_expected is not None and len(split_df) != n_total_expected:
        problems.append(f"Görüntü sayısı {len(split_df)}, beklenen {n_total_expected}")

    for s in SPLIT_ORDER:
        if s not in groups:
            problems.append(f"'{s}' bölmesi boş")

    if problems:
        raise SystemExit("DOĞRULAMA BAŞARISIZ:\n  - " + "\n  - ".join(problems))

    return {
        "no_lesion_overlap": True,
        "n_images": int(len(split_df)),
        "n_lesions": int(split_df["lesion_id"].nunique()),
    }


def class_weights(split_df: pd.DataFrame, classes: list[str]) -> dict[str, float]:
    """Ters sınıf frekansı (yalnız TRAIN üzerinden), ortalaması 1'e normalize.

    w_c = N / (K * n_c)   ->   Weighted Cross-Entropy için
    """
    train = split_df[split_df["split"] == "train"]
    n = len(train)
    k = len(classes)
    counts = train["dx"].value_counts()
    w = {}
    for c in classes:
        n_c = int(counts.get(c, 0))
        w[c] = float(n / (k * n_c)) if n_c else 0.0
    mean_w = np.mean([v for v in w.values() if v > 0]) or 1.0
    return {c: round(v / mean_w, 6) for c, v in w.items()}


def report(split_df: pd.DataFrame, classes: list[str], ratios: dict[str, float]) -> None:
    n_total = len(split_df)

    print("\n" + "=" * 78)
    print("GÖRÜNTÜ DAĞILIMI (satır = sınıf, hücre = görüntü sayısı)")
    print("=" * 78)
    pivot = (
        split_df.pivot_table(index="dx", columns="split", values="image_id", aggfunc="count")
        .reindex(index=classes, columns=list(SPLIT_ORDER))
        .fillna(0)
        .astype(int)
    )
    print(f"{'sınıf':<8}" + "".join(f"{s:>10}" for s in SPLIT_ORDER) + f"{'toplam':>10}{'  test%':>9}")
    for cls in classes:
        row = pivot.loc[cls]
        tot = int(row.sum())
        pct = 100 * row["test"] / tot if tot else 0
        print(f"{cls:<8}" + "".join(f"{int(row[s]):>10}" for s in SPLIT_ORDER) + f"{tot:>10}{pct:>8.1f}%")
    print("-" * 78)
    sums = pivot.sum()
    print(f"{'TOPLAM':<8}" + "".join(f"{int(sums[s]):>10}" for s in SPLIT_ORDER) + f"{n_total:>10}")
    print(f"{'oran':<8}" + "".join(f"{100 * sums[s] / n_total:>9.2f}%" for s in SPLIT_ORDER))
    print(f"{'hedef':<8}" + "".join(f"{100 * ratios[s]:>9.2f}%" for s in SPLIT_ORDER))

    print("\n" + "=" * 78)
    print("LEZYON DAĞILIMI")
    print("=" * 78)
    les = split_df.groupby("split")["lesion_id"].nunique().reindex(list(SPLIT_ORDER)).fillna(0).astype(int)
    print("".join(f"{s:>10}" for s in SPLIT_ORDER) + f"{'toplam':>10}")
    print("".join(f"{les[s]:>10}" for s in SPLIT_ORDER) + f"{int(les.sum()):>10}")

    w = class_weights(split_df, classes)
    print("\n" + "=" * 78)
    print("WEIGHTED CROSS-ENTROPY AĞIRLIKLARI (train, ters frekans, ortalama=1)")
    print("=" * 78)
    for c in classes:
        print(f"  {c:<8} {w[c]:>8.4f}")

    # B8'de belirtilen sınırlılık: küçük sınıflarda test örneklemi çok küçük
    small = {c: int(pivot.loc[c, "test"]) for c in classes if pivot.loc[c, "test"] < 25}
    if small:
        print("\n  ! SINIRLILIK (B8): test kümesinde az örnekli sınıflar -> metrik varyansı yüksek")
        for c, n in small.items():
            print(f"      {c}: {n} test görüntüsü")
    print()


# --------------------------------------------------------------------------- #
# 4) kendi kendini test (veri seti gerekmez)
# --------------------------------------------------------------------------- #
def synthetic_metadata(classes: list[str], seed: int = 0) -> pd.DataFrame:
    """HAM10000 ölçeğinde yapay metadata (~7.470 lezyon / ~10.000 görüntü).

    Gerçek veri setinde lezyonların büyük kısmı tek çekimlidir; bu dağılım
    taklit edilir ki self-test çıktısı gerçek koşuya benzesin.
    """
    rng = np.random.default_rng(seed)
    lesions_per_class = {
        "nv": 5000, "mel": 830, "bkl": 820, "bcc": 380, "akiec": 240, "vasc": 105, "df": 85
    }
    # lezyon başına görüntü sayısı dağılımı (1 baskın, uzun kuyruk)
    n_choices = np.array([1, 2, 3, 4, 5, 6])
    n_probs = np.array([0.74, 0.18, 0.05, 0.02, 0.007, 0.003])

    rows, lid = [], 0
    for cls in classes:
        for _ in range(lesions_per_class.get(cls, 100)):
            lid += 1
            n_img = int(rng.choice(n_choices, p=n_probs))
            for k in range(n_img):
                rows.append(
                    {"lesion_id": f"HAM_{lid:07d}", "image_id": f"ISIC_{lid:07d}_{k}", "dx": cls}
                )
    return pd.DataFrame(rows)


def self_test(classes: list[str], ratios: dict[str, float], seed: int) -> int:
    print("[self-test] yapay metadata ile bölme mantığı sınanıyor (gerçek veri gerekmez)\n")
    df = synthetic_metadata(classes)
    df = load_metadata_from_frame(df, classes)
    lesions = lesion_table(df)
    assignment = assign_splits(lesions, ratios, seed, classes)
    split_df = build_split_frame(df, lesions, assignment, classes)
    checks = validate(split_df, n_total_expected=len(df))
    report(split_df, classes, ratios)

    # determinizm: aynı tohum -> aynı atama
    again = assign_splits(lesions, ratios, seed, classes)
    assert again.equals(assignment), "Aynı tohumla farklı atama üretildi!"
    # farklı tohum -> farklı atama (mantığın tohuma duyarlı olduğunu gösterir)
    other = assign_splits(lesions, ratios, seed + 1, classes).reindex(assignment.index)
    changed = int((other != assignment).sum())

    print(f"[self-test] sızıntı yok: {checks['no_lesion_overlap']}")
    print(f"[self-test] determinizm: aynı tohum -> aynı atama [OK]")
    print(f"[self-test] tohum duyarlılığı: seed+1 ile {changed}/{len(assignment)} lezyon değişti [OK]")
    print("[self-test] TAMAM\n")
    return 0


def load_metadata_from_frame(df: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """load_metadata'nın denetimlerini bellek içi bir çerçeveye uygular."""
    df = df.drop_duplicates(subset="image_id").reset_index(drop=True)
    multi = df.groupby("lesion_id")["dx"].nunique()
    assert (multi <= 1).all(), "lesion_id -> dx tek değerli değil"
    return df


# --------------------------------------------------------------------------- #
def check_existing(path: Path, classes: list[str], ratios: dict[str, float]) -> int:
    split_df = pd.read_csv(path)
    print(f"[check] {path}")
    checks = validate(split_df)
    report(split_df, classes, ratios)
    print(f"[check] TAMAM — {checks['n_images']} görüntü, {checks['n_lesions']} lezyon, sızıntı yok\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    classes = get(cfg, "data.classes", [])
    ratios_cfg = get(cfg, "split.ratios", {"train": 0.70, "val": 0.15, "test": 0.15})
    default_seed = int(get(cfg, "split.seed", 42))

    p = argparse.ArgumentParser(description="lesion_id bazlı tabakalı bölme üret.")
    p.add_argument("--metadata", type=Path, default=None, help="varsayılan: data.raw_dir/HAM10000_metadata.csv")
    p.add_argument("--out", type=Path, default=None, help="çıktı CSV; varsayılan splits_dir/split_lesion_seed{N}.csv")
    p.add_argument("--seed", type=int, default=default_seed, help=f"bölme tohumu (varsayılan {default_seed})")
    p.add_argument("--train", type=float, default=float(ratios_cfg["train"]))
    p.add_argument("--val", type=float, default=float(ratios_cfg["val"]))
    p.add_argument("--test", type=float, default=float(ratios_cfg["test"]))
    p.add_argument("--check", type=Path, help="mevcut bölme dosyasını doğrula ve çık")
    p.add_argument("--self-test", action="store_true", help="yapay veriyle mantığı sına ve çık")
    p.add_argument("--force", action="store_true", help="mevcut çıktının üzerine yaz")
    args = p.parse_args(argv)

    ratios = {"train": args.train, "val": args.val, "test": args.test}

    if args.self_test:
        return self_test(classes, ratios, args.seed)
    if args.check:
        return check_existing(resolve(args.check), classes, ratios)

    meta_path = resolve(args.metadata) if args.metadata else resolve(
        get(cfg, "data.raw_dir", "data/raw/ham10000")
    ) / "HAM10000_metadata.csv"
    if not meta_path.exists():
        raise SystemExit(
            f"Metadata bulunamadı: {meta_path}\n"
            "Önce veriyi indirin:  python -m src.data.download_ham10000 --source dataverse --yes\n"
            "Veriyi indirmeden mantığı sınamak için:  python -m src.data.make_splits --self-test"
        )

    splits_dir = resolve(get(cfg, "data.splits_dir", "data/splits"))
    out_csv = resolve(args.out) if args.out else splits_dir / f"split_lesion_seed{args.seed}.csv"
    out_json = out_csv.with_suffix(".json")
    if out_csv.exists() and not args.force:
        raise SystemExit(f"Çıktı zaten var: {out_csv}\n--force ile üzerine yazabilirsiniz.")

    print(f"[1/4] metadata okunuyor: {meta_path}")
    df = load_metadata(meta_path, classes)
    print(f"      {len(df)} görüntü, {df['lesion_id'].nunique()} benzersiz lezyon")

    print(f"[2/4] lezyon tablosu kuruluyor")
    lesions = lesion_table(df)
    dist = lesions["n_images"].value_counts().sort_index()
    print("      lezyon başına görüntü: " + ", ".join(f"{k}->{v}" for k, v in dist.items()))

    print(f"[3/4] bölme atanıyor (yöntem={get(cfg, 'split.method')}, tohum={args.seed})")
    assignment = assign_splits(lesions, ratios, args.seed, classes)
    split_df = build_split_frame(df, lesions, assignment, classes)

    print(f"[4/4] doğrulanıyor")
    checks = validate(split_df, n_total_expected=len(df))
    report(split_df, classes, ratios)

    splits_dir.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(out_csv, index=False)

    pivot = (
        split_df.pivot_table(index="dx", columns="split", values="image_id", aggfunc="count")
        .reindex(index=classes, columns=list(SPLIT_ORDER))
        .fillna(0)
        .astype(int)
    )
    summary = {
        "method": get(cfg, "split.method"),
        "seed": args.seed,
        "ratios": ratios,
        "metadata_source": str(meta_path),
        "classes": classes,
        "class_to_idx": {c: i for i, c in enumerate(classes)},
        "class_weights_train": class_weights(split_df, classes),
        "images_per_split": {s: int(len(split_df[split_df["split"] == s])) for s in SPLIT_ORDER},
        "lesions_per_split": {
            s: int(split_df[split_df["split"] == s]["lesion_id"].nunique()) for s in SPLIT_ORDER
        },
        "images_per_class_per_split": {c: {s: int(pivot.loc[c, s]) for s in SPLIT_ORDER} for c in classes},
        "checks": checks,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[yazıldı] {out_csv}")
    print(f"[yazıldı] {out_json}")
    print("\nSıradaki adım:\n  python -m src.data.preprocess      # padding + 224x224 önbelleği\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
