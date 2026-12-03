"""HAM10000 veri setini indirir ve tek tip bir düzene normalleştirir.

Çıktı düzeni (``data/raw/ham10000/``)::

    HAM10000_metadata.csv      10.015 satır: lesion_id, image_id, dx, dx_type, age, sex, localization
    images/ISIC_0024306.jpg    10.015 görüntü (600x450 RGB)
    manifest.json              kaynak, tarih, sayımlar, sağlama toplamları

Kaynaklar
---------
``dataverse``  Harvard Dataverse API (birincil/atıf verilen kaynak, kimlik gerekmez)
``kaggle``     ``kaggle`` CLI ile Kaggle aynası (Colab/Kaggle için pratik)
``local``      Elde zaten açılmış bir kopya varsa yalnız normalleştirir

Kullanım
--------
    python -m src.data.download_ham10000 --dry-run              # ne inecek, ne kadar?
    python -m src.data.download_ham10000 --source dataverse --yes
    python -m src.data.download_ham10000 --source kaggle --yes
    python -m src.data.download_ham10000 --source local --from-dir /content/ham10000
    python -m src.data.download_ham10000 --verify-only

Lisans notu: HAM10000, CC BY-NC 4.0 ile dağıtılır (yalnız akademik, ticari
olmayan kullanım). Veri bu depoya işlenmez; ``.gitignore`` ile dışlanmıştır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests

if __package__ in (None, ""):  # `python src/data/download_ham10000.py` ile de çalışsın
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

DATAVERSE_BASE = "https://dataverse.harvard.edu"
CHUNK = 1 << 20  # 1 MiB

# Dataverse, istemcinin varsayilan "python-requests/..." User-Agent'ini 403 ile
# reddediyor. Jenerik (kisisel bilgi icermeyen) bir istemci adi gonderiyoruz.
HEADERS = {"User-Agent": "ham10000-downloader/0.1 (akademik, ticari olmayan arastirma)"}

# Dataverse'ten yalnız bu dosyalar çekilir (veri setinde başka ek dosyalar da var)
WANTED_METADATA = ("metadata",)
WANTED_IMAGES = ("HAM10000_images_part_1", "HAM10000_images_part_2")
WANTED_SEGMENTATIONS = ("segmentations",)

# Metadata'da bulunmasi zorunlu kolonlar (lesion_id bazli bolme icin kritik)
METADATA_COLS = ("lesion_id", "image_id", "dx")


# --------------------------------------------------------------------------- #
# yardımcılar
# --------------------------------------------------------------------------- #
def human(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024 or unit == "TB":
            return f"{nbytes:,.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} TB"


def md5sum(path: Path, chunk: int = CHUNK) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _progress(done: int, total: int, label: str) -> None:
    if total <= 0:
        sys.stdout.write(f"\r  {label}: {human(done)}")
    else:
        pct = 100 * done / total
        bar = "#" * int(pct // 2.5)
        sys.stdout.write(f"\r  {label}: [{bar:<40}] {pct:5.1f}%  {human(done)}/{human(total)}")
    sys.stdout.flush()


def download(url: str, dest: Path, expected_size: int = 0, label: str = "") -> Path:
    """Akış hâlinde indirir; dosya tam boyutta zaten varsa atlar."""
    label = label or dest.name
    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        print(f"  {label}: zaten var, atlanıyor ({human(expected_size)})")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120, headers=HEADERS) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or expected_size
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(CHUNK):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                _progress(done, total, label)
    sys.stdout.write("\n")
    tmp.replace(dest)
    return dest


def extract_zip(zip_path: Path, dest: Path) -> int:
    """Zip içindeki .jpg dosyalarını (dizin yapısını yok sayarak) dest'e açar."""
    dest.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        for i, m in enumerate(members, 1):
            name = Path(m.filename).name
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            target = dest / name
            if not target.exists():
                with zf.open(m) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
            n += 1
            if i % 500 == 0 or i == len(members):
                _progress(i, len(members), f"{zip_path.name} açılıyor")
    sys.stdout.write("\n")
    return n


def classify(label: str) -> str:
    """Dosya adindan icerik turunu belirler; uzantiya guvenmek yetmiyor.

    Dataverse, tablosal olarak ingest ettigi metadata dosyasini
    originalFileName = "HAM10000_metadata" (UZANTISIZ) olarak bildirir.
    """
    low = label.lower()
    if "metadata" in low:
        return "metadata"
    if "segmentation" in low:
        return "segmentations"
    return "images"


def normalize_metadata(src: Path, dst: Path) -> int:
    """Metadata'yi ayraci otomatik algilayarak UTF-8 + virgullu CSV'ye cevirir.

    Kaynak .csv mi .tab mi geldi fark etmesin; asagi akistaki tum scriptler
    tek bicimli bir HAM10000_metadata.csv gorsun.
    """
    import pandas as pd

    df = pd.read_csv(src, sep=None, engine="python")
    missing = [c for c in METADATA_COLS if c not in df.columns]
    if missing:
        raise SystemExit(
            "Metadata'da beklenen kolon(lar) yok: " + str(missing)
            + " | dosya: " + str(src)
            + " | bulunan kolonlar: " + str(list(df.columns))
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False, encoding="utf-8")
    print(f"  metadata normallestirildi -> {dst.name} ({len(df)} satir, {len(df.columns)} kolon)")
    return len(df)



def place(src: Path, dst: Path, mode: str = "hardlink") -> None:
    """Dosyayı hedefe yerleştirir: hardlink (yer kaplamaz) -> olmazsa kopya."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "move":
        shutil.move(str(src), str(dst))
        return
    if mode == "hardlink":
        try:
            dst.hardlink_to(src)
            return
        except (OSError, AttributeError):
            pass  # farklı sürücü / izin yok -> kopyala
    shutil.copy2(src, dst)


# --------------------------------------------------------------------------- #
# kaynak: Harvard Dataverse
# --------------------------------------------------------------------------- #
def dataverse_list(doi: str) -> list[dict[str, Any]]:
    """Veri setindeki dosyaların listesini API'den çeker."""
    url = f"{DATAVERSE_BASE}/api/datasets/:persistentId/"
    r = requests.get(url, params={"persistentId": doi}, timeout=60, headers=HEADERS)
    r.raise_for_status()
    files = r.json()["data"]["latestVersion"]["files"]

    out: list[dict[str, Any]] = []
    for entry in files:
        df = entry["dataFile"]
        # Dataverse tabular olarak "ingest" ettiği dosyaları .tab'e çevirir;
        # bu durumda orijinal CSV'yi almak için format=original gerekir.
        ingested = bool(df.get("originalFileName"))
        out.append(
            {
                "label": entry.get("label", df.get("filename", "")),
                "id": df["id"],
                "filename": df.get("originalFileName") or df.get("filename", ""),
                "size": df.get("originalFileSize") or df.get("filesize", 0),
                "md5": None if ingested else df.get("md5") or df.get("checksum", {}).get("value"),
                "ingested": ingested,
            }
        )
    return out


def dataverse_select(
    files: Iterable[dict], with_segmentations: bool = False, metadata_only: bool = False
) -> list[dict]:
    """İhtiyaç duyulan dosyaları seçer: metadata + iki görüntü arşivi."""
    if metadata_only:
        # Yalniz metadata (674 KB): bolme dosyalari 2,6 GB indirmeden uretilebilsin
        patterns = list(WANTED_METADATA)
    else:
        patterns = list(WANTED_METADATA) + list(WANTED_IMAGES)
        if with_segmentations:
            patterns += list(WANTED_SEGMENTATIONS)

    picked: list[dict] = []
    for f in files:
        name = f["label"].lower()
        if any(p.lower() in name for p in patterns):
            picked.append(f)
    return picked


def fetch_dataverse(
    doi: str,
    work: Path,
    images_out: Path,
    meta_out: Path,
    seg_out: Path,
    with_segmentations: bool,
    assume_yes: bool,
    metadata_only: bool = False,
) -> dict:
    print(f"[dataverse] dosya listesi alınıyor: {doi}")
    all_files = dataverse_list(doi)
    print(f"[dataverse] veri setinde {len(all_files)} dosya var")

    picked = dataverse_select(all_files, with_segmentations, metadata_only)
    if not picked:
        raise SystemExit("Beklenen dosyalar (metadata / HAM10000_images_part_*) bulunamadı.")

    total = sum(f["size"] for f in picked)
    print("\nİndirilecek dosyalar:")
    for f in picked:
        print(f"  - {f['label']:<50} {human(f['size']):>10}")
    print(f"  {'TOPLAM':<50} {human(total):>10}\n")

    if total > (50 << 20) and not assume_yes and not confirm(f"{human(total)} indirilecek. Devam?"):
        raise SystemExit("İptal edildi.")

    checksums: dict[str, str] = {}
    work.mkdir(parents=True, exist_ok=True)
    for f in picked:
        url = f"{DATAVERSE_BASE}/api/access/datafile/{f['id']}"
        if f["ingested"]:
            url += "?format=original"
        kind = classify(f["label"])
        # Metadata uzantisiz gelebilir (originalFileName = "HAM10000_metadata"),
        # bu yuzden adi burada sabitliyoruz.
        dest = work / ("HAM10000_metadata.csv" if kind == "metadata" else f["filename"])
        download(url, dest, f["size"], f["label"])

        if f["md5"]:
            got = md5sum(dest)
            if got != f["md5"]:
                raise SystemExit(
                    "MD5 uyusmadi: " + dest.name
                    + " | beklenen " + str(f['md5'])
                    + " | bulunan " + got
                )
            print(f"  {dest.name}: MD5 dogrulandi")
            checksums[dest.name] = got

        if kind == "images":
            n = extract_zip(dest, images_out)
            print(f"  {dest.name}: {n} goruntu acildi")
        elif kind == "metadata":
            normalize_metadata(dest, meta_out)
        elif kind == "segmentations":
            n = extract_zip(dest, seg_out)
            print(f"  {dest.name}: {n} maske acildi -> {seg_out}")

    return {"source": "dataverse", "doi": doi, "checksums": checksums}


# --------------------------------------------------------------------------- #
# kaynak: Kaggle aynası
# --------------------------------------------------------------------------- #
def fetch_kaggle(slug: str, work: Path, images_out: Path, meta_out: Path, assume_yes: bool) -> dict:
    if shutil.which("kaggle") is None:
        raise SystemExit(
            "kaggle CLI bulunamadı.\n"
            "  pip install kaggle\n"
            "  ve ~/.kaggle/kaggle.json (API token) yerleştirilmeli.\n"
            "Alternatif: --source dataverse (kimlik gerektirmez)."
        )
    if not assume_yes and not confirm(f"Kaggle'dan '{slug}' (~5 GB) indirilecek. Devam?"):
        raise SystemExit("İptal edildi.")

    work.mkdir(parents=True, exist_ok=True)
    print(f"[kaggle] indiriliyor: {slug}")
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", slug, "-p", str(work), "--unzip"],
        check=True,
    )
    collect_from_dir(work, images_out, meta_out, mode="hardlink")
    return {"source": "kaggle", "slug": slug, "checksums": {}}


# --------------------------------------------------------------------------- #
# kaynak: yerel kopya / toplama
# --------------------------------------------------------------------------- #
def collect_from_dir(src_dir: Path, images_out: Path, meta_out: Path, mode: str = "hardlink") -> None:
    """Bir dizini tarar; metadata CSV'sini ve tüm görüntüleri hedefe yerleştirir."""
    src_dir = src_dir.resolve()
    if not src_dir.is_dir():
        raise SystemExit(f"Dizin yok: {src_dir}")

    # 1) metadata
    if not meta_out.exists():
        cands = [p for p in src_dir.rglob("*.csv") if "metadata" in p.name.lower()]
        if not cands:
            raise SystemExit(f"'*metadata*.csv' bulunamadı: {src_dir}")
        print(f"[toplama] metadata: {cands[0].name}")
        normalize_metadata(cands[0], meta_out)

    # 2) görüntüler (aynı image_id birden fazla alt dizinde olabilir -> ilk kazanır)
    images_out.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    jpgs = [p for p in src_dir.rglob("*.jpg") if p.parent != images_out]
    print(f"[toplama] {len(jpgs)} jpg bulundu, yerleştiriliyor ({mode})...")
    for i, p in enumerate(jpgs, 1):
        if p.name in seen:
            continue
        seen.add(p.name)
        place(p, images_out / p.name, mode=mode)
        if i % 1000 == 0 or i == len(jpgs):
            _progress(i, len(jpgs), "yerleştiriliyor")
    sys.stdout.write("\n")


# --------------------------------------------------------------------------- #
# doğrulama
# --------------------------------------------------------------------------- #
def verify(out_dir: Path, n_expected: int, n_lesions_expected: int, classes: list[str]) -> dict:
    """Satır/dosya sayılarını ve metadata-görüntü eşleşmesini denetler."""
    import pandas as pd

    meta_path = out_dir / "HAM10000_metadata.csv"
    images_dir = out_dir / "images"
    if not meta_path.exists():
        raise SystemExit(f"Metadata yok: {meta_path}")
    if not images_dir.is_dir():
        raise SystemExit(f"Görüntü dizini yok: {images_dir}")

    df = pd.read_csv(meta_path)
    files = {p.stem for p in images_dir.glob("*.jpg")}
    ids = set(df["image_id"])

    missing = sorted(ids - files)
    extra = sorted(files - ids)
    n_lesions = df["lesion_id"].nunique()

    print("\n" + "=" * 64)
    print("DOĞRULAMA")
    print("=" * 64)
    print(f"  metadata satırı     : {len(df):>6}   (beklenen {n_expected})")
    print(f"  benzersiz lesion_id : {n_lesions:>6}   (beklenen {n_lesions_expected})")
    print(f"  diskteki jpg        : {len(files):>6}")
    print(f"  eksik görüntü       : {len(missing):>6}")
    print(f"  fazla görüntü       : {len(extra):>6}")

    print("\n  Sınıf dağılımı:")
    counts = df["dx"].value_counts()
    for cls in classes:
        n = int(counts.get(cls, 0))
        print(f"    {cls:<6} {n:>6}  ({100 * n / len(df):5.2f}%)")
    unknown = set(counts.index) - set(classes)
    if unknown:
        print(f"    ! yapılandırmada olmayan sınıf(lar): {sorted(unknown)}")

    ok = (
        len(df) == n_expected
        and n_lesions == n_lesions_expected
        and not missing
        and not unknown
    )
    print("\n  SONUÇ: " + ("TAMAM [OK]" if ok else "EKSIK/FARKLI [HATA]"))
    if missing[:5]:
        print(f"  ilk eksikler: {missing[:5]}")
    print("=" * 64 + "\n")

    return {
        "ok": ok,
        "n_rows": int(len(df)),
        "n_lesions": int(n_lesions),
        "n_images_on_disk": len(files),
        "n_missing": len(missing),
        "n_extra": len(extra),
        "class_counts": {k: int(v) for k, v in counts.items()},
    }


def confirm(question: str) -> bool:
    if not sys.stdin or not sys.stdin.isatty():
        print(f"{question} [etkileşimli olmayan ortam -> --yes gerekli]")
        return False
    return input(f"{question} [e/H] ").strip().lower() in {"e", "y", "evet", "yes"}


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    p = argparse.ArgumentParser(description="HAM10000 indir ve normalleştir.")
    p.add_argument("--source", choices=["dataverse", "kaggle", "local"], default="dataverse")
    p.add_argument("--from-dir", type=Path, help="--source local için kaynak dizin")
    p.add_argument("--out", type=Path, default=None, help="varsayılan: configs/default.yaml -> data.raw_dir")
    p.add_argument("--work", type=Path, default=None, help="arşivlerin indirileceği geçici dizin")
    p.add_argument("--with-segmentations", action="store_true", help="lezyon maskelerini de indir (zorunlu değil)")
    p.add_argument("--keep-archives", action="store_true", help="açtıktan sonra zip'leri silme")
    p.add_argument("--link-mode", choices=["hardlink", "copy"], default="hardlink")
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help="yalniz HAM10000_metadata.csv indir (674 KB); bolmeyi goruntulerden once uretmek icin",
    )
    p.add_argument("--dry-run", action="store_true", help="indirmeden yalnız dosya listesini göster")
    p.add_argument("--verify-only", action="store_true", help="mevcut çıktıyı yalnız doğrula")
    p.add_argument("--yes", "-y", action="store_true", help="boyut onayını sorma")
    args = p.parse_args(argv)

    out_dir = resolve(args.out or get(cfg, "data.raw_dir", "data/raw/ham10000"))
    images_out = out_dir / "images"
    meta_out = out_dir / "HAM10000_metadata.csv"
    work = resolve(args.work) if args.work else out_dir / "_archives"

    n_expected = int(get(cfg, "data.n_images_expected", 10015))
    n_lesions_expected = int(get(cfg, "data.n_lesions_expected", 7470))
    classes = get(cfg, "data.classes", [])

    if args.verify_only:
        info = verify(out_dir, n_expected, n_lesions_expected, classes)
        return 0 if info["ok"] else 1

    if args.dry_run:
        doi = get(cfg, "data.doi")
        files = dataverse_list(doi)
        picked = {f["id"] for f in dataverse_select(files, args.with_segmentations, args.metadata_only)}
        print(f"\n{doi} — veri setindeki dosyalar ('*' = indirilecek):\n")
        total = 0
        for f in sorted(files, key=lambda x: -x["size"]):
            mark = "*" if f["id"] in picked else " "
            print(f" {mark} {f['label']:<55} {human(f['size']):>10}")
            if f["id"] in picked:
                total += f["size"]
        print(f"\n   indirilecek toplam: {human(total)}")
        print(f"   hedef dizin       : {out_dir}\n")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.source == "dataverse":
        meta = fetch_dataverse(
            get(cfg, "data.doi"),
            work,
            images_out,
            meta_out,
            out_dir / "segmentations",
            args.with_segmentations,
            args.yes,
            args.metadata_only,
        )
    elif args.source == "kaggle":
        meta = fetch_kaggle(get(cfg, "data.kaggle_slug"), work, images_out, meta_out, args.yes)
    else:
        if not args.from_dir:
            raise SystemExit("--source local için --from-dir zorunludur.")
        collect_from_dir(args.from_dir, images_out, meta_out, mode=args.link_mode)
        meta = {"source": "local", "from_dir": str(args.from_dir.resolve()), "checksums": {}}

    if not args.keep_archives and work.is_dir() and args.source != "local":
        for z in work.glob("*.zip"):
            z.unlink()
        print(f"[temizlik] arşivler silindi ({work})")

    if args.metadata_only:
        import pandas as pd

        df_meta = pd.read_csv(meta_out)
        info = {
            "ok": True,
            "metadata_only": True,
            "n_rows": int(len(df_meta)),
            "n_lesions": int(df_meta["lesion_id"].nunique()),
        }
        print(f"[metadata-only] {info['n_rows']} satir, {info['n_lesions']} benzersiz lezyon")
        print("  goruntuler henuz indirilmedi; dogrulama atlandi")
    else:
        info = verify(out_dir, n_expected, n_lesions_expected, classes)

    manifest = {
        "dataset": "HAM10000",
        "license": "CC BY-NC 4.0 (akademik, ticari olmayan)",
        "citation": "Tschandl, Rosendahl, Kittler, Scientific Data 5:180161, 2018",
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **meta,
        **info,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[manifest] {out_dir / 'manifest.json'}")
    print("\nSıradaki adım:\n  python -m src.data.make_splits\n")
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
