"""En-boy korumalı kare padding + 224x224 önbelleği (B5).

Neden önbellek?
---------------
Eğitim sırasında 10.015 görüntüyü her epoch'ta 600x450'den açıp yeniden
boyutlandırmak I/O ve CPU darboğazı yaratır (B11: Colab'da görüntüler
/content'e önceden açılır). Bir kez üretilip diske yazılır.

Neden squeeze değil, en-boy korumalı padding?
---------------------------------------------
Doğrudan 224x224'e sıkıştırmak 600x450'yi yatayda ezer ve kenar vinyetinin
geometrisini bozar. Bu projenin ana sorusu modelin KENAR artefaktlarına
bakıp bakmadığı olduğu için kenar geometrisi korunmalıdır.

Neden 'reflect' padding, siyah değil?
-------------------------------------
Sabit siyah dolgu, görüntünün çevresine yapay bir koyu çerçeve ekler ve bu
tam olarak ölçmek istediğimiz şeye (kenar kararması / vinyet) benzer. Yani
siyah dolgu, aranan sinyali taklit ederek analizi kirletir. 'reflect' dolgu
kenar dokusunu aynalar ve böyle bir yapay koyu şerit üretmez.

Dolgu yine de gerçek görüntü verisi DEĞİLDİR. Bu yüzden her görüntü için
içeriğin 224x224 içindeki gerçek kutusu (valid box) kaydedilir:

    data/interim/ham10000_224/valid_boxes.csv
        image_id, orig_w, orig_h, x0, y0, x1, y1

B10'daki kenar enerjisi oranı yalnız bu kutunun içinde hesaplanır; dolgu
bölgesi tamamen dışarıda bırakılır. Formdaki "padding hariç" tanımı budur.

Kullanım
--------
    python -m src.data.preprocess
    python -m src.data.preprocess --split data/splits/split_lesion_seed42.csv
    python -m src.data.preprocess --size 128 --out data/interim/ham10000_128
    python -m src.data.preprocess --format png --only-split test   # artefakt deneyi icin kayipsiz
    python -m src.data.preprocess --verify-only
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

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

PAD_MODES = {"reflect": "reflect", "edge": "edge", "constant": "constant"}
BOX_COLS = ("image_id", "orig_w", "orig_h", "x0", "y0", "x1", "y1")


# --------------------------------------------------------------------------- #
def pad_to_square(arr: np.ndarray, mode: str = "reflect") -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Diziyi en-boy oranını koruyarak kareye tamamlar.

    Döndürür: (kare dizi, içeriğin kare içindeki kutusu (x0, y0, x1, y1))
    """
    h, w = arr.shape[:2]
    side = max(h, w)
    pad_top = (side - h) // 2
    pad_bottom = side - h - pad_top
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left

    if side != h or side != w:
        pad_width = ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0))
        if mode == "constant":
            arr = np.pad(arr, pad_width, mode="constant", constant_values=0)
        else:
            arr = np.pad(arr, pad_width, mode=PAD_MODES[mode])

    box = (pad_left, pad_top, pad_left + w, pad_top + h)
    return arr, box


def scale_box(box: tuple[int, int, int, int], side: int, size: int) -> tuple[int, int, int, int]:
    """Kare içindeki kutuyu yeniden boyutlandırılmış koordinatlara taşır."""
    k = size / side
    x0, y0, x1, y1 = box
    return (
        int(round(x0 * k)),
        int(round(y0 * k)),
        min(size, int(round(x1 * k))),
        min(size, int(round(y1 * k))),
    )


def process_one(job: tuple[str, str, str, int, str, str, int]) -> dict[str, Any]:
    """Tek görüntüyü işler. ProcessPoolExecutor için üst düzey fonksiyon olmalı."""
    image_id, src, dst, size, mode, fmt, quality = job
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            orig_w, orig_h = im.size
            arr = np.asarray(im)

        square, box = pad_to_square(arr, mode)
        side = square.shape[0]
        out = Image.fromarray(square).resize((size, size), Image.LANCZOS)

        dst_path = Path(dst)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "png":
            out.save(dst_path, format="PNG", optimize=True)
        else:
            # subsampling=0: kromatik alt örnekleme kapalı, ince artefakt
            # detayları (cetvel cizgileri, mürekkep kenarı) daha az bozulur
            out.save(dst_path, format="JPEG", quality=quality, subsampling=0)

        sx0, sy0, sx1, sy1 = scale_box(box, side, size)
        return {
            "image_id": image_id,
            "orig_w": orig_w,
            "orig_h": orig_h,
            "x0": sx0,
            "y0": sy0,
            "x1": sx1,
            "y1": sy1,
            "ok": True,
        }
    except Exception as exc:  # bozuk / eksik dosya tüm koşuyu düşürmesin
        return {"image_id": image_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- #
def collect_jobs(
    image_ids: list[str],
    images_dir: Path,
    out_dir: Path,
    size: int,
    mode: str,
    fmt: str,
    quality: int,
    force: bool,
) -> tuple[list, int]:
    ext = "png" if fmt == "png" else "jpg"
    jobs, skipped = [], 0
    for image_id in image_ids:
        dst = out_dir / f"{image_id}.{ext}"
        if dst.exists() and not force:
            skipped += 1
            continue
        src = images_dir / f"{image_id}.jpg"
        jobs.append((image_id, str(src), str(dst), size, mode, fmt, quality))
    return jobs, skipped


def build_cache(jobs: list, workers: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not jobs:
        return records

    done = 0
    total = len(jobs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_one, j) for j in jobs]
        for fut in as_completed(futures):
            records.append(fut.result())
            done += 1
            if done % 200 == 0 or done == total:
                pct = 100 * done / total
                bar = "#" * int(pct // 2.5)
                sys.stdout.write(f"\r  islenen: [{bar:<40}] {pct:5.1f}%  {done}/{total}")
                sys.stdout.flush()
    sys.stdout.write("\n")
    return records


def verify_cache(out_dir: Path, expected_ids: list[str], size: int, fmt: str) -> dict[str, Any]:
    ext = "png" if fmt == "png" else "jpg"
    present = {p.stem for p in out_dir.glob(f"*.{ext}")}
    missing = sorted(set(expected_ids) - present)

    # örneklem üzerinden boyut denetimi
    sample = list(out_dir.glob(f"*.{ext}"))[:25]
    wrong_size = []
    for p in sample:
        with Image.open(p) as im:
            if im.size != (size, size):
                wrong_size.append((p.name, im.size))

    boxes_path = out_dir / "valid_boxes.csv"
    n_boxes = len(pd.read_csv(boxes_path)) if boxes_path.exists() else 0

    print("\n" + "=" * 64)
    print("ONBELLEK DOGRULAMA")
    print("=" * 64)
    print(f"  beklenen goruntu : {len(expected_ids):>6}")
    print(f"  diskte           : {len(present):>6}")
    print(f"  eksik            : {len(missing):>6}")
    print(f"  valid_boxes satir: {n_boxes:>6}")
    print(f"  boyut denetimi   : {len(sample) - len(wrong_size)}/{len(sample)} ornek {size}x{size}")
    ok = not missing and not wrong_size and n_boxes == len(expected_ids)
    print("  SONUC: " + ("TAMAM [OK]" if ok else "EKSIK [HATA]"))
    if missing[:5]:
        print(f"  ilk eksikler: {missing[:5]}")
    if wrong_size[:3]:
        print(f"  yanlis boyut: {wrong_size[:3]}")
    print("=" * 64 + "\n")
    return {"ok": ok, "n_present": len(present), "n_missing": len(missing), "n_boxes": n_boxes}


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    p = argparse.ArgumentParser(description="Padding + yeniden boyutlandirma onbellegi uret.")
    p.add_argument("--raw-dir", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--split", type=Path, default=None, help="islenecek image_id listesi (varsayilan: seed'li bolme)")
    p.add_argument("--only-split", choices=["train", "val", "test"], default=None, help="yalniz bu bolmeyi isle")
    p.add_argument("--size", type=int, default=int(get(cfg, "preprocess.image_size", 224)))
    p.add_argument("--pad-mode", choices=sorted(PAD_MODES), default=get(cfg, "preprocess.pad_mode", "reflect"))
    p.add_argument("--format", choices=["jpg", "png"], default="jpg", help="png = kayipsiz (artefakt deneyi icin)")
    p.add_argument("--quality", type=int, default=95, help="JPEG kalitesi")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true", help="mevcut dosyalarin uzerine yaz")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args(argv)

    raw_dir = resolve(args.raw_dir or get(cfg, "data.raw_dir", "data/raw/ham10000"))
    images_dir = raw_dir / "images"
    out_dir = resolve(args.out or get(cfg, "data.interim_dir", "data/interim/ham10000_224"))

    split_csv = resolve(args.split) if args.split else resolve(
        get(cfg, "data.splits_dir", "data/splits")
    ) / f"split_lesion_seed{get(cfg, 'split.seed', 42)}.csv"
    if not split_csv.exists():
        raise SystemExit(
            f"Bolme dosyasi bulunamadi: {split_csv}\n"
            "Once: python -m src.data.make_splits"
        )
    split_df = pd.read_csv(split_csv)
    if args.only_split:
        split_df = split_df[split_df["split"] == args.only_split]
    image_ids = split_df["image_id"].tolist()

    if args.verify_only:
        info = verify_cache(out_dir, image_ids, args.size, args.format)
        return 0 if info["ok"] else 1

    if not images_dir.is_dir():
        raise SystemExit(
            f"Goruntu dizini yok: {images_dir}\n"
            "Once: python -m src.data.download_ham10000 --source dataverse --yes"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] is listesi hazirlaniyor ({len(image_ids)} goruntu, hedef {args.size}x{args.size}, dolgu={args.pad_mode})")
    jobs, skipped = collect_jobs(
        image_ids, images_dir, out_dir, args.size, args.pad_mode, args.format, args.quality, args.force
    )
    print(f"      islenecek: {len(jobs)}   atlanan (zaten var): {skipped}")

    print(f"[2/3] isleniyor ({args.workers} surec)")
    records = build_cache(jobs, args.workers)
    failed = [r for r in records if not r["ok"]]
    if failed:
        print(f"  ! {len(failed)} goruntu islenemedi, ilk uc:")
        for r in failed[:3]:
            print(f"      {r['image_id']}: {r['error']}")

    # valid_boxes.csv: varsa birlestir, yoksa olustur
    boxes_path = out_dir / "valid_boxes.csv"
    new_boxes = pd.DataFrame([{k: r[k] for k in BOX_COLS} for r in records if r["ok"]])
    if boxes_path.exists() and not args.force:
        old = pd.read_csv(boxes_path)
        new_boxes = pd.concat([old, new_boxes]).drop_duplicates(subset="image_id", keep="last")
    if not new_boxes.empty:
        new_boxes.sort_values("image_id").to_csv(boxes_path, index=False)
        print(f"      valid_boxes.csv: {len(new_boxes)} satir")

    print(f"[3/3] dogrulaniyor")
    info = verify_cache(out_dir, image_ids, args.size, args.format)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_images": str(images_dir),
        "split_csv": str(split_csv),
        "only_split": args.only_split,
        "size": args.size,
        "pad_mode": args.pad_mode,
        "format": args.format,
        "jpeg_quality": args.quality if args.format == "jpg" else None,
        "n_requested": len(image_ids),
        "n_processed": len(records) - len(failed),
        "n_skipped_existing": skipped,
        "n_failed": len(failed),
        "failed": [r["image_id"] for r in failed],
        **info,
    }
    with open(out_dir / "cache_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[manifest] {out_dir / 'cache_manifest.json'}")
    print("\nSiradaki adim:\n  src/data/dataset.py (Dataset / DataLoader / transform)\n")
    return 0 if info["ok"] and not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
