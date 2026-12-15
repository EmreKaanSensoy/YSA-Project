"""Grad-CAM kenar enerjisi oranı (Border Energy Ratio, BER) analizi (B10).

Modelin merkeze (lezyon) mi yoksa kenardaki artefaktlara (cetvel, mürekkep,
vinyet) mı odaklandığını niceliksel olarak ölçer.

Tanım
-----
* Geçerli alan: ``valid_boxes.csv`` içindeki ``(x0, y0, x1, y1)`` kutusu
  (``reflect`` padding bu alanın dışındadır).
* Kenar şeridi: geçerli kutunun her kenarından içeri doğru genişlik ve
  yüksekliğin ``ratio`` (%20) kadarı kalınlığındaki çerçeve.
* ``BER = Σ cam[şerit] / Σ cam[geçerli alan]``.
* Düzgün (uniform) ısı haritası için taban değer tam kare kutuda ``1 - 0,6² = 0,64``'tür.

Kullanım
--------
    python -m src.explain.border_energy --self-test
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config, resolve
else:
    from ..config import get, load_config, resolve


def _default_ratio(ratio: float | None) -> float:
    if ratio is not None:
        return float(ratio)
    return float(get(load_config(), "explain.border_ratio", 0.20))


def load_valid_boxes(cfg: dict[str, Any] | None = None) -> dict[str, tuple[int, int, int, int]]:
    """data/interim/ham10000_224/valid_boxes.csv dosyasını {image_id: (x0,y0,x1,y1)} olarak okur."""
    if cfg is None:
        cfg = load_config()
    interim_dir = resolve(get(cfg, "data.interim_dir", "data/interim/ham10000_224"))
    boxes_path = interim_dir / "valid_boxes.csv"
    if not boxes_path.exists():
        raise FileNotFoundError(f"valid_boxes.csv bulunamadi: {boxes_path}")

    df = pd.read_csv(boxes_path)
    return {
        str(row["image_id"]): (int(row["x0"]), int(row["y0"]), int(row["x1"]), int(row["y1"]))
        for _, row in df.iterrows()
    }


def region_masks(
    box: tuple[int, int, int, int],
    size: int = 224,
    ratio: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Geçerli alan (padding hariç) ve dış kenar şeridi maskelerini döndürür."""
    r = _default_ratio(ratio)
    x0, y0, x1, y1 = [max(0, min(size, int(v))) for v in box]

    valid_mask = np.zeros((size, size), dtype=bool)
    valid_mask[y0:y1, x0:x1] = True

    w = max(0, x1 - x0)
    h = max(0, y1 - y0)
    dx = int(round(w * r))
    dy = int(round(h * r))

    inner_mask = np.zeros((size, size), dtype=bool)
    ix0, ix1 = x0 + dx, x1 - dx
    iy0, iy1 = y0 + dy, y1 - dy
    if ix0 < ix1 and iy0 < iy1:
        inner_mask[iy0:iy1, ix0:ix1] = True

    band_mask = valid_mask & (~inner_mask)
    return valid_mask, band_mask


def border_energy_ratio(
    cam: np.ndarray,
    box: tuple[int, int, int, int],
    ratio: float | None = None,
) -> float:
    """Padding hariç geçerli alanda kenar şeridi enerji oranını (BER) hesaplar."""
    arr = np.asarray(cam, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"cam 2B kare dizi olmali, alinan sekil: {arr.shape}")

    valid_mask, band_mask = region_masks(box, size=arr.shape[0], ratio=ratio)
    total = float(np.sum(arr[valid_mask]))
    if total <= 0.0 or math.isnan(total):
        return float("nan")
    return float(np.sum(arr[band_mask]) / total)


def uniform_baseline(
    box: tuple[int, int, int, int],
    ratio: float | None = None,
    size: int = 224,
) -> float:
    """Düzgün dağılımlı ısı haritası için beklenen BER taban değerini (band/valid alanı) döndürür."""
    valid_mask, band_mask = region_masks(box, size=size, ratio=ratio)
    valid_area = int(valid_mask.sum())
    if valid_area == 0:
        return float("nan")
    return float(band_mask.sum() / valid_area)


def summarize(df: pd.DataFrame, by: str | Sequence[str]) -> pd.DataFrame:
    """Her grup için n, medyan, Q1 ve Q3 özet tablosunu döndürür."""
    rows: list[dict[str, Any]] = []
    group_cols = [by] if isinstance(by, str) else list(by)
    for key, grp in df.groupby(group_cols, dropna=False):
        vals = pd.to_numeric(grp["ber"], errors="coerce").dropna().to_numpy()
        rec: dict[str, Any] = {}
        if len(group_cols) == 1:
            rec[group_cols[0]] = key[0] if isinstance(key, tuple) else key
        else:
            for col, k in zip(group_cols, key):
                rec[col] = k
        rec["n"] = int(vals.size)
        if vals.size > 0:
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            rec["median"] = float(med)
            rec["q1"] = float(q1)
            rec["q3"] = float(q3)
        else:
            rec["median"] = float("nan")
            rec["q1"] = float("nan")
            rec["q3"] = float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def compare_groups(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> dict[str, float]:
    """İki grup arasında iki yönlü Mann-Whitney U testi ve rank-biserial etki büyüklüğü hesaplar."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    xa = xa[~np.isnan(xa)]
    xb = xb[~np.isnan(xb)]
    if xa.size == 0 or xb.size == 0:
        return {
            "u_stat": float("nan"),
            "p_value": float("nan"),
            "rank_biserial": float("nan"),
            "n_a": int(xa.size),
            "n_b": int(xb.size),
        }
    res = mannwhitneyu(xa, xb, alternative="two-sided")
    u_stat = float(res.statistic)
    p_val = float(res.pvalue)
    # r > 0 ise grup a > grup b; r < 0 ise grup a < grup b
    rank_biserial = float((2.0 * u_stat) / (xa.size * xb.size) - 1.0)
    return {
        "u_stat": u_stat,
        "p_value": p_val,
        "rank_biserial": rank_biserial,
        "n_a": int(xa.size),
        "n_b": int(xb.size),
    }


def plot_ber_box(
    df: pd.DataFrame,
    by: str,
    out_path: str | Path,
) -> tuple[Path, Path]:
    """BER dağılımı için kutu grafiği çizer ve PNG + PDF olarak kaydeder."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    png_path = out.with_suffix(".png")
    pdf_path = out.with_suffix(".pdf")

    groups: list[tuple[str, np.ndarray]] = []
    for name, grp in df.groupby(by, dropna=False):
        vals = pd.to_numeric(grp["ber"], errors="coerce").dropna().to_numpy()
        if vals.size > 0:
            groups.append((str(name), vals))

    baseline = (
        float(pd.to_numeric(df["ber_baseline"], errors="coerce").dropna().median())
        if "ber_baseline" in df.columns and df["ber_baseline"].notna().any()
        else 0.64
    )

    fig, ax = plt.subplots(figsize=(max(5.5, 1.4 * len(groups) + 2.0), 4.2))
    ax.boxplot([g[1] for g in groups], tick_labels=[g[0] for g in groups], showfliers=True)
    ax.axhline(
        baseline,
        color="crimson",
        linestyle="--",
        linewidth=1.2,
        label=f"Düzgün harita tabanı ({baseline:.2f})",
    )
    ax.set_ylabel("Kenar Enerjisi Oranı (BER)")
    ax.set_xlabel(by)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


# --------------------------------------------------------------------------- #
def self_test() -> int:
    sq_box = (0, 0, 224, 224)
    rect_box = (0, 28, 224, 196)  # 600x450 -> 224x224 reflect padding kutusu
    ratio = float(get(load_config(), "explain.border_ratio", 0.20))

    print("=== 1) duzgun harita -> BER ≈ taban deger ===")
    cam_unif = np.ones((224, 224), dtype=np.float32)
    base_sq = uniform_baseline(sq_box, ratio=ratio)
    ber_sq = border_energy_ratio(cam_unif, sq_box, ratio=ratio)
    print(f"  kare kutu: BER={ber_sq:.4f}, taban={base_sq:.4f} (beklenen ~0.64)")
    assert math.isclose(ber_sq, base_sq, abs_tol=1e-6)
    assert 0.60 <= base_sq <= 0.68

    print("\n=== 2) yalnizca merkezde enerji -> BER = 0 ===")
    cam_center = np.zeros((224, 224), dtype=np.float32)
    cam_center[100:124, 100:124] = 1.0
    ber_center = border_energy_ratio(cam_center, sq_box, ratio=ratio)
    print(f"  merkez BER={ber_center:.4f}")
    assert math.isclose(ber_center, 0.0, abs_tol=1e-9)

    print("\n=== 3) yalnizca seritte enerji -> BER = 1 ===")
    _, band_sq = region_masks(sq_box, size=224, ratio=ratio)
    cam_band = band_sq.astype(np.float32)
    ber_band = border_energy_ratio(cam_band, sq_box, ratio=ratio)
    print(f"  serit BER={ber_band:.4f}")
    assert math.isclose(ber_band, 1.0, abs_tol=1e-9)

    print("\n=== 4) yalnizca padding'de enerji -> NaN ve etkisiz ===")
    cam_pad = np.zeros((224, 224), dtype=np.float32)
    cam_pad[:28, :] = 1.0
    cam_pad[196:, :] = 1.0
    ber_pad = border_energy_ratio(cam_pad, rect_box, ratio=ratio)
    print(f"  yalniz padding BER={ber_pad}")
    assert math.isnan(ber_pad), "yalniz padding'de enerji varken BER NaN olmali"

    # Gecerli alana padding enerjisi eklemek BER'i degistirmemeli
    ber_rect_clean = border_energy_ratio(cam_center, rect_box, ratio=ratio)
    ber_rect_with_pad = border_energy_ratio(cam_center + cam_pad * 10.0, rect_box, ratio=ratio)
    assert math.isclose(ber_rect_clean, ber_rect_with_pad, abs_tol=1e-9)
    print(f"  padding etkisi kontrolu: {ber_rect_clean:.4f} == {ber_rect_with_pad:.4f}")

    print("\n=== 5) dikdortgen (padding'li) kutuda maskeler ===")
    valid_r, band_r = region_masks(rect_box, size=224, ratio=ratio)
    assert int(valid_r.sum()) == 224 * (196 - 28)
    assert not valid_r[:28, :].any() and not valid_r[196:, :].any()
    assert (band_r <= valid_r).all()
    base_r = uniform_baseline(rect_box, ratio=ratio)
    ber_r_unif = border_energy_ratio(cam_unif, rect_box, ratio=ratio)
    print(f"  dikdortgen kutu: valid_px={int(valid_r.sum())}, taban={base_r:.4f}, BER={ber_r_unif:.4f}")
    assert math.isclose(ber_r_unif, base_r, abs_tol=1e-6)

    print("\n=== 6) summarize, compare_groups, plot_ber_box ===")
    rng = np.random.default_rng(42)
    df_syn = pd.DataFrame(
        {
            "group": ["resnet18_partial"] * 20 + ["scratch"] * 20,
            "ber": np.concatenate([rng.uniform(0.3, 0.5, 20), rng.uniform(0.55, 0.8, 20)]),
            "ber_baseline": 0.64,
        }
    )
    sm = summarize(df_syn, by="group")
    cmp = compare_groups(
        df_syn.loc[df_syn["group"] == "resnet18_partial", "ber"],
        df_syn.loc[df_syn["group"] == "scratch", "ber"],
    )
    print(sm.to_string(index=False))
    print(f"  Mann-Whitney U={cmp['u_stat']:.1f}, p={cmp['p_value']:.4g}, r={cmp['rank_biserial']:.3f}")
    assert cmp["p_value"] < 0.01

    with tempfile.TemporaryDirectory() as td:
        png_p, pdf_p = plot_ber_box(df_syn, by="group", out_path=Path(td) / "ber_test")
        assert png_p.exists() and pdf_p.exists()
        print(f"  kutu grafigi olusturuldu: {png_p.name}, {pdf_p.name}")

    print("\nTUM TESTLER GECTI")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Grad-CAM kenar enerjisi orani (BER) analizi.")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
