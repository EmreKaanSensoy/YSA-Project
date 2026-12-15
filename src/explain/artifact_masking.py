"""Kısa yol öğrenme (artefakt maskeleme) deneyi ve etiketleyici uyumu (B9-4).

Tasarım
-------
1. İki ekip üyesi test kümesindeki aday görüntüleri bağımsız olarak etiketler
   (cetvel, mürekkep işareti, yoğun vinyet). ``inter_rater_agreement`` ile
   Cohen κ hesaplanır; ``build_consensus`` ile uzlaşı kümesi (n ≤ 30) üretilir.
2. Her uzlaşı örneği için üç koşul ölçülür:
   * Orijinal görüntü
   * Artefakt maskeli (uzlaşı kutusu normalize uzayda 0 = ImageNet ortalama rengi)
   * Rastgele kontrol maskeli (aynı boyutta, geçerli alan içinde, IoU=0 ve
     lezyon merkezini kapatmayan 10 rastgele kutunun ortalaması).
3. Lezyon merkezi varsayımı (rapor notu): HAM10000'de piksel düzeyinde lezyon
   segmentasyon maskesi bulunmadığından, lezyon merkezi geçerli alanın
   (``valid_boxes.csv``) ortadaki ``%40 × %40`` bölgesi olarak tanımlanmıştır.

Kullanım
--------
    python -m src.explain.artifact_masking --consensus
    python -m src.explain.artifact_masking --run experiments/<run_id>
    python -m src.explain.artifact_masking --analyze
    python -m src.explain.artifact_masking --self-test
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config, resolve
    from src.data.dataset import build_loaders
    from src.explain.border_energy import border_energy_ratio, load_valid_boxes
    from src.explain.gradcam import _denormalize, build_cam, load_run_model, overlay
    from src.models import resnet18_transfer
else:
    from ..config import get, load_config, resolve
    from ..data.dataset import build_loaders
    from .border_energy import border_energy_ratio, load_valid_boxes
    from .gradcam import _denormalize, build_cam, load_run_model, overlay
    from ..models import resnet18_transfer


ARTIFACT_COLS = ("has_ruler", "has_ink_marking", "has_dense_vignette")
BBOX_COLS = ("artifact_bbox_x", "artifact_bbox_y", "artifact_bbox_w", "artifact_bbox_h")


# --------------------------------------------------------------------------- #
# 4a — Etiket uyumu ve uzlaşı
# --------------------------------------------------------------------------- #
def load_labels(path: str | Path) -> pd.DataFrame:
    """Etiketleyici CSV dosyasını standart sütun tipleriyle yükler."""
    df = pd.read_csv(path)
    df["image_id"] = df["image_id"].astype(str)
    for col in ARTIFACT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    for col in BBOX_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def inter_rater_agreement(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    out_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Cetvel, mürekkep ve vinyet için Cohen κ, yüzde uyum ve 2x2 sayım tablosu hesaplar."""
    merged = pd.merge(df_a, df_b, on="image_id", suffixes=("_a", "_b"), how="inner")
    rows: list[dict[str, Any]] = []
    for col in ARTIFACT_COLS:
        ya = merged[f"{col}_a"].to_numpy(dtype=int)
        yb = merged[f"{col}_b"].to_numpy(dtype=int)
        n = int(len(ya))
        n00 = int(np.sum((ya == 0) & (yb == 0)))
        n01 = int(np.sum((ya == 0) & (yb == 1)))
        n10 = int(np.sum((ya == 1) & (yb == 0)))
        n11 = int(np.sum((ya == 1) & (yb == 1)))
        pct_agree = float((n00 + n11) / n) if n > 0 else float("nan")

        if n == 0 or (len(np.unique(ya)) < 2 and len(np.unique(yb)) < 2):
            warnings.warn(
                f"{col} icin degiskenlik yok; Cohen kappa NaN donduruluyor.",
                UserWarning,
                stacklevel=2,
            )
            kappa = float("nan")
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kappa = float(cohen_kappa_score(ya, yb))
            if math.isnan(kappa):
                warnings.warn(
                    f"{col} icin Cohen kappa NaN cikti.",
                    UserWarning,
                    stacklevel=2,
                )

        rows.append(
            {
                "artifact": col,
                "n": n,
                "cohen_kappa": kappa,
                "percent_agreement": pct_agree,
                "n00": n00,
                "n01": n01,
                "n10": n10,
                "n11": n11,
            }
        )

    res_df = pd.DataFrame(rows)
    if out_csv is not None:
        p = Path(out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(p, index=False)
    return res_df


def _union_box(row_a: pd.Series, row_b: pd.Series) -> tuple[float, float, float, float]:
    boxes: list[tuple[float, float, float, float]] = []
    for r, suf in ((row_a, "_a"), (row_b, "_b")):
        x = r.get(f"artifact_bbox_x{suf}", np.nan)
        y = r.get(f"artifact_bbox_y{suf}", np.nan)
        w = r.get(f"artifact_bbox_w{suf}", np.nan)
        h = r.get(f"artifact_bbox_h{suf}", np.nan)
        if not any(pd.isna(v) for v in (x, y, w, h)) and float(w) > 0 and float(h) > 0:
            boxes.append((float(x), float(y), float(x) + float(w), float(y) + float(h)))
    if not boxes:
        return (np.nan, np.nan, np.nan, np.nan)
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return (x0, y0, x1 - x0, y1 - y0)


def build_consensus(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    resolutions: pd.DataFrame | str | Path | None = None,
    out_consensus: str | Path | None = None,
    out_disagreements: str | Path | None = None,
    sample_size: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """İki etiketleyicinin uzlaşısını ve anlaşmazlıklarını üretir."""
    if sample_size is None:
        sample_size = int(get(load_config(), "explain.artifact_sample_size", 30))

    merged = pd.merge(df_a, df_b, on="image_id", suffixes=("_a", "_b"), how="inner")
    res_map: dict[str, pd.Series] = {}
    if resolutions is not None:
        res_df = pd.read_csv(resolutions) if isinstance(resolutions, (str, Path)) else resolutions
        for _, r in res_df.iterrows():
            res_map[str(r["image_id"])] = r

    consensus_rows: list[dict[str, Any]] = []
    disagreement_rows: list[dict[str, Any]] = []

    for _, row in merged.iterrows():
        img_id = str(row["image_id"])
        ruler_a, ruler_b = int(row["has_ruler_a"]), int(row["has_ruler_b"])
        ink_a, ink_b = int(row["has_ink_marking_a"]), int(row["has_ink_marking_b"])
        vig_a, vig_b = int(row["has_dense_vignette_a"]), int(row["has_dense_vignette_b"])

        both_ruler = ruler_a == 1 and ruler_b == 1
        both_ink = ink_a == 1 and ink_b == 1
        both_vig = vig_a == 1 and vig_b == 1

        disagree = (ruler_a != ruler_b) or (ink_a != ink_b) or (vig_a != vig_b)
        if disagree:
            disagreement_rows.append(
                {
                    "image_id": img_id,
                    "has_ruler_a": ruler_a,
                    "has_ruler_b": ruler_b,
                    "has_ink_marking_a": ink_a,
                    "has_ink_marking_b": ink_b,
                    "has_dense_vignette_a": vig_a,
                    "has_dense_vignette_b": vig_b,
                }
            )

        if img_id in res_map:
            r = res_map[img_id]
            karar = int(r.get("karar", 0))
            if karar == 1:
                bx = float(r.get("bbox_x", r.get("artifact_bbox_x", np.nan)))
                by = float(r.get("bbox_y", r.get("artifact_bbox_y", np.nan)))
                bw = float(r.get("bbox_w", r.get("artifact_bbox_w", np.nan)))
                bh = float(r.get("bbox_h", r.get("artifact_bbox_h", np.nan)))
                has_box = not any(pd.isna(v) for v in (bx, by, bw, bh)) and bw > 0 and bh > 0
                consensus_rows.append(
                    {
                        "image_id": img_id,
                        "has_ruler": int(r.get("has_ruler", int(ruler_a or ruler_b))),
                        "has_ink_marking": int(r.get("has_ink_marking", int(ink_a or ink_b))),
                        "has_dense_vignette": int(r.get("has_dense_vignette", int(both_vig))),
                        "bbox_x": bx,
                        "bbox_y": by,
                        "bbox_w": bw,
                        "bbox_h": bh,
                        "source": "resolved",
                        "in_masking": int(has_box),
                    }
                )
            continue

        if both_ruler or both_ink or both_vig:
            bx, by, bw, bh = _union_box(row, row) if (both_ruler or both_ink) else (np.nan, np.nan, np.nan, np.nan)
            in_mask = int((both_ruler or both_ink) and not pd.isna(bw) and bw > 0 and bh > 0)
            consensus_rows.append(
                {
                    "image_id": img_id,
                    "has_ruler": int(both_ruler),
                    "has_ink_marking": int(both_ink),
                    "has_dense_vignette": int(both_vig),
                    "bbox_x": bx,
                    "bbox_y": by,
                    "bbox_w": bw,
                    "bbox_h": bh,
                    "source": "both",
                    "in_masking": in_mask,
                }
            )

    cols = [
        "image_id",
        "has_ruler",
        "has_ink_marking",
        "has_dense_vignette",
        "bbox_x",
        "bbox_y",
        "bbox_w",
        "bbox_h",
        "source",
        "in_masking",
    ]
    cons_df = pd.DataFrame(consensus_rows, columns=cols)

    # Maskeleme adayi sayisi kontrolu (<= sample_size deterministik secim; < 25 uyari)
    mask_idx = cons_df.index[cons_df["in_masking"] == 1].to_numpy()
    if len(mask_idx) > sample_size:
        rng = np.random.default_rng(seed)
        keep_idx = set(rng.choice(mask_idx, size=sample_size, replace=False).tolist())
        drop_idx = [i for i in mask_idx if i not in keep_idx]
        cons_df.loc[drop_idx, "in_masking"] = 0
    elif len(mask_idx) < 25:
        warnings.warn(
            f"Maskeleme icin uzlasilan ornek sayisi ({len(mask_idx)}) 25'ten az.",
            UserWarning,
            stacklevel=2,
        )

    if out_disagreements is not None:
        dp = Path(out_disagreements)
        dp.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(disagreement_rows).to_csv(dp, index=False)

    if out_consensus is not None:
        cp = Path(out_consensus)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cons_df.to_csv(cp, index=False)

    return cons_df


# --------------------------------------------------------------------------- #
# 4b — Maskeleme
# --------------------------------------------------------------------------- #
def apply_mask(img_tensor: torch.Tensor, box: tuple[int | float, int | float, int | float, int | float]) -> torch.Tensor:
    """Normalize uzaydaki görüntü tensöründe verilen (x, y, w, h) kutusunu 0 ile doldurur.

    Orijinal tensör değiştirilmez (kopya döndürülür). Normalize uzayda 0 değeri
    ImageNet ortalama rengine karşılık gelir.
    """
    out = img_tensor.clone()
    h_img, w_img = out.shape[-2], out.shape[-1]
    x, y, w, h = [int(round(v)) for v in box]
    x0 = max(0, min(w_img, x))
    y0 = max(0, min(h_img, y))
    x1 = max(0, min(w_img, x + w))
    y1 = max(0, min(h_img, y + h))
    out[..., y0:y1, x0:x1] = 0.0
    return out


def _boxes_overlap(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> bool:
    """(x, y, w, h) biçimindeki iki kutunun kesişip kesişmediğini (IoU > 0) döndürür."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    return not (x1 + w1 <= x2 or x2 + w2 <= x1 or y1 + h1 <= y2 or y2 + h2 <= y1)


def random_control_boxes(
    artifact_box: tuple[int | float, int | float, int | float, int | float],
    valid_box: tuple[int, int, int, int],
    n: int = 10,
    seed: int = 42,
    max_attempts: int = 1000,
) -> list[tuple[int, int, int, int]]:
    """Artefakt kutusuyla aynı boyutta, geçerli alan içinde, IoU=0 ve merkez dışı n kontrol kutusu üretir.

    Lezyon merkezi varsayımı: geçerli alanın ortadaki %40 x %40'lık bölgesi.
    """
    ax, ay, aw, ah = [int(round(v)) for v in artifact_box]
    vx0, vy0, vx1, vy1 = [int(v) for v in valid_box]
    vw, vh = vx1 - vx0, vy1 - vy0

    # Gecerli alanin ortadaki %40 x %40 bolgesi (lezyon merkezi)
    cx0 = vx0 + int(round(vw * 0.30))
    cy0 = vy0 + int(round(vh * 0.30))
    cw = max(1, int(round(vw * 0.40)))
    ch = max(1, int(round(vh * 0.40)))
    center_box = (cx0, cy0, cw, ch)
    art_b = (ax, ay, aw, ah)

    max_x = vx1 - aw
    max_y = vy1 - ah
    if max_x < vx0 or max_y < vy0:
        warnings.warn("Artefakt kutusu gecerli alandan buyuk; kontrol kutusu uretilemedi.", UserWarning)
        return []

    rng = np.random.default_rng(seed)
    found: list[tuple[int, int, int, int]] = []
    for _ in range(max_attempts):
        if len(found) >= n:
            break
        rx = int(rng.integers(vx0, max_x + 1))
        ry = int(rng.integers(vy0, max_y + 1))
        cand = (rx, ry, aw, ah)
        if _boxes_overlap(cand, art_b):
            continue
        if _boxes_overlap(cand, center_box):
            continue
        found.append(cand)

    if len(found) < n:
        warnings.warn(
            f"{max_attempts} denemede yalniz {len(found)}/{n} kontrol kutusu bulunabildi.",
            UserWarning,
            stacklevel=2,
        )
    return found


# --------------------------------------------------------------------------- #
# 4c — Deney, analiz ve figürler
# --------------------------------------------------------------------------- #
def _cam_peak(cam: np.ndarray) -> tuple[int, int]:
    idx = int(np.argmax(cam))
    return divmod(idx, cam.shape[1])


def _peak_distance(p1: tuple[int, int], p2: tuple[int, int]) -> float:
    return float(math.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def run_experiment(
    run_dir: str | Path,
    consensus_csv: str | Path,
    n_random: int = 10,
    out_csv: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    model_override: torch.nn.Module | None = None,
    samples_override: list[tuple[torch.Tensor, int, str]] | None = None,
) -> pd.DataFrame:
    """Artefakt maskeleme vs. rastgele kontrol maskeleme deneyini çalıştırır."""
    rdir = Path(run_dir)
    if cfg is None:
        cfg_path = rdir / "config.yaml"
        cfg = load_config(cfg_path) if cfg_path.exists() else load_config()
    ratio = float(get(cfg, "explain.border_ratio", 0.20))

    cons_df = pd.read_csv(consensus_csv)
    cons_df = cons_df[cons_df["in_masking"] == 1].copy()
    cons_df["image_id"] = cons_df["image_id"].astype(str)
    box_map = {
        str(r["image_id"]): (float(r["bbox_x"]), float(r["bbox_y"]), float(r["bbox_w"]), float(r["bbox_h"]))
        for _, r in cons_df.iterrows()
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_override is not None:
        model = model_override.to(device).eval()
    else:
        model, _, _ = load_run_model(rdir, device=device)

    valid_boxes = load_valid_boxes(cfg)

    if samples_override is not None:
        items = samples_override
    else:
        bundle = build_loaders(cfg, seed=42, batch_size=32, num_workers=0, splits=("test",), augment=False)
        items = []
        for imgs, labels, ids in bundle["loaders"]["test"]:
            for i, img_id in enumerate(ids):
                sid = str(img_id)
                if sid in box_map:
                    items.append((imgs[i], int(labels[i]), sid))

    cam_engine = build_cam(model, method="gradcam")
    rows: list[dict[str, Any]] = []

    try:
        for idx, (img_t, y_true, img_id) in enumerate(items):
            if img_id not in box_map:
                continue
            art_box = box_map[img_id]
            v_box = valid_boxes.get(img_id, (0, 28, 224, 196))

            x_orig = img_t.unsqueeze(0).to(device)
            with torch.no_grad():
                probs_orig = torch.softmax(model(x_orig), dim=1)[0].cpu().numpy()
            y_pred_orig = int(probs_orig.argmax())
            p_true_orig = float(probs_orig[y_true])

            target = [ClassifierOutputTarget(y_pred_orig)]
            cam_orig = cam_engine(input_tensor=x_orig, targets=target)[0]
            ber_orig = border_energy_ratio(cam_orig, v_box, ratio=ratio)
            peak_orig = _cam_peak(cam_orig)

            # Artefakt maskeli
            x_art = apply_mask(img_t, art_box).unsqueeze(0).to(device)
            with torch.no_grad():
                probs_art = torch.softmax(model(x_art), dim=1)[0].cpu().numpy()
            y_pred_art = int(probs_art.argmax())
            p_true_art = float(probs_art[y_true])
            cam_art = cam_engine(input_tensor=x_art, targets=target)[0]
            ber_art = border_energy_ratio(cam_art, v_box, ratio=ratio)
            peak_art = _cam_peak(cam_art)

            # Rastgele kontrol kutulari
            ctrl_boxes = random_control_boxes(art_box, v_box, n=n_random, seed=42 + idx)
            dp_rands, dber_rands, shift_rands, flips_rand = [], [], [], []
            for cb in ctrl_boxes:
                x_r = apply_mask(img_t, cb).unsqueeze(0).to(device)
                with torch.no_grad():
                    probs_r = torch.softmax(model(x_r), dim=1)[0].cpu().numpy()
                y_pred_r = int(probs_r.argmax())
                p_true_r = float(probs_r[y_true])
                cam_r = cam_engine(input_tensor=x_r, targets=target)[0]
                ber_r = border_energy_ratio(cam_r, v_box, ratio=ratio)
                peak_r = _cam_peak(cam_r)

                dp_rands.append(p_true_r - p_true_orig)
                dber_rands.append(ber_r - ber_orig)
                shift_rands.append(_peak_distance(peak_r, peak_orig))
                flips_rand.append(int(y_pred_r != y_pred_orig))

            rows.append(
                {
                    "image_id": img_id,
                    "y_true": y_true,
                    "y_pred_orig": y_pred_orig,
                    "p_true_orig": p_true_orig,
                    "ber_orig": ber_orig,
                    "y_pred_art": y_pred_art,
                    "p_true_art": p_true_art,
                    "delta_p_true_art": p_true_art - p_true_orig,
                    "flip_art": int(y_pred_art != y_pred_orig),
                    "delta_ber_art": ber_art - ber_orig,
                    "peak_shift_art": _peak_distance(peak_art, peak_orig),
                    "n_random": len(ctrl_boxes),
                    "delta_p_true_rand": float(np.mean(dp_rands)) if dp_rands else float("nan"),
                    "flip_rand_rate": float(np.mean(flips_rand)) if flips_rand else float("nan"),
                    "delta_ber_rand": float(np.mean(dber_rands)) if dber_rands else float("nan"),
                    "peak_shift_rand": float(np.mean(shift_rands)) if shift_rands else float("nan"),
                }
            )
    finally:
        if hasattr(cam_engine, "activations_and_grads") and cam_engine.activations_and_grads is not None:
            cam_engine.activations_and_grads.release()

    df_res = pd.DataFrame(rows)
    if out_csv is None:
        out_csv = resolve(f"reports/masking_{rdir.name}.csv")
    out_p = Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_p, index=False)
    return df_res


def _paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a - b
    mask = ~np.isnan(diff)
    diff = diff[mask]
    a_c, b_c = a[mask], b[mask]
    n = int(diff.size)
    if n == 0:
        return {"n": 0, "p_value": float("nan"), "rank_biserial": float("nan")}
    if np.all(diff == 0):
        return {"n": n, "p_value": 1.0, "rank_biserial": 0.0}
    res = wilcoxon(a_c, b_c, alternative="two-sided", zero_method="wilcox")
    # Eslestirilmis rank-biserial: (W+ - W-) / (W+ + W-)
    nz = diff[diff != 0]
    ranks = pd.Series(np.abs(nz)).rank().to_numpy()
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    rb = (w_pos - w_neg) / (w_pos + w_neg) if (w_pos + w_neg) > 0 else 0.0
    return {"n": n, "p_value": float(res.pvalue), "rank_biserial": float(rb)}


def analyze(
    results_dfs: Sequence[pd.DataFrame],
    out_md: str | Path | None = None,
) -> tuple[dict[str, Any], str]:
    """3 seed sonuçlarını birleştirir, Wilcoxon testini hesaplar ve Markdown özet üretir."""
    combined = pd.concat(results_dfs, ignore_index=True)
    num_cols = [
        "delta_p_true_art",
        "delta_p_true_rand",
        "delta_ber_art",
        "delta_ber_rand",
        "peak_shift_art",
        "peak_shift_rand",
        "flip_art",
        "flip_rand_rate",
    ]
    per_img = combined.groupby("image_id", as_index=False)[num_cols].mean()

    metrics_spec = [
        ("abs(Δp_true)", np.abs(per_img["delta_p_true_art"].to_numpy()), np.abs(per_img["delta_p_true_rand"].to_numpy())),
        ("ΔBER", per_img["delta_ber_art"].to_numpy(), per_img["delta_ber_rand"].to_numpy()),
        ("Tepe kayması (px)", per_img["peak_shift_art"].to_numpy(), per_img["peak_shift_rand"].to_numpy()),
    ]

    summary: dict[str, Any] = {"n_images": int(len(per_img)), "metrics": {}}
    lines = [
        "# Artefakt Maskeleme Deneyi Özeti (B9-4)",
        "",
        "| Ölçüt | Artefakt Medyan (IQR) | Rastgele Medyan (IQR) | Wilcoxon p | Rank-Biserial r |",
        "|---|---:|---:|---:|---:|",
    ]

    for label, art_v, rand_v in metrics_spec:
        a_q1, a_med, a_q3 = np.nanpercentile(art_v, [25, 50, 75])
        r_q1, r_med, r_q3 = np.nanpercentile(rand_v, [25, 50, 75])
        w = _paired_wilcoxon(art_v, rand_v)
        summary["metrics"][label] = {
            "art_median": float(a_med),
            "art_iqr": float(a_q3 - a_q1),
            "rand_median": float(r_med),
            "rand_iqr": float(r_q3 - r_q1),
            "p_value": w["p_value"],
            "rank_biserial": w["rank_biserial"],
        }
        lines.append(
            f"| {label} | {a_med:.3f} ({a_q3 - a_q1:.3f}) | {r_med:.3f} ({r_q3 - r_q1:.3f}) | "
            f"{w['p_value']:.4g} | {w['rank_biserial']:.3f} |"
        )

    art_flips = int(np.sum(combined["flip_art"] > 0))
    total_evals = int(len(combined))
    rand_flip_mean = float(combined["flip_rand_rate"].mean())
    summary["flips"] = {
        "artifact_flips": art_flips,
        "total_evals": total_evals,
        "random_flip_rate": rand_flip_mean,
    }

    lines.extend(
        [
            "",
            f"- **Tahmin değişimi (flip):** Artefakt maskelemede {art_flips}/{total_evals} "
            f"(%{100 * art_flips / max(1, total_evals):.1f}), rastgele kontrolde ortalama %{100 * rand_flip_mean:.1f}.",
            "- **Not:** n ≈ 25–30; sonuçlar gösterge niteliğindedir.",
        ]
    )

    md_text = "\n".join(lines) + "\n"
    if out_md is not None:
        p = Path(out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md_text, encoding="utf-8")
    return summary, md_text


def plot_paired_dots(df: pd.DataFrame, out_path: str | Path) -> Path:
    """Her örnek için artefakt ve rastgele |Δp_true| değerlerini çizgiyle birleştirir."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    art = np.abs(df["delta_p_true_art"].to_numpy())
    rnd = np.abs(df["delta_p_true_rand"].to_numpy())

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for a, r in zip(art, rnd):
        ax.plot([0, 1], [a, r], color="gray", alpha=0.5, linewidth=1.0)
    ax.scatter(np.zeros_like(art), art, color="crimson", label="Artefakt maskeli", zorder=3)
    ax.scatter(np.ones_like(rnd), rnd, color="steelblue", label="Rastgele kontrol", zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Artefakt Maskeli", "Rastgele Kontrol"])
    ax.set_ylabel("|Δp(gerçek sınıf)|")
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
def self_test() -> int:
    cfg = load_config()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)

        print("=== 1) inter_rater_agreement (kappa=1 ve bilinen karisiklik tablosu) ===")
        df_same = pd.DataFrame(
            {
                "image_id": [f"ID_{i}" for i in range(10)],
                "rater": "esra",
                "has_ruler": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                "has_ink_marking": [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
                "has_dense_vignette": [0, 0, 0, 0, 0, 1, 1, 0, 0, 0],
                "artifact_bbox_x": [10, 10, 10, 20, 20, np.nan, np.nan, np.nan, np.nan, np.nan],
                "artifact_bbox_y": [30, 30, 30, 40, 40, np.nan, np.nan, np.nan, np.nan, np.nan],
                "artifact_bbox_w": [20, 20, 20, 25, 25, np.nan, np.nan, np.nan, np.nan, np.nan],
                "artifact_bbox_h": [20, 20, 20, 25, 25, np.nan, np.nan, np.nan, np.nan, np.nan],
                "notes": "",
            }
        )
        k_same = inter_rater_agreement(df_same, df_same.assign(rater="emre"), out_csv=tdir / "kappa_same.csv")
        assert all(math.isclose(v, 1.0, abs_tol=1e-9) for v in k_same["cohen_kappa"])
        print("  ayni etiketler -> tum kappa = 1.000 [OK]")

        # Bilinen 2x2 tablo: n00=4, n01=1, n10=1, n11=4 -> po=0.8, pe=0.5 -> kappa=0.6
        df_a = pd.DataFrame(
            {
                "image_id": [f"K_{i}" for i in range(10)],
                "has_ruler": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
                "has_ink_marking": [0] * 10,
                "has_dense_vignette": [0] * 10,
            }
        )
        df_b = pd.DataFrame(
            {
                "image_id": [f"K_{i}" for i in range(10)],
                "has_ruler": [0, 0, 0, 0, 1, 0, 1, 1, 1, 1],
                "has_ink_marking": [0] * 10,
                "has_dense_vignette": [0] * 10,
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k_known = inter_rater_agreement(df_a, df_b)
        k_val = float(k_known.loc[k_known["artifact"] == "has_ruler", "cohen_kappa"].iloc[0])
        assert math.isclose(k_val, 0.6, abs_tol=1e-6), f"beklenen kappa=0.6, alinan={k_val}"
        print(f"  bilinen 2x2 tablo -> kappa = {k_val:.3f} (beklenen 0.600) [OK]")

        print("\n=== 2) build_consensus (kutu birlesimi, anlasmazlik, resolutions, 30 siniri) ===")
        n_cand = 36
        df_c1 = pd.DataFrame(
            {
                "image_id": [f"C_{i:02d}" for i in range(n_cand)],
                "has_ruler": [1] * 35 + [1],
                "has_ink_marking": [0] * n_cand,
                "has_dense_vignette": [0] * n_cand,
                "artifact_bbox_x": [10] * n_cand,
                "artifact_bbox_y": [30] * n_cand,
                "artifact_bbox_w": [20] * n_cand,
                "artifact_bbox_h": [20] * n_cand,
            }
        )
        df_c2 = df_c1.copy()
        df_c2.loc[0, "artifact_bbox_x"] = 20  # birlesim: x=10, w=30
        df_c2.loc[35, "has_ruler"] = 0  # anlasmazlik
        res_df = pd.DataFrame(
            [{"image_id": "C_35", "karar": 1, "bbox_x": 15, "bbox_y": 35, "bbox_w": 20, "bbox_h": 20}]
        )
        cons = build_consensus(
            df_c1,
            df_c2,
            resolutions=res_df,
            out_consensus=tdir / "consensus.csv",
            out_disagreements=tdir / "disagreements.csv",
            sample_size=30,
            seed=42,
        )
        assert int((cons["in_masking"] == 1).sum()) == 30
        assert (tdir / "disagreements.csv").exists()
        assert float(cons.loc[cons["image_id"] == "C_00", "bbox_w"].iloc[0]) == 30.0
        assert cons.loc[cons["image_id"] == "C_35", "source"].iloc[0] == "resolved"
        print("  kutu birlesimi=30.0, anlasmazlik + resolution + 30 deterministik secim [OK]")

        print("\n=== 3) apply_mask ve random_control_boxes ===")
        t_img = torch.ones((3, 224, 224), dtype=torch.float32)
        t_masked = apply_mask(t_img, (10, 30, 20, 25))
        assert float(t_img.min()) == 1.0, "orijinal tensor degisti!"
        assert float(t_masked[:, 30:55, 10:30].abs().sum()) == 0.0
        assert float(t_masked[:, 0:25, 0:25].min()) == 1.0

        v_box = (0, 28, 224, 196)
        a_box = (5, 32, 24, 24)
        cb1 = random_control_boxes(a_box, v_box, n=10, seed=42)
        cb2 = random_control_boxes(a_box, v_box, n=10, seed=42)
        assert cb1 == cb2 and len(cb1) == 10
        cx0, cy0, cw, ch = int(round(224 * 0.30)), 28 + int(round(168 * 0.30)), int(round(224 * 0.40)), int(round(168 * 0.40))
        for b in cb1:
            assert b[2] == 24 and b[3] == 24
            assert b[0] >= v_box[0] and b[1] >= v_box[1] and b[0] + b[2] <= v_box[2] and b[1] + b[3] <= v_box[3]
            assert not _boxes_overlap(b, a_box)
            assert not _boxes_overlap(b, (cx0, cy0, cw, ch))
        print("  apply_mask + 10 kontrol kutusu (IoU=0, merkez disi, deterministik) [OK]")

        print("\n=== 4) run_experiment (3 gercek test goruntusu + ImageNet ResNet-18) ===")
        bundle = build_loaders(cfg, seed=42, batch_size=3, num_workers=0, splits=("test",), augment=False)
        imgs_b, labels_b, ids_b = next(iter(bundle["loaders"]["test"]))
        samples_3 = [(imgs_b[i], int(labels_b[i]), str(ids_b[i])) for i in range(3)]
        fake_cons = pd.DataFrame(
            [
                {
                    "image_id": str(ids_b[i]),
                    "has_ruler": 1,
                    "has_ink_marking": 0,
                    "has_dense_vignette": 0,
                    "bbox_x": 5,
                    "bbox_y": 32,
                    "bbox_w": 24,
                    "bbox_h": 24,
                    "source": "both",
                    "in_masking": 1,
                }
                for i in range(3)
            ]
        )
        fake_cons_p = tdir / "fake_cons.csv"
        fake_cons.to_csv(fake_cons_p, index=False)
        try:
            m_res = resnet18_transfer.build_resnet18(n_classes=7, mode="partial", pretrained=True)
        except Exception:
            m_res = resnet18_transfer.build_resnet18(n_classes=7, mode="partial", pretrained=False)
        df_exp = run_experiment(
            run_dir=tdir / "resnet18_partial_wce_aug_s42",
            consensus_csv=fake_cons_p,
            n_random=3,
            out_csv=tdir / "masking_test.csv",
            cfg=cfg,
            model_override=m_res,
            samples_override=samples_3,
        )
        assert len(df_exp) == 3
        print(f"  run_experiment 3 gercek goruntuyle tamamlandi: {list(df_exp['image_id'])} [OK]")

        print("\n=== 5) analyze (Wilcoxon + masking_summary.md ornegi) ===")
        rng = np.random.default_rng(42)
        n_syn = 28
        syn_dfs = []
        for s in range(3):
            syn_dfs.append(
                pd.DataFrame(
                    {
                        "image_id": [f"SYN_{i:02d}" for i in range(n_syn)],
                        "delta_p_true_art": -rng.uniform(0.08, 0.25, n_syn),
                        "delta_p_true_rand": -rng.uniform(0.01, 0.05, n_syn),
                        "delta_ber_art": -rng.uniform(0.05, 0.18, n_syn),
                        "delta_ber_rand": rng.uniform(-0.02, 0.02, n_syn),
                        "peak_shift_art": rng.uniform(18.0, 55.0, n_syn),
                        "peak_shift_rand": rng.uniform(2.0, 10.0, n_syn),
                        "flip_art": rng.choice([0, 1], size=n_syn, p=[0.7, 0.3]),
                        "flip_rand_rate": rng.uniform(0.0, 0.1, n_syn),
                    }
                )
            )
        summ, md_text = analyze(syn_dfs, out_md=tdir / "masking_summary.md")
        assert summ["metrics"]["abs(Δp_true)"]["p_value"] < 0.01
        plot_paired_dots(syn_dfs[0], tdir / "masking_paired.png")
        assert (tdir / "masking_paired.png").exists()
        print("\n--- ORNEK masking_summary.md ---")
        print(md_text.strip())
        print("--- SON ---")

    print("\nTUM TESTLER GECTI")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Artefakt maskeleme deneyi (B9-4).")
    p.add_argument("--consensus", action="store_true", help="kappa + uzlasi uret")
    p.add_argument("--run", type=str, help="experiments/<run_id> klasoru")
    p.add_argument("--analyze", action="store_true", help="masking_*.csv sonuclarini birlestir")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.consensus:
        df_a = load_labels(resolve("reports/artifact_labels_esra.csv"))
        df_b = load_labels(resolve("reports/artifact_labels_emre.csv"))
        inter_rater_agreement(df_a, df_b, out_csv=resolve("reports/artifact_kappa.csv"))
        res_p = resolve("reports/artifact_resolutions.csv")
        build_consensus(
            df_a,
            df_b,
            resolutions=res_p if res_p.exists() else None,
            out_consensus=resolve("reports/artifact_consensus.csv"),
            out_disagreements=resolve("reports/artifact_disagreements.csv"),
        )
        print("kappa ve uzlasi dosyalari uretildi.")
        return 0
    if args.run:
        run_experiment(args.run, consensus_csv=resolve("reports/artifact_consensus.csv"))
        return 0
    if args.analyze:
        files = sorted(resolve("reports").glob("masking_*.csv"))
        if not files:
            raise FileNotFoundError("reports/masking_*.csv bulunamadi.")
        dfs = [pd.read_csv(f) for f in files]
        analyze(dfs, out_md=resolve("reports/masking_summary.md"))
        plot_paired_dots(pd.concat(dfs, ignore_index=True), resolve("reports/figures/masking_paired.png"))
        print("masking_summary.md ve masking_paired.png uretildi.")
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
