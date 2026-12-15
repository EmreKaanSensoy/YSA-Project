"""Grad-CAM / Grad-CAM++ ısı haritaları, BER hesaplama ve nitel paneller (B10).

Tam ısı haritaları diske yazılmaz; BER döngü içinde hesaplanıp ``reports/ber.csv``
dosyasına eklenir (aynı ``model + seed + method`` varsa üzerine yazılır).
Yalnızca seçilen panel/örnek görüntülerin haritaları ``float16`` biçiminde
``experiments/<run_id>/cams_selected.npz`` dosyasına sıkıştırılarak kaydedilir.

Kullanım
--------
    python -m src.explain.gradcam --run experiments/<run_id> [--methods gradcam gradcampp] [--panels]
    python -m src.explain.gradcam --self-test
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config, resolve
    from src.data.dataset import build_loaders
    from src.explain.border_energy import (
        border_energy_ratio,
        load_valid_boxes,
        uniform_baseline,
    )
    from src.models import resnet18_transfer, scratch_cnn
else:
    from ..config import get, load_config, resolve
    from ..data.dataset import build_loaders
    from .border_energy import border_energy_ratio, load_valid_boxes, uniform_baseline
    from ..models import resnet18_transfer, scratch_cnn


MEL_INDEX = 4
NV_INDEX = 5
BER_COLUMNS = [
    "image_id",
    "model",
    "seed",
    "method",
    "cam_target",
    "y_true",
    "y_pred",
    "p_pred",
    "correct",
    "ber",
    "ber_baseline",
]


def _resolve_target_layer(model: nn.Module) -> nn.Module:
    inner = getattr(model, "module", model)
    if hasattr(inner, "layer4"):
        return resnet18_transfer.gradcam_target_layer(model)
    return scratch_cnn.gradcam_target_layer(model)


def build_cam(model: nn.Module, method: str = "gradcam") -> GradCAM | GradCAMPlusPlus:
    """Model için GradCAM veya GradCAMPlusPlus nesnesi döndürür."""
    target_layers = [_resolve_target_layer(model)]
    m = method.lower()
    if m == "gradcam":
        return GradCAM(model=model, target_layers=target_layers)
    if m in ("gradcampp", "gradcam++"):
        return GradCAMPlusPlus(model=model, target_layers=target_layers)
    raise ValueError(f"Desteklenmeyen CAM yontemi: {method!r} (gradcam | gradcampp)")


def _parse_run_id(run_id: str) -> tuple[str, str | None, int]:
    """run_id'den (model_name, resnet_mode, seed) çıkarır."""
    seed_match = re.search(r"_s(\d+)$", run_id)
    seed = int(seed_match.group(1)) if seed_match else 42

    if run_id.startswith("resnet18_"):
        parts = run_id.split("_")
        mode = parts[1] if len(parts) > 1 and parts[1] in ("frozen", "partial", "full") else "partial"
        return f"resnet18_{mode}", mode, seed
    if run_id.startswith("scratch"):
        return "scratch", None, seed
    return run_id, None, seed


def load_run_model(
    run_dir: str | Path,
    device: torch.device | None = None,
) -> tuple[nn.Module, str, int]:
    """experiments/<run_id>/config.yaml ve best.pth dosyasından modeli eval() modunda yükler."""
    rdir = Path(run_dir)
    cfg_path = rdir / "config.yaml"
    cfg = load_config(cfg_path) if cfg_path.exists() else load_config()
    ckpt_path = rdir / "best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint bulunamadi: {ckpt_path}")

    model_name, mode, seed = _parse_run_id(rdir.name)
    cfg_no_pre = dict(cfg)
    if model_name.startswith("resnet18"):
        cfg_no_pre["models"] = dict(cfg.get("models", {}))
        cfg_no_pre["models"]["resnet18"] = dict(
            cfg.get("models", {}).get("resnet18", {}), pretrained=False
        )
        model = resnet18_transfer.build_model(cfg_no_pre, mode=mode)
    else:
        model = scratch_cnn.build_model(cfg)

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            state = ckpt["model"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        else:
            state = ckpt
    else:
        state = ckpt

    model.load_state_dict(state)
    model.to(dev)
    model.eval()
    return model, model_name, seed


def _denormalize(tensor: torch.Tensor, cfg: dict[str, Any] | None = None) -> np.ndarray:
    if cfg is None:
        cfg = load_config()
    mean = np.asarray(get(cfg, "preprocess.mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.asarray(get(cfg, "preprocess.std", [0.229, 0.224, 0.225]), dtype=np.float32)
    img = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * std + mean
    return np.clip(img, 0.0, 1.0)


def overlay(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """[0,1] RGB görüntü üzerine jet renk haritalı ısı haritasını bindirir."""
    cmap = plt.get_cmap("jet")
    hm_rgb = cmap(np.clip(heatmap, 0.0, 1.0))[..., :3]
    blended = (1.0 - alpha) * np.clip(image, 0.0, 1.0) + alpha * hm_rgb
    return np.clip(blended, 0.0, 1.0)


def _upsert_ber_csv(new_df: pd.DataFrame, ber_csv: Path) -> pd.DataFrame:
    ber_csv.parent.mkdir(parents=True, exist_ok=True)
    if ber_csv.exists() and ber_csv.stat().st_size > 0:
        old_df = pd.read_csv(ber_csv)
        keys = set(zip(new_df["model"], new_df["seed"], new_df["method"]))
        keep_mask = [
            (m, s, meth) not in keys
            for m, s, meth in zip(old_df["model"], old_df["seed"], old_df["method"])
        ]
        combined = pd.concat([old_df.loc[keep_mask], new_df], ignore_index=True)
    else:
        combined = new_df.copy()
    combined.to_csv(ber_csv, index=False)
    return combined


def run_ber(
    run_dir: str | Path,
    methods: Sequence[str] | None = None,
    batch_size: int = 32,
    select_ids: set[str] | Sequence[str] | None = None,
    ber_csv: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Test kümesinde Grad-CAM/Grad-CAM++ ile BER hesaplar ve reports/ber.csv'ye yazar."""
    rdir = Path(run_dir)
    if cfg is None:
        cfg_path = rdir / "config.yaml"
        cfg = load_config(cfg_path) if cfg_path.exists() else load_config()
    if methods is None:
        methods = tuple(get(cfg, "explain.methods", ["gradcam", "gradcampp"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_name, seed = load_run_model(rdir, device=device)
    boxes = load_valid_boxes(cfg)
    ratio = float(get(cfg, "explain.border_ratio", 0.20))

    bundle = build_loaders(cfg, seed=42, batch_size=batch_size, splits=("test",), augment=False)
    test_loader = bundle["loaders"]["test"]

    sel_set = set(select_ids) if select_ids is not None else set()
    rows: list[dict[str, Any]] = []
    saved_ids: list[str] = []
    saved_methods: list[str] = []
    saved_targets: list[str] = []
    saved_cams: list[np.ndarray] = []

    cam_engines = {m: build_cam(model, method=m) for m in methods}

    try:
        for images, labels, image_ids in test_loader:
            images = images.to(device)
            with torch.no_grad():
                logits = model(images)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = probs.argmax(axis=1)

            y_true_arr = labels.numpy()

            for m_name, engine in cam_engines.items():
                targets_pred = [ClassifierOutputTarget(int(p)) for p in preds]
                cams_pred = engine(input_tensor=images, targets=targets_pred)

                # Kacirilan melanomlar icin ikinci harita (mel hedefi)
                fn_indices = [
                    i
                    for i in range(len(image_ids))
                    if int(y_true_arr[i]) == MEL_INDEX and int(preds[i]) != MEL_INDEX
                ]
                cams_mel: dict[int, np.ndarray] = {}
                if fn_indices:
                    sub_imgs = images[fn_indices]
                    mel_targets = [ClassifierOutputTarget(MEL_INDEX)] * len(fn_indices)
                    mel_out = engine(input_tensor=sub_imgs, targets=mel_targets)
                    for idx_pos, batch_i in enumerate(fn_indices):
                        cams_mel[batch_i] = mel_out[idx_pos]

                for i, img_id in enumerate(image_ids):
                    img_id = str(img_id)
                    box = boxes.get(img_id, (0, 0, 224, 224))
                    yt = int(y_true_arr[i])
                    yp = int(preds[i])
                    pp = float(probs[i, yp])
                    corr = int(yt == yp)
                    base_val = uniform_baseline(box, ratio=ratio, size=cams_pred[i].shape[0])
                    ber_val = border_energy_ratio(cams_pred[i], box, ratio=ratio)

                    rows.append(
                        {
                            "image_id": img_id,
                            "model": model_name,
                            "seed": seed,
                            "method": m_name,
                            "cam_target": "pred",
                            "y_true": yt,
                            "y_pred": yp,
                            "p_pred": pp,
                            "correct": corr,
                            "ber": ber_val,
                            "ber_baseline": base_val,
                        }
                    )
                    if img_id in sel_set:
                        saved_ids.append(img_id)
                        saved_methods.append(m_name)
                        saved_targets.append("pred")
                        saved_cams.append(cams_pred[i].astype(np.float16))

                    if i in cams_mel:
                        ber_mel = border_energy_ratio(cams_mel[i], box, ratio=ratio)
                        rows.append(
                            {
                                "image_id": img_id,
                                "model": model_name,
                                "seed": seed,
                                "method": m_name,
                                "cam_target": "mel",
                                "y_true": yt,
                                "y_pred": yp,
                                "p_pred": pp,
                                "correct": corr,
                                "ber": ber_mel,
                                "ber_baseline": base_val,
                            }
                        )
                        if img_id in sel_set:
                            saved_ids.append(img_id)
                            saved_methods.append(m_name)
                            saved_targets.append("mel")
                            saved_cams.append(cams_mel[i].astype(np.float16))
    finally:
        for engine in cam_engines.values():
            if hasattr(engine, "activations_and_grads") and engine.activations_and_grads is not None:
                engine.activations_and_grads.release()

    df_out = pd.DataFrame(rows, columns=BER_COLUMNS)
    csv_path = Path(ber_csv) if ber_csv is not None else resolve("reports/ber.csv")
    _upsert_ber_csv(df_out, csv_path)

    if saved_cams:
        npz_path = rdir / "cams_selected.npz"
        np.savez_compressed(
            npz_path,
            image_ids=np.asarray(saved_ids),
            method=np.asarray(saved_methods),
            cam_target=np.asarray(saved_targets),
            cams=np.stack(saved_cams, axis=0),
        )

    return df_out


def _ensure_p_pred(df: pd.DataFrame) -> pd.DataFrame:
    """predictions_test.csv dosyasında p_pred yoksa p_<sınıf> sütunlarından üretir."""
    if "p_pred" in df.columns:
        return df
    prob_cols = [c for c in df.columns if c.startswith("p_")]
    if not prob_cols:
        raise KeyError("pred_df icinde 'p_pred' veya 'p_*' olasilik sutunu bulunamadi.")
    out = df.copy()
    out["p_pred"] = out[prob_cols].max(axis=1)
    return out


def select_panel_ids(
    pred_df: pd.DataFrame,
    n: int = 5,
    consensus_csv: str | Path | None = None,
) -> dict[str, list[str]]:
    """Önceden sabit kurallarla 4 nitel panel grubu için image_id listelerini seçer."""
    df = _ensure_p_pred(pred_df)
    p_mel_col = "p_mel" if "p_mel" in df.columns else "p_pred"

    # (a) dogru melanom: en yuksek p(mel)
    a_df = df[(df["y_true"] == MEL_INDEX) & (df["y_pred"] == MEL_INDEX)].sort_values(
        p_mel_col, ascending=False
    )
    # (b) kacirilan melanom (FN): en guvenli yanlis tahmin
    b_df = df[(df["y_true"] == MEL_INDEX) & (df["y_pred"] != MEL_INDEX)].sort_values(
        "p_pred", ascending=False
    )
    # (c) melanom sanilan nevus (FP): en yuksek p(mel)
    c_df = df[(df["y_true"] == NV_INDEX) & (df["y_pred"] == MEL_INDEX)].sort_values(
        p_mel_col, ascending=False
    )

    # (d) artefaktli ornekler
    cons_path = (
        Path(consensus_csv)
        if consensus_csv is not None
        else resolve("reports/artifact_consensus.csv")
    )
    art_ids: list[str] = []
    if cons_path.exists():
        cons_df = pd.read_csv(cons_path)
        valid_ids = set(df["image_id"].astype(str))
        if "image_id" in cons_df.columns:
            art_ids = [
                str(i) for i in cons_df["image_id"].astype(str).tolist() if str(i) in valid_ids
            ][:n]

    return {
        "correct_mel": a_df["image_id"].astype(str).head(n).tolist(),
        "missed_mel_fn": b_df["image_id"].astype(str).head(n).tolist(),
        "nv_as_mel_fp": c_df["image_id"].astype(str).head(n).tolist(),
        "artifact": art_ids,
    }


def save_panel(samples: Sequence[dict[str, Any]], out_path: str | Path) -> Path:
    """Her satırı Orijinal | Isı Haritası | Bindirme olan nitel Grad-CAM panelini kaydeder."""
    if not samples:
        raise ValueError("save_panel en az bir ornek bekler.")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 3, figsize=(9.5, 3.0 * n_rows), squeeze=False)
    col_titles = ["Orijinal", "Isı Haritası", "Bindirme"]

    for r, s in enumerate(samples):
        img = s["image"]
        hm = s["heatmap"]
        ov = overlay(img, hm, alpha=0.4)
        axes[r, 0].imshow(img)
        axes[r, 1].imshow(hm, cmap="jet", vmin=0.0, vmax=1.0)
        axes[r, 2].imshow(ov)

        title = (
            f"{s.get('image_id', '')} | gerçek: {s.get('true_label', '?')} · "
            f"tahmin: {s.get('pred_label', '?')} ({s.get('prob', 0.0):.2f}) · "
            f"BER: {s.get('ber', float('nan')):.2f}"
        )
        axes[r, 1].set_title(title, fontsize=9)
        for c in range(3):
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_xlabel(col_titles[c])

    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def generate_panels_from_run(
    run_dir: str | Path,
    ber_df: pd.DataFrame,
    methods: Sequence[str] | None = None,
    n: int = 5,
    out_dir: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[Path]:
    """cams_selected.npz ve ber_df kullanarak 4 grup x yöntem panel PNG'lerini kaydeder."""
    rdir = Path(run_dir)
    if cfg is None:
        cfg_path = rdir / "config.yaml"
        cfg = load_config(cfg_path) if cfg_path.exists() else load_config()
    classes = list(get(cfg, "data.classes", ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]))
    if methods is None:
        methods = tuple(get(cfg, "explain.methods", ["gradcam", "gradcampp"]))

    pred_csv = rdir / "predictions_test.csv"
    if pred_csv.exists():
        pred_df = pd.read_csv(pred_csv)
    else:
        pred_df = ber_df[ber_df["cam_target"] == "pred"].drop_duplicates("image_id")

    groups = select_panel_ids(pred_df, n=n)
    npz_path = rdir / "cams_selected.npz"
    if not npz_path.exists():
        return []

    npz = np.load(npz_path, allow_pickle=False)
    cam_lookup: dict[tuple[str, str, str], np.ndarray] = {}
    for idx in range(len(npz["image_ids"])):
        key = (str(npz["image_ids"][idx]), str(npz["method"][idx]), str(npz["cam_target"][idx]))
        cam_lookup[key] = npz["cams"][idx].astype(np.float32)

    needed_ids = {i for ids in groups.values() for i in ids}
    if not needed_ids:
        return []

    bundle = build_loaders(cfg, seed=42, batch_size=32, num_workers=0, splits=("test",), augment=False)
    img_map: dict[str, np.ndarray] = {}
    for imgs, _labels, ids in bundle["loaders"]["test"]:
        for i, img_id in enumerate(ids):
            sid = str(img_id)
            if sid in needed_ids:
                img_map[sid] = _denormalize(imgs[i], cfg)

    fig_dir = Path(out_dir) if out_dir is not None else resolve("reports/figures")
    saved: list[Path] = []
    for meth in methods:
        for grp_name, id_list in groups.items():
            if not id_list:
                continue
            samples: list[dict[str, Any]] = []
            for img_id in id_list:
                hm = cam_lookup.get((img_id, meth, "pred"))
                if hm is None or img_id not in img_map:
                    continue
                sub = ber_df[
                    (ber_df["image_id"].astype(str) == img_id)
                    & (ber_df["method"] == meth)
                    & (ber_df["cam_target"] == "pred")
                ]
                if sub.empty:
                    continue
                row = sub.iloc[0]
                samples.append(
                    {
                        "image_id": img_id,
                        "image": img_map[img_id],
                        "heatmap": hm,
                        "true_label": classes[int(row["y_true"])],
                        "pred_label": classes[int(row["y_pred"])],
                        "prob": float(row["p_pred"]),
                        "ber": float(row["ber"]),
                    }
                )
            if samples:
                out_p = fig_dir / f"gradcam_{rdir.name}_{grp_name}_{meth}.png"
                saved.append(save_panel(samples, out_p))
    return saved


# --------------------------------------------------------------------------- #
def self_test() -> int:
    cfg = load_config()
    classes = list(get(cfg, "data.classes", ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]))
    ratio = float(get(cfg, "explain.border_ratio", 0.20))

    # 4 gercek test goruntusu (onbellek hazirsa) veya rastgele tensor
    interim_dir = resolve(get(cfg, "data.interim_dir", "data/interim/ham10000_224"))
    boxes_csv = interim_dir / "valid_boxes.csv"
    if boxes_csv.exists():
        print("=== 0) onbellekten 4 gercek test goruntusu yukleniyor ===")
        boxes = load_valid_boxes(cfg)
        bundle = build_loaders(cfg, seed=42, batch_size=4, num_workers=0, splits=("test",), augment=False)
        imgs_b, labels_b, ids_b = next(iter(bundle["loaders"]["test"]))
        x = imgs_b[:4]
        ids = [str(i) for i in ids_b[:4]]
        box_list = [boxes.get(i, (0, 28, 224, 196)) for i in ids]
    else:
        print("=== 0) onbellek henuz hazir degil, 4 rastgele tensor ile test ediliyor ===")
        torch.manual_seed(42)
        x = torch.randn(4, 3, 224, 224)
        ids = [f"SYN_{i:04d}" for i in range(4)]
        box_list = [(0, 28, 224, 196)] * 4

    # Modeller: ResNet-18 (pretrained=True dene, yoksa False) ve ScratchCNN
    try:
        m_res = resnet18_transfer.build_resnet18(n_classes=7, mode="partial", pretrained=True)
    except Exception as exc:
        print(f"  [UYARI] ResNet-18 pretrained indirilemedi ({exc}), pretrained=False kullaniliyor.")
        m_res = resnet18_transfer.build_resnet18(n_classes=7, mode="partial", pretrained=False)
    m_res.eval()
    m_scr = scratch_cnn.build_model(cfg)
    m_scr.eval()

    print("\n=== 1) ResNet-18 ve ScratchCNN icin Grad-CAM / Grad-CAM++ + BER ===")
    panel_samples: list[dict[str, Any]] = []
    for name, mdl in [("resnet18_partial", m_res), ("scratch", m_scr)]:
        for meth in ("gradcam", "gradcampp"):
            eng = build_cam(mdl, method=meth)
            try:
                with torch.no_grad():
                    probs = torch.softmax(mdl(x), dim=1).numpy()
                preds = probs.argmax(axis=1)
                cams = eng(input_tensor=x, targets=[ClassifierOutputTarget(int(p)) for p in preds])
                assert cams.shape == (4, 224, 224), cams.shape
                assert float(cams.min()) >= -1e-5 and float(cams.max()) <= 1.0 + 1e-5
                bers = [border_energy_ratio(cams[i], box_list[i], ratio=ratio) for i in range(4)]
                assert all(0.0 <= b <= 1.0 for b in bers if not np.isnan(b))

                # Kacirilan melanom senaryosu (ek mel haritasi)
                cam_mel = eng(input_tensor=x[:1], targets=[ClassifierOutputTarget(MEL_INDEX)])
                assert cam_mel.shape == (1, 224, 224)

                print(f"  {name:16s} | {meth:9s} | shape={cams.shape} | BER[0]={bers[0]:.3f} | mel_cam=OK")
                if name == "resnet18_partial" and meth == "gradcam":
                    for i in range(2):
                        panel_samples.append(
                            {
                                "image_id": ids[i],
                                "image": _denormalize(x[i], cfg),
                                "heatmap": cams[i],
                                "true_label": classes[MEL_INDEX if i == 0 else NV_INDEX],
                                "pred_label": classes[int(preds[i])],
                                "prob": float(probs[i, int(preds[i])]),
                                "ber": bers[i],
                            }
                        )
            finally:
                if hasattr(eng, "activations_and_grads") and eng.activations_and_grads is not None:
                    eng.activations_and_grads.release()

    print("\n=== 2) select_panel_ids ve save_panel testi ===")
    pred_df = pd.DataFrame(
        {
            "image_id": [f"IMG_{i}" for i in range(12)],
            "y_true": [4, 4, 4, 4, 4, 4, 5, 5, 5, 0, 1, 2],
            "y_pred": [4, 4, 4, 5, 5, 2, 4, 4, 5, 0, 1, 2],
            "p_pred": [0.95, 0.88, 0.72, 0.91, 0.65, 0.80, 0.85, 0.60, 0.90, 0.70, 0.75, 0.80],
            "p_mel": [0.95, 0.88, 0.72, 0.05, 0.20, 0.10, 0.85, 0.60, 0.05, 0.02, 0.01, 0.03],
        }
    )
    sel = select_panel_ids(pred_df, n=2, consensus_csv=Path("__yok__.csv"))
    print(f"  secilen gruplar: {sel}")
    assert sel["correct_mel"] == ["IMG_0", "IMG_1"]
    assert sel["missed_mel_fn"] == ["IMG_3", "IMG_5"]
    assert sel["nv_as_mel_fp"] == ["IMG_6", "IMG_7"]
    assert sel["artifact"] == []

    pred_df_eval = pd.DataFrame(
        {
            "image_id": [f"IMG_{i}" for i in range(4)],
            "y_true": [4, 4, 5, 0],
            "y_pred": [4, 5, 4, 0],
            "p_akiec": [0.01, 0.02, 0.01, 0.80],
            "p_bcc": [0.01, 0.02, 0.01, 0.05],
            "p_bkl": [0.01, 0.02, 0.01, 0.05],
            "p_df": [0.01, 0.02, 0.01, 0.02],
            "p_mel": [0.94, 0.05, 0.85, 0.03],
            "p_nv": [0.01, 0.85, 0.10, 0.03],
            "p_vasc": [0.01, 0.02, 0.01, 0.02],
        }
    )
    sel_eval = select_panel_ids(pred_df_eval, n=1, consensus_csv=Path("__yok__.csv"))
    assert sel_eval["missed_mel_fn"] == ["IMG_1"] and sel_eval["nv_as_mel_fp"] == ["IMG_2"]

    with tempfile.TemporaryDirectory() as td_panel:
        sample_panel = Path(td_panel) / "gradcam_selftest_gradcam.png"
        save_panel(panel_samples, sample_panel)
        assert sample_panel.exists()
        print(f"  ornek panel gecici dizinde dogrulandi: {sample_panel.name}")

    print("\n=== 3) load_run_model (gecici sahte run klasoru) ===")
    with tempfile.TemporaryDirectory() as td:
        fake_run = Path(td) / "resnet18_partial_wce_aug_s42"
        fake_run.mkdir(parents=True)
        torch.save({"model": m_res.state_dict()}, fake_run / "best.pth")
        loaded_m, m_name, seed = load_run_model(fake_run, device=torch.device("cpu"))
        assert m_name == "resnet18_partial" and seed == 42
        assert not loaded_m.training
        out = loaded_m(x[:1])
        assert out.shape == (1, 7)
        print(f"  load_run_model -> model={m_name}, seed={seed}, eval={not loaded_m.training}, out={tuple(out.shape)}")

    print("\nTUM TESTLER GECTI")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Grad-CAM / Grad-CAM++ ve BER hesaplayici (B10).")
    p.add_argument("--run", type=str, help="experiments/<run_id> klasoru")
    p.add_argument("--methods", nargs="+", default=None, help="gradcam gradcampp")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--ber-csv", type=str, default=None, help="varsayilan: reports/ber.csv")
    p.add_argument("--panels", action="store_true", help="nitel panelleri kaydet")
    p.add_argument("--panel-n", type=int, default=5, help="grup basina ornek sayisi")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()
    if args.run:
        rdir = Path(args.run)
        select_ids: set[str] | None = None
        if args.panels:
            pred_csv = rdir / "predictions_test.csv"
            if pred_csv.exists():
                groups = select_panel_ids(pd.read_csv(pred_csv), n=args.panel_n)
                select_ids = {i for ids in groups.values() for i in ids}
        df = run_ber(
            rdir,
            methods=args.methods,
            batch_size=args.batch_size,
            select_ids=select_ids,
            ber_csv=args.ber_csv,
        )
        print(f"ber.csv guncellendi ({len(df)} satir).")
        if args.panels:
            if select_ids is None:
                groups = select_panel_ids(df[df["cam_target"] == "pred"], n=args.panel_n)
                select_ids = {i for ids in groups.values() for i in ids}
                df = run_ber(
                    rdir,
                    methods=args.methods,
                    batch_size=args.batch_size,
                    select_ids=select_ids,
                    ber_csv=args.ber_csv,
                )
            panels = generate_panels_from_run(rdir, df, methods=args.methods, n=args.panel_n)
            print(f"{len(panels)} panel kaydedildi.")
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
