"""ISKELET — Grad-CAM / Grad-CAM++ isi haritalari (B10).

Hedef katman: ResNet-18 -> layer4 ; sifirdan CNN -> son evrisim blogu.
Incelenecek ornekler: dogru siniflandirilanlar ve ozellikle KACIRILAN
melanomlar (false negative) karsilastirmali gosterilir.

Planlanan API
-------------
    build_cam(model, method="gradcam") -> CAM
    cam_for_images(cam, images, target_class=None) -> np.ndarray  # (N,H,W) 0-1
    overlay(image, heatmap, alpha=0.4) -> np.ndarray
    save_panel(samples, out_path)   # orijinal | isi haritasi | bindirme
"""
from __future__ import annotations

raise NotImplementedError("gradcam.py henuz yazilmadi.")
