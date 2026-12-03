"""Veri seti figürleri — rapor §3 (Veri Seti ve Ön İşleme) ve §7 (Sınırlılıklar).

İş Bölümü'nde Emre'nin üretmesi gereken çıktılar arasında "sınıf dağılımı ve
örnek görüntü figürleri" geçiyor. Bu script yalnız bölme CSV'sine dayanan
figürleri üretir; görüntü gerektirenler indirme bittikten sonra eklenir.

Üretilen figürler
-----------------
``fig1_sinif_dagilimi``        7 sınıfın görüntü sayısı (dengesizliğin kanıtı,
                               Weighted CE'nin gerekçesi)
``fig2_lezyon_basina_goruntu`` lezyon başına görüntü sayısı dağılımı
                               (lesion_id bazlı bölmenin gerekçesi: sızıntı)
``fig3_test_sinif_sayilari``   test kümesindeki sınıf sayıları, df/vasc
                               vurgulu (rapor §7 varyans sınırlılığı)

Grafik kuralları
----------------
* Tek seri kullanılan figürlerde gösterge (legend) yok; başlık seriyi adlandırır.
* Renk bilgi taşır: vurgulanan sınıf dışındaki tüm çubuklar aynı tonda.
  Yalnız eksende yazılı olanı tekrar renklendirmek bilgi katmaz.
* Palet doğrulandı (CVD ΔE 23,1 · normal görüş ΔE 34,2 · kontrast >= 3:1),
  yani renk körlüğünde ve siyah-beyaz baskıda ayrışır; ayrıca her çubuk
  doğrudan sayı etiketi taşıdığı için bilgi renge tek başına bağlı değildir.
* Eksenler geri planda: üst/sağ çerçeve yok, ızgara yalnız değer ekseninde.

Kullanım
--------
    python -m src.data.make_dataset_figures
    python -m src.data.make_dataset_figures --formats png pdf --dpi 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.config import get, load_config, resolve
else:
    from ..config import get, load_config, resolve

# --- Doğrulanmış palet (dataviz referans paleti, light mode) ---
C_BASE = "#257de0"       # kategorik slot 1 (mavi)  - ana seri
C_ACCENT = "#ec4647"     # kategorik slot 8 (kirmizi) - vurgulanan varlik
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
SURFACE = "#ffffff"
GRID = "#e6e6e6"

# Sınıfların tam adları (rapor okuyucusu için; kısaltmalar klinik terimler)
CLASS_LABELS = {
    "akiec": "akiec\naktinik keratoz",
    "bcc": "bcc\nbazal hücreli karsinom",
    "bkl": "bkl\nbenign keratoz",
    "df": "df\ndermatofibrom",
    "mel": "mel\nmelanom",
    "nv": "nv\nmelanositik nevüs",
    "vasc": "vasc\nvasküler lezyon",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_PRIMARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        }
    )


def recessive_axes(ax, value_axis: str = "x") -> None:
    """Izgara yalnız değer ekseninde, çerçeve geri planda."""
    ax.set_axisbelow(True)
    ax.grid(axis=value_axis, color=GRID, linewidth=0.8)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)


def tr_int(v: int) -> str:
    """Binlik ayraci nokta (Turkce): 10015 -> 10.015"""
    return f"{v:,}".replace(",", ".")


def tr_pct(v: float, digits: int = 1) -> str:
    """Turkce yuzde bicimi: 66.9 -> %66,9"""
    return "%" + f"{v:.{digits}f}".replace(".", ",")


def caption(ax, lines: list[str], y: float = -0.30) -> None:
    """Aciklamayi x ekseni etiketinin ALTINA koyar.

    Eksen koordinatlarinda y<0 kullanilir; bbox_inches="tight" bu metni
    kirpmaz. Satirlari elle bolmek tasmayi onler.
    """
    ax.text(
        0.0,
        y,
        chr(10).join(lines),
        transform=ax.transAxes,
        fontsize=8.5,
        color=TEXT_SECONDARY,
        va="top",
        ha="left",
        linespacing=1.5,
    )


def save(fig, out_dir: Path, name: str, formats: list[str], dpi: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = out_dir / f"{name}.{fmt}"
        # PDF'e varsayilan olarak uretim zamani gomulur; ayni figur her
        # uretimde farkli byte verir ve git'te sahte degisiklik gorunur.
        # CreationDate=None bunu kapatir, diff'ler temiz kalir.
        metadata = {"CreationDate": None} if fmt == "pdf" else None
        fig.savefig(path, dpi=dpi, bbox_inches="tight", metadata=metadata)
        paths.append(path)
    plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
def fig_class_distribution(df: pd.DataFrame, classes: list[str]) -> plt.Figure:
    """Sınıf dengesizliği: 7 sınıfın görüntü sayısı."""
    counts = df["dx"].value_counts()
    order = sorted(classes, key=lambda c: -int(counts.get(c, 0)))
    values = [int(counts.get(c, 0)) for c in order]
    total = sum(values)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = [C_ACCENT if c == "mel" else C_BASE for c in order]
    bars = ax.barh(range(len(order)), values, height=0.62, color=colors)
    ax.invert_yaxis()

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([CLASS_LABELS.get(c, c) for c in order], fontsize=8.5)
    ax.set_xlabel("görüntü sayısı")
    ax.set_xlim(0, max(values) * 1.16)
    recessive_axes(ax, "x")

    for i, (bar, v) in enumerate(zip(bars, values)):
        ax.text(
            bar.get_width() + max(values) * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{tr_int(v)}  ({tr_pct(100 * v / total)})",
            va="center",
            fontsize=9,
            color=TEXT_PRIMARY,
        )

    # mel vurgusunu adıyla belirt (bilgi yalnız renge bağlı kalmasın).
    # Ok çubuğun ORTASINA bağlanır; ucuna bağlanırsa değer etiketini keser.
    mel_i = order.index("mel")
    ax.annotate(
        "melanom: çalışmanın\nbirincil klinik hedefi",
        xy=(values[mel_i] * 0.55, mel_i),
        xytext=(max(values) * 0.42, mel_i + 1.15),
        fontsize=8.5,
        color=C_ACCENT,
        arrowprops=dict(arrowstyle="-", color=C_ACCENT, linewidth=1.2),
    )

    ratio = values[0] / values[-1]
    ax.set_title("HAM10000 sınıf dağılımı", pad=14)
    caption(
        ax,
        [
            f"Toplam {tr_int(total)} görüntü. En büyük sınıf en küçüğünün "
            f"{ratio:.0f} katı ({order[0]} / {order[-1]}).",
            "Ağırlıklı Cross-Entropy bu nedenle kullanılıyor.",
        ],
        y=-0.22,
    )
    return fig


def fig_images_per_lesion(df: pd.DataFrame) -> plt.Figure:
    """lesion_id bazlı bölmenin gerekçesi: aynı lezyonun birden çok çekimi."""
    per_lesion = df.groupby("lesion_id")["image_id"].size()
    dist = per_lesion.value_counts().sort_index()
    n_lesions = int(per_lesion.size)
    n_images = int(len(df))
    n_multi = int((per_lesion > 1).sum())

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = [int(k) for k in dist.index]
    y = [int(v) for v in dist.values]
    colors = [C_BASE if k == 1 else C_ACCENT for k in x]
    bars = ax.bar(x, y, width=0.6, color=colors)

    ax.set_xlabel("aynı lezyona ait görüntü sayısı")
    ax.set_ylabel("lezyon sayısı")
    ax.set_xticks(x)
    ax.set_ylim(0, max(y) * 1.16)
    recessive_axes(ax, "y")

    for bar, v in zip(bars, y):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(y) * 0.02,
            tr_int(v),
            ha="center",
            fontsize=9,
            color=TEXT_PRIMARY,
        )

    ax.annotate(
        f"{tr_int(n_multi)} lezyon birden çok çekim içeriyor:\ngörüntü düzeyinde bölme sızıntı üretir",
        # Ok çubuğun SAĞ kenarından, yarı yükseklikten çıkar; tepesine
        # bağlanırsa üstündeki değer etiketini keser.
        xy=(2.28, y[1] * 0.5),
        xytext=(2.75, max(y) * 0.62),
        fontsize=8.5,
        color=C_ACCENT,
        arrowprops=dict(arrowstyle="-", color=C_ACCENT, linewidth=1.2),
    )

    ax.set_title("Lezyon başına görüntü sayısı", pad=14)
    caption(
        ax,
        [
            f"{tr_int(n_images)} görüntü, yalnız {tr_int(n_lesions)} benzersiz lezyon.",
            "Bölme birimi bu yüzden görüntü değil, lezyondur.",
        ],
        y=-0.26,
    )
    return fig


def fig_test_counts(df: pd.DataFrame, classes: list[str]) -> plt.Figure:
    """Rapor §7: test kümesinde az örnekli sınıflar -> yüksek metrik varyansı."""
    test = df[df["split"] == "test"]
    counts = test["dx"].value_counts()
    order = sorted(classes, key=lambda c: -int(counts.get(c, 0)))
    values = [int(counts.get(c, 0)) for c in order]
    small = {c for c in order if int(counts.get(c, 0)) < 25}

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    colors = [C_ACCENT if c in small else C_BASE for c in order]
    bars = ax.barh(range(len(order)), values, height=0.6, color=colors)
    ax.invert_yaxis()

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=9)
    ax.set_xlabel("test kümesindeki görüntü sayısı")
    ax.set_xlim(0, max(values) * 1.18)
    recessive_axes(ax, "x")

    for bar, v, c in zip(bars, values, order):
        label = tr_int(v)
        if c in small:
            label += "  (varyans yüksek)"
        ax.text(
            bar.get_width() + max(values) * 0.014,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=9,
            color=C_ACCENT if c in small else TEXT_PRIMARY,
        )

    ax.set_title("Test kümesi sınıf sayıları", pad=14)
    caption(
        ax,
        [
            "Kırmızı sınıflarda 25'ten az test örneği var: bu sınıflarda recall ve F1",
            "değerleri yüksek varyans gösterir (rapor §7 Sınırlılıklar).",
        ],
        y=-0.28,
    )
    return fig


# --------------------------------------------------------------------------- #
# Görüntü gerektiren figürler (indirme + önbellek tamamlandıktan sonra)
# --------------------------------------------------------------------------- #
def fig_sample_images(
    df: pd.DataFrame, classes: list[str], cache_dir: Path, n_per_class: int = 4, seed: int = 42
) -> plt.Figure:
    """Her sınıftan örnek görüntüler — modelin gerçekte gördüğü 224x224 hâliyle."""
    rng = np.random.default_rng(seed)
    train = df[df["split"] == "train"]

    fig, axes = plt.subplots(
        len(classes), n_per_class, figsize=(1.55 * n_per_class + 1.2, 1.62 * len(classes))
    )
    for r, cls in enumerate(classes):
        ids = train[train["dx"] == cls]["image_id"].tolist()
        pick = rng.choice(ids, size=min(n_per_class, len(ids)), replace=False)
        for c in range(n_per_class):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c < len(pick):
                with Image.open(cache_dir / f"{pick[c]}.jpg") as im:
                    ax.imshow(im)
            if c == 0:
                ax.set_ylabel(
                    cls,
                    rotation=0,
                    ha="right",
                    va="center",
                    fontsize=10,
                    color=TEXT_PRIMARY,
                    labelpad=14,
                )
    fig.suptitle("Sınıflardan örnek görüntüler (224x224 önbellek)", fontsize=12, fontweight="bold")
    fig.text(
        0.5,
        0.055,
        "Eğitim kümesinden tohumlu rastgele seçim. Üst ve alt kenardaki şeritler "
        "en-boy korumalı reflect dolgudur.",
        ha="center",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(top=0.945, bottom=0.085, hspace=0.08, wspace=0.05)
    return fig


def fig_padding_steps(
    df: pd.DataFrame, raw_dir: Path, cache_dir: Path, image_id: str | None = None, seed: int = 7
) -> plt.Figure:
    """Ön işleme adımları ve dolgu modu tercihinin gerekçesi (rapor §3)."""
    from .preprocess import pad_to_square

    if image_id is None:
        rng = np.random.default_rng(seed)
        pool = sorted(df[df["split"] == "test"]["image_id"].tolist())
        image_id = str(rng.choice(pool))

    with Image.open(raw_dir / "images" / f"{image_id}.jpg") as im:
        arr = np.asarray(im.convert("RGB"))
    sq_reflect, box = pad_to_square(arr, "reflect")
    sq_const, _ = pad_to_square(arr, "constant")
    with Image.open(cache_dir / f"{image_id}.jpg") as im:
        cached = np.asarray(im.convert("RGB"))

    boxes = pd.read_csv(cache_dir / "valid_boxes.csv")
    row = boxes[boxes["image_id"] == image_id].iloc[0]

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 4.0))
    panels = [
        (arr, f"1. Orijinal\n{arr.shape[1]}x{arr.shape[0]}", None),
        (sq_reflect, "2. Reflect dolgu (seçilen)\n600x600", C_BASE),
        (sq_const, "3. Siyah dolgu (reddedilen)\n600x600", C_ACCENT),
        (cached, f"4. Önbellek + geçerli kutu\n224x224 (geçerli y={row['y0']}..{row['y1']})", None),
    ]
    for ax, (img, title, border) in zip(axes, panels):
        ax.imshow(img)
        # Panel 1 kare degil; hepsini ustten hizala ki basliklar ayni satirda olsun
        ax.set_anchor("N")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(bool(border))
            if border:
                sp.set_color(border)
                sp.set_linewidth(2)
        ax.set_title(title, fontsize=9.5, color=TEXT_PRIMARY, pad=8)

    # 2. ve 3. panelde dolgu şeritlerinin sınırını göster
    for ax in (axes[1], axes[2]):
        for y in (box[1], box[3]):
            ax.axhline(y, color="#ffffff", linewidth=1.0, linestyle=(0, (4, 3)))

    # 4. panelde geçerli kutu (padding hariç gerçek içerik)
    axes[3].add_patch(
        plt.Rectangle(
            (row["x0"], row["y0"]),
            row["x1"] - row["x0"],
            row["y1"] - row["y0"],
            fill=False,
            edgecolor=C_BASE,
            linewidth=1.8,
        )
    )
    fig.text(
        0.5,
        0.045,
        "Siyah dolgu görüntünün çevresine yapay bir koyu çerçeve ekler ve bu, çalışmanın ölçtüğü "
        "kenar artefaktını (vinyet) taklit eder;\nbu yüzden reflect dolgu seçildi. Kenar enerjisi "
        "oranı yalnız 4. paneldeki geçerli kutunun içinde hesaplanır — dolgu hesaba katılmaz.",
        ha="center",
        fontsize=8.5,
        color=TEXT_SECONDARY,
        linespacing=1.5,
    )
    fig.suptitle(f"Ön işleme adımları ({image_id})", fontsize=12, fontweight="bold", y=0.985)
    # Ust/alt payi acikca ayarla: suptitle panel basliklarina degmesin,
    # altta aciklama ile paneller arasinda bos serit kalmasin.
    fig.subplots_adjust(left=0.01, right=0.99, top=0.76, bottom=0.17, wspace=0.06)
    return fig


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    p = argparse.ArgumentParser(description="Veri seti figurlerini uret.")
    p.add_argument("--split-csv", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--formats", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"])
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--sample-id", default=None, help="fig5 icin belirli bir image_id")
    args = p.parse_args(argv)

    classes = get(cfg, "data.classes", [])
    split_seed = get(cfg, "split.seed", 42)
    split_csv = args.split_csv or resolve(
        get(cfg, "data.splits_dir", "data/splits")
    ) / f"split_lesion_seed{split_seed}.csv"
    if not Path(split_csv).exists():
        raise SystemExit(f"Bolme dosyasi yok: {split_csv}\nOnce: python -m src.data.make_splits")

    out_dir = resolve(args.out_dir) if args.out_dir else resolve("reports/figures")
    df = pd.read_csv(split_csv)
    setup_style()

    jobs = [
        ("fig1_sinif_dagilimi", lambda: fig_class_distribution(df, classes)),
        ("fig2_lezyon_basina_goruntu", lambda: fig_images_per_lesion(df)),
        ("fig3_test_sinif_sayilari", lambda: fig_test_counts(df, classes)),
    ]

    # Görüntü gerektirenler yalnız veri ve önbellek hazırsa üretilir
    raw_dir = resolve(get(cfg, "data.raw_dir", "data/raw/ham10000"))
    cache_dir = resolve(get(cfg, "data.interim_dir", "data/interim/ham10000_224"))
    have_cache = (cache_dir / "valid_boxes.csv").exists()
    have_raw = (raw_dir / "images").is_dir()

    if have_cache:
        jobs.append(
            ("fig4_ornek_goruntuler", lambda: fig_sample_images(df, classes, cache_dir))
        )
    if have_cache and have_raw:
        jobs.append(
            ("fig5_on_isleme_adimlari", lambda: fig_padding_steps(df, raw_dir, cache_dir, args.sample_id))
        )

    for name, builder in jobs:
        paths = save(builder(), out_dir, name, args.formats, args.dpi)
        print(f"[yazildi] {' , '.join(p_.name for p_ in paths)}")

    print(f"\n{len(jobs)} figur -> {out_dir}")
    if not have_cache:
        print("Goruntu gerektiren figurler atlandi: once")
        print("  python -m src.data.download_ham10000 --source dataverse --yes")
        print("  python -m src.data.preprocess")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
