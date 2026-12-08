"""Artefakt etiketleme aracı (İş Bölümü, "Ortak görev" protokolü).

150 adayı klavyeyle hızlıca gezip ``has_ruler`` / ``has_ink_marking`` /
``has_dense_vignette`` alanlarını işaretlemeye ve cetvel/mürekkep için
224x224 koordinatlarında kutu çizmeye yarar. Kaldığı yerden devam eder.

Protokol hatırlatmaları
-----------------------
* Uzlaşı aşamasına kadar KARŞI TARAFIN dosyasına bakılmaz; bu araç yalnız
  ``--rater`` ile verilen kişinin dosyasını açar.
* Vinyetin kutusu YOKTUR, yalnız etiketi işaretlenir. Vinyet maskeleme
  deneyine girmez, BER analizinde ayrı grup olarak kullanılır.
* Etiketleme modelin tahminlerine bakmadan, tercihen eğitim bitmeden yapılır.
* Aday listesinde tanı (``dx``) bilerek yoktur — görülse etiketleme yanlılığı
  oluşur ve κ yapay yükselir.

Ekran
-----
Solda orijinal 600x450 (yalnız inceleme için, detay burada daha iyi görünür),
sağda modelin gördüğü 224x224 önbellek görüntüsü. **Kutu sağ panele çizilir**,
çünkü protokol kutuyu 224x224 koordinatlarında istiyor.

Tuşlar
------
    r              cetvel (ruler) işaretini aç/kapat
    i              mürekkep işareti (ink) aç/kapat
    v              yoğun vinyet aç/kapat
    0              üç işareti de sıfırla
    fare ile sürükle   sağ panelde kutu çiz
    c              kutuyu sil
    n / → / boşluk  sonraki görüntü
    p / ←          önceki görüntü
    g              ilk etiketlenmemiş görüntüye git
    s              kaydet
    q / Esc        kaydet ve çık

Her gezinmede otomatik kaydedilir; program kapanırsa iş kaybolmaz.

Kullanım
--------
    python -m src.data.label_artifacts --rater emre
    python -m src.data.label_artifacts --rater emre --start 42
    python -m src.data.label_artifacts --rater emre --summary
    python -m src.data.label_artifacts --self-test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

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

FLAGS = ("has_ruler", "has_ink_marking", "has_dense_vignette")
FLAG_KEYS = {"r": "has_ruler", "i": "has_ink_marking", "v": "has_dense_vignette"}
FLAG_LABELS = {
    "has_ruler": "cetvel",
    "has_ink_marking": "mürekkep",
    "has_dense_vignette": "vinyet",
}
BOX_FIELDS = ("artifact_bbox_x", "artifact_bbox_y", "artifact_bbox_w", "artifact_bbox_h")
LABEL_COLS = ("image_id", "rater", *FLAGS, *BOX_FIELDS, "notes")

C_ON = "#ec4647"
C_OFF = "#9c9c9c"
C_TEXT = "#191919"
C_DIM = "#666666"


# --------------------------------------------------------------------------- #
class LabelStore:
    """Etiket dosyasını yükler, günceller ve atomik olarak kaydeder.

    GUI'den bağımsızdır; mantığı başlıksız (headless) test edilebilir.

    Etiketlenmemiş satır = boş hücre. Etiketlenmiş ve artefakt yok = 0.
    Bu ayrım şablona yeni sütun eklemeden yapılır.
    """

    def __init__(self, candidates_csv: Path, labels_csv: Path, rater: str) -> None:
        self.labels_csv = Path(labels_csv)
        self.rater = rater

        cands = pd.read_csv(candidates_csv)
        if "image_id" not in cands.columns:
            raise SystemExit(f"Aday dosyasinda image_id yok: {candidates_csv}")
        self.image_ids: list[str] = cands["image_id"].astype(str).tolist()

        if self.labels_csv.exists():
            df = pd.read_csv(self.labels_csv, dtype={"notes": "object"})
        else:
            df = pd.DataFrame({c: pd.Series(dtype="object") for c in LABEL_COLS})

        # Aday listesindeki her görüntü için bir satır garanti et
        existing = set(df["image_id"].astype(str)) if len(df) else set()
        missing = [i for i in self.image_ids if i not in existing]
        if missing:
            add = pd.DataFrame({c: pd.Series(dtype="object") for c in LABEL_COLS})
            add["image_id"] = missing
            add["rater"] = rater
            df = pd.concat([df, add], ignore_index=True)

        df["rater"] = rater
        df = df.set_index("image_id").reindex(self.image_ids).reset_index()
        self.df = df[list(LABEL_COLS)]

    # -- sorgular ---------------------------------------------------------- #
    def _row(self, index: int) -> int:
        return index

    def is_labeled(self, index: int) -> bool:
        return all(pd.notna(self.df.at[index, f]) for f in FLAGS)

    def flags(self, index: int) -> dict[str, int]:
        out = {}
        for f in FLAGS:
            v = self.df.at[index, f]
            out[f] = int(v) if pd.notna(v) and str(v) != "" else 0
        return out

    def box(self, index: int) -> tuple[int, int, int, int] | None:
        vals = [self.df.at[index, f] for f in BOX_FIELDS]
        if any(pd.isna(v) or str(v) == "" for v in vals):
            return None
        return tuple(int(float(v)) for v in vals)  # type: ignore[return-value]

    def needs_box(self, index: int) -> bool:
        """Cetvel veya mürekkep işaretliyse kutu beklenir (vinyetin kutusu yok)."""
        fl = self.flags(index)
        return bool(fl["has_ruler"] or fl["has_ink_marking"])

    def stray_box(self, index: int) -> bool:
        """Kutu var ama hiçbir artefakt işareti yok.

        Bu satır maskeleme deneyi için anlamsızdır: kutunun içi maskelenecek,
        ama neyin maskelendiği belli değil. En sık hata, kutunun artefakt
        yerine LEZYONUN etrafına çizilmesidir; o kutu maskelenirse lezyonun
        kendisi silinir ve deney ters anlam kazanır.
        """
        return self.box(index) is not None and not any(self.flags(index).values())

    def progress(self) -> tuple[int, int]:
        done = sum(1 for i in range(len(self.df)) if self.is_labeled(i))
        return done, len(self.df)

    def first_unlabeled(self) -> int:
        for i in range(len(self.df)):
            if not self.is_labeled(i):
                return i
        return 0

    # -- güncellemeler ----------------------------------------------------- #
    def ensure_labeled(self, index: int) -> None:
        """Boş alanları 0'a çeker: görüntü görülmüş sayılır."""
        for f in FLAGS:
            if pd.isna(self.df.at[index, f]) or str(self.df.at[index, f]) == "":
                self.df.at[index, f] = 0

    def toggle(self, index: int, flag: str) -> int:
        self.ensure_labeled(index)
        new = 0 if int(self.df.at[index, flag]) else 1
        self.df.at[index, flag] = new
        if flag == "has_dense_vignette" and new:
            pass  # vinyetin kutusu yok, kutuya dokunma
        return new

    def clear_flags(self, index: int) -> None:
        for f in FLAGS:
            self.df.at[index, f] = 0

    def set_box(self, index: int, x: int, y: int, w: int, h: int, size: int = 224) -> None:
        x = max(0, min(size - 1, int(x)))
        y = max(0, min(size - 1, int(y)))
        w = max(1, min(size - x, int(w)))
        h = max(1, min(size - y, int(h)))
        self.ensure_labeled(index)
        for f, v in zip(BOX_FIELDS, (x, y, w, h)):
            self.df.at[index, f] = v

    def clear_box(self, index: int) -> None:
        for f in BOX_FIELDS:
            self.df.at[index, f] = pd.NA

    def set_note(self, index: int, text: str) -> None:
        self.df.at[index, "notes"] = text

    # -- kalıcılık --------------------------------------------------------- #
    def save(self) -> Path:
        self.labels_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.labels_csv.with_suffix(".csv.tmp")
        # Sayisal sutunlari Int64'e cevir: aksi halde NaN yuzunden float olur
        # ve dosyaya "1.0 / 30.0" yazilir. Kappa hesabi tam sayi gormeli.
        out = self.df.copy()
        for col in (*FLAGS, *BOX_FIELDS):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        out.to_csv(tmp, index=False)
        tmp.replace(self.labels_csv)
        return self.labels_csv

    def summary(self) -> dict[str, int]:
        done, total = self.progress()
        labeled = self.df[[pd.notna(self.df.at[i, FLAGS[0]]) for i in range(len(self.df))]]
        out = {"etiketlenen": done, "toplam": total}
        for f in FLAGS:
            vals = pd.to_numeric(labeled[f], errors="coerce").fillna(0)
            out[FLAG_LABELS[f]] = int(vals.sum())
        out["kutulu"] = sum(1 for i in range(len(self.df)) if self.box(i) is not None)
        out["kutu_eksik"] = sum(
            1 for i in range(len(self.df)) if self.needs_box(i) and self.box(i) is None
        )
        out["kutu_fazla"] = sum(1 for i in range(len(self.df)) if self.stray_box(i))
        return out

    def stray_box_indices(self) -> list[int]:
        return [i for i in range(len(self.df)) if self.stray_box(i)]

    def vignette_only_box(self, index: int) -> bool:
        """Yalnız vinyet işaretli olmasına rağmen kutu çizilmiş satır.

        Protokol vinyete kutu çizilmemesini söyler: vinyet tek bir nesne değil,
        çerçevenin tamamını saran yaygın bir karartma. Bir kutu onu yakalayamaz
        ve kutunun içini maskelemek vinyeti kaldırmaz. Vinyet nicel olarak
        kenar enerjisi oranıyla (``explain.border_ratio``) ölçülür.

        Pratik gerekçe: iki etiketleyici aynı kurala uymazsa B9-4'te hangi
        bölgenin maskelendiği dosyadan dosyaya değişir.
        """
        fl = self.flags(index)
        return (
            self.box(index) is not None
            and bool(fl["has_dense_vignette"])
            and not fl["has_ruler"]
            and not fl["has_ink_marking"]
        )

    def vignette_box_indices(self) -> list[int]:
        return [i for i in range(len(self.df)) if self.vignette_only_box(i)]

    def reset_all(self) -> int:
        """Tüm satırları etiketlenmemiş hâle döndürür (işaretler + kutular + notlar).

        Etiketlemeye sıfırdan başlamak için. Kaç satırın sıfırlandığını döndürür.
        """
        n = sum(1 for i in range(len(self.df)) if self.is_labeled(i))
        for col in (*FLAGS, *BOX_FIELDS):
            self.df[col] = pd.NA
        self.df["notes"] = pd.NA
        return n


# --------------------------------------------------------------------------- #
class LabelerApp:
    """matplotlib tabanlı etiketleme arayüzü."""

    def __init__(self, store: LabelStore, raw_dir: Path, cache_dir: Path, start: int = 0) -> None:
        import matplotlib

        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        from matplotlib.widgets import RectangleSelector

        self.plt = plt
        self.store = store
        self.raw_dir = Path(raw_dir)
        self.cache_dir = Path(cache_dir)
        self.index = max(0, min(start, len(store.df) - 1))

        self.fig, (self.ax_raw, self.ax_cache) = plt.subplots(1, 2, figsize=(13, 6.6))
        self.fig.canvas.manager.set_window_title(f"Artefakt etiketleme — {store.rater}")
        self.rect_patch = None

        self.selector = RectangleSelector(
            self.ax_cache,
            self._on_select,
            useblit=True,
            button=[1],
            minspanx=3,
            minspany=3,
            spancoords="pixels",
            interactive=True,
        )
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.fig.canvas.mpl_connect("close_event", lambda _evt: self.store.save())
        self._draw()

    # -- çizim -------------------------------------------------------------- #
    def _draw(self) -> None:
        from PIL import Image

        idx = self.index
        image_id = self.store.df.at[idx, "image_id"]

        for ax in (self.ax_raw, self.ax_cache):
            ax.clear()
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_anchor("N")  # 600x450 ile kare goruntu ustten hizalansin

        raw_path = self.raw_dir / "images" / f"{image_id}.jpg"
        if raw_path.exists():
            with Image.open(raw_path) as im:
                self.ax_raw.imshow(im.convert("RGB"))
        self.ax_raw.set_title("orijinal 600x450 — yalnız inceleme", fontsize=10, color=C_DIM)

        with Image.open(self.cache_dir / f"{image_id}.jpg") as im:
            self.ax_cache.imshow(im.convert("RGB"))
        self.ax_cache.set_title(
            "224x224 — kutuyu ARTEFAKTIN etrafına çiz (lezyonun değil)",
            fontsize=10,
            color=C_TEXT,
        )

        box = self.store.box(idx)
        if box:
            x, y, w, h = box
            self.rect_patch = self.plt.Rectangle(
                (x, y), w, h, fill=False, edgecolor=C_ON, linewidth=2
            )
            self.ax_cache.add_patch(self.rect_patch)

        self._draw_header()
        self.fig.canvas.draw_idle()

    def _draw_header(self) -> None:
        idx = self.index
        image_id = self.store.df.at[idx, "image_id"]
        fl = self.store.flags(idx)
        done, total = self.store.progress()

        for txt in list(self.fig.texts):
            txt.remove()

        self.fig.suptitle(
            f"{idx + 1} / {len(self.store.df)}   ·   {image_id}   ·   "
            f"etiketlenen: {done}/{total}",
            fontsize=12,
            fontweight="bold",
            color=C_TEXT,
        )

        parts = []
        for key, flag in FLAG_KEYS.items():
            mark = "X" if fl[flag] else "-"
            parts.append((f"[{mark}] {FLAG_LABELS[flag]} ({key})", C_ON if fl[flag] else C_OFF))
        x = 0.07
        for text, color in parts:
            t = self.fig.text(x, 0.075, text, fontsize=12, color=color, fontweight="bold")
            x += 0.17

        warn = ""
        if self.store.needs_box(idx) and self.store.box(idx) is None:
            warn = "  !  cetvel/mürekkep işaretli ama kutu yok"
        elif self.store.stray_box(idx):
            warn = "  !  KUTU VAR ama artefakt işaretli değil — kutu ARTEFAKTIN etrafına çizilir (c ile sil)"
        self.fig.text(
            0.07,
            0.025,
            "r/i/v işaretle · 0 sıfırla · sürükle kutu · c kutuyu sil · "
            "n ileri · p geri · g ilk boş · q kaydet-çık" + warn,
            fontsize=9,
            color=C_ON if warn else C_DIM,
        )

    # -- olaylar ------------------------------------------------------------ #
    def _on_select(self, eclick, erelease) -> None:
        if eclick.xdata is None or erelease.xdata is None:
            return
        x0, x1 = sorted((eclick.xdata, erelease.xdata))
        y0, y1 = sorted((eclick.ydata, erelease.ydata))
        self.store.set_box(self.index, round(x0), round(y0), round(x1 - x0), round(y1 - y0))
        self.store.save()
        self._draw()

    def _goto(self, index: int) -> None:
        self.store.ensure_labeled(self.index)
        self.store.save()
        self.index = max(0, min(index, len(self.store.df) - 1))
        self.selector.set_visible(False)
        self._draw()

    def _on_key(self, event) -> None:
        key = (event.key or "").lower()
        if key in FLAG_KEYS:
            self.store.toggle(self.index, FLAG_KEYS[key])
            self.store.save()
            self._draw()
        elif key == "0":
            self.store.clear_flags(self.index)
            self.store.save()
            self._draw()
        elif key == "c":
            self.store.clear_box(self.index)
            self.store.save()
            self._draw()
        elif key in ("n", "right", " "):
            self._goto(self.index + 1)
        elif key in ("p", "left"):
            self._goto(self.index - 1)
        elif key == "g":
            self._goto(self.store.first_unlabeled())
        elif key == "s":
            path = self.store.save()
            print(f"kaydedildi: {path}")
        elif key in ("q", "escape"):
            self.store.ensure_labeled(self.index)
            self.store.save()
            self.plt.close(self.fig)

    def run(self) -> None:
        self.plt.show()


# --------------------------------------------------------------------------- #
def self_test() -> int:
    """GUI olmadan depolama mantığını sınar."""
    import tempfile

    print("[self-test] LabelStore mantigi (GUI yok)\n")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cands = tmp / "cand.csv"
        pd.DataFrame({"image_id": [f"ISIC_{i:04d}" for i in range(5)]}).to_csv(cands, index=False)
        labels = tmp / "labels_test.csv"

        st = LabelStore(cands, labels, "test")
        assert st.progress() == (0, 5), st.progress()
        print(f"  baslangic ilerleme: {st.progress()} [OK]")

        # etiketlenmemis ile 'artefakt yok' ayrimi
        st.ensure_labeled(0)
        assert st.is_labeled(0) and not st.is_labeled(1)
        assert st.flags(0) == {f: 0 for f in FLAGS}
        print("  'goruldu, artefakt yok' ile 'henuz bakilmadi' ayri [OK]")

        st.toggle(1, "has_ruler")
        assert st.flags(1)["has_ruler"] == 1
        st.toggle(1, "has_ruler")
        assert st.flags(1)["has_ruler"] == 0
        print("  toggle acip kapatiyor [OK]")

        st.toggle(2, "has_ink_marking")
        assert st.needs_box(2), "murekkep isaretliyken kutu beklenmeli"
        st.toggle(3, "has_dense_vignette")
        assert not st.needs_box(3), "vinyetin kutusu olmamali"
        print("  kutu kurali: cetvel/murekkep evet, vinyet hayir [OK]")

        st.set_box(2, -5, 10, 1000, 40)  # sinirlarin disi
        assert st.box(2) == (0, 10, 224, 40), st.box(2)
        print(f"  kutu 224x224'e kirpildi: {st.box(2)} [OK]")

        st.save()
        st2 = LabelStore(cands, labels, "test")
        assert st2.box(2) == (0, 10, 224, 40)
        assert st2.flags(2)["has_ink_marking"] == 1
        assert not st2.is_labeled(4), "dokunulmamis satir etiketli gorunmemeli"
        print("  kaydet/yeniden yukle durumu koruyor [OK]")

        st2.clear_box(2)
        st2.save()
        st3 = LabelStore(cands, labels, "test")
        assert st3.box(2) is None
        print("  kutu silme kalici [OK]")

        cols = list(pd.read_csv(labels).columns)
        assert cols == list(LABEL_COLS), cols
        print(f"  sutunlar sablonla ayni: {cols} [OK]")

        print(f"\n  ozet: {st3.summary()}")
    print("\n[self-test] TAMAM")
    return 0


def print_summary(store: LabelStore) -> int:
    s = store.summary()
    done, total = s["etiketlenen"], s["toplam"]
    print(f"\nEtiketleme ozeti — {store.rater}")
    print("=" * 46)
    print(f"  ilerleme        : {done}/{total}  (%{100 * done / total:.0f})")
    print(f"  cetvel          : {s['cetvel']}")
    print(f"  murekkep        : {s['mürekkep']}")
    print(f"  vinyet          : {s['vinyet']}")
    print(f"  kutu cizilen    : {s['kutulu']}")
    if s["kutu_eksik"]:
        print(f"  ! kutu eksik    : {s['kutu_eksik']} (cetvel/murekkep isaretli ama kutu yok)")
    if s["kutu_fazla"]:
        idx = store.stray_box_indices()
        print(f"  ! kutu fazla    : {s['kutu_fazla']} (kutu var ama artefakt isaretli degil)")
        print("    Kutu ARTEFAKTIN etrafina cizilir; maskeleme deneyinde kutunun ici")
        print("    silinir. Lezyonun etrafina cizilmis kutu lezyonu siler.")
        print("    Temizlemek icin: --clear-stray-boxes")
        print(f"    Siralar: {[i + 1 for i in idx][:12]}")
    print("=" * 46)
    if done < total:
        print(f"  devam: python -m src.data.label_artifacts --rater {store.rater}\n")
    else:
        print("  Tamamlandi. Esra da bitirdiginde iki dosya birlikte eklenir:")
        print("  git add -f reports/artifact_labels_emre.csv reports/artifact_labels_esra.csv\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    p = argparse.ArgumentParser(description="Artefakt etiketleme araci.")
    p.add_argument("--rater", help="etiketleyici adi (ornek: emre)")
    p.add_argument("--candidates", type=Path, default=None)
    p.add_argument("--labels", type=Path, default=None)
    p.add_argument("--start", type=int, default=None, help="bu sirayla basla (1 tabanli)")
    p.add_argument("--summary", action="store_true", help="ilerlemeyi yazdir ve cik")
    p.add_argument(
        "--clear-stray-boxes",
        action="store_true",
        help="artefakt isareti olmayan satirlardaki kutulari sil (isaretler korunur)",
    )
    p.add_argument(
        "--clear-vignette-boxes",
        action="store_true",
        help="yalniz vinyet isaretli satirlardaki kutulari sil (protokol: vinyetin kutusu olmaz)",
    )
    p.add_argument(
        "--reset",
        action="store_true",
        help="TUM satirlari etiketlenmemis hale dondur (isaretler ve kutular silinir)",
    )
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.rater:
        p.error("--rater zorunlu (ornek: --rater emre)")

    reports = resolve("reports")
    cands = args.candidates or reports / "artifact_candidates.csv"
    labels = args.labels or reports / f"artifact_labels_{args.rater}.csv"
    if not Path(cands).exists():
        raise SystemExit(
            f"Aday dosyasi yok: {cands}\n"
            "Once: python -m src.data.make_artifact_candidates --emit-label-sheets"
        )

    store = LabelStore(Path(cands), Path(labels), args.rater)

    if args.reset:
        n = store.reset_all()
        store.save()
        print(f"{n} satir sifirlandi; dosya bastan basliyor: {labels}")
        return print_summary(store)

    if args.clear_stray_boxes:
        idx = store.stray_box_indices()
        if not idx:
            print("Artefakt isareti olmayan kutu yok, degisiklik yapilmadi.")
            return 0
        for i in idx:
            store.clear_box(i)
        store.save()
        print(f"{len(idx)} kutu silindi (isaretler korundu): {[i + 1 for i in idx]}")
        return print_summary(store)

    if args.clear_vignette_boxes:
        idx = store.vignette_box_indices()
        if not idx:
            print("Yalniz vinyet isaretli satirda kutu yok, degisiklik yapilmadi.")
            return 0
        for i in idx:
            store.clear_box(i)
        store.save()
        print(f"{len(idx)} vinyet kutusu silindi (vinyet isaretleri korundu): "
              f"{[i + 1 for i in idx]}")
        return print_summary(store)

    if args.summary:
        return print_summary(store)

    raw_dir = resolve(get(cfg, "data.raw_dir", "data/raw/ham10000"))
    cache_dir = resolve(get(cfg, "data.interim_dir", "data/interim/ham10000_224"))
    if not cache_dir.is_dir():
        raise SystemExit(
            f"Onbellek yok: {cache_dir}\nOnce: python -m src.data.preprocess"
        )

    start = (args.start - 1) if args.start else store.first_unlabeled()
    done, total = store.progress()
    print(f"Etiketleme basliyor — {args.rater}: {done}/{total} tamam, {start + 1}. sıradan devam")
    print("Tuslar: r/i/v isaretle · 0 sifirla · surukle kutu · c sil · n/p gez · g ilk bos · q cik")
    print("Vinyetin kutusu YOKTUR. Karsi tarafin dosyasina bakmayin.\n")

    app = LabelerApp(store, raw_dir, cache_dir, start)
    app.run()
    return print_summary(store)


if __name__ == "__main__":
    raise SystemExit(main())
