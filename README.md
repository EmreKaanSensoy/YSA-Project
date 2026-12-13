# Deri Lezyonu Sınıflandırmasında Transfer Öğrenme ve Grad-CAM ile Artefakt Analizi

**YZM393 Yapay Sinir Ağları — Dönem Projesi**
Samsun Üniversitesi · Bilgisayar ve Bilişim Bilimleri Fakültesi · Yazılım Mühendisliği

| | |
|---|---|
| **Veri seti** | HAM10000 (ISIC 2018) — 10.015 görüntü, 7.470 lezyon, 7 sınıf |
| **Görev** | Çok sınıflı sınıflandırma + açıklanabilirlik (artefakt / kısa yol analizi) |
| **Ekip** | Esra Musul · Emre Kaan Şensoy |
| **Eğitim ortamı** | Google Colab / Kaggle Notebooks (NVIDIA T4) |

## Projenin sorusu

Model 7 lezyon sınıfını (melanom dâhil) ne kadar iyi ayırıyor — **ve** kararını
verirken gerçekten lezyona mı bakıyor, yoksa görüntüdeki artefaktlara mı
(cetvel, mürekkep işareti, kenar vinyeti)? İkinci soru, yüksek doğruluk veren
modellerin klinikte *kısa yol öğrenme* (shortcut learning) ile yanıltıcı
kararlar verebilmesinden kaynaklanıyor.

## Kurulum

```bash
python -m venv .venv && .venv/Scripts/activate     # Windows
pip install -r requirements.txt
```

Yalnız veri indirme + bölme için `numpy pandas requests PyYAML` yeterlidir;
`torch`, `scikit-learn`, `grad-cam` eğitim aşamasında gerekir.

## Kullanım

### 1. Veriyi indir

```bash
# Ne inecek, ne kadar yer tutacak? (indirmeden)
python -m src.data.download_ham10000 --dry-run

# Yalnız metadata (674 KB) — bölmeyi görüntülerden önce üretmek için
python -m src.data.download_ham10000 --metadata-only --yes

# Tam veri seti (2,6 GB) — Harvard Dataverse, kimlik gerektirmez
python -m src.data.download_ham10000 --source dataverse --yes

# Alternatifler
python -m src.data.download_ham10000 --source kaggle --yes          # kaggle CLI + token gerekir
python -m src.data.download_ham10000 --source local --from-dir /content/ham10000
python -m src.data.download_ham10000 --verify-only                  # mevcut kopyayı denetle
```

Çıktı düzeni her kaynakta aynıdır:

```
data/raw/ham10000/
├── HAM10000_metadata.csv      10.015 satır (ayracı ne olursa olsun UTF-8 + virgüllü hale getirilir)
├── images/ISIC_*.jpg          10.015 görüntü
└── manifest.json              kaynak, tarih, MD5'ler, sayımlar
```

### 2. lesion_id bazlı bölmeyi üret

```bash
python -m src.data.make_splits                                      # seed 42, %70/%15/%15
python -m src.data.make_splits --check data/splits/split_lesion_seed42.csv
python -m src.data.make_splits --self-test                          # veri seti olmadan mantık testi
```

**Neden `lesion_id`?** 10.015 görüntü yalnız 7.470 lezyona ait — aynı lezyonun
birden çok çekimi var. Görüntü düzeyinde rastgele bölünürse aynı lezyonun bir
çekimi eğitime, diğeri teste düşer; bu **veri sızıntısıdır** ve test başarımını
yapay olarak şişirir. Bölme birimi bu yüzden görüntü değil, lezyondur.

Üretilen bölme (seed 42) depoya işlenmiştir, yeniden üretmeye gerek yoktur:

| sınıf | train | val | test | toplam |
|---|---|---|---|---|
| akiec | 229 | 49 | 49 | 327 |
| bcc | 360 | 77 | 77 | 514 |
| bkl | 769 | 165 | 165 | 1099 |
| df | 81 | 17 | 17 | 115 |
| mel | 779 | 167 | 167 | 1113 |
| nv | 4693 | 1006 | 1006 | 6705 |
| vasc | 100 | 21 | 21 | 142 |
| **TOPLAM** | **7011 (%70,00)** | **1502 (%15,00)** | **1502 (%15,00)** | **10015** |

Lezyon sayıları: 4597 / 1436 / 1437. Bölmeler arası `lesion_id` kesişimi **boş**.

Weighted Cross-Entropy ağırlıkları (train, ters frekans, ortalama = 1) aynı
çalışmada `data/splits/split_lesion_seed42.json` içine yazılır:
`nv 0.046 · mel 0.278 · bkl 0.282 · bcc 0.602 · akiec 0.947 · vasc 2.168 · df 2.677`

> **Sınırlılık (B8):** test kümesinde `df` 17, `vasc` 21 görüntü kalıyor. Bu iki
> sınıfta metrik varyansı yüksek olacak; final raporunda açıkça tartışılacak.

### 3. 224x224 önbelleğini üret

```bash
python -m src.data.preprocess                                       # seed 42 bölmesindeki tüm görüntüler
python -m src.data.preprocess --size 128 --out data/interim/ham10000_128
python -m src.data.preprocess --format png --only-split test        # kayıpsız (artefakt deneyi için)
python -m src.data.preprocess --verify-only
```

**Neden squeeze değil, en-boy korumalı padding?** Doğrudan 224x224'e sıkıştırmak
600x450'yi yatayda ezer ve kenar vinyetinin geometrisini bozar. Projenin ana
sorusu modelin kenar artefaktlarına bakıp bakmadığı olduğu için kenar geometrisi
korunmalıdır.

**Neden `reflect` dolgu, siyah değil?** Sabit siyah dolgu görüntünün çevresine
yapay bir koyu çerçeve ekler — yani tam olarak ölçmek istediğimiz şeyi (kenar
kararması / vinyet) taklit eder ve analizi kirletir. Ölçtük: siyah dolgu kenarda
**-149,5** parlaklık farkı yaratıyor, `reflect` ise **-0,0**.

**`valid_boxes.csv` neden önemli?** Dolgu gerçek görüntü verisi değildir. Her
görüntü için içeriğin 224x224 içindeki gerçek kutusu kaydedilir
(600x450 görüntüler için `x0=0, y0=28, x1=224, y1=196`). B10'daki kenar enerjisi
oranı yalnız bu kutunun içinde hesaplanır; formdaki "padding hariç" tanımı budur.

```
data/interim/ham10000_224/
├── ISIC_*.jpg              224x224, JPEG q95, kromatik alt örnekleme kapalı
├── valid_boxes.csv         image_id, orig_w, orig_h, x0, y0, x1, y1
└── cache_manifest.json     boyut, dolgu modu, sayımlar, işlenemeyenler
```

Koşu yeniden başlatılabilir (var olan dosyalar atlanır) ve bozuk/eksik tek bir
görüntü tüm koşuyu düşürmez — hata listesi manifest'e yazılır, çıkış kodu 1 olur.

### 4. Eğitim hattı bileşenleri

```bash
python -m src.data.dataset --self-test          # sözleşme denetimleri
python -m src.models.scratch_cnn --self-test    # mimari, parametre sayısı, Grad-CAM katmanı
python -m src.models.scratch_cnn --summary
python -m src.data.make_artifact_candidates --emit-label-sheets
python -m src.data.make_artifact_candidates --check
```

**Sıfırdan CNN parametre sayısı: 981.031 (0,981 M).** Bu değer rapora aynen
yazılacak. Blok çıkışları: 112 → 56 → 28 → 14 → **7×7** (224 / 2⁵).

`dataset.py` sözleşmesi: `__getitem__` → `(tensor, label, image_id)`. `image_id`
Grad-CAM/BER kayıtlarının `image_id` ile eşlenmesi için zorunlu. Sınıf ağırlıkları
`data/splits/split_lesion_seed42.json` dosyasından okunur, kodda sabit yazılmaz.
Artırma yalnız `train`'de; `val`/`test` yalnız `ToTensor + Normalize`.

### 4b. Eğitim (`train.py`)

```bash
# B9 deneyleri — yalnız tek bayrak değişir, hepsi aynı script
python -m src.train --model scratch  --loss weighted_ce --seed 42      # B9-0 baseline
python -m src.train --model resnet18 --mode partial --loss weighted_ce --seed 42   # B9-1
python -m src.train --model resnet18 --mode frozen  --loss weighted_ce --seed 42   # B9-2
python -m src.train --model resnet18 --mode partial --loss ce          --seed 42   # B9-3 (ağırlıksız)
python -m src.train --model resnet18 --mode partial --no-augment       --seed 42   # B9-3 (artırmasız)

python -m src.train --model resnet18 --mode partial --epochs 1         # duman testi
python -m src.train --model resnet18 --mode partial --seed 42 --resume # Colab koptuysa
```

`lr` elle verilmez: `scratch` → `train.lr_scratch` (1e-3), `resnet18` →
`train.lr_finetune` (1e-4). Koşu klasörü `experiments/<run_id>/` ve `run_id`
biçimi `{model}[_{mode}]_{loss}_{aug|noaug}_s{seed}`.

Her koşu şunları yazar: `config.yaml` (bayraklar uygulanmış son hâli),
`history.csv`, `best.pth` (en iyi **doğrulama** Makro-F1), `last.pth`
(`--resume` için optimizer/scheduler/scaler/epoch), `log.txt`.

**Erken durdurma kapalıdır** (`train.early_stopping.enabled: false`). Gerekçe:
sabit uzunluklu kosinüs zamanlayıcı kazancının çoğunu son düşük-LR aşamasında
verir; sabır = 6 ile `s123` epoch 19'da (LR 2,97×10⁻⁴, programın %63'ü) ve
`s2026` epoch 17'de kesildi, oysa 30 epoch'u tamamlayan `s42` en iyi sonucunu
epoch 26'da (LR 4,3×10⁻⁵) verdi. Program tamamlanır, en iyi **doğrulama**
epoch'unun ağırlıkları `best.pth` olarak saklanır. `--early-stopping` ile
açılabilir.

Eğitim ayarı değiştikten sonra biten koşuları yeniden eğitmek için `--restart`
gerekir; `--resume` tek başına `done` işaretli koşuyu atlar.

AMP yalnız CUDA'da açılır; CPU'da otomatik kapanır.

### 4d. Colab'da koşturma

`notebooks/colab_train.ipynb` — GPU seç, `KIM` değişkenini ayarla, **Run all**.

| `KIM` | Ne koşar | Süre |
|---|---|---|
| `duman` | Aşama 2 duman testi: scratch + resnet18_partial, 1'er epoch | ~5 dk |
| `emre` | Sıfırdan CNN × 3 tohum (B9-0 baseline) | ~30 dk |
| `esra` | ResNet-18'in 5 varyantı × 3 tohum (15 koşu) | birkaç oturum |

Checkpoint'ler Google Drive'a yazılır. **Oturum koparsa aynı defteri tekrar açıp
Run all demek yeterli:** biten koşular atlanır (`last.pth` içindeki `done` işareti),
yarım kalan koşu kaldığı epoch'tan devam eder.

İlk çalıştırmada veri Dataverse'ten iner (~2,7 GB) ve 224x224 önbelleği üretilip
Drive'a 204 MB'lık zip olarak kaydedilir. Bunu beklemek istemezseniz yerelde üretilen
`ham10000_224_cache.zip` dosyasını doğrudan `Drive/YSA-Proje/` altına yükleyin;
defter onu bulup açar, indirme hiç yapılmaz.

> HAM10000 **CC BY-NC 4.0**: Drive klasörünü herkese açık paylaşmayın.

### 4c. Değerlendirme (`evaluate.py`)

```bash
python -m src.evaluate --run experiments/scratch_wce_aug_s42
python -m src.evaluate --runs experiments/scratch_wce_aug_s42                               experiments/scratch_wce_aug_s123                               experiments/scratch_wce_aug_s2026 --aggregate
python -m src.evaluate --aggregate --glob "experiments/*"      # tüm deneyler tek tabloda
python -m src.evaluate --self-test
```

`--run` koşu klasörüne `metrics_test.json`, `predictions_test.csv`
(`image_id, y_true, y_pred, p_akiec…p_vasc`) ve `confusion_test.png` yazar.
`predictions_test.csv` Esra'nın Grad-CAM/BER döngüsünün girdisidir.

`--aggregate` tohumları `metrics.aggregate_seeds` ile birleştirip
`reports/results_summary.md` dosyasında tek tablo üretir (ortalama ± ss, ddof=1;
hedefi geçen hücrelerde ✓).

Karmaşıklık matrisinde **köşegen mavi, köşegen dışı kırmızı** rampadadır: tek
rampa kullanılsa büyük bir hata (örn. `nv → akiec` %86) doğru tahminle aynı
koyulukta görünür ve matris yanlış okunur.

### 5. Rapor figürleri

```bash
python -m src.data.make_dataset_figures                      # PNG (300 dpi) + PDF
python -m src.data.make_dataset_figures --sample-id ISIC_0032531
```

| Figür | İçerik | Rapor bölümü |
|---|---|---|
| `fig1_sinif_dagilimi` | 7 sınıfın görüntü sayısı, nv/df oranı 58× | §3 |
| `fig2_lezyon_basina_goruntu` | 1.956 lezyon birden çok çekim içeriyor | §3 |
| `fig3_test_sinif_sayilari` | test kümesinde df 17, vasc 21 | §7 |
| `fig4_ornek_goruntuler` | 7 sınıf × 4 örnek, 224×224 önbellekten | §3 |
| `fig5_on_isleme_adimlari` | orijinal → reflect → siyah (reddedilen) → önbellek + geçerli kutu | §3 |

`fig4` içinde projenin motivasyonu doğrudan görünüyor: `akiec` örneklerinden
birinde mor mürekkep işareti, `bcc` ve `mel` satırlarında koyu vinyet köşeleri,
birkaç örnekte köşelerde cetvel çentikleri var.

Son üçü veri ve önbellek hazır değilse sessizce atlanır.

### 6. Artefakt etiketleme (ortak görev)

```bash
python -m src.data.label_artifacts --rater emre        # kaldığın yerden devam eder
python -m src.data.label_artifacts --rater emre --start 42
python -m src.data.label_artifacts --rater emre --summary
python -m src.data.label_artifacts --self-test         # GUI'siz mantık testi
```

Solda orijinal 600×450 (inceleme), sağda 224×224 (kutu buraya çizilir, çünkü
protokol kutuyu bu koordinatlarda istiyor).

| Tuş | İşlev |
|---|---|
| `r` / `i` / `v` | cetvel / mürekkep / vinyet işaretini aç-kapat |
| `0` | üç işareti de sıfırla |
| fare ile sürükle | sağ panelde kutu çiz |
| `c` | kutuyu sil |
| `n` · `→` · boşluk | sonraki |
| `p` · `←` | önceki |
| `g` | ilk etiketlenmemiş görüntüye atla |
| `q` · `Esc` | kaydet ve çık |

Her işlemde otomatik kaydedilir. "Henüz bakılmadı" (boş hücre) ile "bakıldı,
artefakt yok" (0) ayrı tutulur, böylece ilerleme doğru sayılır. Cetvel veya
mürekkep işaretliyken kutu yoksa araç uyarır; **vinyetin kutusu yoktur**.

## Artefakt yaygınlığı (ölçüm sonucu)

Test kümesinden seed'li rastgele seçilen 150 aday Emre tarafından etiketlendi
(2026-12-07). Model tahminlerine bakılmadan, eğitim koşuları başlamadan önce.

| Artefakt | Görüntü | Oran |
|---|---:|---:|
| Cetvel / ölçek işareti | 11 | %7,3 |
| Yoğun vinyet (koyu köşe) | 3 | %2,0 |
| Mürekkep işareti | 0 | %0,0 |
| **En az bir artefakt** | **13** | **%8,7** |

Bir görüntüde iki artefakt birlikte bulundu. Kutu yalnız cetvel/mürekkep için
çizilir; vinyet tek bir nesne değil çerçeveyi saran yaygın bir karartma olduğu
için kutuyla yakalanamaz ve kenar enerjisi oranıyla (`explain.border_ratio`)
ölçülür.

### B9-4 örneklem sayısı neden 30 değil

İş bölümü uzlaşı sonrası 25-30 örnek öngörüyordu; bu sayı yaygınlık ölçülmeden
önce yazılmıştı. Maskelenebilir tek tür cetvel olduğu için Emre'nin listesinde
**11** aday var, Esra ile uzlaşı sonrası ~8-10 beklenir.

25-30'a ulaşmak için aday havuzunun 150'den ~450'ye çıkarılması, yani iki kişinin
de 300'er görüntü daha etiketlemesi gerekirdi. Bu yola **gidilmedi**:

- Kısa yol öğrenmenin büyük örneklemli kanıtı B9-4 değil, **B10'daki kenar
  enerjisi oranıdır**: BER etiketleme gerektirmez ve 1.502 test görüntüsünün
  tamamında hesaplanır.
- B9-4 **eşleştirilmiş** bir karşılaştırmadır (aynı görüntüde artefakt maskesi
  ile aynı boyutta rastgele bölge maskesi). Wilcoxon işaretli sıra testinde
  n = 10 için iki yönlü en küçük p değeri 0,002'dir; tutarlı bir etki bu
  örneklemle de anlamlı çıkabilir.
- Ölçülen yaygınlığın (%8,7) kendisi raporlanacak bir bulgudur; havuzu
  büyütmek bu tahmini değiştirmez, yalnız güven aralığını daraltır.

`explain.artifact_sample_size` bu nedenle **üst sınır** olarak yorumlanır:
gerçekleşen sayı `min(30, uzlaşılan kutulu artefakt)`. Rapordaki Sınırlılıklar
bölümünde örneklemin küçüklüğü ve bunun istatistiksel güce etkisi açıkça
yazılacak.

Havuzu sonradan büyütmek istenirse mevcut 150 etiket korunarak üzerine ek aday
eklenebilir (iki aşamalı örnekleme, birleşim yine düzgün rastgele örneklemdir).

## Veri durumu

Bu depoda veri tutulmaz; aşağıdakiler yerel olarak üretilir ve doğrulanmıştır:

| Varlık | Durum |
|---|---|
| `data/raw/ham10000/` | 10.015 görüntü, 7.470 lezyon, MD5 doğrulandı (2,7 GB) |
| `data/interim/ham10000_224/` | 10.015 önbellek görüntüsü + `valid_boxes.csv`, 0 eksik |
| `data/splits/split_lesion_seed42.csv` | depoda, %70,00 / %15,00 / %15,00 |

## İş bölümü ve bekleyen bağımlılıklar

Görev dağılımı ekip içi belgeye göredir ve öneri formunun B2 tablosundan
farklıdır — final raporuna güncel dağılımı gösteren bir tablo eklenecek.

| Dosya | Sahip | Durum |
|---|---|---|
| `download_ham10000.py`, `make_splits.py`, `preprocess.py`, `dataset.py`, `scratch_cnn.py`, `make_artifact_candidates.py` | Emre | tamam |
| `metrics.py`, `resnet18_transfer.py` | Esra | tamam (PR #1) |
| `train.py`, `evaluate.py` | Emre | tamam |
| `gradcam.py`, `border_energy.py`, `artifact_masking.py` | Esra | — |

Kritik yol açıldı: Esra'nın `metrics.py` ve `resnet18_transfer.py` dosyaları
geldi, `train.py` ve `evaluate.py` onların üzerine yazıldı. Artık B9'daki dört
deneyin tamamı koşturulabilir.

## Tekrarlanabilirlik

- **Bölme tohumu sabittir** (`split.seed = 42`) ve bölme dosyaları depoda tutulur.
- B8'deki 3 tekrar (`seed = 42, 123, 2026`) yalnız **ağırlık başlatma ve
  mini-batch sıralamasını** değiştirir; bölme hiç değişmez.
- Test kümesi yalnız en sonda, bir kez kullanılır. Hiperparametre seçimi ve
  erken durdurma sadece doğrulama kümesiyle yapılır.
- Tüm sabitler tek yerde: `configs/default.yaml`.

## Dizin yapısı

```
configs/default.yaml        tüm hiperparametreler ve sabitler
src/
├── config.py, paths.py     yapılandırma ve yol çözümü
├── data/
│   ├── download_ham10000.py   [TAMAM] indirme + normalleştirme + doğrulama
│   ├── make_splits.py         [TAMAM] lesion_id bazlı tabakalı bölme
│   ├── preprocess.py          [TAMAM] padding + 224x224 önbelleği + valid_boxes
│   ├── dataset.py             [TAMAM] Dataset / DataLoader / transform
│   ├── make_artifact_candidates.py  [TAMAM] ortak etiketleme aday listesi
│   ├── make_dataset_figures.py      [TAMAM] rapor figürleri (fig1-fig5)
│   └── label_artifacts.py          [TAMAM] etiketleme aracı (GUI)
├── models/
│   ├── scratch_cnn.py         [TAMAM] 5 bloklu CNN, 981.031 parametre (baseline)
│   └── resnet18_transfer.py   [TAMAM] frozen / partial / full (Esra)
├── train.py                   [TAMAM] eğitim döngüsü, AMP, early stopping, --resume
├── evaluate.py                [TAMAM] test metrikleri + 3 tohum özeti
├── explain/
│   ├── gradcam.py             [iskelet] Grad-CAM / Grad-CAM++
│   ├── border_energy.py       [iskelet] kenar enerjisi oranı (nicel)
│   └── artifact_masking.py    [iskelet] B9-4 maskeleme + rastgele kontrol
└── utils/
    ├── seed.py                [TAMAM] tohum sabitleme
    └── metrics.py             [TAMAM] metrikler + aggregate_seeds (Esra)
data/splits/                depoda tutulur (tekrarlanabilirlik)
data/raw/, data/interim/    .gitignore ile dışlanır (lisans + boyut)
experiments/                koşu çıktıları (gitignore)
reports/                    figürler, artefakt etiketleme şablonu
```

## Yol haritası

| # | Adım | Durum |
|---|---|---|
| 1 | Veri indirme + normalleştirme + doğrulama | **tamam** |
| 2 | `lesion_id` bazlı tabakalı bölme (+ sızıntı denetimi, sınıf ağırlıkları) | **tamam** |
| 3 | 224x224 önbellek (en-boy korumalı padding) | **tamam** |
| 4 | Dataset / DataLoader / veri artırma | **tamam** |
| 5 | Sıfırdan CNN mimarisi (baseline, 981.031 parametre) | **tamam** |
| 6 | ResNet-18 transfer (frozen / partial / full) | **tamam** (Esra) |
| 7 | Metrikler + hedef kontrolü (Makro-F1, Dengeli Doğruluk, Melanom Recall) | **tamam** (Esra) |
| 8 | Eğitim döngüsü + test değerlendirmesi (`train.py`, `evaluate.py`) | **tamam** |
| 9 | B9-1..4 ablasyonları, 3 tohumla (koşu sırası) | — |
| 10 | Grad-CAM + kenar enerjisi oranı | — |
| 11 | B9-4 artefakt maskeleme deneyi (+ rastgele kontrol) | — |
| + | Artefakt aday listesi (150 örnek, ortak etiketleme) | **tamam** |

**Başarı ölçütü (B8):** fine-tuned ResNet-18 için test kümesinde
Makro-F1 >= 0,72 · Dengeli Doğruluk >= 0,75 · Melanom Recall >= 0,70.

> Not: Harvard Dataverse kaydında `ISIC2018_Task3_Test_Images.zip` (401 MB) ve
> `ISIC2018_Task3_Test_GroundTruth.tab` da bulunuyor. İstenirse projeye tamamen
> bağımsız, resmî bir dış test kümesi olarak eklenebilir — formda yok, opsiyonel.

## Veri seti, lisans ve atıf

HAM10000 **CC BY-NC 4.0** ile dağıtılır: yalnız akademik ve ticari olmayan
araştırma amaçlı kullanım. Veri seti kamuya açık ve anonimleştirilmiştir, kişisel
hasta kimlik bilgisi içermez. Görüntüler bu depoya **işlenmez**.

1. P. Tschandl, C. Rosendahl, H. Kittler, "The HAM10000 dataset...", *Scientific Data*, 5:180161, 2018.
2. J. K. Winkler ve ark., "Association Between Surgical Skin Markings... Melanoma Recognition", *JAMA Dermatology*, 155(10):1135–1141, 2019.
3. A. Bissoto, M. Fornaciali, E. Valle, S. Avila, "(De)constructing bias on skin lesion datasets", *CVPR Workshops*, 2019.
4. R. R. Selvaraju ve ark., "Grad-CAM: Visual Explanations from Deep Networks...", *ICCV*, 2017.
5. PyTorch & Torchvision — https://pytorch.org · pytorch-grad-cam — https://github.com/jacobgil/pytorch-grad-cam
