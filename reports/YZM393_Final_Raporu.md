# Deri Lezyonu Sınıflandırmasında Transfer Öğrenme ve Grad-CAM ile Artefakt Analizi

**Samsun Üniversitesi · Bilgisayar ve Bilişim Bilimleri Fakültesi · Yazılım Mühendisliği Bölümü**  
**Ders:** YZM393 Yapay Sinir Ağları (2026–2027 Güz Dönemi) — Doç. Dr. Musa Aydın  
**Ekip:** Esra Musul (231118021) · Emre Kaan Şensoy  
**Kod Deposu:** https://github.com/EmreKaanSensoy/YSA-Project

---

## Güncel Ekip Görev Dağılımı

Öneri formunun B2 tablosuna kıyasla uygulama aşamasında yapılan görev paylaşımı aşağıdaki şekilde güncellenmiştir (deney kapsamı, veri bölmesi ve değerlendirme ölçütleri öneriyle birebir aynıdır):

| Üye | Sorumluluk Alanları |
|---|---|
| **Emre Kaan Şensoy** | Veri indirme (`download_ham10000.py`), `lesion_id` bazlı bölme (`make_splits.py`), `reflect` dolgu önbelleği (`preprocess.py`), PyTorch `Dataset`/yükleyiciler (`dataset.py`), eğitim ve değerlendirme altyapısı (`train.py`, `evaluate.py`), sıfırdan CNN baseline (`scratch_cnn.py`, 3 koşu), bağımsız artefakt etiketleme, Rapor §1, §3, §4.1, §4.3, §7 |
| **Esra Musul** | Değerlendirme metrikleri (`metrics.py`), ResNet-18 transfer modeli (`resnet18_transfer.py`, 15 koşu), Grad-CAM/Grad-CAM++ (`gradcam.py`), kenar enerjisi oranı (`border_energy.py`), artefakt maskeleme ve kontrol deneyi (`artifact_masking.py`), bağımsız artefakt etiketleme ve uzlaşı, Rapor Özet, §2, §4.2, §4.4, §5, §6, §8 |

---

## Özet

Bu çalışmada **HAM10000** dermoskopi veri seti (10.015 görüntü, 7.470 lezyon, 7 sınıf) üzerinde hem sınıflandırma başarımı hem de modellerin klinik güvenilirliği açısından **kısa yol öğrenme (shortcut learning)** davranışı incelenmiştir. Veri sızıntısını önlemek amacıyla `lesion_id` düzeyinde tabakalı `%70 / %15 / %15` bölme uygulanmış, en-boy oranını ve kenar geometrisini korumak için siyah dolgu yerine `reflect` dolgu kullanılmıştır. 5 bloklu sıfırdan eğitilen CNN (0,981M parametre) temel karşılaştırma olarak alınmış; ImageNet ön eğitimli **ResNet-18** üzerinde üç aktarım modu (`frozen`, `partial`, `full`), kayıp fonksiyonu (`weighted_ce` vs. `ce`) ve veri artırma (`aug` vs. `noaug`) ablasyonları 3 tohumla (`42, 123, 2026`; toplam 18 koşu) değerlendirilmiştir.

Test kümesinde sıfırdan CNN `0,491 ± 0,017` Makro-F1 elde ederken, kısmi (`partial`) ve tam (`full`) ince ayarlı ResNet-18 modelleri sırasıyla **`0,718 ± 0,024`** ve **`0,725 ± 0,014`** Makro-F1 (`ROC-AUC = 0,965`) skorlarına ulaşarak `≥ 0,72` hedefini yakalamıştır/aşmıştır. Ters frekanslı ağırlıklı kayıp tüm metrikleri iyileştirmiş, veri artırma ise erken aşırı öğrenmeyi önleyerek Makro-F1'de `+0,071` kazanç sağlamıştır. Açıklanabilirlik analizinde Grad-CAM ve Grad-CAM++ ile hesaplanan Kenar Enerjisi Oranı (BER), `resnet18_partial` için medyan `0,472` (`mel` için `0,425`) ile düzgün harita tabanının (`0,644`) belirgin biçimde altında kalmıştır. İki ekip üyesinin bağımsız etiketlediği 150 görüntüde yüksek uyum elde edilmiş (`cetvel κ = 0,846`, `vinyet κ = 0,744`, mürekkep `0/150`), uzlaşılan 11 cetvel örneğinde yapılan kontrollü maskeleme deneyinde ise artefakt maskeleme ile 10× rastgele kontrol maskelemesi arasında anlamlı bir fark bulunmamıştır (Wilcoxon $p > 0,05$; tahmin değişimi `%21,2` vs. `%19,7`). Bulgular, ince ayarlı ResNet-18 modelinin kararlarını kenar cetvellerine değil merkezdeki lezyon morfolojisine dayandırdığını göstermektedir.

---

## 1. Giriş

Deri kanserleri arasında en yüksek ölüm oranına sahip tür olan melanomun erken evrede saptanması, hastanın sağkalım oranını doğrudan belirlemektedir. Dermoskopik görüntülerden otomatik lezyon sınıflandırması yapan evrişimli sinir ağları (CNN) uzman düzeyine yaklaşan doğruluklar bildirse de, iki temel sorun klinik uygulamaya geçişi kısıtlamaktadır: (i) veri setlerindeki şiddetli sınıf dengesizliği ve aynı lezyona ait çoklu çekimlerden doğan **veri sızıntısı** riski, (ii) modellerin lezyonun biyolojik örüntüleri yerine cetvel çizgisi, cerrahi mürekkep işareti veya mercek vinyeti gibi **artefaktlardan kopya çekmesi (kısa yol öğrenme)**.

Bu çalışmanın iki temel amacı vardır:
1. Aynı lezyon düzeyinde sızdırmaz bölme, kayıp fonksiyonu ve veri artırma protokolü altında sıfırdan CNN ile ResNet-18 transfer öğrenme stratejilerini (`frozen`, `partial`, `full`) kontrollü ablasyonlarla karşılaştırmak.
2. Grad-CAM / Grad-CAM++, Kenar Enerjisi Oranı (BER) ve eşleştirilmiş kontrollü artefakt maskeleme deneyiyle modellerin karar dayanaklarını hem niteliksel hem niceliksel olarak sınamak.

---

## 2. Literatür Taraması

Dermoskopi görüntülerinde otomatik deri lezyonu sınıflandırması için standartlaştırılmış kamuya açık veri setlerinin geliştirilmesi kritik rol oynamıştır. **Tschandl vd. (2018)**, çok kaynaklı dermoskopi görüntülerinden oluşan ve 7 yaygın pigmentli deri lezyonu sınıfını kapsayan **HAM10000** veri setini (10.015 görüntü, 7.470 benzersiz lezyon) tanıtarak evrişimli sinir ağlarının bu alandaki eğitim ve değerlendirme süreçleri için temel bir referans sunmuştur.

Derin öğrenme modelleri yüksek doğruluk değerlerine ulaşabilse de klinik güvenilirlik açısından **kısa yol öğrenme** önemli bir risk oluşturmaktadır. **Winkler vd. (2019)**, cerrahi mürekkep işaretlerinin melanom tanısı için eğitilen derin CNN modellerinin tahmin olasılıklarını ve yanlış pozitif oranlarını anlamlı biçimde yanlı etkilediğini göstermiştir. Benzer biçimde **Bissoto vd. (2019)**, deri lezyonu veri setlerindeki artefakt ve çekim koşulları kaynaklı yanlılıkları (*shortcut bias*) inceleyerek modellerin lezyon yerine arka plan veya kenar artefaktlarından yararlanabileceğini ortaya koymuştur (bkz. Geirhos vd., 2020).

Bu yanlılıkların tespiti için gradyan tabanlı açıklanabilirlik yöntemleri yaygın olarak kullanılmaktadır. **Selvaraju vd. (2017)** tarafından önerilen **Grad-CAM**, hedef sınıfa ait gradyanları son evrişim katmanının aktivasyon haritalarıyla ağırlıklandırarak modelin karar verirken odaklandığı bölgeleri görselleştirir. **Chattopadhay vd. (2018)** tarafından geliştirilen **Grad-CAM++** ise pozitif kısmi türev ağırlıklandırması ile daha keskin yerelleştirme sağlamayı amaçlar. Bu çalışmada transfer öğrenme stratejileri ile Grad-CAM / Grad-CAM++ ve kontrollü artefakt maskeleme deneyi bir arada ele alınmaktadır.

---

## 3. Veri Seti ve Ön İşleme

### 3.1 Veri Seti
Çalışmada **HAM10000** veri seti kullanılmıştır (Tschandl vd., 2018; DOI: `10.7910/DVN/DBW86T`, CC BY-NC 4.0). Veri seti Avusturya ve Avustralya kaynaklı **10.015** adet `600×450` RGB dermoskopik görüntüden ve 7 tanı sınıfından oluşur:

| Kod | Tanı | Görüntü | Oran |
|---|---|---:|---:|
| `nv` | Melanositik nevüs | 6.705 | %66,9 |
| `mel` | Melanom | 1.113 | %11,1 |
| `bkl` | Benign keratoz benzeri lezyon | 1.099 | %11,0 |
| `bcc` | Bazal hücreli karsinom | 514 | %5,1 |
| `akiec` | Aktinik keratoz / intraepitelyal karsinom | 327 | %3,3 |
| `vasc` | Vasküler lezyon | 142 | %1,4 |
| `df` | Dermatofibrom | 115 | %1,1 |
| | **Toplam** | **10.015** | **%100** |

En büyük sınıf (`nv`) en küçük sınıftan (`df`) **58 kat** büyüktür. Bu nedenle yalnızca doğruluk (accuracy) yanıltıcıdır; başarı ölçütü olarak **Makro-F1**, **Dengeli Doğruluk** ve **Melanom Recall** birlikte raporlanmıştır.

![Sınıf dağılımı](figures/fig1_sinif_dagilimi.png)

### 3.2 Sızdırmaz Bölme: `lesion_id` Düzeyinde Bölme
10.015 görüntü yalnızca **7.470 ayrı lezyona** aittir; lezyonların %26,2'si birden fazla (2–6) çekime sahiptir. Görüntü düzeyinde rastgele bölme aynı lezyonun farklı açılardaki fotoğraflarını eğitim ve teste dağıtarak veri sızıntısına yol açar. Bu nedenle `src/data/make_splits.py` ile sabit tohum (`seed = 42`) ve LPT sezgiseli kullanılarak lezyon düzeyinde `%70 / %15 / %15` tabakalı bölme yapılmıştır (`no_lesion_overlap: true`):

| Bölme | Görüntü | Oran | Lezyon | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Eğitim | 7.011 | %70,00 | 4.597 | 229 | 360 | 769 | 81 | 779 | 4.693 | 100 |
| Doğrulama | 1.502 | %15,00 | 1.436 | 49 | 77 | 165 | 17 | 167 | 1.006 | 21 |
| Test | 1.502 | %15,00 | 1.437 | 49 | 77 | 165 | 17 | 167 | 1.006 | 21 |

![Lezyon başına görüntü sayısı](figures/fig2_lezyon_basina_goruntu.png)

### 3.3 Ön İşleme, `reflect` Dolgu ve `valid_boxes.csv`
`600×450` (4:3) görüntüleri doğrudan `224×224` boyutuna sıkıştırmak lezyon geometrisini bozar, merkezden kırpmak ise kenardaki cetvel ve vinyet artefaktlarını keser. Bu nedenle görüntüler üst ve alttan 75'er piksel doldurularak `600×600` kareye tamamlanmış ve `224×224`'e indirilmiştir. Sabit siyah dolgu (`constant`) kenarda ortalama **−170,3** parlaklık düşüşü yaratarak yapay vinyet oluşturduğu için, kenar farkı **+0,4** olan `reflect` dolgu seçilmiştir. Dolgu piksellerini BER analizinin dışında tutmak amacıyla her görüntü için gerçek içerik kutusu `(0, 28, 224, 196)` `valid_boxes.csv` dosyasına kaydedilmiş ve ImageNet istatistikleriyle (`mean=[0,485, 0,456, 0,406]`, `std=[0,229, 0,224, 0,225]`) normalizasyon uygulanmıştır.

![Ön işleme adımları](figures/fig5_on_isleme_adimlari.png)

### 3.4 Veri Artırma ve Sınıf Ağırlıkları
Yalnızca eğitim bölmesine `RandomHorizontalFlip(0,5)`, `RandomVerticalFlip(0,5)`, `RandomRotation(±20°)` ve dar tutulan `ColorJitter(0,1 / 0,1 / 0,1 / 0,05)` uygulanmıştır. Ters frekans sınıf ağırlıkları yalnızca eğitim bölmesinden $w_c = N / (K \cdot n_c)$ formülüyle hesaplanmıştır: `nv=0,0462`, `mel=0,2783`, `bkl=0,2819`, `bcc=0,6022`, `akiec=0,9467`, `vasc=2,1680`, `df=2,6766`.

---

## 4. Yöntem

### 4.1 Sıfırdan Eğitilen CNN (Temel Karşılaştırma)
`ScratchCNN`, beş adet `[Conv2d(3×3, padding=1, bias=False) → BatchNorm2d → ReLU → MaxPool2d(2)]` bloğundan (`3→32→64→128→256→256`), ardından Küresel Ortalama Havuzlama (`GAP`), `Dropout(0,4)` ve `Linear(256→7)` katmanlarından oluşur. Toplam **981.031 (~0,981 M)** parametre içerir; GAP hem ezberlemeyi azaltır hem de son bloğun (`features[-1]`, `256×7×7`) uzamsal karşılığını koruyarak Grad-CAM uygulanmasını sağlar.

### 4.2 Transfer Öğrenme (ResNet-18)
ImageNet-1K ön eğitimli **ResNet-18** omurgasının (`ResNet18_Weights.IMAGENET1K_V1`) son katmanı `Linear(512, 7)` ile değiştirilmiştir. Üç dondurma modu karşılaştırılmıştır:
- **`frozen`:** Tüm omurga (`stem`, `layer1`–`layer4`) donuk, yalnız `fc` eğitilir (**3.591** / 11.180.103 parametre, **%0,03**).
- **`partial` (önerilen):** Erken katmanlar (`stem`, `layer1`, `layer2`) dondurulur; `layer3`, `layer4` ve `fc` eğitilir (**10.497.031** / 11.180.103 parametre, **%93,89**).
- **`full`:** Tüm katmanlar ince ayara açıktır (**11.180.103** / 11.180.103 parametre, **%100,00**).

Donuk aşamalardaki `BatchNorm2d` katmanları `ResNet18Transfer.train()` override edilerek `eval()` modunda tutulmuştur; böylece ImageNet istatistiklerinin bozulması önlenmiştir.

### 4.3 Eğitim Ayarları ve Test Disiplini
Tüm 18 koşu `src/train.py` ile çalıştırılmıştır: **AdamW** (`weight_decay = 1e-4`), öğrenme oranı sıfırdan CNN için `1e-3` ve ResNet-18 için `1e-4`, `CosineAnnealingLR(T_max=30)`, `batch_size = 32`, CUDA AMP ve **30 epoch tam kosinüs programı**. İlk turda açık olan erken durdurma (`patience=6`), koşuları LR sıfıra inmeden kestiği ve tohum sapmasını yapay biçimde artırdığı (ör. `s42` 26. epoch'ta tepe yaparken `s123/s2026` 19/17. epoch'ta kesildiği) için doğrulama eğrilerine dayanılarak kapatılmış, tüm 18 koşuda en iyi doğrulama Makro-F1 ağırlığı (`best.pth`) kaydedilmiştir. Tekrar tohumları (`42, 123, 2026`) yalnızca ağırlık başlatma ve mini-yığın sırasını değiştirir; bölme sabittir (`split.seed=42`). Test kümesi her koşu için **yalnızca bir kez** değerlendirilmiştir.

### 4.4 Açıklanabilirlik ve Kısa Yol Öğrenme Yöntemi
- **Grad-CAM & Grad-CAM++:** ResNet-18 için `layer4`, sıfırdan CNN için `features[-1]` hedeflenmiştir. Varsayılan hedef tahmin edilen sınıftır; kaçırılan melanomlarda ek olarak `mel` hedefiyle ikinci harita üretilmiştir.
- **Kenar Enerjisi Oranı (BER):** `valid_boxes.csv` içindeki geçerli kutunun ($V$) her kenarından %20 kalınlığındaki dış şeritte ($B$) $\text{BER} = \sum_B \text{CAM} / \sum_V \text{CAM}$ hesaplanır (düzgün harita tabanı: **0,644**). Grup farkları iki yönlü **Mann-Whitney U** ve **rank-biserial** etki büyüklüğüyle sınanır.
- **Bağımsız Etiketleme ve Maskeleme (B9-4):** 150 rastgele test görüntüsü iki üye tarafından bağımsız etiketlenip Cohen $\kappa$ hesaplanmıştır. Uzlaşılan 11 cetvel örneğinde orijinal görüntü, artefakt maskeli görüntü (normalize uzayda `0` = ImageNet ortalaması) ve aynı boyutta geçerli alan içinde IoU=0, merkez dışı (`%40×%40` merkez varsayımı) 10 rastgele kontrol kutusu ortalaması karşılaştırılmış, istatistiksel anlamlılık eşleştirilmiş **Wilcoxon işaretli sıra testi** ile ölçülmüştür.

---

## 5. Deney Sonuçları ve Ablasyon Çalışmaları

### 5.1 Deney 1 — Mimari ve Transfer Öğrenme Karşılaştırması

| Model / Koşu | Makro-F1 | Dengeli Doğruluk | Melanom Recall | Makro ROC-AUC |
|---|---:|---:|---:|---:|
| `scratch_wce_aug` (baseline) | 0,491 ± 0,017 | 0,558 ± 0,024 | 0,451 ± 0,030 | 0,920 ± 0,004 |
| `resnet18_frozen_wce_aug` | 0,333 ± 0,007 | 0,472 ± 0,002 | 0,575 ± 0,063 | 0,837 ± 0,003 |
| `resnet18_partial_wce_aug` | 0,718 ± 0,024 | 0,691 ± 0,027 | 0,479 ± 0,051 | 0,958 ± 0,001 |
| `resnet18_full_wce_aug` | **0,725 ± 0,014 ✓** | **0,696 ± 0,016** | 0,539 ± 0,026 | **0,965 ± 0,006** |

| Model | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scratch_wce_aug` | 0,592 ± 0,089 | 0,351 ± 0,045 | 0,430 ± 0,026 | 0,431 ± 0,122 | 0,451 ± 0,030 | 0,886 ± 0,014 | 0,762 ± 0,048 |
| `resnet18_frozen_wce_aug` | 0,204 ± 0,074 | 0,701 ± 0,079 | 0,240 ± 0,031 | 0,392 ± 0,034 | **0,575 ± 0,063** | 0,604 ± 0,010 | 0,587 ± 0,027 |
| `resnet18_partial_wce_aug` | 0,571 ± 0,041 | **0,758 ± 0,042** | 0,655 ± 0,010 | 0,608 ± 0,090 | 0,479 ± 0,051 | **0,974 ± 0,007** | 0,794 ± 0,073 |
| `resnet18_full_wce_aug` | 0,497 ± 0,105 | **0,758 ± 0,061** | **0,657 ± 0,013** | **0,647 ± 0,000** | 0,539 ± 0,026 | 0,969 ± 0,002 | **0,810 ± 0,048** |

- `frozen` modu (`0,333`) ImageNet özelliklerinin dermoskopiye ince ayar olmadan aktarılamaması nedeniyle sıfırdan CNN'in bile altında kalmıştır (`nv` duyarlılığı `0,604`).
- `partial` (`0,718 ± 0,024`) ve `full` (`0,725 ± 0,014 ✓`) sıfırdan CNN'e göre **+0,227 – +0,234** Makro-F1 artışı sağlamış ve `full` modeli `≥ 0,72` hedefini karşılamıştır.

![Deney 1 doğrulama eğrileri](figures/exp1_val_macro_f1_curves.png)

### 5.2 Deney 2 — Sınıf Dengesizliği Ablasyonu (`ce` vs. `weighted_ce`)

| Kayıp Fonksiyonu (`resnet18_partial`) | Makro-F1 | Dengeli Doğruluk | Melanom Recall | `df` Recall | `vasc` Recall | `akiec` Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standart Cross-Entropy (`ce`) | 0,696 ± 0,015 | 0,656 ± 0,005 | 0,453 ± 0,015 | 0,569 ± 0,090 | 0,762 ± 0,048 | 0,442 ± 0,103 | 0,847 ± 0,003 |
| Ağırlıklı Cross-Entropy (`weighted_ce`) | **0,718 ± 0,024** | **0,691 ± 0,027** | **0,479 ± 0,051** | **0,608 ± 0,090** | **0,794 ± 0,073** | **0,571 ± 0,041** | **0,853 ± 0,005** |

Ters frekanslı ağırlıklı kayıp hem tüm azınlık sınıflarında (`akiec` +0,129, `df` +0,039, `vasc` +0,032, `mel` +0,026) hem de genel doğrulukta (`0,847 → 0,853`) üstünlük sağlamıştır.

### 5.3 Deney 3 — Veri Artırma Ablasyonu (`noaug` vs. `aug`)

| Veri Artırma (`resnet18_partial`, `weighted_ce`) | Makro-F1 | Dengeli Doğruluk | Melanom Recall | Makro ROC-AUC |
|---|---:|---:|---:|---:|
| Artırma Yok (`noaug`) | 0,647 ± 0,008 | 0,621 ± 0,007 | 0,471 ± 0,069 | 0,952 ± 0,002 |
| Artırma Var (`aug`) | **0,718 ± 0,024** | **0,691 ± 0,027** | **0,479 ± 0,051** | **0,958 ± 0,001** |

Veri artırmayı kaldırmak Makro-F1'i **-0,071** düşürmüştür; artırmasız modelde eğitim kaybı 6. epoch'ta `0,02` altına düşüp sıfırlanırken doğrulama kaybı `~0,75`'e tırmanarak erken aşırı öğrenme göstermiştir.

![Deney 3 kayıp eğrileri](figures/exp3_aug_loss_curves.png)

---

## 6. Açıklanabilirlik ve Kısa Yol Öğrenme Bulguları

### 6.1 Grad-CAM / Grad-CAM++ Nitel Analiz
- **Doğru melanom (`correct_mel`):** `ISIC_0026360`, `ISIC_0030798`, `ISIC_0032892`, `ISIC_0034216`, `ISIC_0032970` örneklerinde ResNet-18 aktivasyonu tam lezyon merkezindedir (`BER = 0,38–0,47`).
- **Kaçırılan melanom (`missed_mel_fn`):** `ISIC_0025394`, `ISIC_0032509`, `ISIC_0030759` örneklerinde odak yine lezyon üzerindedir (`BER = 0,40–0,56`); yanlış negatifler artefakttan değil morfolojik benzerlikten kaynaklanmaktadır.
- **Yanlış pozitif (`nv_as_mel_fp`) ve artefaktlar:** Alt kısmında büyük çift cetvel bulunan `ISIC_0026432` görüntüsünde ResNet-18 cetveli yok sayıp merkezdeki nevüse odaklanmıştır (`BER = 0,35`). Buna karşın `ISIC_0025781` ve `ISIC_0025926` cetvel örneklerinde **sıfırdan CNN** kenar artefaktlarına kayarken (`BER = 0,84` ve `0,68`), **ResNet-18** odağı merkezde korumuştur (`BER = 0,52` ve `0,41`).

### 6.2 Kenar Enerjisi Oranı (BER) Analizi

| Karşılaştırma Grubu | $n_A$ / $n_B$ | Medyan BER (IQR) — A | Medyan BER (IQR) — B | Mann-Whitney $p$ | Rank-Biserial $r$ |
|---|---:|---:|---:|---:|---:|
| `resnet18_partial` vs. `scratch` (Grad-CAM) | 4.506 / 4.506 | 0,472 (0,422–0,513) | 0,466 (0,379–0,553) | 0,738 | +0,004 |
| Doğru vs. Yanlış (`resnet18_partial`) | 3.846 / 660 | 0,476 (0,430–0,514) | 0,437 (0,376–0,499) | $1{,}00 \times 10^{-21}$ | +0,233 |
| `mel` vs. `nv` (`resnet18_partial`) | 501 / 3.018 | 0,425 (0,373–0,483) | 0,486 (0,451–0,520) | $3{,}34 \times 10^{-54}$ | -0,432 |
| Artefaktlı vs. Diğer (`resnet18_partial`) | 39 / 4.467 | 0,450 (0,408–0,511) | 0,472 (0,423–0,513) | 0,247 | -0,108 |
| `gradcam` vs. `gradcampp` (`resnet18_partial`) | 4.506 / 4.506 | 0,472 (0,422–0,513) | 0,476 (0,434–0,511) | 0,0021 | -0,037 |

Tüm gruplarda medyan BER (`0,425–0,486`), düzgün harita tabanı olan **`0,644`'ün altındadır**; artefaktlı ve temiz görüntüler arasında anlamlı bir fark gözlenmemiştir ($p = 0,247$).

![BER kutu grafiği](figures/ber_boxplot.png)

### 6.3 Etiketleyici Uyumu ve Maskeleme Deneyi

| Artefakt Türü | n | Cohen $\kappa$ | Yüzde Uyum | 2×2 Sayım (00 / 01 / 10 / 11) |
|---|---:|---:|---:|---|
| Cetvel (`has_ruler`) | 150 | **0,846** | %98,0 | 138 / 2 / 1 / 9 |
| Mürekkep (`has_ink_marking`) | 150 | NaN *(sıfır varyans)* | %100,0 | 150 / 0 / 0 / 0 |
| Yoğun Vinyet (`has_dense_vignette`) | 150 | **0,744** | %98,7 | 145 / 0 / 2 / 3 |

Anlaşmazlıkların çözümü sonrası 11 cetvel ve 3 vinyet uzlaşılmıştır. 11 cetvel × 3 tohum (`33` değerlendirme; `ISIC_0025781`'de büyük kutu nedeniyle rastgele kutu yerleşemediğinden Wilcoxon 10 görüntü üzerinden hesaplanmıştır):

| Ölçüt | Artefakt Medyan (IQR) | Rastgele Medyan (IQR) | Wilcoxon $p$ | Rank-Biserial $r$ |
|---|---:|---:|---:|---:|
| `abs(Δp_true)` | 0,054 (0,122) | 0,021 (0,040) | 0,4316 | +0,309 |
| `ΔBER` | -0,001 (0,014) | 0,006 (0,011) | 0,1309 | -0,564 |
| Tepe kayması (px) | 0,333 (20,349) | 12,107 (9,123) | 0,0645 | -0,673 |

- **Tahmin değişimi (flip):** Artefakt maskelemede **7/33 (%21,2)**, rastgele kontrolde **%19,7**. ($n = 11$; sonuçlar gösterge niteliğindedir.)
- `ISIC_0025926` ve `ISIC_0031016` örneklerinde cetvel kapatıldığında gerçek sınıf olasılığının düşmek yerine *arttığı* (`0,31 → 0,85` ve `0,62 → 0,86`), Grad-CAM odağının ise lezyonda sabit kaldığı görülmüştür.

![Maskeleme eşleştirilmiş grafik](figures/masking_paired.png)
![Maskeleme nitel paneli](figures/masking_panel.png)

---

## 7. Sınırlılıklar

1. **Tek veri seti, dar popülasyon:** Yalnızca HAM10000 (Avusturya ve Avustralya, ağırlıklı açık ten) kullanılmıştır; harici doğrulama yapılmamıştır.
2. **Azınlık sınıflarında varyans:** Test kümesinde `df` 17, `vasc` 21 görüntüdür; tek görüntülük değişim sırasıyla 5,9 ve 4,8 puan oynama yaratır.
3. **Artefakt yaygınlığı ve küçük örneklem:** 150 görüntüde cetvel 11, vinyet 3, mürekkep 0 çıkmıştır (mürekkep işaretlerinin HAM10000'deki yokluğu nedeniyle Winkler vd. 2019 etkisi sınanamamıştır). Maskeleme deneyi 11 örnekle sınırlıdır.
4. **Döndürme köşeleri, Grad-CAM çözünürlüğü ve nedensellik:** ±20° döndürme siyah üçgen köşeler bırakır; Grad-CAM `7×7` haritadan `224×224`'e büyütülür; BER ilişkiseldir ve üstveri (yaş, cinsiyet, yerleşim) kullanılmamıştır.

---

## 8. Genel Sonuç

- **Hedefler:** `Makro-F1 ≥ 0,72` hedefi `resnet18_full_wce_aug` (`0,725 ± 0,014 ✓`) ile karşılanmış, `partial` (`0,718 ± 0,024`) sınıra yaklaşmıştır. `Dengeli Doğruluk ≥ 0,75` (`0,696`) ve `Melanom Recall ≥ 0,70` (`0,539` / `frozen` `0,575`) hedefleri aşılamamıştır.
- **Ana Bulgu:** İnce ayarlı ResNet-18 sıfırdan CNN'e kıyasla çok büyük genelleme artışı sağlamış; BER (`0,472 < 0,644`) ve maskeleme deneyi ($p > 0,05$) modelin kararlarını kenar cetvellerine değil lezyona dayandırdığını ortaya koymuştur.
- **Gelecek Çalışma:** Melanom duyarlılığını artırmak için odak kaybı (*Focal Loss*) veya klinik maliyet duyarlı eşikleme; mürekkep artefaktlarını sınamak için ISIC 2019/2020 üzerinde harici doğrulama önerilir.

---

## 9. Donanım, Tekrarlanabilirlik ve Akademik Dürüstlük Beyanı

- **Ortam ve Donanım:** Python 3.11 / 3.13, PyTorch ≥ 2.1 (`torch 2.14.1+cu130` Colab üzerinde), `torchvision`, `scikit-learn`, `scipy`, `pytorch-grad-cam`. Eğitimler Google Colab **NVIDIA Tesla T4 (15 GB VRAM)** GPU'sunda, `set_seed(seed)` ve sabit bölme (`split.seed=42`) ile çalıştırılmıştır.
- **Akademik Dürüstlük ve Yapay Zekâ Kullanım Beyanı:** Tüm mimari, eğitim, değerlendirme ve XAI kodları ekip tarafından yazılmış ve test edilmiştir; kodlama düzenlemeleri, hata ayıklama ve rapor taslağı yazımı süreçlerinde yapay zekâ kodlama asistanlarından (Claude / Gemini) yararlanılmış, tüm deneysel çıktılar ve yorumlar ekip tarafından doğrulanmıştır.

---

## Kaynakça

- Bissoto, A., Fornaciali, M., Valle, E., & Avila, S. (2019). (De)constructing bias on skin lesion datasets. *IEEE/CVF CVPR Workshops*.
- Chattopadhay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018). Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks. *IEEE WACV*, pp. 839–847.
- Codella, N., vd. (2019). Skin lesion analysis toward melanoma detection 2018: A challenge hosted by ISIC. *arXiv:1902.03368*.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
- Deng, J., vd. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*.
- Geirhos, R., vd. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *ICLR*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*.
- Selvaraju, R. R., vd. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.
- Winkler, J. K., vd. (2019). Association between surgical skin markings in dermoscopic images and diagnostic performance of a deep learning CNN for melanoma recognition. *JAMA Dermatology*, 155(10), 1135–1141.
