# YZM393 Final Raporu — Esra Musul Bölümleri

> **Durum:** Tüm deneyler (15 ResNet-18 + 3 Sıfırdan CNN = 18 koşu), Grad-CAM / BER ve artefakt maskeleme analizleri tamamlanarak gerçek test çıktılarıyla doldurulmuştur.
>
> **Veri kaynakları:** `reports/results_summary.json`, `reports/results_summary.md`, `reports/ber.csv`, `reports/artifact_kappa.csv`, `reports/artifact_consensus.csv`, `reports/masking_summary.md`, `reports/runs/*/history.csv`.

---

## 2. Literatür Taraması

Dermoskopi görüntülerinde otomatik deri lezyonu sınıflandırması, özellikle melanomun erken tanısı açısından klinik karar destek sistemlerinin temel araştırma alanlarından biridir. Bu alanda standartlaştırılmış ve kamuya açık kıyaslama veri setlerinin geliştirilmesi büyük önem taşımaktadır. **Tschandl vd. (2018)**, çok kaynaklı dermoskopi görüntülerinden oluşan ve 7 yaygın pigmentli deri lezyonu sınıfını kapsayan **HAM10000** veri setini (10.015 görüntü, 7.470 benzersiz lezyon) tanıtarak evrişimli sinir ağlarının (CNN) bu alandaki eğitim ve değerlendirme süreçleri için temel bir referans sunmuştur.

Derin öğrenme modelleri dermoskopi sınıflandırmasında yüksek doğruluk değerlerine ulaşabilse de, klinik güvenilirlik açısından **kısa yol öğrenme (shortcut learning)** önemli bir risk oluşturmaktadır. **Winkler vd. (2019)**, dermoskopi görüntülerinde sıkça rastlanan cerrahi mürekkep işaretlerinin (*skin markings*), melanom tanısı için eğitilen bir derin CNN modelinin tahmin olasılıklarını ve yanlış pozitif oranlarını anlamlı biçimde yanlı etkilediğini göstermiştir. Benzer biçimde **Bissoto vd. (2019)**, deri lezyonu veri setlerindeki artefakt ve çekim koşulları kaynaklı yanlılıkları (*shortcut bias*) inceleyerek, modellerin lezyonun kendisi yerine arka plan veya kenar artefaktlarından yararlanarak yüksek skor elde edebileceğini ortaya koymuştur.

Bu tür yanlılıkların tespiti için gradyan tabanlı açıklanabilirlik (XAI) yöntemleri yaygın olarak kullanılmaktadır. **Selvaraju vd. (2017)** tarafından önerilen **Grad-CAM**, hedef sınıfa ait gradyanları son evrişim katmanının aktivasyon haritalarıyla ağırlıklandırarak modelin karar verirken görüntünün hangi bölgelerine odaklandığını görselleştirir. **Chattopadhay vd. (2018)** tarafından geliştirilen **Grad-CAM++** ise piksel düzeyinde pozitif kısmi türev ağırlıklandırması kullanarak, özellikle birden fazla odak bölgesi içeren veya parçalı yapılarda daha keskin yerelleştirme sağlamayı amaçlar. Bu çalışmada hem transfer öğrenme stratejileri sistematik olarak karşılaştırılmakta hem de Grad-CAM / Grad-CAM++ ve kontrollü artefakt maskeleme deneyiyle kısa yol öğrenme niceliksel olarak incelenmektedir.

---

## 4.2 Transfer Öğrenme (ResNet-18)

Ön eğitimli model olarak ImageNet-1K üzerinde eğitilmiş **ResNet-18** omurgası (`torchvision.models.resnet18`, `ResNet18_Weights.IMAGENET1K_V1`) kullanılmıştır. Son tam bağlantılı katman (`fc`), HAM10000'deki 7 sınıfı (`akiec, bcc, bkl, df, mel, nv, vasc`) tahmin edecek şekilde `Linear(512, 7)` ile değiştirilmiştir.

Katman dondurma (freezing) stratejisinin etkisini ölçmek amacıyla üç farklı mod tanımlanmıştır:
1. **`frozen`:** Tüm omurga (`stem`, `layer1`–`layer4`) dondurulur, yalnızca yeni eklenen `fc` sınıflandırıcı başlığı eğitilir.
2. **`partial` (önerilen):** Erken katmanlar (`stem`: `conv1`, `bn1` ile `layer1` ve `layer2`) genel kenar ve doku özniteliklerini koruduğu için dondurulur; dermoskopiye özgü yüksek seviye örüntüleri öğrenmek üzere `layer3`, `layer4` ve `fc` ince ayara (fine-tuning) açılır.
3. **`full`:** Hiçbir katman dondurulmaz, ağın tamamı ince ayarla güncellenir.

Donuk katmanlardaki `BatchNorm2d` katmanları, eğitim sırasında `model.train()` çağrılsa dahi `eval()` modunda tutulmuştur (`ResNet18Transfer.train()` override edilerek). Bunun gerekçesi, ağırlıkları donuk olan bir katmanda `running_mean` ve `running_var` istatistiklerinin yeni veri dağılımıyla güncellenmesinin ImageNet'ten aktarılan öznitelik ölçeklerini bozmasını önlemektir.

Tüm ResNet-18 ince ayar koşularında **AdamW** optimizasyon algoritması (`weight_decay = 1e-4`), başlangıç öğrenme oranı **`lr = 1e-4`**, `CosineAnnealingLR` öğrenme oranı planlayıcısı, `batch_size = 32` ve 30 epoch tam kosinüs programı (erken durdurma kapalı; en iyi doğrulama Makro-F1 ağırlığı `best.pth` olarak kaydedilir) kullanılmıştır.

| Mod | Donuk Aşamalar | Eğitilebilir Parametre | Toplam Parametre | Eğitilebilir Oran |
|---|---|---:|---:|---:|
| `frozen` | `stem, layer1, layer2, layer3, layer4` | 3.591 | 11.180.103 | %0,03 |
| `partial` | `stem, layer1, layer2` | 10.497.031 | 11.180.103 | %93,89 |
| `full` | Yok | 11.180.103 | 11.180.103 | %100,00 |

---

## 4.4 Açıklanabilirlik ve Kısa Yol Öğrenme (Artefakt) Yöntemi

### Grad-CAM ve Grad-CAM++
Model kararlarının uzamsal olarak yorumlanması için **Grad-CAM** ve **Grad-CAM++** yöntemleri uygulanmıştır. Hedef evrişim katmanı ResNet-18 için `layer4`, sıfırdan CNN için son evrişim bloğudur. Her test görüntüsü için varsayılan hedef sınıf modelin tahmin ettiği sınıftır; ayrıca melanomu kaçırılan örneklerde (*false negative*, $y_{\text{true}} = \text{mel}, y_{\text{pred}} \neq \text{mel}$) modelin melanom sınıfı için nereye baktığını incelemek üzere ek bir `mel` hedefli ısı haritası üretilmiştir.

### Kenar Enerjisi Oranı (Border Energy Ratio, BER)
Isı haritasının merkeze (lezyon) mi yoksa kenardaki artefaktlara mı odaklandığını niceliksel olarak ölçmek için **Kenar Enerjisi Oranı (BER)** tanımlanmıştır. Ön işleme aşamasında `reflect` dolgu (padding) uygulandığından, dolgu pikselleri analize dâhil edilmez; tüm hesaplama `valid_boxes.csv` dosyasındaki geçerli görüntü kutusu $V = (x_0, y_0, x_1, y_1)$ içinde yapılır (600×450 görüntülerde $0, 28, 224, 196$). Kenar şeridi $B \subset V$, geçerli kutunun her kenarından içeri doğru genişlik ve yüksekliğin %20'si kalınlığındaki dış çerçevedir:

$$\text{BER} = \frac{\sum_{(i,j) \in B} \text{CAM}(i,j)}{\sum_{(i,j) \in V} \text{CAM}(i,j)}$$

Düzgün dağılımlı (uniform) bir ısı haritası için beklenen taban değer dikdörtgen geçerli kutu üzerinde **0,644** (`0,6439`, tam kare kutuda $1 - 0{,}6^2 = 0{,}64$) olarak ölçülmüştür. $\text{BER} > 0{,}644$ değerleri modelin kenar bölgesine orantısız odaklandığına işaret eder. Gruplar arası karşılaştırmalarda medyan ve çeyrekler arası aralık (IQR) ile iki yönlü **Mann-Whitney U** testi ve **rank-biserial** etki büyüklüğü kullanılır.

### Bağımsız Artefakt Etiketleme ve Maskeleme Deneyi (B9-4)
Test kümesinden sabit tohumla (`seed = 42`) seçilen $n = 150$ aday görüntü iki ekip üyesi tarafından birbirinden bağımsız olarak cetvel (`has_ruler`), mürekkep işareti (`has_ink_marking`) ve yoğun kenar vinyeti (`has_dense_vignette`) açısından etiketlenmiştir. Etiketleyici uyumu her artefakt türü için **Cohen $\kappa$** katsayısı ve yüzde uyum ile ölçülmüştür. Bu alt örneklemde hiç mürekkep işareti bulunmadığından (HAM10000'in doğal dağılımıyla uyumlu olarak 0/150) ve vinyet kutusuz tanımlandığından, kutu maskeleme deneyi uzlaşılan **cetvel** artefaktları ($n = 11$) üzerinden yürütülmüştür (vinyet örnekleri BER grubunda ayrıca değerlendirilmiştir).

Maskeleme deneyinde her örnek üç koşulda değerlendirilmiştir (Grad-CAM hedef sınıfı her üç koşulda orijinal tahmin sınıfıdır):
1. **Orijinal görüntü**
2. **Artefakt maskeli görüntü:** Uzlaşılan artefakt kutusu normalize uzayda `0` değeriyle (ImageNet ortalama rengi) doldurulur.
3. **Rastgele kontrol maskeli görüntü:** Aynı genişlik ve yükseklikte, tamamen geçerli alan içinde kalan, artefakt kutusuyla kesişmeyen ($\text{IoU} = 0$) ve lezyon merkezini kapatmayan 10 rastgele kutu denenerek ortalaması alınır. *Varsayım:* HAM10000'de piksel düzeyinde lezyon maskesi bulunmadığından, lezyon merkezi geçerli alanın ortadaki $\%40 \times \%40$'lık bölgesi olarak tanımlanmıştır.

Artefakt ve rastgele kontrol koşulları; $|\Delta p_{\text{true}}|$, $\Delta\text{BER}$ ve Grad-CAM tepe noktası kayması (piksel) ölçütleri üzerinden eşleştirilmiş **Wilcoxon işaretli sıra testi** ve eşleştirilmiş **rank-biserial** etki büyüklüğü ile karşılaştırılmıştır.

---

## 5.1 Deney 1 — Mimari ve Transfer Öğrenme Karşılaştırması

Bütün deneyler aynı `lesion_id` tabakalı bölmesi üzerinde 3 eğitim tohumuyla (`42, 123, 2026`) tekrarlanmıştır.

**Tablo 5.1 — Deney 1 Ana Sonuçları (Test Kümesi, Ortalama ± Std, n = 3)**

| Model / Koşu | Makro-F1 | Dengeli Doğruluk | Melanom Recall | Makro ROC-AUC |
|---|---:|---:|---:|---:|
| `scratch_wce_aug` (baseline) | 0,491 ± 0,017 | 0,558 ± 0,024 | 0,451 ± 0,030 | 0,920 ± 0,004 |
| `resnet18_frozen_wce_aug` | 0,333 ± 0,007 | 0,472 ± 0,002 | 0,575 ± 0,063 | 0,837 ± 0,003 |
| `resnet18_partial_wce_aug` | 0,718 ± 0,024 | 0,691 ± 0,027 | 0,479 ± 0,051 | 0,958 ± 0,001 |
| `resnet18_full_wce_aug` | **0,725 ± 0,014 ✓** | **0,696 ± 0,016** | 0,539 ± 0,026 | **0,965 ± 0,006** |

*(`✓` öneri formundaki Makro-F1 ≥ 0,72 hedefini karşılayan sonucu gösterir.)*

**Tablo 5.2 — Deney 1 Sınıf Bazında Duyarlılık (Recall) Değerleri (Ortalama ± Std)**

| Model | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `scratch_wce_aug` | 0,592 ± 0,089 | 0,351 ± 0,045 | 0,430 ± 0,026 | 0,431 ± 0,122 | 0,451 ± 0,030 | 0,886 ± 0,014 | 0,762 ± 0,048 |
| `resnet18_frozen_wce_aug` | 0,204 ± 0,074 | 0,701 ± 0,079 | 0,240 ± 0,031 | 0,392 ± 0,034 | **0,575 ± 0,063** | 0,604 ± 0,010 | 0,587 ± 0,027 |
| `resnet18_partial_wce_aug` | 0,571 ± 0,041 | **0,758 ± 0,042** | 0,655 ± 0,010 | 0,608 ± 0,090 | 0,479 ± 0,051 | **0,974 ± 0,007** | 0,794 ± 0,073 |
| `resnet18_full_wce_aug` | 0,497 ± 0,105 | **0,758 ± 0,061** | **0,657 ± 0,013** | **0,647 ± 0,000** | 0,539 ± 0,026 | 0,969 ± 0,002 | **0,810 ± 0,048** |

**Yorum:**
1. **Dondurulmuş omurga (`frozen`) neden düşük kaldı?** Yalnızca son doğrusal katmanın eğitilmesi Makro-F1'de `0,333` ile sıfırdan CNN'in (`0,491`) bile gerisinde kalmıştır. ImageNet üzerindeki doğal nesne öznitelikleri, ince ayar yapılmadan dermoskopik pigment ağı ve vasküler örüntüleri ayırmak için yeterli değildir; `frozen` modelinde melanom recall `0,575` görünse de `nv` duyarlılığı `0,604`'e düşmüş (genel doğruluk `0,550`), yani aşırı yanlış pozitif üretilmiştir.
2. **İnce ayarın etkisi (`partial` ve `full`):** `layer3–4` katmanlarının açılması (`partial`) Makro-F1'i sıfırdan CNN'e göre **+0,227** artırarak `0,718 ± 0,024` düzeyine çıkarmıştır (`ROC-AUC = 0,958`). Tüm katmanların açıldığı `full` modunda ise Makro-F1 **`0,725 ± 0,014 ✓`** ile belirlenen hedef eşiği (`0,72`) aşmış ve `ROC-AUC = 0,965` değerine ulaşmıştır (`reports/figures/exp1_val_macro_f1_curves.png`).
3. **Melanom duyarlılığı neden `0,70` hedefinin altında kaldı?** `weighted_ce` ters frekans ağırlıklandırması çok nadir sınıflara (`df = 2,677`, `vasc = 2,168`) yüksek ağırlık verirken, `mel` (`0,278`) ağırlığı nispeten ılımlı kalmaktadır; ayrıca test kümesindeki `mel` ve `nv`/`bkl` arasındaki morfolojik örtüşme nedeniyle hatalar ağırlıklı olarak `mel → nv` yönünde gerçekleşmiştir (`reports/runs/resnet18_full_wce_aug_s42/confusion_test.png`).

---

## 5.2 Deney 2 — Sınıf Dengesizliği Ablasyonu (Kayıp Fonksiyonu)

Kısmi ince ayarlı `resnet18_partial` mimarisi üzerinde standart çapraz entropi (`ce`) ile ters sınıf frekansına göre ağırlıklandırılmış çapraz entropi (`weighted_ce`) karşılaştırılmıştır.

**Tablo 5.3 — Deney 2 Kayıp Fonksiyonu Ablasyonu (Test Kümesi, Ortalama ± Std, n = 3)**

| Kayıp Fonksiyonu (`resnet18_partial`) | Makro-F1 | Dengeli Doğruluk | Melanom Recall | `df` Recall | `vasc` Recall | `akiec` Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standart Cross-Entropy (`ce`) | 0,696 ± 0,015 | 0,656 ± 0,005 | 0,453 ± 0,015 | 0,569 ± 0,090 | 0,762 ± 0,048 | 0,442 ± 0,103 | 0,847 ± 0,003 |
| Ağırlıklı Cross-Entropy (`weighted_ce`) | **0,718 ± 0,024** | **0,691 ± 0,027** | **0,479 ± 0,051** | **0,608 ± 0,090** | **0,794 ± 0,073** | **0,571 ± 0,041** | **0,853 ± 0,005** |

**Yorum:** Ters frekans ağırlıklandırması azınlık sınıflarının tamamında belirgin artış sağlamıştır (`akiec` +0,129, `df` +0,039, `vasc` +0,032, `mel` +0,026). Dikkat çekici biçimde, ağırlıklı kayıp yalnızca Makro-F1 (`+0,022`) ve Dengeli Doğruluk (`+0,035`) değerlerini değil, genel doğruluğu (`0,847 → 0,853`) da koruyarak/artırarak dengesiz veri setlerinde `weighted_ce` kullanımının açık üstünlüğünü doğrulamıştır.

---

## 5.3 Deney 3 — Veri Artırma Ablasyonu

Kısmi ince ayarlı `resnet18_partial` (`weighted_ce`) modeli veri artırma olmadan (`noaug`) ve geometrik + renk artırmasıyla (`aug`) eğitilmiştir.

**Tablo 5.4 — Deney 3 Veri Artırma Ablasyonu (Test Kümesi, Ortalama ± Std, n = 3)**

| Veri Artırma (`resnet18_partial`, `weighted_ce`) | Makro-F1 | Dengeli Doğruluk | Melanom Recall | Makro ROC-AUC |
|---|---:|---:|---:|---:|
| Artırma Yok (`noaug`) | 0,647 ± 0,008 | 0,621 ± 0,007 | 0,471 ± 0,069 | 0,952 ± 0,002 |
| Artırma Var (`aug`) | **0,718 ± 0,024** | **0,691 ± 0,027** | **0,479 ± 0,051** | **0,958 ± 0,001** |

**Yorum:** Veri artırmanın kaldırılması test Makro-F1 skorunu **-0,071**, Dengeli Doğruluğu ise **-0,070** düşürmüştür. Eğitim eğrileri (`reports/figures/exp3_aug_loss_curves.png`) aşırı öğrenmenin mekanizmasını açıkça göstermektedir: artırmasız modelde eğitim kaybı daha 6. epoch'ta `0,02` düzeyine inip sıfırlanırken doğrulama kaybı `~0,75` bandına tırmanmış (en iyi doğrulama epoch'ları tohum 42 ve 123'te sırasıyla 9 ve 3 olmuştur); buna karşın veri artırmalı model 30 epoch boyunca düzenli genelleme yaparak doğrulama kaybını `~0,55` civarında tutmuştur.

---

## 6.1 Grad-CAM / Grad-CAM++ Nitel Analiz

Seed 42 modelleri (`resnet18_partial_wce_aug_s42` ve `scratch_wce_aug_s42`) üzerinde sabit seçim kuralıyla 4 grup panel üretilmiştir (`reports/figures/gradcam_*`).

1. **(a) Doğru melanom örnekleri (`correct_mel`):** ResNet-18 `partial` modeli (`ISIC_0026360`, `ISIC_0030798`, `ISIC_0032892`, `ISIC_0034216`, `ISIC_0032970`; tümü $p=1{,}00$) yüksek aktivasyonu doğrudan merkezdeki pigmentli lezyon gövdesine yoğunlaştırmaktadır (`BER = 0,38–0,47`).
2. **(b) Kaçırılan melanomlar (`missed_mel_fn`):** `ISIC_0025394`, `ISIC_0028126`, `ISIC_0032509`, `ISIC_0026438` (`mel → nv`) ve `ISIC_0030759` (`mel → bkl`) örneklerinde ResNet-18'in yine arka plan yerine lezyon bölgesine (`BER = 0,40–0,56`) baktığı görülmektedir. Bu durum yanlış negatiflerin belirgin bir kenar artefaktından değil, erken evre melanomların nevüs/keratoz ile olan görsel benzerliğinden kaynaklandığını düşündürmektedir.
3. **(c) Melanom sanılan nevüsler (`nv_as_mel_fp`):** Alt kısmında belirgin çift cetvel bulunan `ISIC_0026432` görüntüsünde bile ResNet-18'in ısı haritası (`BER = 0,35`) cetveli tamamen göz ardı ederek yalnızca ortadaki küçük koyu nevüse odaklanmıştır.
4. **(d) Artefaktlı örnekler (`artifact`) — Transfer vs. Sıfırdan CNN farkı:** Aynı cetvelli örneklerde iki mimari arasında dikkat çekici bir fark gözlenmiştir:
   - `ISIC_0025781` (sağ kenarda cetvel + vinyet) ve `ISIC_0025926` (sağ üstte cetvel) görüntülerinde **sıfırdan CNN**, aktivasyonu sağ/üst kenar artefakt bölgesine kaydırırken (`BER = 0,84` ve `0,68` — taban değerin üstünde), **ResNet-18 `partial`** odağı merkezdeki lezyonda tutmuştur (`BER = 0,52` ve `0,41`).
   - `ISIC_0027454` ve `ISIC_0028231` görüntülerinde de ResNet-18'in ısı haritası sağ üst köşedeki cetvel çizgilerinden etkilenmemiştir (`BER = 0,49` ve `0,51`).

---

## 6.2 Kenar Enerjisi Oranı (BER) Analizi

`reports/ber.csv` (19.096 satır; 3 tohum × 1.502 test görüntüsü × 2 model × 2 CAM yöntemi + kaçırılan melanom `mel` hedefli ek haritalar) üzerinden yapılan grup karşılaştırmaları Tablo 6.1'de ve `reports/figures/ber_boxplot.png` grafiğinde sunulmuştur. Geçerli dikdörtgen kutu üzerindeki düzgün harita tabanı **0,644**'tür.

**Tablo 6.1 — BER Grup Karşılaştırmaları (Tahmin Hedefi `cam_target=pred`, Mann-Whitney U)**

| Karşılaştırma Grubu (Grup A vs. Grup B) | $n_A$ / $n_B$ | Medyan BER (IQR) — A | Medyan BER (IQR) — B | Mann-Whitney $p$ | Rank-Biserial $r$ |
|---|---:|---:|---:|---:|---:|
| `resnet18_partial` vs. `scratch` (Grad-CAM) | 4.506 / 4.506 | 0,472 (0,422–0,513) | 0,466 (0,379–0,553) | 0,738 | +0,004 |
| Doğru vs. Yanlış tahminler (`resnet18_partial`) | 3.846 / 660 | 0,476 (0,430–0,514) | 0,437 (0,376–0,499) | $1{,}00 \times 10^{-21}$ | +0,233 |
| `mel` vs. `nv` (`resnet18_partial`) | 501 / 3.018 | 0,425 (0,373–0,483) | 0,486 (0,451–0,520) | $3{,}34 \times 10^{-54}$ | -0,432 |
| Artefaktlı vs. Diğer örnekler (`resnet18_partial`) | 39 / 4.467 | 0,450 (0,408–0,511) | 0,472 (0,423–0,513) | 0,247 | -0,108 |
| `gradcam` vs. `gradcampp` (`resnet18_partial`) | 4.506 / 4.506 | 0,472 (0,422–0,513) | 0,476 (0,434–0,511) | 0,0021 | -0,037 |

**Yorum:** Tüm gruplarda medyan BER değerleri (`0,425–0,486`) düzgün harita tabanı olan **`0,644`'ün belirgin biçimde altındadır**. Bu bulgu, modellerin enerjiyi kenarlara değil merkezdeki lezyon bölgesine yoğunlaştırdığını gösterir. `scratch` modelinin medyanı benzer olsa da IQR aralığı (`0,379–0,553`) ResNet-18'e (`0,422–0,513`) kıyasla daha geniştir; yani sıfırdan CNN bazı görüntülerde kenar bölgesine daha fazla taşmaktadır. Artefaktlı örnekler (`n = 39` görüntü-tohum değerlendirmesi) ile diğer test görüntüleri arasında BER açısından anlamlı bir fark bulunmamıştır ($p = 0{,}247$).

---

## 6.3 Artefakt Maskeleme Deneyi (Kısa Yol Öğrenme)

### Etiketleyici Uyumu (Cohen $\kappa$)

150 rastgele test görüntüsü üzerinde iki ekip üyesinin bağımsız etiketleme uyumu çok yüksek çıkmıştır (`reports/artifact_kappa.csv`):

| Artefakt Türü | n | Cohen $\kappa$ | Yüzde Uyum | 2×2 Sayım (00 / 01 / 10 / 11) |
|---|---:|---:|---:|---|
| Cetvel (`has_ruler`) | 150 | **0,846** | %98,0 | 138 / 2 / 1 / 9 |
| Mürekkep (`has_ink_marking`) | 150 | NaN *(sıfır varyans)* | %100,0 | 150 / 0 / 0 / 0 |
| Yoğun Vinyet (`has_dense_vignette`) | 150 | **0,744** | %98,7 | 145 / 0 / 2 / 3 |

Beş anlaşmazlık birlikte incelenerek çözülmüş (`reports/artifact_resolutions.csv`), nihai uzlaşı kümesinde (`reports/artifact_consensus.csv`) toplam **13 artefaktlı görüntü** yer almıştır: **11 cetvel** (`in_masking = 1`) ve **3 yoğun vinyet** (bir görüntüde hem cetvel hem vinyet birlikte bulunmaktadır).

### Maskeleme Sonuçları (Eşleştirilmiş Wilcoxon)

`resnet18_partial_wce_aug` modelinin 3 tohumu üzerinde 11 cetvel örneği (`11 × 3 = 33` değerlendirme) koşturulmuştur (`reports/masking_summary.md`, `reports/figures/masking_paired.png`, `reports/figures/masking_panel.png`). Not: `ISIC_0025781` örneğinde cetvel kutusu (`w=80, h=140`) çok geniş olduğundan geçerli alan içinde merkez dışı ve çakışmasız rastgele kontrol kutusu yerleşememiş (`n_random = 0`), bu nedenle eşleştirilmiş Wilcoxon karşılaştırması 10 görüntü üzerinden yapılmıştır.

| Ölçüt | Artefakt Medyan (IQR) | Rastgele Medyan (IQR) | Wilcoxon $p$ | Rank-Biserial $r$ |
|---|---:|---:|---:|---:|
| `abs(Δp_true)` | 0,054 (0,122) | 0,021 (0,040) | 0,4316 | +0,309 |
| `ΔBER` | -0,001 (0,014) | 0,006 (0,011) | 0,1309 | -0,564 |
| Tepe kayması (px) | 0,333 (20,349) | 12,107 (9,123) | 0,0645 | -0,673 |

- **Tahmin değişimi (flip):** Artefakt maskelemede **7/33 (%21,2)**, rastgele kontrolde ortalama **%19,7**.
- **Sınırlılık notu:** $n = 11$ ($< 25\text{–}30$); sonuçlar HAM10000'deki düşük cetvel yaygınlığı nedeniyle gösterge niteliğindedir.

**Yorum:** Artefakt maskeleme ile rastgele kontrol kutusu maskelemesi arasında $|\Delta p_{\text{true}}|$, $\Delta\text{BER}$ veya Grad-CAM tepe kayması açısından istatistiksel olarak anlamlı bir fark bulunmamıştır ($p > 0{,}05$); tahmin değişim oranları da (%21,2 vs. %19,7) neredeyse aynıdır. Ayrıca `ISIC_0025926` ve `ISIC_0031016` gibi örneklerde cetvel kapatıldığında gerçek sınıf olasılığının düşmek yerine *arttığı* (`0,31 → 0,85` ve `0,62 → 0,86`), Grad-CAM odağının ise lezyonda sabit kaldığı görülmüştür (`masking_panel.png`). Dolayısıyla `resnet18_partial` modelinde cetvel kaynaklı sistematik bir kısa yol öğrenme bulgusuna rastlanmamıştır; bu sonuç büyük örneklemli BER analiziyle (§6.2) tamamen tutarlıdır.

---

## 8. Genel Sonuç

1. **Hedef eşiklerin karşılanma durumu:**
   - **Makro-F1 ≥ 0,72:** `resnet18_full_wce_aug` modeli **`0,725 ± 0,014 ✓`** ile hedefi karşılamıştır (`resnet18_partial_wce_aug` ise `0,718 ± 0,024` ile sınırda kalmıştır). Sıfırdan CNN (`0,491`) ve donuk ResNet-18 (`0,333`) hedeflerin oldukça altında kalmıştır.
   - **Dengeli Doğruluk ≥ 0,75:** En yüksek değer `0,696 ± 0,016` (`full`) ve `0,691 ± 0,027` (`partial`) ile hedefin ~5 puan gerisindedir.
   - **Melanom Recall ≥ 0,70:** `0,539 ± 0,026` (`full`) ve `0,479 ± 0,051` (`partial`) olarak gerçekleşmiştir.
2. **Ana bulgular:**
   - Kısmi/tam transfer öğrenme (`0,718–0,725`), sıfırdan CNN baseline'a (`0,491`) göre Makro-F1'de **+0,23** civarında çok güçlü bir kazanç sağlamıştır; buna karşın omurganın tamamen dondurulması (`frozen: 0,333`) dermoskopik alan kayması nedeniyle yetersiz kalmıştır.
   - Ters sınıf frekanslı ağırlıklı kayıp (`weighted_ce`) azınlık sınıflarının tamamını iyileştirmiş; veri artırma ise erken aşırı öğrenmeyi önleyerek Makro-F1'i **+0,071** yükseltmiştir.
   - Açıklanabilirlik (Grad-CAM, BER = `0,472 < 0,644`) ve kontrollü maskeleme deneyi (`p > 0,05`, flip `%21,2` vs. `%19,7`), ince ayarlı ResNet-18'in kararlarını kenar cetvellerine değil merkezdeki lezyon morfolojisine dayandırdığını göstermiştir.
3. **Gelecek çalışma önerileri:** Melanom duyarlılığını `≥ 0,70` düzeyine çekmek için klinik maliyete dayalı asimetrik sınıf ağırlıkları / odak kaybı (*Focal Loss*) denenebilir; ayrıca cerrahi mürekkep işaretlerinin bulunduğu harici dermoskopi veri setleri (ör. ISIC 2019/2020 alt kümeleri) üzerinde aynı maskeleme protokolü tekrarlanabilir.

---

## Kaynakça (Esra Bölümleri)

- [1] P. Tschandl, C. Rosendahl, H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, 5:180161, 2018.
- [2] J. K. Winkler vd., "Association Between Surgical Skin Markings in Dermoscopic Images and Diagnostic Performance of a Deep Learning Convolutional Neural Network for Melanoma Recognition," *JAMA Dermatology*, 155(10):1135–1141, 2019.
- [3] A. Bissoto, M. Fornaciali, E. Valle, S. Avila, "(De)constructing bias on skin lesion datasets," *IEEE/CVF CVPR Workshops*, 2019.
- [4] R. R. Selvaraju vd., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *ICCV*, 2017.
- [5] A. Chattopadhay, A. Sarkar, P. Howlader, V. N. Balasubramanian, "Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks," *IEEE Winter Conference on Applications of Computer Vision (WACV)*, 2018, pp. 839–847.
