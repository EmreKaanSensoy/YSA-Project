# YZM393 Final Raporu Taslağı — Esra Musul Bölümleri

> Bu dosya deney sonucu gerektirmeyen yöntem/literatür bölümlerinin akademik Türkçe taslağını ve deney/analiz bölümlerinin doldurulacak tablo iskeletlerini içerir.

---

## 2. Literatür Taraması

Dermoskopi görüntülerinde otomatik deri lezyonu sınıflandırması, özellikle melanomun erken tanısı açısından klinik karar destek sistemlerinin temel araştırma alanlarından biridir. Bu alanda standartlaştırılmış ve kamuya açık kıyaslama veri setlerinin geliştirilmesi büyük önem taşımaktadır. **Tschandl vd. (2018)**, çok kaynaklı dermoskopi görüntülerinden oluşan ve 7 yaygın pigmentli deri lezyonu sınıfını kapsayan **HAM10000** veri setini (10.015 görüntü, 7.470 benzersiz lezyon) tanıtarak evrişimli sinir ağlarının (CNN) bu alandaki eğitim ve değerlendirme süreçleri için temel bir referans sunmuştur.

Derin öğrenme modelleri dermoskopi sınıflandırmasında yüksek doğruluk değerlerine ulaşabilse de, klinik güvenilirlik açısından **kısa yol öğrenme (shortcut learning)** önemli bir risk oluşturmaktadır. **Winkler vd. (2019)**, dermoskopi görüntülerinde sıkça rastlanan cerrahi mürekkep işaretlerinin (skin markings), melanom tanısı için eğitilen bir derin CNN modelinin tahmin olasılıklarını ve yanlış pozitif oranlarını anlamlı biçimde yanlı etkilediğini göstermiştir. Benzer biçimde **Bissoto vd. (2019)**, deri lezyonu veri setlerindeki artefakt ve çekim koşulları kaynaklı yanlılıkları (*shortcut bias*) inceleyerek, modellerin lezyonun kendisi yerine arka plan veya kenar artefaktlarından yararlanarak yüksek skor elde edebileceğini ortaya koymuştur.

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
Isı haritasının merkeze (lezyon) mi yoksa kenardaki artefaktlara mı odaklandığını niceliksel olarak ölçmek için **Kenar Enerjisi Oranı (BER)** tanımlanmıştır. Ön işleme aşamasında `reflect` dolgu (padding) uygulandığından, dolgu pikselleri analize dâhil edilmez; tüm hesaplama `valid_boxes.csv` dosyasındaki geçerli görüntü kutusu $V = (x_0, y_0, x_1, y_1)$ içinde yapılır. Kenar şeridi $B \subset V$, geçerli kutunun her kenarından içeri doğru genişlik ve yüksekliğin %20'si kalınlığındaki dış çerçevedir:

$$\text{BER} = \frac{\sum_{(i,j) \in B} \text{CAM}(i,j)}{\sum_{(i,j) \in V} \text{CAM}(i,j)}$$

Düzgün dağılımlı (uniform) bir ısı haritası için beklenen taban değer tam kare kutuda $1 - 0{,}6^2 = 0{,}64$'tür (dikdörtgen `valid_boxes` kutularında alan oranıyla hesaplanır). $\text{BER} > 0{,}64$ değerleri modelin kenar bölgesine orantısız odaklandığına işaret eder. Gruplar arası karşılaştırmalarda medyan ve çeyrekler arası aralık (IQR) ile iki yönlü **Mann-Whitney U** testi ve **rank-biserial** etki büyüklüğü kullanılır.

### Bağımsız Artefakt Etiketleme ve Maskeleme Deneyi (B9-4)
Test kümesinden sabit tohumla seçilen aday görüntüler iki ekip üyesi tarafından birbirinden bağımsız olarak cetvel (`has_ruler`), mürekkep işareti (`has_ink_marking`) ve yoğun kenar vinyeti (`has_dense_vignette`) açısından etiketlenir. Etiketleyici uyumu her artefakt türü için **Cohen $\kappa$** katsayısı ve yüzde uyum ile ölçülür. İki üyenin de cetvel veya mürekkep için "var" dediği örneklerde artefakt kutusu iki kutunun birleşimi (*union*) olarak alınır; anlaşmazlıklar birlikte çözülür ve maskeleme deneyi için deterministik olarak en fazla $n = 30$ örnek seçilir (yoğun vinyet kutusuzdur ve yalnızca BER analizinde ayrı grup olarak incelenir).

Maskeleme deneyinde her örnek üç koşulda değerlendirilir (Grad-CAM hedef sınıfı her üç koşulda orijinal tahmin sınıfıdır):
1. **Orijinal görüntü**
2. **Artefakt maskeli görüntü:** Uzlaşılan artefakt kutusu normalize uzayda `0` değeriyle (ImageNet ortalama rengi) doldurulur.
3. **Rastgele kontrol maskeli görüntü:** Aynı genişlik ve yükseklikte, tamamen geçerli alan içinde kalan, artefakt kutusuyla kesişmeyen ($\text{IoU} = 0$) ve lezyon merkezini kapatmayan 10 rastgele kutu denenerek ortalaması alınır. *Varsayım:* HAM10000'de piksel düzeyinde lezyon maskesi bulunmadığından, lezyon merkezi geçerli alanın ortadaki $\%40 \times \%40$'lık bölgesi olarak tanımlanmıştır.

Artefakt ve rastgele kontrol koşulları; $|\Delta p_{\text{true}}|$, $\Delta\text{BER}$ ve Grad-CAM tepe noktası kayması (piksel) ölçütleri üzerinden eşleştirilmiş **Wilcoxon işaretli sıra testi** ve eşleştirilmiş **rank-biserial** etki büyüklüğü ile karşılaştırılır; tahmin değişimi (*flip*) oranları ayrıca raporlanır.

---

## 5.1 Deney 1 — Mimari ve Transfer Öğrenme Karşılaştırması

| Model / Koşu | Makro-F1 | Dengeli Doğruluk | Melanom Recall | Makro ROC-AUC |
|---|---:|---:|---:|---:|
| `scratch_wce_aug` (baseline) | — | — | — | — |
| `resnet18_frozen_wce_aug` | — | — | — | — |
| `resnet18_partial_wce_aug` | — | — | — | — |
| `resnet18_full_wce_aug` | — | — | — | — |

---

## 5.2 Deney 2 — Sınıf Dengesizliği Ablasyonu (Kayıp Fonksiyonu)

| Kayıp Fonksiyonu (`resnet18_partial`) | Makro-F1 | Dengeli Doğruluk | Melanom Recall | `df` Recall | `vasc` Recall | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Standart Cross-Entropy (`ce`) | — | — | — | — | — | — |
| Ağırlıklı Cross-Entropy (`weighted_ce`) | — | — | — | — | — | — |

---

## 5.3 Deney 3 — Veri Artırma Ablasyonu

| Veri Artırma (`resnet18_partial`, `weighted_ce`) | Makro-F1 | Dengeli Doğruluk | Melanom Recall | Makro ROC-AUC |
|---|---:|---:|---:|---:|
| Artırma Yok (`noaug`) | — | — | — | — |
| Artırma Var (`aug`) | — | — | — | — |

---

## 6.1 Grad-CAM / Grad-CAM++ Nitel Analiz

- Panel grupları (seed 42, sabit seçim kuralıyla): (a) Doğru melanom, (b) Kaçırılan melanom (FN), (c) Melanom sanılan nevüs (FP), (d) Artefaktlı örnekler.
- Bulgular ve görsel yorumlar deneyler tamamlandıktan sonra eklenecektir.

---

## 6.2 Kenar Enerjisi Oranı (BER) Analizi

| Karşılaştırma Grubu | n | Medyan BER | IQR (Q1–Q3) | Mann-Whitney p | Rank-Biserial r |
|---|---:|---:|---:|---:|---:|
| `resnet18_partial` vs. `scratch` | — | — | — | — | — |
| Doğru vs. Yanlış tahminler | — | — | — | — | — |
| `mel` vs. `nv` | — | — | — | — | — |
| Artefaktlı vs. Diğer örnekler | — | — | — | — | — |
| `gradcam` vs. `gradcampp` | — | — | — | — | — |

---

## 6.3 Artefakt Maskeleme Deneyi (Kısa Yol Öğrenme)

### Etiketleyici Uyumu (Cohen $\kappa$)

| Artefakt Türü | n | Cohen $\kappa$ | Yüzde Uyum |
|---|---:|---:|---:|
| Cetvel (`has_ruler`) | 150 | 0,846 | %98,0 |
| Mürekkep (`has_ink_marking`) | 150 | NaN *(sıfır varyans)* | %100,0 |
| Yoğun Vinyet (`has_dense_vignette`) | 150 | 0,744 | %98,7 |

### Maskeleme Sonuçları (Eşleştirilmiş Wilcoxon)

| Ölçüt | Artefakt Medyan (IQR) | Rastgele Medyan (IQR) | Wilcoxon p | Rank-Biserial r |
|---|---:|---:|---:|---:|
| `abs(Δp_true)` | — | — | — | — |
| `ΔBER` | — | — | — | — |
| Tepe kayması (px) | — | — | — | — |

- **Not:** $n \approx 25\text{–}30$; sonuçlar gösterge niteliğindedir.

---

## 8. Genel Sonuç

- Hedef eşiklerin (`Makro-F1 ≥ 0,72`, `Dengeli Doğruluk ≥ 0,75`, `Melanom Recall ≥ 0,70`) karşılanma durumu: —
- Ana bulgular (transfer öğrenme, sınıf dengesizliği, veri artırma ve kısa yol öğrenme): —
- Gelecek çalışma önerileri: —

---

## Kaynakça (Esra Bölümleri)

- [1] P. Tschandl, C. Rosendahl, H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, 5:180161, 2018.
- [2] J. K. Winkler vd., "Association Between Surgical Skin Markings in Dermoscopic Images and Diagnostic Performance of a Deep Learning Convolutional Neural Network for Melanoma Recognition," *JAMA Dermatology*, 155(10):1135–1141, 2019.
- [3] A. Bissoto, M. Fornaciali, E. Valle, S. Avila, "(De)constructing bias on skin lesion datasets," *IEEE/CVF CVPR Workshops*, 2019.
- [4] R. R. Selvaraju vd., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization," *ICCV*, 2017.
- [5] A. Chattopadhay, A. Sarkar, P. Howlader, V. N. Balasubramanian, "Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks," *IEEE Winter Conference on Applications of Computer Vision (WACV)*, 2018, pp. 839–847.
