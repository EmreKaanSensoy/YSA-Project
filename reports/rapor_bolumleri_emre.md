# YZM393 Proje Raporu — Emre'nin bölümleri (taslak)

> **Durum:** §3, §4.1, §4.3 ve §7 yazıldı; temel karşılaştırma sonuçları
> işlendi. Tek açık yer §7'deki maskeleme örneklem sayısıdır — Esra'nın
> etiketlemesi ve uzlaşı aşaması beklenmektedir. Esra'nın bölümleri
> (§4.2, §5, §6) bu dosyada yok. Özet ve Giriş henüz yazılmadı.
>
> Buradaki her sayı depodaki üretilmiş dosyalardan okundu, elle yazılmadı:
> `data/splits/split_lesion_seed42.json`, `configs/default.yaml`,
> `data/interim/ham10000_224/cache_manifest.json`,
> `reports/artifact_labels_emre.csv`.

---

## 3. Veri Seti ve Ön İşleme

### 3.1 Veri seti

Çalışmada HAM10000 veri seti kullanılmıştır (Tschandl ve ark., 2018). Veri seti
Avusturya (Viyana Tıp Üniversitesi) ve Avustralya (Queensland) kaynaklı, 20 yılı
aşkın sürede toplanmış **10.015 dermoskopik görüntü** içerir. Görüntülerin
tamamı 600×450 piksel çözünürlüktedir ve yedi tanı sınıfına ayrılmıştır. Veri
seti Harvard Dataverse üzerinden CC BY-NC 4.0 lisansıyla dağıtılmaktadır
(DOI: 10.7910/DVN/DBW86T); bu lisans ticari kullanıma ve yeniden dağıtıma izin
vermediğinden görüntüler proje deposuna eklenmemiş, indirme işlemi
`src/data/download_ham10000.py` ile betikleştirilmiştir.

**Tablo 3.1 — Sınıf dağılımı**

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

Dağılım ağır biçimde dengesizdir: en büyük sınıf (`nv`) en küçük sınıftan
(`df`) **58 kat** daha fazla görüntüye sahiptir. Bu oran, yalnızca doğruluk
(accuracy) ölçütünün kullanılmasını anlamsız kılar — hiçbir şey öğrenmeyip her
görüntüye `nv` diyen bir model %66,9 doğruluk elde eder. Bu nedenle çalışmada
başarı ölçütü olarak Makro-F1, Dengeli Doğruluk ve Melanom Duyarlılığı
(recall) birlikte raporlanmıştır (§4.3).

### 3.2 Sızdırmaz bölme: neden `lesion_id`

HAM10000'deki 10.015 görüntü **7.470 ayrı lezyona** aittir. Yani 2.545 görüntü,
zaten veri setinde bulunan bir lezyonun farklı büyütme, açı veya zamandaki
ikinci (ya da üçüncü) çekimidir. Lezyonların %26,2'si birden fazla görüntüye
sahiptir:

**Tablo 3.2 — Lezyon başına görüntü sayısı**

| Görüntü | Lezyon | Oran |
|---:|---:|---:|
| 1 | 5.514 | %73,8 |
| 2 | 1.423 | %19,0 |
| 3 | 490 | %6,6 |
| 4 | 34 | %0,5 |
| 5 | 5 | %0,1 |
| 6 | 4 | %0,1 |

Görüntü düzeyinde rastgele bölme yapılırsa aynı lezyonun bir fotoğrafı eğitim,
diğeri test kümesine düşer. Model o lezyonu test anında "tanır"; bu, yeni bir
hastaya genelleme yeteneğini değil, ezberleme yeteneğini ölçer ve bildirilen
başarıyı iyimser yönde saptırır. Dermoskopi literatüründe bu, raporlanan
başarıların abartılmasının bilinen bir nedenidir.

Bu nedenle bölme **lezyon düzeyinde** yapılmıştır: bir lezyonun bütün görüntüleri
aynı bölmeye gider. Uygulanan yöntem (`src/data/make_splits.py`):

1. Her sınıf için lezyonlar sabit tohumla (`seed = 42`) karıştırılır.
2. Lezyonlar görüntü sayısına göre azalan biçimde sıralanır (LPT, *longest
   processing time* sezgiseli).
3. Her lezyon, o sınıfta hedef görüntü sayısına en çok ihtiyaç duyan bölmeye
   atanır.

İkinci ve üçüncü adım gereklidir: lezyonlar 1-6 görüntü taşıdığı için yalnızca
lezyon sayısını %70-15-15 bölmek görüntü sayısında sapmaya yol açar. LPT ile
önce büyük lezyonlar yerleştirilip küçükler boşlukları doldurduğunda hedef
oranlara üç basamak hassasiyetle ulaşılmıştır.

**Tablo 3.3 — Bölme sonuçları**

| Bölme | Görüntü | Oran | Lezyon |
|---|---:|---:|---:|
| Eğitim | 7.011 | %70,00 | 4.597 |
| Doğrulama | 1.502 | %15,00 | 1.436 |
| Test | 1.502 | %15,00 | 1.437 |

**Tablo 3.4 — Sınıf × bölme (görüntü sayısı)**

| Sınıf | Eğitim | Doğrulama | Test |
|---|---:|---:|---:|
| `akiec` | 229 | 49 | 49 |
| `bcc` | 360 | 77 | 77 |
| `bkl` | 769 | 165 | 165 |
| `df` | 81 | 17 | 17 |
| `mel` | 779 | 167 | 167 |
| `nv` | 4.693 | 1.006 | 1.006 |
| `vasc` | 100 | 21 | 21 |

Bölme betiği, üç bölme arasında ortak `lesion_id` bulunmadığını otomatik olarak
doğrular ve sonucu bölme JSON'una yazar (`no_lesion_overlap: true`). Bölme
dosyaları tekrarlanabilirlik için depoda tutulmaktadır; bölme tohumu bütün
deneylerde sabittir ve §4.3'teki üç tekrar tohumundan bağımsızdır.

### 3.3 Ön işleme ve 224×224 önbelleği

Görüntülerin tamamı 600×450, yani 4:3 en-boy oranındadır; ağ girdisi ise
224×224 karedir. Üç seçenek değerlendirilmiştir:

- **Doğrudan yeniden boyutlandırma:** 600×450 → 224×224 lezyonu yatayda sıkıştırır.
  Asimetri ve sınır düzensizliği melanom tanısında kullanılan ölçütler olduğundan
  (ABCD kuralı) geometrik bozulma tanısal bilgiyi doğrudan etkiler.
- **Merkezden kırpma:** kare elde eder ama kenardaki lezyon dokusunu ve
  çevre deriyi atar; ayrıca bu çalışmanın konusu olan kenar artefaktlarını
  (vinyet, cetvel) kısmen silerek analizi anlamsızlaştırır.
- **En-boy koruyarak kare dolgu** *(seçilen)*: 600×450 görüntü üst ve alttan
  75'er piksel doldurularak 600×600'e tamamlanır, sonra 224×224'e indirilir.

Dolgu kipi ölçümle seçilmiştir. Ölçüt, dolgu şeridinin ortalama parlaklığı ile
ona komşu 10 piksellik gerçek görüntü şeridinin ortalama parlaklığı arasındaki
farktır; sıfıra yakın değer, dolgunun kenarda yapay bir parlaklık sıçraması
yaratmadığı anlamına gelir (200 görüntü, sabit tohum):

**Tablo 3.5 — Dolgu kipi karşılaştırması**

| Kip | Ortalama fark | Medyan | Std |
|---|---:|---:|---:|
| `constant` (siyah) | −170,3 | −173,9 | 26,0 |
| `reflect` | **+0,4** | −0,9 | 8,2 |
| `edge` | −0,5 | +0,2 | 4,3 |

Siyah dolgu, görüntünün üst ve alt kenarına 0'a yakın parlaklıkta geniş birer
şerit ekler. Bu şerit, çalışmanın incelediği **vinyet artefaktının ta kendisine
benzer**: koyu kenar, aydınlık merkez. Siyah dolgu kullanılsaydı her görüntüye
yapay bir vinyet eklenmiş olurdu ve "model kenardaki karartıya mı bakıyor"
sorusu ölçülemez hâle gelirdi. `reflect` ve `edge` bu açıdan eşdeğerdir;
`reflect` doku sürekliliğini de koruduğu için seçilmiştir.

Ön işlenmiş görüntüler `data/interim/ham10000_224/` altında JPEG (kalite 95,
alt örnekleme kapalı) olarak önbelleğe alınır. Önbellek künyesi 10.015/10.015
görüntünün hatasız üretildiğini kaydetmektedir.

**`valid_boxes.csv`.** Önbellek üretilirken her görüntü için *gerçek içerik
kutusu* 224×224 koordinat sisteminde kaydedilir; 600×450 girdiler için bu kutu
`(0, 28, 224, 196)`'dır. Bu dosya §5'teki kenar enerjisi oranı (BER) tanımı için
zorunludur: "kenar bölgesi" hesaplanırken dolgu şeritleri dışarıda bırakılmazsa,
ölçülen kenar enerjisinin bir kısmı gerçek görüntüye değil bizim eklediğimiz
dolguya ait olur.

Son adımda görüntüler ImageNet ortalama ve standart sapmasıyla normalize edilir
(`mean = [0,485, 0,456, 0,406]`, `std = [0,229, 0,224, 0,225]`). Sıfırdan
eğitilen ağda bu zorunlu değildir, ancak iki modelin aynı girdi dağılımını
görmesi karşılaştırmayı adil kılar.

### 3.4 Veri artırma

Artırma yalnız eğitim bölmesine uygulanır; doğrulama ve test yalnız
`ToTensor + Normalize` görür.

| Dönüşüm | Parametre | Gerekçe |
|---|---|---|
| Yatay çevirme | p = 0,5 | Dermoskopide lezyonun yönü tanısal bilgi taşımaz |
| Dikey çevirme | p = 0,5 | Aynı |
| Döndürme | ±20° | Prob yerleşimi rastgeledir |
| Renk sarsması | parlaklık/kontrast/doygunluk 0,1 · ton 0,05 | Cihaz ve aydınlatma farkları |

Renk sarsması bilinçli olarak dar tutulmuştur: pigment rengi ve kırmızılık
dermoskopik tanıda doğrudan kullanılan ölçütlerdir, geniş bir ton kaydırması
sınıf bilgisini bozar.

> **Not (§7'de de geçer):** ±20° döndürme, kare görüntünün köşelerinde siyah
> üçgenler bırakır. Bu üçgenler, çalışmanın incelediği vinyet artefaktına
> benzemektedir. Artırma yalnız eğitimde uygulandığı, artefakt analizi ise test
> kümesinde yapıldığı için analiz doğrudan kirlenmez; yine de modelin eğitim
> sırasında koyu köşelere maruz kalması bulguların yorumunda dikkate alınmalıdır.

### 3.5 Sınıf ağırlıkları

Dengesizlik, kayıp fonksiyonunda sınıf ağırlıklarıyla ele alınmıştır. Ağırlık,
ters sınıf frekansının ortalaması 1 olacak biçimde normalize edilmiş hâlidir:

$$w_c = \frac{N}{K \cdot n_c}$$

Burada $N$ eğitim görüntüsü sayısı, $K = 7$ sınıf sayısı, $n_c$ ise $c$
sınıfının eğitim görüntüsü sayısıdır. Ağırlıklar **yalnız eğitim bölmesinden**
hesaplanır; doğrulama veya test dağılımının kullanılması bu kümelerden kayıp
fonksiyonuna bilgi sızdırırdı.

**Tablo 3.6 — Sınıf ağırlıkları (eğitim bölmesi)**

| Sınıf | `nv` | `mel` | `bkl` | `bcc` | `akiec` | `vasc` | `df` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ağırlık | 0,0462 | 0,2783 | 0,2819 | 0,6022 | 0,9467 | 2,1680 | 2,6766 |

Ağırlıklar kodda sabit yazılmamış, bölme JSON'undan okunmaktadır; bölme
değişirse ağırlıklar da kendiliğinden değişir.

---

## 4.1 Sıfırdan Eğitilen CNN (temel karşılaştırma)

Transfer öğrenmenin katkısını ölçebilmek için ImageNet ön eğitimi kullanmayan,
sıfırdan eğitilen bir evrişimli ağ temel karşılaştırma (baseline) olarak
tanımlanmıştır.

### Mimari

Ağ beş özdeş bloktan oluşur. Her blok:

```
Conv2d(3×3, padding = 1, bias = False) → BatchNorm2d → ReLU → MaxPool2d(2)
```

Kanal ilerlemesi 3 → 32 → 64 → 128 → 256 → 256'dır. Beş havuzlama katmanı
224 piksellik girdiyi $224 / 2^5 = 7$ piksele indirir. Blokların ardından
Küresel Ortalama Havuzlama (GAP), `Dropout(0,4)` ve `Linear(256 → 7)` gelir.

**Tablo 4.1 — Katman katman parametre dökümü**

| Blok | Evrişim | Parametre | BN | Toplam | Çıktı boyutu |
|---|---|---:|---:|---:|---|
| 1 | 3→32, 3×3 | 864 | 64 | 928 | 32×112×112 |
| 2 | 32→64, 3×3 | 18.432 | 128 | 18.560 | 64×56×56 |
| 3 | 64→128, 3×3 | 73.728 | 256 | 73.984 | 128×28×28 |
| 4 | 128→256, 3×3 | 294.912 | 512 | 295.424 | 256×14×14 |
| 5 | 256→256, 3×3 | 589.824 | 512 | 590.336 | 256×7×7 |
| GAP | — | — | — | 0 | 256×1×1 |
| Sınıflandırıcı | Linear(256→7) | 1.799 | — | 1.799 | 7 logit |
| | | | | **981.031** | |

**Toplam parametre sayısı: 981.031 (0,981 M).** Karşılaştırma için ResNet-18'in
7 sınıflı hâli 11.180.103 parametre taşır; sıfırdan ağ yaklaşık **11 kat**
küçüktür.

### Tasarım kararları

**Küresel Ortalama Havuzlama.** Son blok çıkışı 256×7×7'dir. Bu tensör
düzleştirilip (flatten) tam bağlı bir katmana verilseydi gizli katmanlı bir
sınıflandırıcı 3.213.319 parametre getirirdi — yani ağın tamamından üç kat
fazlası, ve bunların tümü eğitim verisini ezberlemeye en yatkın katmanda
toplanırdı. GAP bu bloğu 1.799 parametreye indirir. İkinci ve bu çalışma için
daha önemli nedeni ise GAP'ın uzamsal karşılıkları koruması, böylece
Grad-CAM ısı haritalarının son evrişim bloğunun 7×7 etkinleştirme haritalarıyla
doğrudan ilişkilendirilebilmesidir.

**Evrişimlerde `bias = False`.** Her evrişimin ardından toplu normalleştirme
geldiği ve BN'in kendi kaydırma (shift) parametresi bulunduğu için evrişim
yanlılığı gereksizdir; kaldırılması 1.184 parametre tasarrufu sağlar.

**Dropout yalnız sınıflandırıcıdan önce (p = 0,4).** Evrişim bloklarında
düzenlileştirme görevini toplu normalleştirme ve veri artırma üstlenir.

**Ağırlık başlatma.** Evrişimler Kaiming normal (`fan_out`, ReLU), BN ölçek 1 /
kaydırma 0, sınıflandırıcı $\mathcal{N}(0, 0{,}01)$ ile başlatılır.

**Çıktı.** Ağ yedi **logit** döndürür; softmax uygulanmaz, çünkü
`CrossEntropyLoss` logit bekler. Olasılıklar yalnız değerlendirme aşamasında,
ROC-AUC hesabı için softmax ile elde edilir.

**Grad-CAM hedef katmanı** son evrişim bloğudur (`features[-1]`, 256×7×7).

### Sonuçlar

Model üç tohumla (42, 123, 2026) eğitilmiş, test kümesinde bir kez
değerlendirilmiştir. Değerler ortalama ± standart sapmadır (ddof = 1).

**Tablo 4.2 — Temel karşılaştırma sonuçları (test kümesi, 3 tohum)**

| Ölçüt | Değer | Hedef (B8) | Durum |
|---|---:|---:|---|
| Makro-F1 | 0,491 ± 0,017 | ≥ 0,72 | karşılanmadı |
| Dengeli Doğruluk | 0,558 ± 0,024 | ≥ 0,75 | karşılanmadı |
| Melanom duyarlılığı | 0,451 ± 0,030 | ≥ 0,70 | karşılanmadı |
| ROC-AUC (OvR, makro) | 0,920 ± 0,004 | — | — |
| Doğruluk | 0,743 ± 0,011 | — | — |

**Tablo 4.3 — Sınıf bazında duyarlılık (test kümesi, 3 tohum)**

| Sınıf | Test görüntüsü | Duyarlılık |
|---|---:|---:|
| `nv` | 1.006 | 0,886 ± 0,014 |
| `vasc` | 21 | 0,762 ± 0,048 |
| `akiec` | 49 | 0,592 ± 0,089 |
| `mel` | 167 | 0,451 ± 0,030 |
| `df` | 17 | 0,431 ± 0,122 |
| `bkl` | 165 | 0,430 ± 0,026 |
| `bcc` | 77 | 0,351 ± 0,045 |

Karmaşıklık matrisi Şekil 4.1'de verilmiştir (`reports/runs/scratch_wce_aug_s42/confusion_test.png`). En büyük tek hata `bcc` → `akiec`
yönündedir (77 görüntünün 33'ü, %43); ikisi de güneş hasarlı deride görülen
melanom dışı lezyonlar olduğundan bu, klinik olarak anlamlı bir karışıklıktır.
Melanomun %17'si `akiec`, %17'si `bkl` olarak sınıflandırılmıştır.

Üç gözlem rapor açısından önemlidir:

**Doğruluk yanıltıcıdır.** Model %74,3 doğruluk elde etmiştir; oysa hiçbir şey
öğrenmeyip her görüntüye `nv` diyen bir model %66,9 alır. Dengeli Doğruluğun
%55,8'de kalması, aradaki farkın gerçek ayırt etme gücünden çok sınıf
dağılımından geldiğini gösterir. §3.1'de sözü edilen ölçüt seçiminin gerekçesi
burada somutlaşmaktadır.

**Sıralama iyi, karar eşiği kötü.** ROC-AUC 0,920 iken Makro-F1 0,491'dir. Model
doğru sınıfa yüksek olasılık atamakta, ancak `argmax` kararı çoğunluk sınıfına
kaymaktadır. Ağırlıklı kayıp bu kaymayı azaltmış, tamamen gidermemiştir. Bu
boşluk, eşik ayarının (ya da sınıf başına eşiğin) bu veri setinde ayrı bir kazanç
kaynağı olabileceğine işaret eder; bu çalışmanın kapsamı dışındadır.

**Belirlenimcilik doğrulanmıştır.** Erken durdurma kapatıldıktan sonra yapılan
ikinci koşu turunda `s42` koşusunun sonucu, ilk tura göre bit düzeyinde aynı
çıkmıştır (en iyi epoch 26, doğrulama Makro-F1 0,5046). Bu koşu ilk turda da
30 epoch'u tamamlamış, dolayısıyla ayar değişikliğinden etkilenmemişti; sonucun
birebir tekrarlanması tohum sabitlemesinin çalıştığını göstermektedir.

Bu modelin B8 hedeflerini (Makro-F1 ≥ 0,72) karşılaması **beklenmemektedir**;
görevi, transfer öğrenmenin sağladığı kazancın büyüklüğünü ölçülebilir kılmaktır.

---

## 4.3 Eğitim Ayarları

Bütün deneyler tek bir betikle (`src/train.py`), yalnızca komut satırı bayrakları
değiştirilerek koşturulmuştur. Böylece deneyler arasındaki tek farkın incelenen
değişken olduğu garanti altına alınır.

**Tablo 4.3 — Eğitim hiperparametreleri**

| Ayar | Değer | Gerekçe |
|---|---|---|
| İyileştirici | AdamW | Ayrıştırılmış ağırlık sönümü (Loshchilov ve Hutter, 2019) |
| Ağırlık sönümü | 1×10⁻⁴ | |
| Öğrenme oranı | 1×10⁻³ (sıfırdan) / 1×10⁻⁴ (ince ayar) | Ön eğitimli ağırlıklar büyük adımlarla bozulur |
| Zamanlayıcı | CosineAnnealingLR, `T_max = 30` | (Loshchilov ve Hutter, 2017) |
| Yığın boyutu | 32 | |
| En fazla epoch | 30 | |
| Erken durdurma | **kapalı** (aşağıdaki gerekçe) | |
| Karışık hassasiyet | AMP (yalnız CUDA) | Bellek ve süre kazancı |
| Kayıp | Ağırlıklı Çapraz Entropi | §3.5 |
| Tohumlar | 42, 123, 2026 | |

**Erken durdurma neden kapatıldı.** İlk koşu turunda erken durdurma açıktı
(`val_macro_f1`, sabır 6). Doğrulama eğrileri incelendiğinde bu ayarın kosinüs
zamanlayıcıyla çeliştiği görülmüştür. Kosinüs programı kazancının önemli bir
bölümünü öğrenme oranının sıfıra yaklaştığı son aşamada verir; sabır penceresi
ise bu aşama gelmeden dolabilmektedir:

| Koşu | Durduğu epoch | O andaki LR | Programın tamamlanan kısmı | En iyi epoch |
|---|---:|---:|---:|---:|
| `s42` | 30 (tamamlandı) | 0 | %100 | **26** |
| `s123` | 19 | 2,97×10⁻⁴ | %63 | 13 |
| `s2026` | 17 | — | %57 | 11 |

Programı tamamlayan tek koşu olan `s42`, en iyi doğrulama sonucunu epoch 26'da,
yani öğrenme oranının 4,3×10⁻⁵'e indiği geç aşamada vermiştir. Erken durdurulan
iki koşu bu aşamaya hiç ulaşamamıştır. Bu durumda tohumlar arası sapmanın bir
bölümü eğitim değişkenliğini değil, koşuların farklı noktalarda kesilmiş
olmasını yansıtır.

Bu nedenle erken durdurma kapatılmış, kosinüs programının tamamlanması ve en iyi
**doğrulama** epoch'unun ağırlıklarının saklanması yöntemi benimsenmiştir.
Karar yalnızca doğrulama eğrilerine ve öğrenme oranı değerlerine dayanmaktadır;
test sonuçları bu kararda kullanılmamıştır. Değişiklik bütün deneylere (18 koşu)
aynı biçimde uygulanmıştır.

Değişikliğin etkisi beklendiği yönde olmuştur. Programı tamamlayan koşularda en
iyi epoch 23, 26 ve 27'ye, yani öğrenme oranının düştüğü geç aşamaya kaymıştır.
Ortalama başarı az değişmiş, **ölçümün kararlılığı belirgin biçimde artmıştır**:

**Tablo 4.4 — Erken durdurmanın kapatılmasının etkisi (test kümesi, 3 tohum)**

| Ölçüt | Erken durdurma açık | Kapalı | Standart sapma değişimi |
|---|---|---|---:|
| Makro-F1 | 0,487 ± 0,027 | 0,491 ± 0,017 | −%38 |
| Dengeli Doğruluk | 0,533 ± 0,053 | 0,558 ± 0,024 | −%54 |
| Melanom duyarlılığı | 0,435 ± 0,066 | 0,451 ± 0,030 | −%54 |
| ROC-AUC | 0,915 ± 0,007 | 0,920 ± 0,004 | −%39 |

Bu sonuç, düzeltmenin modeli daha iyi hâle getirmediğini, **ölçümü daha
güvenilir** hâle getirdiğini göstermektedir: ilk turda raporlanan tohum
sapmasının yarıya yakını eğitim değişkenliği değil, koşuların kosinüs programının
farklı noktalarında kesilmiş olmasıydı.

**Model seçimi neden Makro-F1'e bakıyor.** Erken durdurma ve en iyi ağırlıkların
(`best.pth`) seçimi doğrulama Makro-F1'ine göre yapılır. Doğruluk kullanılsaydı
ölçüt `nv` sınıfı tarafından domine edilir, azınlık sınıflarını tamamen
kaçıran bir model "iyi" sayılırdı. Makro-F1 her sınıfa eşit ağırlık verir.

**Test kümesi disiplini.** Model seçimi, erken durdurma ve hiperparametre
kararlarının tamamı yalnız doğrulama kümesine bakar. Test kümesi her koşu için
**bir kez** görülür ve sonucuna bakılarak hiçbir ayar değiştirilmez. Aksi hâlde
test kümesi fiilen ikinci bir doğrulama kümesine dönüşür ve bildirilen başarı
iyimser olur.

**Tekrarlanabilirlik.** Her koşu `set_seed(seed)` ile başlar; tohum Python,
NumPy ve PyTorch üreteçlerini, `DataLoader` işçilerini ve cuDNN belirlenimci
kipini kapsar. Üç tekrar tohumu (42, 123, 2026) **yalnızca** ağırlık başlatmayı
ve yığın sıralamasını değiştirir; veri bölmesi her koşuda aynıdır
(`split.seed = 42`). Bu ayrım, raporlanan standart sapmanın eğitim
değişkenliğini ölçmesini, bölme şansını ölçmemesini sağlar.

**Koşu çıktıları.** Her koşu `experiments/<run_id>/` altına `config.yaml`
(bayraklar uygulanmış son hâli), `history.csv`, `best.pth`, `last.pth` ve
`log.txt` yazar. `run_id` biçimi `{model}[_{mode}]_{loss}_{aug|noaug}_s{seed}`
olduğundan deney matrisindeki her koşu adından okunabilir.

---

## 7. Sınırlılıklar

**Tek veri seti, dar popülasyon.** Bütün sonuçlar HAM10000 üzerinde elde
edilmiştir. Veri seti iki merkezden (Avusturya ve Avustralya) toplanmıştır ve
ağırlıklı olarak açık ten tiplerini içerir. Koyu ten tiplerinde lezyon
görünümü belirgin biçimde farklılaştığından, bildirilen başarıların farklı
popülasyonlara genellenmesi beklenmemelidir. Harici bir doğrulama kümesi
kullanılmamıştır.

**Azınlık sınıflarında ölçüm belirsizliği.** Test kümesinde `df` için 17,
`vasc` için 21 görüntü bulunmaktadır. Bu sınıflarda tek bir görüntünün doğru
ya da yanlış sınıflandırılması duyarlılığı sırasıyla yaklaşık 5,9 ve 4,8 puan
oynatır. Bu, kuramsal bir kaygı değildir: temel karşılaştırma modelinde `df`
duyarlılığı üç tohumda 0,294 · 0,471 · 0,529 (standart sapma 0,122) çıkmıştır —
17 görüntülük bir kümede yalnızca 5, 8 ve 9 doğru sınıflandırma demektir. Erken
durdurmanın açık olduğu ilk koşu turunda bir tohum bu sınıfı **tamamen**
kaçırmıştı (duyarlılık 0,000). Azınlık sınıflarında tek bir koşunun sonucu
yanıltıcıdır; bu nedenle bütün sonuçlar üç tohumun ortalaması olarak
raporlanmıştır. Bu sınıflara ait sınıf bazında sonuçlar yönelim göstergesi olarak
okunmalı, kesin başarı tahmini olarak değil. Lezyon düzeyinde bölme bu durumu
hafifletmez; aksine, azınlık sınıflarında az sayıda lezyon bulunduğu için
kaçınılmaz kılar.

**Artefakt etiketlemesinin kapsamı.** Artefakt analizi, test kümesinden sabit
tohumla seçilen 150 görüntülük bir örneklem üzerinde yürütülmüştür. Ölçülen
yaygınlık %8,7'dir (cetvel 11, vinyet 3, mürekkep 0 görüntü). İki sonuç bundan
doğar:

- **Mürekkep işareti hiç gözlenmemiştir.** Literatürde cerrahi deri
  işaretlerinin melanom sınıflandırıcılarını yanılttığı gösterilmiştir
  (Winkler ve ark., 2019); bu çalışma o etkiyi sınayamamıştır. Bulgunun yokluğu
  mürekkep işaretlerinin HAM10000'de bulunmadığı anlamına gelmez, 150 görüntülük
  örneklemde rastlanmadığı anlamına gelir.
- **Maskeleme deneyinin örneklemi küçüktür.** Kutuyla maskelenebilen tek artefakt
  türü cetveldir (vinyet yaygın bir kenar etkisidir, kutuyla temsil edilemez).
  Protokolde öngörülen 25-30 örnek yerine uzlaşı sonrası `[SONUÇ]` örnekle
  çalışılmıştır. Eşleştirilmiş tasarım bu örneklemde anlamlı sonuç verebilir,
  ancak orta büyüklükteki bir etkiyi kaçırma olasılığı yüksektir. 25-30'a ulaşmak
  aday havuzunun ~450'ye çıkarılmasını gerektirirdi.

**İki etiketleyici, uzmanlık sınırı.** Etiketleme iki lisans öğrencisi
tarafından, dermatoloji uzmanı denetimi olmadan yapılmıştır. Uyum Cohen κ ile
raporlanmıştır (§5), ancak yüksek uyum doğruluğu değil tutarlılığı gösterir;
iki etiketleyici aynı sistematik hatayı paylaşıyor olabilir.

**Veri artırmanın yarattığı yapay kenar.** §3.4'te belirtildiği gibi ±20°
döndürme kare görüntünün köşelerinde siyah üçgenler bırakır ve bu, incelenen
vinyet artefaktına benzer. Artırma yalnız eğitimde uygulandığından analiz
doğrudan kirlenmez, ancak model eğitim boyunca koyu köşelere maruz kalmıştır;
"model vinyete duyarlı" bulgusunun bir bölümü bu maruziyetten kaynaklanıyor
olabilir. Artırmasız ablasyon (B9-3) bu olasılığa kısmi kanıt sağlar.

**Grad-CAM'in çözünürlüğü.** Her iki modelde de ısı haritaları 7×7 etkinleştirme
haritalarından üretilip 224×224'e büyütülür. Küçük artefaktların (ince bir cetvel
çentiği) konumu bu çözünürlükte ancak kabaca belirlenebilir. Kenar enerjisi oranı
bu nedenle keskin bir sınır testi değil, yönelim ölçütü olarak yorumlanmalıdır.

**Nedensellik.** BER ilişkiseldir: modelin dikkatinin kenarda yoğunlaştığını
gösterir, kararın kenardan kaynaklandığını kanıtlamaz. Maskeleme deneyi (B9-4)
nedensel kanıt sağlar, ancak yukarıda belirtilen küçük örneklemle sınırlıdır.

**Kullanılmayan bilgi.** HAM10000 yaş, cinsiyet ve lezyon yerleşimi
üstverilerini de içerir. Çalışma yalnız görüntüyü kullanmıştır; bu bilgilerin
eklenmesi başarıyı artırabilirdi, ancak kısa yol öğrenme sorusunu
bulanıklaştırırdı.

**Belirlenimcilik.** Tohumlar sabitlenmiş ve cuDNN belirlenimci kipi
açılmıştır; buna rağmen GPU'da bazı işlemler bit düzeyinde tekrarlanabilir
değildir. Farklı donanımda sonuçlar küçük sapmalar gösterebilir — raporlanan
standart sapmalar bu belirsizliği zaten kapsamaktadır.

---

## Kaynakça (bu bölümler için)

> Biçim birleştirmesi son aşamada yapılacak. Künyeler yayından doğrulanmalıdır.

- Chattopadhay, A., Sarkar, A., Howlader, P., & Balasubramanian, V. N. (2018).
  Grad-CAM++: Generalized gradient-based visual explanations for deep
  convolutional networks. *WACV*.
- Codella, N., ve ark. (2019). Skin lesion analysis toward melanoma detection
  2018: A challenge hosted by the International Skin Imaging Collaboration
  (ISIC). *arXiv:1902.03368*.
- Cohen, J. (1960). A coefficient of agreement for nominal scales.
  *Educational and Psychological Measurement*, 20(1), 37-46.
- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009).
  ImageNet: A large-scale hierarchical image database. *CVPR*.
- Geirhos, R., ve ark. (2020). Shortcut learning in deep neural networks.
  *Nature Machine Intelligence*, 2, 665-673.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for
  image recognition. *CVPR*.
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with
  warm restarts. *ICLR*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization.
  *ICLR*.
- Selvaraju, R. R., ve ark. (2017). Grad-CAM: Visual explanations from deep
  networks via gradient-based localization. *ICCV*.
- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a
  large collection of multi-source dermatoscopic images of common pigmented
  skin lesions. *Scientific Data*, 5, 180161.
- Winkler, J. K., ve ark. (2019). Association between surgical skin markings in
  dermoscopic images and diagnostic performance of a deep learning convolutional
  neural network for melanoma recognition. *JAMA Dermatology*, 155(10), 1135-1141.
