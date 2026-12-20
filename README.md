# BalıkPusula

BalıkPusula, balık görüntülerini sınıflandırmak ve görüntülerdeki balıkları tespit etmek amacıyla geliştirilen derin öğrenme tabanlı bir bilgisayarlı görü projesidir.

Proje kapsamında MobileNetV2 tabanlı görüntü sınıflandırma ve YOLO26n tabanlı nesne tespiti altyapıları geliştirilmiş, veri setleri analiz edilmiş ve bağımsız model değerlendirmeleri gerçekleştirilmiştir.

## Projenin Amacı

Balık fotoğraflarından tür tahmini yapabilen bir sistem geliştirmek ve bu altyapıyı ilerleyen aşamalarda balık türleri hakkında bilgilendirme ve balıkçılık rehberliği sunabilecek şekilde genişletmek.

## Mevcut Özellikler

- MobileNetV2 tabanlı görüntü sınıflandırma modeli.
- Dokuz farklı balık sınıfı için tür tahmini.
- Görüntü veri setlerinin kalite ve dağılım analizi.
- Birebir aynı ve benzer görüntülerin tespiti.
- Eğitim, doğrulama ve test kümelerinin grup bazlı ayrılması.
- Model performansının sınıflandırma raporu ve karmaşıklık matrisiyle değerlendirilmesi.
- DEEPECOMAR veri seti için nesne tespiti etiketlerinin kalite analizi.
- YOLO26n ile beş sınıflı balık nesne tespiti.
- Grup bazlı V1.2 veri seti ve bağımsız OBSEA test değerlendirmesi.

## Görüntü Sınıflandırma Modeli

Model, MobileNetV2 mimarisi ve transfer öğrenme yaklaşımı kullanılarak geliştirilmiştir.

**Model özellikleri:**

- Mimari: MobileNetV2
- Giriş boyutu: 160 × 160 piksel
- Sınıf sayısı: 9
- Öğrenme yaklaşımı: Transfer Learning

**Tanımlanan sınıflar:**

1. Black Sea Sprat
2. Gilt Head Bream
3. Horse Mackerel
4. Red Mullet
5. Red Sea Bream
6. Sea Bass
7. Shrimp
8. Striped Red Mullet
9. Trout

### Model Performansı

| Metrik | Sonuç |
|---|---:|
| Test doğruluğu | %97,18 |
| Test görüntüsü | 71 |
| Test kaybı | 0,0658 |

Bu sonuç, mevcut test veri seti üzerindeki performansı göstermektedir. Test kümesinin sınırlı büyüklüğü nedeniyle gerçek saha koşullarındaki performansın ayrıca değerlendirilmesi gerekmektedir.

Model yalnızca eğitim sırasında tanımlanan dokuz sınıf için tahmin üretir. Bu sınıfların dışında kalan türlerde güvenilir tanıma garantisi bulunmamaktadır.

## Kullanılan Teknolojiler

- Python
- TensorFlow
- Keras
- MobileNetV2
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pillow

## Kurulum

Projeyi yerel bilgisayarınıza aldıktan sonra proje klasöründe aşağıdaki adımları uygulayın.

Sanal ortam oluşturun:

```bash
python -m venv .venv
```

Sanal ortamı etkinleştirin:

```bash
source .venv/bin/activate
```

Gerekli kütüphaneleri yükleyin:

```bash
python -m pip install -r requirements.txt
```

## Veri Seti Yapısı

Ham veri setleri Git deposuna dahil edilmemiştir. Veri setlerinin orijinal kaynaklarından temin edilerek aşağıdaki klasör yapısına yerleştirilmesi gerekir.

```text
dataset/
└── raw/
    └── source/
        ├── Fish_Dataset/
        │   └── Fish_Dataset/
        │       └── [Sınıf klasörleri]
        │
        └── NA_Fish_Dataset/
            └── [Sınıf klasörleri]
```

Veri setlerinin dosya ve klasör yapısının korunması, analiz ve eğitim aşamalarının doğru çalışması açısından önemlidir.

## Çalıştırma

### 1. Veri seti analizi

```bash
python src/prepare_dataset.py
```

Veri setindeki görüntüleri, sınıfları ve maske eşleşmelerini analiz eder.

### 2. Benzer görüntülerin kontrolü

```bash
python src/check_na_duplicates.py
```

Birebir aynı ve görsel olarak benzer fotoğrafları tespit ederek aday tekrar raporu oluşturur.

### 3. Veri setinin bölünmesi

```bash
python src/prepare_splits.py
```

Görüntüleri eğitim, doğrulama ve test kümelerine ayırır. Aynı görüntü grubuna ait fotoğrafların farklı kümelere düşmesini önlemeye yönelik kontroller uygular.

### 4. Modelin eğitilmesi

```bash
python src/train_model.py
```

MobileNetV2 modelini eğitir ve performans raporlarını oluşturur.

### 5. Fotoğraf üzerinden tür tahmini

```bash
python src/predict.py fotograf.jpg
```

Belirtilen fotoğraf üzerinden en yüksek olasılığa sahip üç sınıfı ve tahmin skorlarını gösterir.

## DEEPECOMAR Veri Seti Analizi

Projede ayrıca nesne tespiti için etiketlenmiş DEEPECOMAR veri seti incelenmektedir.

Bu veri seti üzerinde:

- Görüntü ve etiket eşleşmeleri kontrol edilir.
- Geçersiz etiketler ve kutu koordinatları incelenir.
- Eğitim ve doğrulama kümeleri arasındaki olası veri sızıntısı araştırılır.
- Sınıf dağılımları ve nesne kutusu boyutları analiz edilir.

Analiz aracını çalıştırmak için:

```bash
python src/audit_deepecomar.py /veri/setinin/yolu.zip
```

Bu araç DEEPECOMAR veri setinin kalite analizine yardımcı olur. YOLO26n nesne tespit modelinin veri hazırlama, eğitim ve bağımsız test aşamaları aşağıda açıklanmıştır.

## Proje Çıktıları

Model eğitimi ve veri analizi sonucunda aşağıdaki raporlar oluşturulur:

- Sınıflandırma performans raporu
- Confusion matrix
- Eğitim ve doğrulama grafikleri
- Test metrikleri
- Veri seti analiz raporları
- Sınıf dağılımı raporları

## Geliştirme Alanları

- Daha fazla balık türünü içeren veri setlerinin eklenmesi.
- Farklı saha koşullarında çekilmiş görüntülerle model performansının değerlendirilmesi.
- YOLO26n modelinin, özellikle Coris julis sınıfının recall değerinin iyileştirilmesi.
- Balık türlerine ilişkin bilgilendirme altyapısının oluşturulması.
- Sınıflandırma ve nesne tespiti sistemlerinin ortak bir uygulama altyapısında birleştirilmesi.

## Proje Durumu

BalıkPusula aktif geliştirme aşamasındadır. MobileNetV2 sınıflandırma altyapısına ek olarak YOLO26n nesne tespit modeli geliştirilmiş, V1.2 veri seti hazırlanmış ve bağımsız OBSEA testi tamamlanmıştır.
---

## YOLO26n Nesne Tespiti

BalıkPusula'nın ikinci model altyapısı, su altı görüntülerinde balıkların tespit edilmesi için YOLO26n mimarisini kullanır.

### Model sınıfları

| ID | Sınıf |
|---:|---|
| 0 | Chromis chromis |
| 1 | Coris julis |
| 2 | Diplodus sargus |
| 3 | Diplodus vulgaris |
| 4 | other_fish |

`other_fish`, diğer balık etiketlerini kapsayan genel sınıftır; tür teşhisi anlamına gelmez.

### V1.2 veri seti

| Özellik | Sonuç |
|---|---:|
| Toplam görüntü | 5.136 |
| Eğitim | 3.705 |
| Doğrulama | 1.249 |
| Bağımsız test | 182 |
| Nesne kutusu | 51.190 |

Veri hazırlama kontrolleri:
- SHA256 ile 74 birebir kopya görüntü kaldırıldı.
- 26 yinelenen anotasyon kutusu kaldırıldı.
- Grup bazlı split kontrolünde sızıntı bulunmadı.
- Yinelenen SHA256 kalmadı.
- OBSEA'nın özgün split ayrımı korundu.
- VIVO görüntüleri çekim tarihine göre gruplandırıldı.
- VLCsnap görüntülerinin tamamı eğitimde tutuldu.

### Eğitim ayarları

| Parametre | Değer |
|---|---|
| Model | YOLO26n |
| Epoch | 50 |
| Görüntü boyutu | 640 |
| Batch | 4 |
| Cihaz | Apple M2 / MPS |
| Seed | 42 |

### Doğrulama sonuçları

| Metrik | Sonuç |
|---|---:|
| Precision | 0,618 |
| Recall | 0,457 |
| mAP@50 | 0,502 |
| mAP@50-95 | 0,299 |

### Bağımsız test sonuçları

Test, eğitim ve model seçimi için kullanılmamış 182 OBSEA görüntüsü üzerinde gerçekleştirildi.

| Metrik | Sonuç |
|---|---:|
| Precision | 0,765 |
| Recall | 0,614 |
| mAP@50 | 0,666 |
| mAP@50-95 | 0,381 |

| Sınıf | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Chromis chromis | 0,688 | 0,662 | 0,684 | 0,319 |
| Coris julis | 0,705 | 0,273 | 0,344 | 0,178 |
| Diplodus sargus | 0,704 | 0,711 | 0,732 | 0,430 |
| Diplodus vulgaris | 0,939 | 0,812 | 0,898 | 0,537 |
| other_fish | 0,789 | 0,611 | 0,672 | 0,441 |

Test kümesi yalnızca OBSEA kaynaklıdır. Diplodus vulgaris testte 38 nesne kutusuyla temsil edilmektedir. Coris julis sınıfının düşük recall değeri önemli bir geliştirme alanıdır.

### Veri kaynakları

- OBSEA v4.1: https://zenodo.org/records/14888328
- DEEPECOMAR: https://universe.roboflow.com/faster-iof2u/train_all_sp/dataset/1

Her iki kaynağın lisansı CC BY 4.0 olarak belirtilmiştir. Kaynak atıfları korunmalıdır.

### V1.2 veri setini oluşturma

Birleşik aday havuzunu oluşturmak için:

    python src/build_combined_yolo_dataset.py

Grup bazlı ve tekilleştirilmiş V1.2 veri setini oluşturmak için:

    python src/build_yolo_five_class_v1_2_grouped.py

Varsayılan çıktı:

    dataset/processed/yolo_five_class_v1_2_grouped/

### Eğitim ve test çıktıları

Eğitim:

    outputs/yolo_training/yolo26n_fish5_v1_2_grouped/

Bağımsız test:

    outputs/yolo_validation/yolo26n_fish5_v1_2_grouped_test/

En iyi model ağırlığı:

    outputs/yolo_training/yolo26n_fish5_v1_2_grouped/weights/best.pt

Model ağırlıkları, ham veri setleri ve büyük eğitim çıktıları Git deposuna dahil edilmez.

## Veri Kataloğu

`catalog/` klasöründe Türkiye balık türlerine ilişkin katalog ve görüntü kaynak kayıtları bulunur.

- `species.json`: Tür isimleri ve kaynak bilgileri.
- `image_sources.csv`: Görüntü, gözlem, lisans ve atıf bilgileri.

Katalog eksiksiz bir Türkiye balık faunası listesi değildir ve avlanma mevzuatı kaynağı olarak kullanılmamalıdır.
