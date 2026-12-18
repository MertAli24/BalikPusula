# BalıkPusula

BalıkPusula, balık türlerinin dijital görüntüler üzerinden sınıflandırılmasını amaçlayan, derin öğrenme tabanlı bir görüntü işleme projesidir.

Proje kapsamında görüntü sınıflandırma modeli geliştirilmiş, veri setleri analiz edilmiş ve farklı balık türlerinin tanınmasına yönelik bir makine öğrenmesi altyapısı oluşturulmuştur.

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

Bu aşama veri setinin analizine yöneliktir; henüz eğitilmiş bir nesne tespit modelinin parçası değildir.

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
- Nesne tespiti modelinin geliştirilmesi.
- Balık türlerine ilişkin bilgilendirme altyapısının oluşturulması.
- Sınıflandırma ve nesne tespiti sistemlerinin ortak bir uygulama altyapısında birleştirilmesi.

## Proje Durumu

BalıkPusula aktif geliştirme aşamasındadır. Görüntü sınıflandırma altyapısı tamamlanmış olup veri seti genişletme ve nesne tespiti çalışmaları devam etmektedir.