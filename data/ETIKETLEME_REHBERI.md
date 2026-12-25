# YOLO-OBB Etiketleme Rehberi (İlaç Kutuları)

Bu proje **`yolo26n-obb`** (Oriented Bounding Box / Yönlü Kutu) modeliyle eğitilecektir. Standart dikdörtgen yerine kutunun açısına göre döndürülmüş 4 köşe (OBB) etiketlenir.

## 1. Hangi Araçlar Kullanılabilir?

- **Roboflow (Önerilen — en kolay):**
  - Yeni proje açarken proje türünü **"Object Detection (OBB)"** / **"Oriented Bounding Box"** olarak seç.
  - Polygon veya akıllı araçla kutunun 4 köşesini işaretle.
  - Dışa aktarırken formatı **`YOLOv8 Oriented Bounding Boxes`** (Ultralytics YOLO OBB formatı ile uyumludur) seç.
- **CVAT (Alternatif — ücretsiz / açık kaynak):**
  - Kutu veya poligon ile etiketleyip **Ultralytics YOLO OBB 1.0** formatında dışa aktar.
- **Label Studio (Alternatif):**
  - Rotated rectangle / polygon etiketiyle dışa aktar.

## 2. Etiketleme Sınıfı Önerisi

İki seçenekten birini seçebilirsin:
- **Seçenek A (En hızlı ve önerilen):** Tek sınıf: `ilac_kutusu`
  - Model kutuyu bulur, açısını düzleştirir, ardından klasik görüntü işleme + Tesseract OCR metni okur.
- **Seçenek B (Daha hedefli ama daha fazla etiketleme):** Çoklu sınıf: `ilac_kutusu`, `ilac_adi`, `etkin_madde`, `dozaj`
  - Doğrudan metin bloklarını da tespit eder; ancak her fotoğrafta 3-4 kat daha fazla kutu çizmen gerekir.

## 3. YOLO-OBB Etiket Formatı (`.txt`)

Her görüntü için aynı ada sahip bir `.txt` dosyası oluşur. Her satır:

```text
sinif_id x1 y1 x2 y2 x3 y3 x4 y4
```

Tüm koordinatlar `0` ile `1` arasında normalize edilmiş 4 köşe noktasıdır.

## 4. Çekim ve Veri Çoğaltma (Augmentation) İpuçları

- **Gerçekçi çekimler:** Farklı açılar (eğik/yan/düz), farklı ışıklar (loş/gün ışığı/flaş), parlama olan yüzeyler ve farklı arka planlar kullan.
- **Bölme oranı:** Önerilen bölme `%70 train`, `%20 val`, `%10 test`. **Aynı ilacın benzer çekimlerini** mümkünse aynı bölmede tutmaya dikkat et (veri sızıntısını önlemek için).
- **Augmentation yaparken dikkat!**
  - **Yatay/dikey çevirme (horizontal/vertical flip) KULLANMA!** Yazılar aynalanırsa Tesseract OCR ve insan gözü için bozulur.
  - Güvenli çoğaltmalar: hafif parlaklık/kontrast değişimi, küçük döndürme (`±15°`), hafif bulanıklık/gürültü, küçük kırpma/ölçekleme.

## 5. Colab'a Yüklenecek `.zip` Yapısı

```text
ilac_verisi.zip
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

`data.yaml` örneği:

```yaml
path: /content/data/yolo
train: images/train
val: images/val
test: images/test

names:
  0: ilac_kutusu
```
