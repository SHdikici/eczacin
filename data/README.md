# Veri Klasörü Rehberi

Sağlanacak ilaç kutusu fotoğrafları ve etiketler Google Colab'a `.zip` olarak yüklenecektir.

## Önerilen `.zip` İçeriği

```text
ilac_verisi.zip
├── images/
│   ├── train/
│   ├── val/
│   └── test/        # (isteğe bağlı, nihai değerlendirme için önerilir)
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

> Büyük görüntüler, `.zip` dosyaları ve eğitilmiş ağırlıklar `.gitignore` ile repo dışında tutulur.

## `ilac_listesi.csv` Şablonu

Sağlayacağınız verideki ilaçlardan oluşturulacak tablo için önerilen sütunlar:

```csv
ilac_adi,etkin_madde,dozaj,form,kisa_not
```
