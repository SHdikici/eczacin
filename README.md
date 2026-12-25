# Görme Engelliler ve Yaşlılar İçin İlaç Kutusu Okuma ve Sesli Bilgilendirme Sistemi

YZM209 – Sayısal Görüntü İşleme dersi kapsamında geliştirilen; telefonla çekilen Türkçe ilaç kutusu fotoğraflarından **klasik görüntü işleme**, **YOLO tabanlı tespit** (ders uygulamalarıyla uyumlu), **OCR** ve **sesli bilgilendirme (TTS)** ile ilaç bilgilerini okuyan prototip sistem.

> Çalışma ortamı: **Google Colab** (veri `zip` olarak yüklenir).

## Seçilen Teknolojiler

- **Tespit / Düzleştirme:** `YOLO26n-OBB` (Ultralytics yönlü kutu tespiti)
- **Klasik Görüntü İşleme:** OpenCV (gri tonlama, Gauss, CLAHE, adaptif eşikleme, perspektif düzleştirme, morfoloji)
- **OCR:** `Tesseract` (`tur` Türkçe dil paketi)
- **Eşleştirme:** `rapidfuzz` (sağlanan veriden oluşturulan `data/ilac_listesi.csv`)
- **Sesli Çıktı (TTS):** `edge-tts` (`gTTS` yedekli)
- **Arayüz:** `Gradio` (`share=True` ile Colab canlı demo)

## Proje Klasör Yapısı

```text
GoruntuIslemeProje/
├── data/
│   ├── raw/                  # Ham ilaç kutusu fotoğrafları (git'e eklenmez)
│   ├── processed/            # Ön işleme ve düzleştirme çıktıları (git'e eklenmez)
│   ├── yolo/                 # Etiketlenmiş YOLO veri seti (images/, labels/, data.yaml)
│   ├── ilac_listesi.csv      # Sağlanan verideki ilaçlardan oluşturulacak bilgi listesi
│   └── README.md             # Veri hazırlama ve zip formatı rehberi
├── models/                   # Eğitilmiş model ağırlıkları (*.pt git'e eklenmez)
├── notebooks/                # Google Colab notebook dosyaları
│   └── README.md
├── outputs/
│   ├── audio/                # Üretilen ses dosyaları (TTS)
│   ├── figures/              # Öncesi/sonrası görselleri, karışıklık matrisi, grafikler
│   └── logs/                 # Deney ve hız/doğruluk ölçüm kayıtları
├── raporlar/
│   └── SENERHAMZADIKICI.docx # Proje öneri formu (mevcut dosya)
├── src/
│   ├── __init__.py
│   ├── preprocess.py         # Klasik görüntü işleme (gri tonlama, Gauss, CLAHE, adaptif eşik, perspektif, morfoloji)
│   ├── detector.py           # YOLO modeli ile kutu / bölge tespiti ve kırpma
│   ├── ocr_engine.py         # Tesseract ve PaddleOCR karşılaştırmalı metin okuma
│   ├── matcher.py            # İlaç listesiyle bulanık eşleştirme (fuzzy matching)
│   └── tts.py                # Türkçe sesli çıktı üretimi
├── app.py                    # Demo arayüzü (Colab uyumlu)
├── requirements.txt          # Gerekli Python paketleri
└── README.md
```

## Hedefler (Proje Öneri Formuyla Uyumlu)

- **H1:** En az 30 farklı ilaç kutusu fotoğrafından oluşan veri seti ve ön işleme adımları (≥ %90 parlama/aydınlatma iyileşmesi, öncesi/sonrası görselleri)
- **H2:** Kutu sınırlarının tespiti ve perspektif düzleştirme (≥ %85 başarı)
- **H3:** Metin bölgelerinin ayrılması ve OCR ile ilaç adı, etkin madde ve dozaj okuma (≥ %80 ilaç adı doğruluğu)
- **H4:** İlaç listesiyle eşleştirme ve sesli bilgilendirme prototipi (≤ 10 sn yanıt süresi, ≥ %75 doğru seslendirme)
