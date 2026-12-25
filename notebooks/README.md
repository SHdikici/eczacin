# Google Colab Notebook'ları

Veri seti ve model/OCR/TTS kararları netleştikten sonra burada şu notebook'lar oluşturulacaktır:

1. `01_veri_ve_onislem_analizi.ipynb` — Veri keşfi, öncesi/sonrası klasik görüntü işleme ve perspektif düzleştirme karşılaştırmaları (`H1–H2`)
2. `02_yolo_egitim.ipynb` — Seçilen YOLO modelinin eğitimi, mAP/PR/confusion matrix çıktıları ve ön eğitimli vs. sıfırdan karşılaştırma (`H2–H3`)
3. `03_ocr_karsilastirma_ve_ablation.ipynb` — Ham görüntü vs. klasik ön işleme vs. YOLO + ön işleme, Tesseract vs. PaddleOCR kıyaslaması (`H3`)
4. `04_pipeline_ve_arayuz.ipynb` — İlaç listesi eşleştirme, TTS sesli çıktı süre/doğruluk ölçümü ve Gradio demo arayüzü (`H4`)
