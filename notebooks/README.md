# Google Colab Notebook'ları

1. `01_ortam_kurulumu_ve_veri_kontrol.ipynb` — Repo kurulumu, `tesseract-ocr-tur` ve `requirements.txt` kurulumu, GPU kontrolü, Roboflow YOLO-OBB `.zip` açma ve doğrulama (`H1`)
2. `02_yolo_obb_egitim.ipynb` — `yolo26n-obb` eğitimi (`fliplr=0.0`, `flipud=0.0`), isteğe bağlı sıfırdan karşılaştırma, `results.png` / `confusion_matrix.png` / `BoxPR_curve.png` ve `models/best.pt` kaydı (`H2–H3`)
3. `03_klasik_onislem_ocr_ablation.ipynb` — Parlama oranı ölçümü ve ham görüntü vs. CLAHE vs. adaptif eşik + morfoloji OCR karşılaştırması (`H1–H3`)
4. `04_tam_sistem_ve_gradio_demo.ipynb` — İlaç listesi eşleştirme, `edge-tts` sesli çıktı ve canlı `Gradio` (`share=True`) demo arayüzü (`H4`)
