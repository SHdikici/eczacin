"""Görme Engelliler ve Yaşlılar İçin İlaç Kutusu Okuma Sistemi — Gradio Arayüzü.

Google Colab veya yerel ortamda çalıştırmak için:
    python app.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from src.detector import MedicineBoxDetector
from src.matcher import MedicineMatcher
from src.ocr_engine import run_tesseract
from src.preprocess import preprocess_for_ocr
from src.tts import DEFAULT_VOICE, synthesize_speech


WEIGHTS_PATH = Path(os.getenv("YOLO_OBB_WEIGHTS", "models/best.pt"))
MEDICINE_CSV = Path(os.getenv("MEDICINE_CSV", "data/ilac_listesi.csv"))

detector = MedicineBoxDetector(weights_path=WEIGHTS_PATH)
matcher = MedicineMatcher(csv_path=MEDICINE_CSV)


def process_medicine_image(
    image_rgb: np.ndarray,
    ocr_source: str,
    psm: int,
    voice: str,
    min_match_score: float,
):
    if image_rgb is None:
        return None, None, None, "Lütfen bir ilaç kutusu fotoğrafı yükleyiniz.", "", None

    start = time.perf_counter()
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # 1. Tespit (YOLO-OBB; ağırlık yoksa klasik kontur yedeği) + perspektif düzleştirme
    annotated_bgr, warped_bgr, method_used, det_conf = detector.detect_and_crop(image_bgr)

    # 2. Klasik görüntü işleme
    prep = preprocess_for_ocr(warped_bgr)

    # 3. OCR girdisini seç
    if ocr_source == "CLAHE (Gri)":
        ocr_input = prep.clahe
    elif ocr_source == "Adaptif Eşik + Morfoloji":
        ocr_input = prep.morph_clean
    else:
        ocr_input = prep.original

    ocr_res = run_tesseract(ocr_input, lang="tur", psm=int(psm))

    # 4. İlaç listesi eşleştirme
    match = matcher.match(ocr_res.clean_text, min_score=float(min_match_score))
    if match is not None:
        speech_text = match.to_speech_text()
        match_summary = (
            f"**Eşleşen İlaç:** {match.ilac_adi} (Skor: {match.score:.1f})\n"
            f"**Etkin Madde:** {match.etkin_madde or '-'}\n"
            f"**Dozaj:** {match.dozaj or '-'}\n"
            f"**Form:** {match.form or '-'}\n"
            f"**Not:** {match.kisa_not or '-'}"
        )
    else:
        speech_text = (
            f"İlaç listesinde kesin eşleşme bulunamadı. Okunan metin: {ocr_res.clean_text[:180]}"
            if ocr_res.clean_text
            else "İlaç kutusu üzerindeki yazı okunamadı. Lütfen daha aydınlık bir fotoğraf çekiniz."
        )
        match_summary = "İlaç listesinde eşleşme bulunamadı (data/ilac_listesi.csv dosyasını kontrol edin)."

    # 5. Sesli çıktı (edge-tts, yedek gTTS)
    audio_path, tts_engine = synthesize_speech(
        speech_text,
        output_path="outputs/audio/sonuc.mp3",
        voice=voice,
    )

    total_sec = time.perf_counter() - start
    conf_str = f"{det_conf:.2f}" if det_conf is not None else "-"
    info_md = (
        f"{match_summary}\n\n"
        f"---\n"
        f"**Tespit Yöntemi:** `{method_used}` (güven: `{conf_str}`)\n"
        f"**OCR Girdisi:** `{ocr_source}` | **OCR Süresi:** `{ocr_res.elapsed_ms:.0f} ms`\n"
        f"**TTS Motoru:** `{tts_engine}` | **Toplam Süre:** `{total_sec:.2f} sn`"
    )

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    warped_rgb = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
    processed_preview = (
        cv2.cvtColor(ocr_input, cv2.COLOR_GRAY2RGB)
        if ocr_input.ndim == 2
        else cv2.cvtColor(ocr_input, cv2.COLOR_BGR2RGB)
    )

    return (
        annotated_rgb,
        warped_rgb,
        processed_preview,
        info_md,
        ocr_res.clean_text,
        audio_path,
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Eczacın — İlaç Kutusu Okuma ve Sesli Bilgilendirme") as demo:
        gr.Markdown(
            "# Eczacın — İlaç Kutusu Okuma ve Sesli Bilgilendirme Sistemi\n"
            "YOLO26-OBB + Klasik Görüntü İşleme + Tesseract OCR (`tur`) + `edge-tts`"
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="numpy", label="İlaç Kutusu Fotoğrafı")
                ocr_source = gr.Radio(
                    choices=["CLAHE (Gri)", "Adaptif Eşik + Morfoloji", "Ham Kırpılmış"],
                    value="CLAHE (Gri)",
                    label="OCR Ön İşleme Modu",
                )
                psm = gr.Slider(3, 13, value=6, step=1, label="Tesseract PSM Modu")
                voice = gr.Dropdown(
                    choices=["tr-TR-EmelNeural", "tr-TR-AhmetNeural"],
                    value=DEFAULT_VOICE,
                    label="Türkçe Ses (edge-tts)",
                )
                min_score = gr.Slider(
                    30, 95, value=55, step=1, label="Minimum Eşleştirme Skoru"
                )
                run_btn = gr.Button("Analiz Et ve Seslendir", variant="primary")

            with gr.Column(scale=2):
                with gr.Row():
                    out_det = gr.Image(label="1. Tespit (YOLO-OBB / Kontur)")
                    out_warp = gr.Image(label="2. Perspektif Düzleştirilmiş")
                    out_proc = gr.Image(label="3. OCR Girdisi")
                out_audio = gr.Audio(label="Sesli Bilgilendirme", type="filepath")
                out_info = gr.Markdown(label="Sonuç ve Performans Özeti")
                out_ocr = gr.Textbox(label="Ham / Temiz OCR Metni", lines=4)

        run_btn.click(
            fn=process_medicine_image,
            inputs=[input_img, ocr_source, psm, voice, min_score],
            outputs=[out_det, out_warp, out_proc, out_info, out_ocr, out_audio],
        )
    return demo


if __name__ == "__main__":
    share_flag = os.getenv("GRADIO_SHARE", "0") == "1"
    build_demo().launch(share=share_flag)
