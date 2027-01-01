"""Tesseract OCR modülü (Türkçe dil paketi `tur` ile).

Özellikler:
- Ham veya ön işlenmiş görüntülerde tekli OCR çalıştırma
- Kutu içi metin ters/yan geldiğinde 0° / 90° / 180° / 270° deneyip en iyi açıyı seçme
- Birden fazla PSM modunu (ör. 3, 6, 11) kıyaslama desteği
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Iterable, Tuple

import cv2
import numpy as np


@dataclass
class OCRResult:
    """OCR çıktısı ve ölçüm bilgileri."""

    text: str
    clean_text: str
    elapsed_ms: float
    psm: int
    lang: str
    angle: int = 0
    avg_conf: float = 0.0


def clean_ocr_text(raw_text: str) -> str:
    """Tesseract çıktısındaki gereksiz boşluk ve gürültü karakterlerini temizler."""
    text = raw_text.replace("\x0c", " ")
    text = re.sub(r"[^\w\sçğıİöşüÇĞÖŞÜ.,:/+\-()]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _rotate_image(image: np.ndarray, angle: int) -> np.ndarray:
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image


def _score_tesseract_data(data: dict) -> Tuple[float, float]:
    """Tesseract `image_to_data` çıktısından (toplam_skor, ortalama_güven) hesaplar."""
    confs = []
    good_chars = 0
    for txt, conf_raw in zip(data.get("text", []), data.get("conf", [])):
        word = (txt or "").strip()
        if not word:
            continue
        try:
            conf = float(conf_raw)
        except (TypeError, ValueError):
            continue
        if conf < 0:
            continue
        alnum = sum(ch.isalnum() for ch in word)
        if alnum < 2:
            continue
        confs.append(conf)
        good_chars += alnum

    if not confs:
        return 0.0, 0.0
    avg_conf = sum(confs) / len(confs)
    # Uzun ve yüksek güvenli kelimeleri tercih et
    score = avg_conf * (good_chars ** 0.5)
    return score, avg_conf


def run_tesseract(
    image: np.ndarray,
    lang: str = "tur",
    psm: int = 6,
    oem: int = 3,
    angle: int = 0,
) -> OCRResult:
    """Görüntü üzerinde Tesseract OCR çalıştırır ve süreyi (ms) ölçer."""
    import pytesseract

    rotated = _rotate_image(image, angle)
    start = time.perf_counter()
    config = f"--oem {oem} --psm {psm}"
    raw_text = pytesseract.image_to_string(rotated, lang=lang, config=config)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return OCRResult(
        text=raw_text.strip(),
        clean_text=clean_ocr_text(raw_text),
        elapsed_ms=elapsed_ms,
        psm=psm,
        lang=lang,
        angle=angle,
    )


def run_tesseract_best_orientation(
    image: np.ndarray,
    lang: str = "tur",
    psm: int = 6,
    oem: int = 3,
    angles: Iterable[int] = (0, 90, 180, 270),
) -> OCRResult:
    """Verilen açılarda (varsayılan 0/90/180/270) OCR dener ve en yüksek skorlu sonucu döndürür."""
    import pytesseract

    start = time.perf_counter()
    config = f"--oem {oem} --psm {psm}"
    best_score = -1.0
    best_conf = 0.0
    best_angle = 0
    best_text = ""

    for angle in angles:
        rotated = _rotate_image(image, angle)
        data = pytesseract.image_to_data(
            rotated,
            lang=lang,
            config=config,
            output_type=pytesseract.Output.DICT,
        )
        score, avg_conf = _score_tesseract_data(data)
        if score > best_score:
            best_score = score
            best_conf = avg_conf
            best_angle = angle
            best_text = " ".join(
                (t or "").strip() for t in data.get("text", []) if (t or "").strip()
            )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return OCRResult(
        text=best_text.strip(),
        clean_text=clean_ocr_text(best_text),
        elapsed_ms=elapsed_ms,
        psm=psm,
        lang=lang,
        angle=best_angle,
        avg_conf=best_conf,
    )
