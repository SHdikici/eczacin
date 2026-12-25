"""Tesseract OCR modülü (Türkçe dil paketi `tur` ile).

Ön işleme adımlarının katkısını ölçebilmek için hem ham hem de işlenmiş
görüntülerle doğrudan çalıştırılabilir.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np


@dataclass
class OCRResult:
    """OCR çıktısı ve ölçüm bilgileri."""

    text: str
    clean_text: str
    elapsed_ms: float
    psm: int
    lang: str


def clean_ocr_text(raw_text: str) -> str:
    """Tesseract çıktısındaki gereksiz boşluk ve gürültü karakterlerini temizler."""
    text = raw_text.replace("\x0c", " ")
    text = re.sub(r"[^\w\sçğıİöşüÇĞÖŞÜ.,:/+\-()]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def run_tesseract(
    image: np.ndarray,
    lang: str = "tur",
    psm: int = 6,
    oem: int = 3,
) -> OCRResult:
    """Görüntü üzerinde Tesseract OCR çalıştırır ve süreyi (ms) ölçer."""
    import pytesseract

    start = time.perf_counter()
    config = f"--oem {oem} --psm {psm}"
    raw_text = pytesseract.image_to_string(image, lang=lang, config=config)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return OCRResult(
        text=raw_text.strip(),
        clean_text=clean_ocr_text(raw_text),
        elapsed_ms=elapsed_ms,
        psm=psm,
        lang=lang,
    )
