"""Klasik görüntü işleme hattı (OpenCV).

Adımlar:
1. 4 noktalı (OBB) perspektif düzleştirme
2. Parlama (specular highlight) azaltma
3. Gri tonlama, Gauss bulanıklaştırma
4. CLAHE (yerel kontrast / aydınlatma eşitleme)
5. Adaptif eşikleme ve morfolojik temizlik
6. Öncesi/sonrası karşılaştırma görseli üretimi
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def order_points(pts: np.ndarray) -> np.ndarray:
    """4 köşe noktasını [sol-üst, sağ-üst, sağ-alt, sol-alt] sırasına getirir."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # sol-üst
    rect[2] = pts[np.argmax(s)]  # sağ-alt

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # sağ-üst
    rect[3] = pts[np.argmax(diff)]  # sol-alt
    return rect


def warp_perspective_obb(
    image: np.ndarray,
    corners: np.ndarray,
    ensure_horizontal: bool = True,
    padding: int = 8,
) -> np.ndarray:
    """YOLO-OBB'den gelen 4 köşeyi kullanarak kutu yüzeyini düzleştirir."""
    rect = order_points(corners)
    (tl, tr, br, bl) = rect

    width_a = np.linalg.norm(br - bl)
    width_b = np.linalg.norm(tr - tl)
    max_width = max(int(round(max(width_a, width_b))), 1)

    height_a = np.linalg.norm(tr - br)
    height_b = np.linalg.norm(tl - bl)
    max_height = max(int(round(max(height_a, height_b))), 1)

    dst = np.array(
        [
            [padding, padding],
            [max_width + padding - 1, padding],
            [max_width + padding - 1, max_height + padding - 1],
            [padding, max_height + padding - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (max_width + 2 * padding, max_height + 2 * padding),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if ensure_horizontal and warped.shape[0] > warped.shape[1] * 1.15:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)

    return warped


def detect_box_contour(image: np.ndarray) -> Optional[np.ndarray]:
    """Klasik kenar/kontur yöntemiyle (yedek/karşılaştırma) en büyük 4 köşeli kutuyu bulur."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_area = image.shape[0] * image.shape[1]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        if area < 0.08 * img_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)

    # 4 köşe çıkmazsa minimum alanlı döndürülmüş dikdörtgen
    largest = contours[0]
    if cv2.contourArea(largest) < 0.08 * img_area:
        return None
    rect = cv2.minAreaRect(largest)
    return cv2.boxPoints(rect).astype(np.float32)


def reduce_glare(image: np.ndarray, threshold: int = 240) -> np.ndarray:
    """Parlak ilaç kutusu yüzeylerindeki aşırı parlamayı (inpainting ile) hafifletir."""
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        bgr = image.copy()

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Yüksek parlaklık (V) + düşük doygunluk (S) = tipik flaş/lamba parlaması
    glare_mask = cv2.inRange(hsv, (0, 0, threshold), (180, 45, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    glare_mask = cv2.dilate(glare_mask, kernel, iterations=1)

    if cv2.countNonZero(glare_mask) == 0:
        return bgr

    # Çok büyük bir alan seçildiyse metni bozmamak için inpainting uygulama
    ratio = cv2.countNonZero(glare_mask) / float(glare_mask.size)
    if ratio > 0.25:
        return bgr

    return cv2.inpaint(bgr, glare_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)


@dataclass
class PreprocessResult:
    """Ön işleme ara adımlarını saklar (rapor ve ablation karşılaştırmaları için)."""

    original: np.ndarray
    deglared: np.ndarray
    gray: np.ndarray
    denoised: np.ndarray
    clahe: np.ndarray
    adaptive_thresh: np.ndarray
    morph_clean: np.ndarray

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "original": self.original,
            "deglared": self.deglared,
            "gray": self.gray,
            "denoised": self.denoised,
            "clahe": self.clahe,
            "adaptive_thresh": self.adaptive_thresh,
            "morph_clean": self.morph_clean,
        }


def preprocess_for_ocr(
    image: np.ndarray,
    apply_glare_removal: bool = True,
    blur_ksize: int = 3,
    clahe_clip: float = 2.0,
    clahe_grid: Tuple[int, int] = (8, 8),
    block_size: int = 31,
    thresh_c: int = 10,
    upscale_min_height: int = 800,
) -> PreprocessResult:
    """Klasik görüntü işleme hattını uygular ve ara çıktıları döndürür."""
    work = image.copy()

    # Küçük kutu kırpmalarını OCR için büyüt
    h, w = work.shape[:2]
    if h < upscale_min_height:
        scale = upscale_min_height / float(max(h, 1))
        work = cv2.resize(
            work,
            (max(int(w * scale), 1), max(int(h * scale), 1)),
            interpolation=cv2.INTER_CUBIC,
        )

    deglared = reduce_glare(work) if apply_glare_removal else work.copy()
    gray = (
        cv2.cvtColor(deglared, cv2.COLOR_BGR2GRAY)
        if deglared.ndim == 3
        else deglared.copy()
    )

    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    denoised = cv2.GaussianBlur(gray, (k, k), 0)

    clahe_obj = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    clahe_img = clahe_obj.apply(denoised)

    b_size = block_size if block_size % 2 == 1 else block_size + 1
    adaptive = cv2.adaptiveThreshold(
        clahe_img,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        b_size,
        thresh_c,
    )

    # Küçük gürültü noktalarını temizlemek için hafif morfolojik açma/kapama
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    morph_clean = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, morph_kernel)

    return PreprocessResult(
        original=work,
        deglared=deglared,
        gray=gray,
        denoised=denoised,
        clahe=clahe_img,
        adaptive_thresh=adaptive,
        morph_clean=morph_clean,
    )


def estimate_glare_ratio(image: np.ndarray, threshold: int = 240) -> float:
    """Görüntüdeki parlama (yüksek V, düşük S) piksel oranını [0, 1] aralığında ölçer."""
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, threshold), (180, 45, 255))
    return float(cv2.countNonZero(mask)) / float(mask.size)
