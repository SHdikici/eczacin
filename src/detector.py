"""Ultralytics YOLO26-OBB tabanlı ilaç kutusu tespit ve düzleştirme modülü."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .preprocess import detect_box_contour, warp_perspective_obb


@dataclass
class OBBDetection:
    """Tek bir yönlü kutu (OBB) tespit sonucu."""

    class_id: int
    class_name: str
    confidence: float
    corners: np.ndarray  # şekil: (4, 2), float32


class MedicineBoxDetector:
    """YOLO-OBB modelini yükler, tespit yapar ve kutuyu perspektifle düzleştirir."""

    def __init__(self, weights_path: str | Path = "models/best.pt", conf: float = 0.25):
        self.weights_path = Path(weights_path)
        self.conf = conf
        self._model = None

        if self.weights_path.exists():
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights_path))

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def detect(self, image: np.ndarray, conf: Optional[float] = None) -> List[OBBDetection]:
        """Görüntüde YOLO-OBB ile ilaç kutularını tespit eder."""
        if self._model is None:
            return []

        threshold = self.conf if conf is None else conf
        results = self._model.predict(source=image, conf=threshold, verbose=False)
        detections: List[OBBDetection] = []

        for result in results:
            if result.obb is None or len(result.obb) == 0:
                continue
            xyxyxyxy = result.obb.xyxyxyxy.cpu().numpy()
            confs = result.obb.conf.cpu().numpy()
            clss = result.obb.cls.cpu().numpy().astype(int)
            names = result.names

            for corners, score, cls_id in zip(xyxyxyxy, confs, clss):
                detections.append(
                    OBBDetection(
                        class_id=int(cls_id),
                        class_name=str(names.get(int(cls_id), cls_id)),
                        confidence=float(score),
                        corners=corners.astype(np.float32),
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_and_crop(
        self,
        image: np.ndarray,
        conf: Optional[float] = None,
        fallback_contour: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, str, Optional[float]]:
        """En iyi ilaç kutusunu bulur, görselleştirir ve perspektif düzleştirir.

        Returns:
            (annotated_image, cropped_warped_image, method_used, confidence)
        """
        annotated = image.copy()
        detections = self.detect(image, conf=conf)

        if detections:
            best = detections[0]
            pts = best.corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], isClosed=True, color=(0, 200, 0), thickness=3)
            label = f"{best.class_name} {best.confidence:.2f}"
            x0, y0 = int(best.corners[0][0]), max(int(best.corners[0][1]) - 10, 20)
            cv2.putText(
                annotated,
                label,
                (x0, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 200, 0),
                2,
                cv2.LINE_AA,
            )
            warped = warp_perspective_obb(image, best.corners)
            return annotated, warped, "yolo_obb", best.confidence

        if fallback_contour:
            contour_pts = detect_box_contour(image)
            if contour_pts is not None:
                pts = contour_pts.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [pts], isClosed=True, color=(0, 165, 255), thickness=3)
                warped = warp_perspective_obb(image, contour_pts)
                return annotated, warped, "classic_contour", None

        return annotated, image.copy(), "full_image", None
