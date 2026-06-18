from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

from anpr.config import AppConfig


class PlateDetector:
    def __init__(self, config: AppConfig):
        self.config = config
        self.model = YOLO(str(config.yolo_model_path))
        self.model.to(config.device)

        print("Детектор номеров загружен.")

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        predictions = self.model.predict(
            frame,
            verbose=False,
            device=self.config.device,
        )

        result = []

        for box_data in predictions[0].boxes.data:
            x1, y1, x2, y2, confidence, _ = box_data.cpu().numpy()

            if confidence >= self.config.detection_confidence:
                result.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(confidence),
                })

        return result

    def track(self, frame: np.ndarray) -> list[dict[str, Any]]:
        predictions = self.model.track(
            frame,
            persist=True,
            verbose=False,
            device=self.config.device,
        )

        result = []
        boxes = predictions[0].boxes

        if boxes.id is None:
            return result

        track_ids = boxes.id.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()

        for coords, track_id, confidence in zip(coordinates, track_ids, confidences):
            if confidence >= self.config.detection_confidence:
                result.append({
                    "bbox": [
                        int(coords[0]),
                        int(coords[1]),
                        int(coords[2]),
                        int(coords[3]),
                    ],
                    "confidence": float(confidence),
                    "track_id": track_id,
                })

        return result