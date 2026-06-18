from typing import Any

import cv2
import numpy as np


class PlateResultDrawer:
    @staticmethod
    def draw(frame: np.ndarray, results: list[dict[str, Any]]) -> np.ndarray:
        for result in results:
            x1, y1, x2, y2 = result["bbox"]
            label = result.get("text", "")

            color = (
                (0, 255, 0)
                if result.get("is_valid_format", False)
                else (0, 165, 255)
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2,
            )

            cv2.putText(
                frame,
                label,
                (x1, max(30, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2,
            )

        return frame