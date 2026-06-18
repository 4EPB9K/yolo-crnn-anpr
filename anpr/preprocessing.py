from pathlib import Path

import cv2
import numpy as np

from anpr.config import AppConfig


class PlateImagePreprocessor:
    def __init__(self, config: AppConfig):
        self.config = config
        self.config.debug_crops_dir.mkdir(parents=True, exist_ok=True)

    def upscale(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        target_width, target_height = 400, 100

        if width >= target_width and height >= target_height:
            return image

        scale = max(target_width / width, target_height / height)
        new_size = (int(width * scale), int(height * scale))

        return cv2.resize(image, new_size, interpolation=cv2.INTER_LANCZOS4)

    def expand_box(self, frame: np.ndarray, bbox: list[int], padding: float) -> list[int]:
        frame_height, frame_width = frame.shape[:2]
        x1, y1, x2, y2 = bbox

        box_width = x2 - x1
        box_height = y2 - y1

        pad_x = int(box_width * padding)
        pad_y = int(box_height * padding)

        return [
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(frame_width, x2 + pad_x),
            min(frame_height, y2 + pad_y),
        ]

    def make_crops(self, frame: np.ndarray, bbox: list[int]) -> list[tuple[str, np.ndarray]]:
        crops = []

        for padding in self.config.crop_paddings:
            x1, y1, x2, y2 = self.expand_box(frame, bbox, padding)
            crop = frame[y1:y2, x1:x2]

            if crop.size > 0:
                crops.append((f"padding_{padding:.2f}", crop))

        return crops

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        gray = self.to_gray(image)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        return clahe.apply(gray)

    def to_gray(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        return image.copy()

    def sharpen(self, image: np.ndarray) -> np.ndarray:
        kernel = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0],
        ])

        return cv2.filter2D(image, -1, kernel)

    def rotated_versions(self, image: np.ndarray) -> list[tuple[str, np.ndarray]]:
        variants = []
        height, width = image.shape[:2]
        center = (width // 2, height // 2)

        for angle in (-5, -3, 3, 5):
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                image,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            variants.append((f"rotate_{angle}", rotated))

        return variants

    def threshold_versions(self, image: np.ndarray) -> list[tuple[str, np.ndarray]]:
        gray = self.to_gray(image)
        clahe = self.enhance_contrast(gray)
        blurred = cv2.GaussianBlur(clahe, (3, 3), 0)

        _, otsu = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            11,
        )

        return [
            ("otsu", otsu),
            ("otsu_inverted", cv2.bitwise_not(otsu)),
            ("adaptive", adaptive),
            ("adaptive_inverted", cv2.bitwise_not(adaptive)),
        ]

    def order_points(self, points: np.ndarray) -> np.ndarray:
        rectangle = np.zeros((4, 2), dtype="float32")

        coordinate_sum = points.sum(axis=1)
        rectangle[0] = points[np.argmin(coordinate_sum)]
        rectangle[2] = points[np.argmax(coordinate_sum)]

        coordinate_diff = np.diff(points, axis=1)
        rectangle[1] = points[np.argmin(coordinate_diff)]
        rectangle[3] = points[np.argmax(coordinate_diff)]

        return rectangle

    def perspective_transform(self, image: np.ndarray, points: np.ndarray) -> np.ndarray:
        rect = self.order_points(points)
        top_left, top_right, bottom_right, bottom_left = rect

        width_bottom = np.linalg.norm(bottom_right - bottom_left)
        width_top = np.linalg.norm(top_right - top_left)
        output_width = max(int(width_bottom), int(width_top))

        height_right = np.linalg.norm(top_right - bottom_right)
        height_left = np.linalg.norm(top_left - bottom_left)
        output_height = max(int(height_right), int(height_left))

        if output_width <= 0 or output_height <= 0:
            return image

        destination = np.array([
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ], dtype="float32")

        matrix = cv2.getPerspectiveTransform(rect, destination)

        return cv2.warpPerspective(image, matrix, (output_width, output_height))

    def correct_perspective_if_possible(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.size == 0:
            return image

        gray = self.to_gray(image)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        _, binary = cv2.threshold(
            blurred,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        contours, _ = cv2.findContours(
            binary.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if not contours:
            return image

        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

            if len(approx) == 4:
                return self.perspective_transform(image, approx.reshape(4, 2))

        return image

    def build_variants(self, image: np.ndarray) -> list[tuple[str, np.ndarray]]:
        if image is None or image.size == 0:
            return []

        image = self.upscale(image)

        variants = [("original", image)]

        gray = self.to_gray(image)
        variants.append(("gray", gray))

        contrast = self.enhance_contrast(image)
        variants.append(("contrast", contrast))
        variants.append(("contrast_sharp", self.sharpen(contrast)))

        rotations = self.rotated_versions(image)
        variants.extend(rotations)

        for name, rotated in rotations:
            variants.append((f"{name}_contrast", self.enhance_contrast(rotated)))

        perspective = self.correct_perspective_if_possible(image)

        if perspective is not None and perspective.size > 0:
            variants.append(("perspective", perspective))
            variants.append(("perspective_contrast", self.enhance_contrast(perspective)))

        variants.extend(self.threshold_versions(image))

        return variants

    def save_debug_variants(
        self,
        variants: list[tuple[str, np.ndarray]],
        prefix: str,
    ) -> None:
        if not self.config.debug_save_crops:
            return

        for name, image in variants:
            if image is None or image.size == 0:
                continue

            path = self.config.debug_crops_dir / f"{prefix}_{name}.jpg"
            cv2.imwrite(str(path), image)