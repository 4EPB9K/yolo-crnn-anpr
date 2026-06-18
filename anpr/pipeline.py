from collections import Counter
from typing import Any

import numpy as np

from anpr.config import AppConfig
from anpr.postprocess import RussianPlateNormalizer
from anpr.preprocessing import PlateImagePreprocessor
from anpr.recognizer import PlateTextRecognizer


class LicensePlatePipeline:
    def __init__(self, config: AppConfig, recognizer: PlateTextRecognizer):
        self.config = config
        self.recognizer = recognizer
        self.preprocessor = PlateImagePreprocessor(config)

        self.track_history: dict[int, list[str]] = {}
        self.track_buffer_size = 15

    def recognize_plate(self, plate_image: np.ndarray, debug_prefix: str) -> dict[str, Any]:
        variants = self.preprocessor.build_variants(plate_image)
        self.preprocessor.save_debug_variants(variants, debug_prefix)

        attempts = []

        early_accept = {
            "original",
            "gray",
            "contrast",
            "contrast_sharp",
            "rotate_-5",
            "rotate_-3",
            "rotate_3",
            "rotate_5",
            "rotate_-5_contrast",
            "rotate_-3_contrast",
            "rotate_3_contrast",
            "rotate_5_contrast",
        }

        for variant_name, variant_image in variants:
            raw_text = self.recognize_with_tta(variant_image)
            processed = RussianPlateNormalizer.process(raw_text)

            processed["variant"] = variant_name
            processed["score"] = self.score_result(processed)

            attempts.append(processed)

            if variant_name in early_accept and processed["is_valid"]:
                processed["attempts"] = attempts
                return processed

        if not attempts:
            return {
                "raw_text": "",
                "normalized_text": "",
                "final_text": "",
                "is_valid": False,
                "status": "no_ocr_attempts",
                "variant": "",
                "score": 0,
                "attempts": [],
            }

        valid_attempts = [item for item in attempts if item["is_valid"]]
        best = max(valid_attempts or attempts, key=lambda item: item["score"])
        best["attempts"] = attempts

        return best

    def recognize_with_tta(self, image: np.ndarray) -> str:
        results = []

        for gamma in (0.8, 1.0, 1.3):
            adjusted = np.clip(
                image.astype(np.float32) * gamma,
                0,
                255,
            ).astype(np.uint8)

            text = self.recognizer.recognize(adjusted)
            results.append(text)

            if RussianPlateNormalizer.is_valid(text):
                return text

        if not results:
            return ""

        return Counter(results).most_common(1)[0][0]

    def score_result(self, processed: dict[str, Any]) -> int:
        score = 0

        if processed.get("is_valid"):
            score += 100

        if processed.get("status") == "valid":
            score += 30

        if processed.get("status") == "corrected_by_format":
            score += 10

        if len(processed.get("final_text", "")) in (8, 9):
            score += 10

        score += min(len(processed.get("normalized_text", "")), 9)

        return score

    def vote_by_position(self, candidates: list[str]) -> str:
        valid = [item for item in candidates if len(item) in (8, 9)]

        if not valid:
            return max(candidates, key=len) if candidates else ""

        length_counter = Counter(len(item) for item in valid)
        best_length = length_counter.most_common(1)[0][0]

        group = [item for item in valid if len(item) == best_length]

        result = []

        for position in range(best_length):
            chars = Counter(item[position] for item in group)
            result.append(chars.most_common(1)[0][0])

        return "".join(result)

    def stabilize_text(self, track_id: int, new_text: str) -> str:
        if not new_text:
            return ""

        history = self.track_history.setdefault(track_id, [])
        history.append(new_text)

        if len(history) > self.track_buffer_size:
            history.pop(0)

        counts = Counter(history)
        best_text, best_count = counts.most_common(1)[0]

        voted = self.vote_by_position(history)

        if best_count >= 3:
            return best_text

        if RussianPlateNormalizer.is_valid(voted):
            return voted

        return ""

    def process_frame(
        self,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        for index, detection in enumerate(detections):
            bbox = detection["bbox"]
            crops = self.preprocessor.make_crops(frame, bbox)

            if not crops:
                detection.update({
                    "text": "",
                    "raw_text": "",
                    "is_valid_format": False,
                    "status": "empty_roi",
                })
                continue

            best_recognition = None

            for crop_name, crop in crops:
                recognition = self.recognize_plate(
                    crop,
                    debug_prefix=f"plate_{index + 1}_{crop_name}",
                )

                recognition["crop_name"] = crop_name

                if recognition["is_valid"]:
                    if best_recognition is None:
                        best_recognition = recognition
                    elif (
                        recognition["status"] == "valid"
                        and best_recognition["status"] != "valid"
                    ):
                        best_recognition = recognition
                elif best_recognition is None:
                    best_recognition = recognition
                elif (
                    not best_recognition["is_valid"]
                    and recognition["score"] > best_recognition["score"]
                ):
                    best_recognition = recognition

            if best_recognition is None:
                detection.update({
                    "text": "",
                    "raw_text": "",
                    "is_valid_format": False,
                    "status": "no_recognition",
                })
                continue

            final_text = best_recognition["final_text"]
            is_valid = best_recognition["is_valid"]

            detection.update({
                "raw_text": best_recognition["raw_text"],
                "normalized_text": best_recognition["normalized_text"],
                "final_text": final_text,
                "is_valid_format": is_valid,
                "status": best_recognition["status"],
                "ocr_variant": best_recognition["variant"],
                "ocr_crop": best_recognition.get("crop_name", ""),
                "ocr_attempts": best_recognition["attempts"],
            })

            if "track_id" in detection:
                if is_valid:
                    stable_text = self.stabilize_text(detection["track_id"], final_text)
                    detection["text"] = stable_text or final_text
                else:
                    detection["text"] = f"INVALID:{best_recognition['raw_text']}"
            else:
                detection["text"] = (
                    final_text
                    if is_valid
                    else f"INVALID:{best_recognition['raw_text']}"
                )

        return detections