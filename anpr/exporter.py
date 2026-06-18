import csv
import json
from pathlib import Path
from typing import Any


class ResultExporter:
    @staticmethod
    def simplify(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        simplified = []

        for item in results:
            simplified.append({
                "bbox": item.get("bbox"),
                "confidence": item.get("confidence"),
                "raw_text": item.get("raw_text", ""),
                "normalized_text": item.get("normalized_text", ""),
                "final_text": item.get("final_text", ""),
                "is_valid_format": item.get("is_valid_format", False),
                "status": item.get("status", ""),
                "ocr_crop": item.get("ocr_crop", ""),
                "ocr_variant": item.get("ocr_variant", ""),
            })

        return simplified

    @classmethod
    def save_json(cls, results: list[dict[str, Any]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                cls.simplify(results),
                file,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def save_csv(cls, results: list[dict[str, Any]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

        rows = cls.simplify(results)

        fieldnames = [
            "bbox",
            "confidence",
            "raw_text",
            "normalized_text",
            "final_text",
            "is_valid_format",
            "status",
            "ocr_crop",
            "ocr_variant",
        ]

        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)