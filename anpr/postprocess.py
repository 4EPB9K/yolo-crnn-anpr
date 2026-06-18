import re
from typing import Any


class RussianPlateNormalizer:
    pattern = re.compile(r"^[ABCEHKMOPTXY]\d{3}[ABCEHKMOPTXY]{2}\d{2,3}$")

    cyr_to_lat = {
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M",
        "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
        "У": "Y", "Х": "X",
    }

    digit_fix = {
        "O": "0", "О": "0", "Q": "0", "D": "0",
        "I": "1", "L": "1", "|": "1",
        "Z": "2",
        "S": "5",
        "B": "8", "В": "8",
        "G": "6",
        "T": "7",
        "A": "4",
        "E": "3",
    }

    letter_fix = {
        "0": "O",
        "8": "B",
        "4": "A",
        "6": "B",
        "3": "E",
        "9": "P",
        "1": "I",
    }

    @classmethod
    def normalize(cls, value: str) -> str:
        if not value:
            return ""

        cleaned = []

        for char in value.upper():
            char = cls.cyr_to_lat.get(char, char)

            if char.isalnum():
                cleaned.append(char)

        return "".join(cleaned)

    @classmethod
    def is_valid(cls, value: str) -> bool:
        normalized = cls.normalize(value)
        return bool(cls.pattern.match(normalized))

    @classmethod
    def fix_by_position(cls, value: str) -> str:
        normalized = cls.normalize(value)

        if len(normalized) not in (8, 9):
            return normalized

        letter_positions = {0, 4, 5}
        result = []

        for index, char in enumerate(normalized):
            if index in letter_positions:
                result.append(cls.letter_fix.get(char, char))
            else:
                result.append(cls.digit_fix.get(char, char))

        return "".join(result)

    @classmethod
    def process(cls, raw_value: str) -> dict[str, Any]:
        normalized = cls.normalize(raw_value)

        if cls.is_valid(normalized):
            return {
                "raw_text": raw_value,
                "normalized_text": normalized,
                "final_text": normalized,
                "is_valid": True,
                "status": "valid",
            }

        corrected = cls.fix_by_position(normalized)

        if corrected != normalized and cls.is_valid(corrected):
            return {
                "raw_text": raw_value,
                "normalized_text": normalized,
                "final_text": corrected,
                "is_valid": True,
                "status": "corrected_by_format",
            }

        if len(normalized) < 8:
            status = "invalid_too_short"
        elif len(normalized) > 9:
            status = "invalid_too_long"
        else:
            status = "invalid_format"

        return {
            "raw_text": raw_value,
            "normalized_text": normalized,
            "final_text": normalized,
            "is_valid": False,
            "status": status,
        }