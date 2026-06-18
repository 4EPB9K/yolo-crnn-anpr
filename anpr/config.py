from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class AppConfig:
    yolo_model_path: Path = Path("models/yolo/model/best.pt")
    ocr_model_path: Path = Path("models/ocr_crnn/model/crnn_ocr_model_best.pth")

    ocr_img_height: int = 32
    ocr_img_width: int = 128

    ocr_alphabet: str = "0123456789ABCEHKMOPTXY"
    ru_allowed_letters: str = "ABCEHKMOPTXY"

    detection_confidence: float = 0.5
    crop_padding_ratio: float = 0.03
    crop_paddings: tuple[float, ...] = (0.0, 0.03, 0.06, 0.10)

    debug_save_crops: bool = True
    debug_crops_dir: Path = Path("debug_crops")

    device: torch.device = torch.device("cpu")