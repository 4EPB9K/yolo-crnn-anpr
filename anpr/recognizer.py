import cv2
import torch
import torch.nn as nn
from torchvision import transforms

from anpr.config import AppConfig


class PlateCRNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
        )

        self.rnn = nn.LSTM(
            input_size=512 * 2,
            hidden_size=256,
            bidirectional=True,
            num_layers=2,
            batch_first=True,
        )

        self.classifier = nn.Linear(512, num_classes)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.cnn(image)

        batch, channels, height, width = features.size()
        sequence = features.reshape(batch, channels * height, width)
        sequence = sequence.permute(0, 2, 1)

        sequence, _ = self.rnn(sequence)

        logits = self.classifier(sequence)
        logits = logits.permute(1, 0, 2)

        return nn.functional.log_softmax(logits, dim=2)


class PlateTextRecognizer:
    def __init__(self, config: AppConfig):
        self.config = config

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Grayscale(),
            transforms.Resize(
                (config.ocr_img_height, config.ocr_img_width),
                interpolation=transforms.InterpolationMode.LANCZOS,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

        self.index_to_char = {
            index + 1: char
            for index, char in enumerate(config.ocr_alphabet)
        }
        self.index_to_char[0] = ""

        num_classes = len(config.ocr_alphabet) + 1

        model = PlateCRNN(num_classes).to(config.device)
        state = torch.load(config.ocr_model_path, map_location=config.device)
        model.load_state_dict(state)
        model.eval()

        self.model = model

        print("OCR-распознаватель загружен.")

    @torch.no_grad()
    def recognize(self, plate_image) -> str:
        if plate_image is None or plate_image.size == 0:
            return ""

        tensor = self.transform(plate_image).unsqueeze(0).to(self.config.device)
        prediction = self.model(tensor)

        return self._decode_ctc(prediction)

    def _decode_ctc(self, prediction: torch.Tensor) -> str:
        best_path = prediction.permute(1, 0, 2).argmax(dim=2)[0]

        result = []
        previous_index = 0

        for item in best_path:
            index = item.item()

            if index != 0 and index != previous_index:
                result.append(self.index_to_char.get(index, ""))

            previous_index = index

        return "".join(result)