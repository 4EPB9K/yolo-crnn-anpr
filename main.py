import argparse
from pathlib import Path

import cv2

from anpr.exporter import ResultExporter
from anpr.config import AppConfig
from anpr.detector import PlateDetector
from anpr.pipeline import LicensePlatePipeline
from anpr.recognizer import PlateTextRecognizer
from anpr.visualizer import PlateResultDrawer


def is_video_source(source: str) -> bool:
    video_extensions = (".mp4", ".avi", ".mov", ".mkv")
    return source.isnumeric() or source.lower().endswith(video_extensions)


def print_image_results(source: str, results: list[dict]) -> None:
    print(f"\nИсточник: {Path(source).name}")

    if not results:
        print("Номера не найдены.")
        return

    for index, result in enumerate(results, start=1):
        print(f"\nКандидат #{index}")
        print(f"  BBox:                {result['bbox']}")
        print(f"  Уверенность:         {result['confidence']:.2f}")
        print(f"  Сырой OCR:           {result.get('raw_text', '')}")
        print(f"  Нормализованный OCR: {result.get('normalized_text', '')}")
        print(f"  Итоговый результат:  {result.get('final_text', '')}")
        print(f"  Валиден РФ:          {result.get('is_valid_format', False)}")
        print(f"  Статус:              {result.get('status', '')}")
        print(f"  Лучший crop:         {result.get('ocr_crop', '')}")
        print(f"  Лучший вариант OCR:  {result.get('ocr_variant', '')}")

        print("  Попытки OCR:")
        for attempt in result.get("ocr_attempts", []):
            print(
                f"    {attempt.get('variant', ''):24s} "
                f"raw={attempt.get('raw_text', ''):12s} "
                f"final={attempt.get('final_text', ''):12s} "
                f"valid={str(attempt.get('is_valid', False)):5s} "
                f"status={attempt.get('status', '')}"
            )


def process_image(
    source: str,
    detector: PlateDetector,
    pipeline: LicensePlatePipeline,
    config: AppConfig,
    save_json: str | None = None,
    save_csv: str | None = None,
    save_image: str | None = None,
) -> None:
    frame = cv2.imread(source)

    if frame is None:
        raise OSError(f"Не удалось открыть изображение: {source}")

    detections = detector.detect(frame)
    results = pipeline.process_frame(frame, detections)

    print_image_results(source, results)

    drawn_frame = PlateResultDrawer.draw(frame.copy(), results)

    if save_json:
        ResultExporter.save_json(results, Path(save_json))
        print(f"JSON сохранён: {save_json}")

    if save_csv:
        ResultExporter.save_csv(results, Path(save_csv))
        print(f"CSV сохранён: {save_csv}")

    if save_image:
        Path(save_image).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save_image, drawn_frame)
        print(f"Изображение с разметкой сохранено: {save_image}")

    if config.debug_save_crops:
        print(f"\nDebug-crops сохранены в: {config.debug_crops_dir}")

    cv2.imshow("ANPR Result", drawn_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_video(
    source: str,
    detector: PlateDetector,
    pipeline: LicensePlatePipeline,
) -> None:
    capture_source = int(source) if source.isnumeric() else source
    cap = cv2.VideoCapture(capture_source)

    if not cap.isOpened():
        raise OSError(f"Не удалось открыть видеоисточник: {source}")

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        detections = detector.track(frame)
        results = pipeline.process_frame(frame, detections)

        frame = PlateResultDrawer.draw(frame, results)
        cv2.imshow("ANPR Result", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ANPR-система для распознавания автомобильных номеров."
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Путь к изображению, видеофайлу или ID камеры.",
    )

    parser.add_argument(
        "--save-json",
        help="Путь для сохранения результата в JSON.",
    )

    parser.add_argument(
        "--save-csv",
        help="Путь для сохранения результата в CSV.",
    )

    parser.add_argument(
        "--save-image",
        help="Путь для сохранения изображения с разметкой.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = AppConfig()

    try:
        detector = PlateDetector(config)
        recognizer = PlateTextRecognizer(config)
        pipeline = LicensePlatePipeline(config, recognizer)

        if is_video_source(args.source):
            process_video(args.source, detector, pipeline)
        else:
            process_image(
                args.source,
                detector,
                pipeline,
                config,
                save_json=args.save_json,
                save_csv=args.save_csv,
                save_image=args.save_image,
            )

    except (OSError, FileNotFoundError) as error:
        print(f"Критическая ошибка: {error}")
    except Exception as error:
        print(f"Непредвиденная ошибка: {error}")


if __name__ == "__main__":
    main()
