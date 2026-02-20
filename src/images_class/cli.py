from __future__ import annotations

import argparse
from pathlib import Path
import sys

from images_class.client import LMStudioClient, LMStudioClientError
from images_class.pipeline import ImageAnalysisPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="images-class",
        description="Klasyfikacja obrazow przez LM Studio i przenoszenie wynikow do analyzed/img_x.",
    )
    parser.add_argument(
        "--model",
        default="qwen3-vl-8b-instruct-mlx",
        help="Nazwa modelu w LM Studio (id z /v1/models)",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:1234",
        help="Adres serwera LM Studio",
    )
    parser.add_argument(
        "--to-analyze",
        type=Path,
        default=Path("to_analyze"),
        help="Folder ze zdjeciami do analizy",
    )
    parser.add_argument(
        "--analyzed",
        type=Path,
        default=Path("analyzed"),
        help="Folder wynikowy",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Zatrzymaj dzialanie przy pierwszym bledzie analizy",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    client = LMStudioClient(base_url=args.base_url)
    print(f"Ladowanie modelu '{args.model}' z {args.base_url}...", flush=True)

    try:
        load_result = client.ensure_model_loaded(args.model)
    except LMStudioClientError as exc:
        print(f"Blad ladowania modelu: {exc}", file=sys.stderr)
        return 1
    active_model = load_result.model
    if active_model != args.model:
        print(f"Uzyto dopasowanego modelu: {active_model}", flush=True)
    if load_result.already_loaded:
        print("Model byl juz zaladowany. Pomijam ponowne ladowanie.", flush=True)
    else:
        print("Model zaladowany i gotowy.", flush=True)

    pipeline = ImageAnalysisPipeline(
        client=client,
        model=active_model,
        to_analyze=args.to_analyze,
        analyzed=args.analyzed,
        stop_on_error=args.stop_on_error,
    )

    try:
        processed = pipeline.run(progress=lambda message: print(message, flush=True))
    except Exception as exc:
        print(f"Blad podczas przetwarzania: {exc}", file=sys.stderr)
        return 2

    if not processed:
        print("Brak zdjec do analizy.")
        return 0

    print(f"Przetworzono: {len(processed)} plik(ow).")
    for item in processed:
        print(f"- {item.image_path} | opis: {item.text_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
