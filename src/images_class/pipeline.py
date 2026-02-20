from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import shutil
from typing import Callable

from images_class.client import LMStudioClient
from images_class.parser import (
    AnalysisResult,
    build_prompt_with_limits,
    parse_model_response,
)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


@dataclass(slots=True)
class ProcessedItem:
    source: Path
    destination_dir: Path
    image_path: Path
    text_path: Path
    result: AnalysisResult


class ImageAnalysisPipeline:
    def __init__(
        self,
        client: LMStudioClient,
        model: str,
        to_analyze: Path,
        analyzed: Path,
        default_min_words: int = 20,
        default_max_words: int = 50,
        jewelry_min_words: int = 50,
        jewelry_max_words: int = 70,
        stop_on_error: bool = False,
    ) -> None:
        self.client = client
        self.model = model
        self.to_analyze = Path(to_analyze)
        self.analyzed = Path(analyzed)
        self.default_min_words = default_min_words
        self.default_max_words = default_max_words
        self.jewelry_min_words = jewelry_min_words
        self.jewelry_max_words = jewelry_max_words
        self.stop_on_error = stop_on_error

    def run(self, progress: Callable[[str], None] | None = None) -> list[ProcessedItem]:
        self.to_analyze.mkdir(parents=True, exist_ok=True)
        self.analyzed.mkdir(parents=True, exist_ok=True)

        processed: list[ProcessedItem] = []
        prompt = build_prompt_with_limits(
            default_min_words=self.default_min_words,
            default_max_words=self.default_max_words,
            jewelry_min_words=self.jewelry_min_words,
            jewelry_max_words=self.jewelry_max_words,
        )
        images = list_images(self.to_analyze)

        if progress:
            progress(f"Znaleziono {len(images)} plik(ow) do analizy w: {self.to_analyze}")

        for index, image_path in enumerate(images, start=1):
            if progress:
                progress(f"[{index}/{len(images)}] Analiza: {image_path.name}")
            try:
                raw_output = self.client.analyze_image(self.model, image_path, prompt)
                result = parse_model_response(
                    raw_output,
                    default_min_words=self.default_min_words,
                    default_max_words=self.default_max_words,
                    jewelry_min_words=self.jewelry_min_words,
                    jewelry_max_words=self.jewelry_max_words,
                )
                item = self._persist_result(image_path, result)
                processed.append(item)
                if progress:
                    progress(f"[{index}/{len(images)}] OK: {item.destination_dir.name}")
            except Exception as exc:
                if progress:
                    progress(f"[{index}/{len(images)}] BLAD: {image_path.name} ({exc})")
                if self.stop_on_error:
                    raise

        return processed

    def _persist_result(self, source_image: Path, result: AnalysisResult) -> ProcessedItem:
        destination_dir = self.analyzed / f"img_{next_image_index(self.analyzed)}"
        destination_dir.mkdir(parents=True, exist_ok=False)

        destination_image = destination_dir / source_image.name
        shutil.move(str(source_image), destination_image)

        text_path = destination_dir / f"{source_image.stem}.txt"
        text_path.write_text(result.to_text(), encoding="utf-8")

        return ProcessedItem(
            source=source_image,
            destination_dir=destination_dir,
            image_path=destination_image,
            text_path=text_path,
            result=result,
        )


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []

    return sorted(
        [
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ],
        key=lambda p: p.name.lower(),
    )


def next_image_index(analyzed_folder: Path) -> int:
    if not analyzed_folder.exists():
        return 1

    current_max = 0
    pattern = re.compile(r"^img_(\d+)$")

    for path in analyzed_folder.iterdir():
        if not path.is_dir():
            continue

        match = pattern.match(path.name)
        if not match:
            continue

        index = int(match.group(1))
        if index > current_max:
            current_max = index

    return current_max + 1
