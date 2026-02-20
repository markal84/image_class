from pathlib import Path

from images_class.pipeline import ImageAnalysisPipeline, list_images, next_image_index


class FakeClient:
    def __init__(self, response: str) -> None:
        self.response = response

    def analyze_image(self, model: str, image_path: Path, prompt: str) -> str:
        assert model == "qwen3_vl"
        assert "osoba na zdjeciu" in prompt
        assert image_path.exists()
        return self.response


class CapturingClient(FakeClient):
    def __init__(self, response: str) -> None:
        super().__init__(response)
        self.prompts: list[str] = []

    def analyze_image(self, model: str, image_path: Path, prompt: str) -> str:
        self.prompts.append(prompt)
        return super().analyze_image(model, image_path, prompt)


def test_next_image_index_and_list_images(tmp_path: Path) -> None:
    analyzed = tmp_path / "analyzed"
    analyzed.mkdir()
    (analyzed / "img_1").mkdir()
    (analyzed / "img_4").mkdir()
    (analyzed / "random").mkdir()

    to_analyze = tmp_path / "to_analyze"
    to_analyze.mkdir()
    (to_analyze / "a.jpg").write_bytes(b"x")
    (to_analyze / "b.png").write_bytes(b"x")
    (to_analyze / "ignore.txt").write_text("no")

    assert next_image_index(analyzed) == 5
    assert [p.name for p in list_images(to_analyze)] == ["a.jpg", "b.png"]


def test_pipeline_moves_image_and_writes_text(tmp_path: Path) -> None:
    to_analyze = tmp_path / "to_analyze"
    analyzed = tmp_path / "analyzed"
    to_analyze.mkdir()
    analyzed.mkdir()
    (analyzed / "img_1").mkdir()

    input_image = to_analyze / "img_003.jpg"
    input_image.write_bytes(b"fake-image")

    fake_response = (
        "osoba na zdjeciu: tak\n"
        "przyblizony wiek osoby: 27\n"
        "opis zdjecia: Na zdjeciu widoczna jest mloda osoba stojaca na ulicy, "
        "w tle budynki, samochody i jasne swiatlo dzienne podkreslajace miejski charakter miejsca."
    )

    pipeline = ImageAnalysisPipeline(
        client=FakeClient(fake_response),
        model="qwen3_vl",
        to_analyze=to_analyze,
        analyzed=analyzed,
    )

    processed = pipeline.run()

    assert len(processed) == 1
    target_dir = analyzed / "img_2"
    assert target_dir.exists()

    moved_image = target_dir / "img_003.jpg"
    txt_file = target_dir / "img_003.txt"

    assert moved_image.exists()
    assert txt_file.exists()
    assert not input_image.exists()

    content = txt_file.read_text(encoding="utf-8")
    assert "osoba na zdjeciu: tak" in content
    assert "przyblizony wiek osoby: 27" in content


def test_pipeline_reports_progress_messages(tmp_path: Path) -> None:
    to_analyze = tmp_path / "to_analyze"
    analyzed = tmp_path / "analyzed"
    to_analyze.mkdir()
    analyzed.mkdir()
    (to_analyze / "x.jpg").write_bytes(b"fake-image")

    fake_response = (
        "osoba na zdjeciu: nie\n"
        "opis zdjecia: Na zdjeciu nie ma osoby, widoczny jest stonowany produkt z delikatnym cieniem."
    )

    pipeline = ImageAnalysisPipeline(
        client=FakeClient(fake_response),
        model="qwen3_vl",
        to_analyze=to_analyze,
        analyzed=analyzed,
    )

    messages: list[str] = []
    pipeline.run(progress=messages.append)

    assert any("Znaleziono 1 plik(ow)" in message for message in messages)
    assert any("[1/1] Analiza: x.jpg" in message for message in messages)
    assert any("[1/1] OK: img_1" in message for message in messages)


def test_pipeline_uses_custom_prompt_limits(tmp_path: Path) -> None:
    to_analyze = tmp_path / "to_analyze"
    analyzed = tmp_path / "analyzed"
    to_analyze.mkdir()
    analyzed.mkdir()
    (to_analyze / "custom.jpg").write_bytes(b"fake-image")

    fake_response = (
        "osoba na zdjeciu: tak\n"
        "przyblizony wiek osoby: 30\n"
        "opis zdjecia: To jest opis testowy dla sprawdzenia konfiguracji limitow slow."
    )
    client = CapturingClient(fake_response)

    pipeline = ImageAnalysisPipeline(
        client=client,
        model="qwen3_vl",
        to_analyze=to_analyze,
        analyzed=analyzed,
        default_min_words=12,
        default_max_words=34,
        jewelry_min_words=56,
        jewelry_max_words=67,
    )

    pipeline.run()

    assert client.prompts
    assert "opis zdjecia: 12 do 34 slow" in client.prompts[0]
    assert "opis: 56 do 67 slow" in client.prompts[0]
