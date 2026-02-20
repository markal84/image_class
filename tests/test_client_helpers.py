from pathlib import Path

from images_class.client import _image_to_data_url, extract_chat_content, resolve_model_name


def test_extract_chat_content_from_message_string() -> None:
    response = {"choices": [{"message": {"content": "line1"}}]}
    assert extract_chat_content(response) == "line1"


def test_extract_chat_content_from_message_list() -> None:
    response = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "text", "text": "linia a"},
                        "linia b",
                    ]
                }
            }
        ]
    }
    assert extract_chat_content(response) == "linia a\nlinia b"


def test_image_to_data_url(tmp_path: Path) -> None:
    image = tmp_path / "test.jpg"
    image.write_bytes(b"abc")

    output = _image_to_data_url(image)

    assert output.startswith("data:image/jpeg;base64,")
    assert output.endswith("YWJj")


def test_resolve_model_name_maps_alias_to_full_id() -> None:
    available = {
        "qwen3-vl-8b-instruct-mlx",
        "qwen3-tts-12hz-0.6b-customvoice",
        "mistralai/ministral-3-14b-reasoning",
    }

    assert resolve_model_name("qwen3_vl", available) == "qwen3-vl-8b-instruct-mlx"


def test_resolve_model_name_returns_input_when_no_match() -> None:
    available = {"model-a", "model-b"}
    assert resolve_model_name("unknown-model", available) == "unknown-model"
