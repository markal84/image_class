import pytest

from images_class.client import LMStudioClient, LMStudioClientError


def test_ensure_model_loaded_skips_load_when_model_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LMStudioClient(base_url="http://localhost:1234")

    monkeypatch.setattr(
        client,
        "_safe_get_models",
        lambda timeout: {"qwen3-vl-8b-instruct-mlx"},
    )
    monkeypatch.setattr(client, "_is_model_ready", lambda model, timeout: True)

    def fail_post_json(*args, **kwargs):
        raise AssertionError("_post_json nie powinien byc wywolany")

    monkeypatch.setattr(client, "_post_json", fail_post_json)

    result = client.ensure_model_loaded("qwen3_vl")

    assert result.model == "qwen3-vl-8b-instruct-mlx"
    assert result.already_loaded is True


def test_ensure_model_loaded_calls_load_when_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LMStudioClient(base_url="http://localhost:1234")

    monkeypatch.setattr(
        client,
        "_safe_get_models",
        lambda timeout: {"qwen3-vl-8b-instruct-mlx"},
    )

    ready_states = iter([False, True])
    monkeypatch.setattr(client, "_is_model_ready", lambda model, timeout: next(ready_states))

    calls: list[str] = []

    def fake_post_json(path: str, payload: dict, timeout: float) -> dict:
        calls.append(path)
        assert payload["model"] == "qwen3-vl-8b-instruct-mlx"
        return {"ok": True}

    monkeypatch.setattr(client, "_post_json", fake_post_json)

    result = client.ensure_model_loaded("qwen3_vl")

    assert calls == ["/api/v1/models/load"]
    assert result.model == "qwen3-vl-8b-instruct-mlx"
    assert result.already_loaded is False


def test_ensure_model_loaded_fails_fast_for_unknown_model(monkeypatch: pytest.MonkeyPatch) -> None:
    client = LMStudioClient(base_url="http://localhost:1234")

    monkeypatch.setattr(client, "_safe_get_models", lambda timeout: {"qwen3-vl-8b-instruct-mlx"})

    with pytest.raises(LMStudioClientError) as exc:
        client.ensure_model_loaded("unknown_model")

    assert "Dostepne modele" in str(exc.value)
