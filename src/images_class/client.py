from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
import mimetypes
import re

import requests


class LMStudioClientError(RuntimeError):
    """Raised when LM Studio request fails."""


@dataclass(slots=True)
class ModelLoadResult:
    model: str
    already_loaded: bool


class LMStudioClient:
    def __init__(self, base_url: str = "http://localhost:1234", session: requests.Session | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()

    def ensure_model_loaded(self, model: str, timeout: float = 120.0) -> ModelLoadResult:
        available_models = self._safe_get_models(timeout=timeout)
        resolved_model = resolve_model_name(model, available_models)

        if available_models and resolved_model not in available_models:
            available = ", ".join(sorted(available_models))
            raise LMStudioClientError(
                f"Model '{model}' nie istnieje w LM Studio. Dostepne modele: {available}"
            )

        probe_timeout = min(timeout, 20.0)
        if self._is_model_ready(resolved_model, timeout=probe_timeout):
            return ModelLoadResult(model=resolved_model, already_loaded=True)

        payload = {"model": resolved_model}
        errors: list[str] = []

        try:
            self._post_json(path="/api/v1/models/load", payload=payload, timeout=timeout)
        except LMStudioClientError as exc:
            errors.append(str(exc))

        # Po probie load sprawdzamy ponownie gotowosc modelu.
        if self._is_model_ready(resolved_model, timeout=probe_timeout):
            return ModelLoadResult(model=resolved_model, already_loaded=False)

        message = "; ".join(errors) if errors else "Nie udalo sie zaladowac modelu"
        if available_models:
            available = ", ".join(sorted(available_models))
            message = f"{message}. Dostepne modele: {available}"
        raise LMStudioClientError(
            f"Model '{model}' (uzyto '{resolved_model}') nie jest gotowy do inferencji. Szczegoly: {message}"
        )

    def analyze_image(self, model: str, image_path: Path, prompt: str, timeout: float = 180.0) -> str:
        image_data_url = _image_to_data_url(image_path)

        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 260,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],
        }

        errors: list[str] = []
        for path in ("/v1/chat/completions", "/api/v1/chat/completions", "/api/v1/chat"):
            try:
                response = self._post_json(path=path, payload=payload, timeout=timeout)
                content = extract_chat_content(response)
                if content:
                    return content
            except LMStudioClientError as exc:
                errors.append(str(exc))

        joined = "; ".join(errors) if errors else "Brak odpowiedzi modelu"
        raise LMStudioClientError(f"Analiza obrazu nie powiodla sie: {joined}")

    def _post_json(self, path: str, payload: dict, timeout: float) -> dict:
        url = f"{self.base_url}{path}"
        try:
            response = self.session.post(url, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            raise LMStudioClientError(f"Blad polaczenia z {url}: {exc}") from exc

        if response.status_code >= 400:
            raise LMStudioClientError(
                f"{url} zwrocil status {response.status_code}: {response.text.strip()}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise LMStudioClientError(f"{url} zwrocil niepoprawny JSON") from exc

    def _safe_get_models(self, timeout: float) -> set[str]:
        endpoints = ("/api/v1/models", "/v1/models")
        identifiers: set[str] = set()

        for path in endpoints:
            url = f"{self.base_url}{path}"
            try:
                response = self.session.get(url, timeout=timeout)
                response.raise_for_status()
                data = response.json()
            except (requests.RequestException, ValueError):
                continue

            if isinstance(data, dict) and isinstance(data.get("data"), list):
                for item in data["data"]:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        identifiers.add(item["id"])
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        identifiers.add(item["id"])
                    elif isinstance(item, str):
                        identifiers.add(item)

        return identifiers

    def _is_model_ready(self, model: str, timeout: float) -> bool:
        probe_payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "ping"}],
        }

        for path in ("/v1/chat/completions", "/api/v1/chat/completions", "/api/v1/chat"):
            url = f"{self.base_url}{path}"
            try:
                response = self.session.post(url, json=probe_payload, timeout=timeout)
            except requests.RequestException:
                continue

            if response.status_code < 400:
                return True

            body = response.text.strip().lower()
            if _is_model_not_ready_error(body):
                return False

        return False


def _image_to_data_url(image_path: Path) -> str:
    mime_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def extract_chat_content(response_json: dict) -> str:
    choices = response_json.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if not isinstance(first, dict):
            return ""

        message = first.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            return _coerce_content(content)

        content = first.get("text")
        return _coerce_content(content)

    if isinstance(response_json.get("content"), str):
        return response_json["content"]

    if isinstance(response_json.get("response"), str):
        return response_json["response"]

    return ""


def _coerce_content(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
        return "\n".join(chunk for chunk in chunks if chunk)
    return ""


def resolve_model_name(requested: str, available_models: set[str]) -> str:
    if requested in available_models:
        return requested
    if not available_models:
        return requested

    normalized_requested = _normalize_model_name(requested)
    normalized_map: dict[str, list[str]] = {}
    for model in available_models:
        normalized_map.setdefault(_normalize_model_name(model), []).append(model)

    exact_normalized = normalized_map.get(normalized_requested)
    if exact_normalized:
        return sorted(exact_normalized)[0]

    candidates = sorted(
        available_models,
        key=lambda model: (_rank_candidate(model, normalized_requested), len(model), model),
    )
    best = candidates[0]
    if _rank_candidate(best, normalized_requested) < 100:
        return best
    return requested


def _normalize_model_name(value: str) -> str:
    cleaned = value.lower().strip().replace("_", "-")
    return re.sub(r"[^a-z0-9-]+", "-", cleaned).strip("-")


def _rank_candidate(candidate: str, normalized_requested: str) -> int:
    normalized_candidate = _normalize_model_name(candidate)
    if normalized_candidate == normalized_requested:
        return 0
    if normalized_candidate.startswith(normalized_requested):
        return 1
    if normalized_requested in normalized_candidate:
        return 2

    tokens = [token for token in normalized_requested.split("-") if token]
    if tokens and all(token in normalized_candidate for token in tokens):
        return 3
    return 100


def _is_model_not_ready_error(body: str) -> bool:
    needles = (
        "model_not_loaded",
        "model is not loaded",
        "model not loaded",
        "no model loaded",
        "load a model",
        "model_not_found",
        "not found in downloaded models",
    )
    return any(needle in body for needle in needles)
