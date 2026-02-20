from __future__ import annotations

from dataclasses import dataclass
import re

_MIN_WORDS_DEFAULT = 20
_MAX_WORDS_DEFAULT = 50
_MIN_WORDS_JEWELRY = 50
_MAX_WORDS_JEWELRY = 70

_JEWELRY_KEYWORDS = (
    "pierscion",
    "obracz",
    "bizuter",
    "kolczyk",
    "naszyjnik",
    "lancuszek",
    "bransolet",
    "broszk",
)

_HUMAN_KEYWORDS = (
    "osoba",
    "kobiet",
    "mezczyzn",
    "dziecko",
    "twarz",
    "dlon",
    "postac",
    "portret",
)

_GEMSTONE_ALIASES = {
    "diament": "diament",
    "brylant": "diament",
    "szmaragd": "szmaragd",
    "rubin": "rubin",
    "szafir": "szafir",
    "ametyst": "ametyst",
    "topaz": "topaz",
    "jaspis": "jaspis",
    "opal": "opal",
    "cyrkonia": "cyrkonia",
    "perla": "perla",
    "akwamaryn": "akwamaryn",
    "granat": "granat",
    "turkus": "turkus",
    "onyks": "onyks",
}


@dataclass(slots=True)
class AnalysisResult:
    person_present: bool
    approx_age: str
    description: str
    jewelry_mode: bool = False
    ring_gold_color: str = "nie dotyczy"
    gemstones: str = "nie dotyczy"

    def to_text(self) -> str:
        if self.jewelry_mode:
            return (
                f"kolor zlota pierscionka: {self.ring_gold_color}\n"
                f"kamienie szlachetne pierscionka: {self.gemstones}\n"
                f"opis: {self.description}\n"
            )

        person = "tak" if self.person_present else "nie"
        return (
            f"osoba na zdjeciu: {person}\n"
            f"przyblizony wiek osoby: {self.approx_age}\n"
            f"opis zdjecia: {self.description}\n"
        )


def build_prompt() -> str:
    return build_prompt_with_limits(
        default_min_words=_MIN_WORDS_DEFAULT,
        default_max_words=_MAX_WORDS_DEFAULT,
        jewelry_min_words=_MIN_WORDS_JEWELRY,
        jewelry_max_words=_MAX_WORDS_JEWELRY,
    )


def build_prompt_with_limits(
    *,
    default_min_words: int,
    default_max_words: int,
    jewelry_min_words: int,
    jewelry_max_words: int,
) -> str:
    default_min_words, default_max_words = _sanitize_limits(
        default_min_words, default_max_words, _MIN_WORDS_DEFAULT, _MAX_WORDS_DEFAULT
    )
    jewelry_min_words, jewelry_max_words = _sanitize_limits(
        jewelry_min_words, jewelry_max_words, _MIN_WORDS_JEWELRY, _MAX_WORDS_JEWELRY
    )
    return (
        "Przeanalizuj jedno zdjecie i odpowiedz tylko w jednym z ponizszych formatow.\n"
        "FORMAT A (uzyj domyslnie, dokladnie 3 linie):\n"
        "osoba na zdjeciu: tak/nie\n"
        "przyblizony wiek osoby: liczba lat albo nie dotyczy\n"
        f"opis zdjecia: {default_min_words} do {default_max_words} slow\n\n"
        "FORMAT B (uzyj tylko gdy NIE MA osoby i wykryto bizuterie, np. pierscionek/obraczka):\n"
        "kolor zlota pierscionka: nazwa koloru (np. zolte, biale, rozowe)\n"
        "kamienie szlachetne pierscionka: lista albo brak\n"
        f"opis: {jewelry_min_words} do {jewelry_max_words} slow\n\n"
        "Zasady:\n"
        "- Bez dodatkowych linii i bez markdown.\n"
        "- Jesli nie ma osoby i nie ma bizuterii, uzyj FORMAT A z 'osoba na zdjeciu: nie'.\n"
        "- Opisy maja spelniac limity slow."
    )


def parse_model_response(
    raw_response: str,
    *,
    default_min_words: int = _MIN_WORDS_DEFAULT,
    default_max_words: int = _MAX_WORDS_DEFAULT,
    jewelry_min_words: int = _MIN_WORDS_JEWELRY,
    jewelry_max_words: int = _MAX_WORDS_JEWELRY,
) -> AnalysisResult:
    default_min_words, default_max_words = _sanitize_limits(
        default_min_words, default_max_words, _MIN_WORDS_DEFAULT, _MAX_WORDS_DEFAULT
    )
    jewelry_min_words, jewelry_max_words = _sanitize_limits(
        jewelry_min_words, jewelry_max_words, _MIN_WORDS_JEWELRY, _MAX_WORDS_JEWELRY
    )

    text = _strip_markdown(raw_response)
    person_present = _extract_person_flag(text)
    approx_age = _extract_value(text, "przyblizony wiek osoby")
    description = _extract_value(text, "opis zdjecia") or _extract_value(text, "opis")
    ring_gold_color = _extract_value(text, "kolor zlota pierscionka")
    gemstones = _extract_value(text, "kamienie szlachetne pierscionka")

    if approx_age is None:
        approx_age = "nie dotyczy" if not person_present else "nieznany"
    if description is None:
        description = _fallback_description(text)

    jewelry_detected = _detect_jewelry(text)
    jewelry_mode = (not person_present) and (
        bool(ring_gold_color) or bool(gemstones) or jewelry_detected
    )

    if jewelry_mode:
        ring_gold_color = (ring_gold_color or _guess_gold_color(text)).strip()
        gemstones = (gemstones or _guess_gemstones(text)).strip()
        description = _clamp_description_words(description, jewelry_min_words, jewelry_max_words)
    else:
        ring_gold_color = "nie dotyczy"
        gemstones = "nie dotyczy"
        description = _clamp_description_words(description, default_min_words, default_max_words)

    return AnalysisResult(
        person_present=person_present,
        approx_age=approx_age.strip(),
        description=description.strip(),
        jewelry_mode=jewelry_mode,
        ring_gold_color=ring_gold_color,
        gemstones=gemstones,
    )


def _strip_markdown(text: str) -> str:
    trimmed = text.strip()
    if trimmed.startswith("```") and trimmed.endswith("```"):
        trimmed = "\n".join(trimmed.splitlines()[1:-1])
    return trimmed


def _extract_person_flag(text: str) -> bool:
    person_value = _extract_value(text, "osoba na zdjeciu")
    if person_value is None:
        normalized = _normalize_label(text)
        if _extract_value(text, "kolor zlota pierscionka") or _extract_value(
            text, "kamienie szlachetne pierscionka"
        ):
            return False
        if "bez osoby" in normalized or "brak osoby" in normalized or "nie ma osoby" in normalized:
            return False
        if any(keyword in normalized for keyword in _HUMAN_KEYWORDS):
            return True
        return False

    normalized = _normalize_label(person_value)
    if normalized.startswith("tak"):
        return True
    if normalized.startswith("nie"):
        return False
    return "tak" in normalized


def _extract_value(text: str, key: str) -> str | None:
    normalized_key = _normalize_label(key)

    for line in text.splitlines():
        if ":" not in line:
            continue
        left, right = line.split(":", 1)
        if _normalize_label(left).strip() == normalized_key:
            value = right.strip()
            if value:
                return value
    return None


def _normalize_label(value: str) -> str:
    value = value.lower()
    value = value.translate(
        str.maketrans(
            {
                "ą": "a",
                "ć": "c",
                "ę": "e",
                "ł": "l",
                "ń": "n",
                "ó": "o",
                "ś": "s",
                "ż": "z",
                "ź": "z",
            }
        )
    )
    return re.sub(r"\s+", " ", value).strip()


def _fallback_description(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    meaningful = [line for line in lines if ":" not in line]
    if meaningful:
        return max(meaningful, key=len)
    return "Na zdjeciu widoczna jest scena z roznymi elementami otoczenia oraz kontekstem sytuacyjnym."


def _detect_jewelry(text: str) -> bool:
    normalized = _normalize_label(text)
    return any(keyword in normalized for keyword in _JEWELRY_KEYWORDS)


def _guess_gold_color(text: str) -> str:
    normalized = _normalize_label(text)
    if "biale zloto" in normalized:
        return "biale"
    if "rozowe zloto" in normalized:
        return "rozowe"
    if "zolte zloto" in normalized or "zloty" in normalized or "zlote" in normalized:
        return "zolte"
    return "nieznany"


def _guess_gemstones(text: str) -> str:
    normalized = _normalize_label(text)
    found: list[str] = []
    for alias, canonical in _GEMSTONE_ALIASES.items():
        if alias in normalized and canonical not in found:
            found.append(canonical)
    return ", ".join(found) if found else "brak"


def _clamp_description_words(description: str, min_words: int, max_words: int) -> str:
    words = description.split()

    if len(words) > max_words:
        words = words[:max_words]

    if len(words) < min_words:
        filler = (
            "Dodatkowo widoczne sa elementy tla, oswietlenie, perspektywa i uklad obiektow, "
            "co pomaga lepiej zrozumiec kontekst oraz charakter sceny."
        ).split()
        while len(words) < min_words:
            words.extend(filler)
        words = words[:min_words]

    return " ".join(words)


def _sanitize_limits(
    min_words: int,
    max_words: int,
    fallback_min: int,
    fallback_max: int,
) -> tuple[int, int]:
    min_value = min_words if isinstance(min_words, int) and min_words > 0 else fallback_min
    max_value = max_words if isinstance(max_words, int) and max_words > 0 else fallback_max
    if min_value > max_value:
        min_value, max_value = max_value, min_value
    return min_value, max_value
