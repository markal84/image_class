from images_class.parser import build_prompt_with_limits, parse_model_response


def test_parse_model_response_trims_description_to_50_words() -> None:
    long_description = " ".join([f"slowo{i}" for i in range(70)])
    raw = (
        "```\n"
        "osoba na zdjeciu: tak\n"
        "przyblizony wiek osoby: 31\n"
        f"opis zdjecia: {long_description}\n"
        "```"
    )

    result = parse_model_response(raw)

    assert result.person_present is True
    assert result.approx_age == "31"
    assert len(result.description.split()) == 50


def test_parse_model_response_expands_short_description_and_defaults_age() -> None:
    raw = "osoba na zdjeciu: nie\nopis zdjecia: krotki opis"

    result = parse_model_response(raw)

    assert result.person_present is False
    assert result.approx_age == "nie dotyczy"
    assert len(result.description.split()) == 20
    assert result.to_text().startswith("osoba na zdjeciu: nie")


def test_parse_model_response_uses_jewelry_template_without_person() -> None:
    short_jewelry_description = "Pierscionek widoczny na jasnym tle z dekoracyjnym stylem."
    raw = (
        "kolor zlota pierscionka: biale\n"
        "kamienie szlachetne pierscionka: diament, szmaragd\n"
        f"opis: {short_jewelry_description}\n"
    )

    result = parse_model_response(raw)
    output = result.to_text()

    assert result.person_present is False
    assert result.jewelry_mode is True
    assert result.ring_gold_color == "biale"
    assert result.gemstones == "diament, szmaragd"
    assert 50 <= len(result.description.split()) <= 70
    assert output.startswith("kolor zlota pierscionka: biale")


def test_build_prompt_with_limits_reflects_values() -> None:
    prompt = build_prompt_with_limits(
        default_min_words=11,
        default_max_words=33,
        jewelry_min_words=44,
        jewelry_max_words=55,
    )

    assert "opis zdjecia: 11 do 33 slow" in prompt
    assert "opis: 44 do 55 slow" in prompt


def test_parse_model_response_respects_custom_default_limits() -> None:
    raw = "osoba na zdjeciu: tak\nprzyblizony wiek osoby: 42\nopis zdjecia: krotki opis testowy"

    result = parse_model_response(raw, default_min_words=5, default_max_words=7)

    assert 5 <= len(result.description.split()) <= 7


def test_parse_model_response_respects_custom_jewelry_limits() -> None:
    raw = (
        "kolor zlota pierscionka: zolte\n"
        "kamienie szlachetne pierscionka: diament\n"
        "opis: Krotki opis bizuterii"
    )

    result = parse_model_response(raw, jewelry_min_words=9, jewelry_max_words=10)

    assert result.jewelry_mode is True
    assert 9 <= len(result.description.split()) <= 10
