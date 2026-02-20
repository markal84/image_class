# images-class

System analizuje obrazy z folderu `to_analyze` przez LM Studio (Qwen3-VL), a potem przenosi kazdy plik do kolejnego folderu `analyzed/img_x` wraz z opisem `.txt`.

## Co dostajesz

- Analiza zdjec pojedynczo (jedno po drugim).
- Przenoszenie kazdego zdjecia do nowego folderu `analyzed/img_x`.
- Plik opisu `.txt` obok zdjecia, w formacie standardowym:

```text
osoba na zdjeciu: tak/nie
przyblizony wiek osoby: ...
opis zdjecia: 20-50 slow
```

- Specjalny format dla bizuterii: jesli model wykryje bizuterie i nie ma osoby na zdjeciu:

```text
kolor zlota pierscionka: ...
kamienie szlachetne pierscionka: ...
opis: 50-70 slow
```

## Wymagania

- macOS (lub Linux)
- Python 3.11+
- LM Studio uruchomione lokalnie
- Zaladowany model wizualny, np. `qwen3-vl-8b-instruct-mlx` (lub inna nazwa modelu z LM Studio)

## Krok po kroku (dla osoby nietechnicznej)

1. Otworz aplikacje **Terminal**.
2. Wejdz do folderu projektu:

```bash
cd /Volumes/crucial/projects/images_class
```

3. Utworz lokalne srodowisko Pythona:

```bash
python3 -m venv .venv
```

4. Aktywuj srodowisko:

```bash
source .venv/bin/activate
```

Po aktywacji powinno pojawic sie `(.venv)` na poczatku linii.

5. Zainstaluj projekt:

```bash
python -m pip install -e .
```

6. Uruchom LM Studio i zaladuj model wizualny (np. `qwen3-vl-8b-instruct-mlx`).
7. W LM Studio wlacz serwer lokalny (powinien sluchac na `http://localhost:1234`).
8. Wrzuc zdjecia do folderu:

```text
/Volumes/crucial/projects/images_class/to_analyze
```

9. Uruchom analize:

```bash
images-class --model qwen3_vl --base-url http://localhost:1234
```

Najlepiej podawac dokladny `id` modelu z LM Studio, np.:

```bash
images-class --model qwen3-vl-8b-instruct-mlx --base-url http://localhost:1234
```

Aplikacja potrafi tez dopasowac prosty alias (np. `qwen3_vl`) do realnego `id` jesli znajdzie jednoznaczne dopasowanie.
Przed ladowaniem aplikacja sprawdza, czy model jest juz gotowy do inferencji. Jesli tak, pomija ponowne ladowanie (bez podwojnego zuzycia zasobow).

W trakcie dzialania zobaczysz prosty progress w terminalu, np.:

```text
[1/5] Analiza: img_001.jpg
[1/5] OK: img_2
```

## Proste GUI

Mozesz uruchomic GUI i klikac zamiast wpisywac komendy:

```bash
source .venv/bin/activate
python gui_app.py
```

Jesli dostaniesz blad `No module named '_tkinter'`, doinstaluj Tk dla Homebrew Python:

```bash
brew install python-tk@3.14
```

W GUI ustawisz:
- model i URL LM Studio,
- foldery `to_analyze` i `analyzed`,
- limity dlugosci opisu:
  - `Opis min/max slow` (format standardowy),
  - `Bizuteria min/max slow` (format bizuterii).

Kliknij `Analizuj`, a postep bedzie widoczny na zywo w oknie.

10. Otworz folder wynikowy:

```text
/Volumes/crucial/projects/images_class/analyzed
```

Kazde przetworzone zdjecie trafi do kolejnego podfolderu (`img_1`, `img_2`, ...).

## Najczestszy problem

Jesli zobaczysz blad ladowania modelu, to nazwa po `--model` nie zgadza sie z nazwa modelu w LM Studio.
Sprobuj podac dokladna nazwe modelu widoczna w LM Studio, np.:

```bash
images-class --model qwen3-vl-8b-instruct-mlx --base-url http://localhost:1234
```

## Uwaga o folderach

Foldery `to_analyze` i `analyzed` sa juz dodane do projektu. Program dodatkowo sam je tworzy, jesli nie istnieja.

## Testy

Aktywuj srodowisko (`source .venv/bin/activate`), a potem:

```bash
pytest --cov=src/images_class --cov-report=term-missing
```
