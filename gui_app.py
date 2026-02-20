#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import sys

try:
    import tkinter as tk
    from tkinter import messagebox, scrolledtext, ttk
except ModuleNotFoundError as exc:
    if exc.name == "_tkinter":
        raise SystemExit(
            "Brak tkinter w Pythonie.\n"
            "Dla Homebrew Python 3.14 uruchom:\n"
            "  brew install python-tk@3.14\n"
            "Nastepnie uruchom ponownie:\n"
            "  python gui_app.py"
        ) from exc
    raise

try:
    from images_class.client import LMStudioClient, LMStudioClientError
    from images_class.pipeline import ImageAnalysisPipeline
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from images_class.client import LMStudioClient, LMStudioClientError
    from images_class.pipeline import ImageAnalysisPipeline


@dataclass(slots=True)
class GuiSettings:
    base_url: str
    model: str
    to_analyze: Path
    analyzed: Path
    default_min_words: int
    default_max_words: int
    jewelry_min_words: int
    jewelry_max_words: int
    stop_on_error: bool


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Images Class - GUI")
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.worker: threading.Thread | None = None

        cwd = Path.cwd()
        self.model_var = tk.StringVar(value="qwen3-vl-8b-instruct-mlx")
        self.base_url_var = tk.StringVar(value="http://localhost:1234")
        self.to_analyze_var = tk.StringVar(value=str(cwd / "to_analyze"))
        self.analyzed_var = tk.StringVar(value=str(cwd / "analyzed"))
        self.default_min_var = tk.StringVar(value="20")
        self.default_max_var = tk.StringVar(value="50")
        self.jewelry_min_var = tk.StringVar(value="50")
        self.jewelry_max_var = tk.StringVar(value="70")
        self.stop_on_error_var = tk.BooleanVar(value=False)

        form = ttk.Frame(root, padding=12)
        form.grid(row=0, column=0, sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        rows = [
            ("Model", self.model_var),
            ("LM Studio URL", self.base_url_var),
            ("Folder to_analyze", self.to_analyze_var),
            ("Folder analyzed", self.analyzed_var),
            ("Opis min slow", self.default_min_var),
            ("Opis max slow", self.default_max_var),
            ("Bizuteria min slow", self.jewelry_min_var),
            ("Bizuteria max slow", self.jewelry_max_var),
        ]

        for idx, (label, variable) in enumerate(rows):
            ttk.Label(form, text=label).grid(row=idx, column=0, sticky="w", pady=2)
            ttk.Entry(form, textvariable=variable, width=48).grid(
                row=idx, column=1, sticky="ew", pady=2
            )

        form.columnconfigure(1, weight=1)

        ttk.Checkbutton(
            form,
            text="Zatrzymaj przy pierwszym bledzie",
            variable=self.stop_on_error_var,
        ).grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(6, 4))

        self.analyze_button = ttk.Button(form, text="Analizuj", command=self.start_analysis)
        self.analyze_button.grid(row=len(rows) + 1, column=0, columnspan=2, sticky="ew", pady=(2, 8))

        self.log = scrolledtext.ScrolledText(form, height=16, width=84, state="disabled")
        self.log.grid(row=len(rows) + 2, column=0, columnspan=2, sticky="nsew")
        form.rowconfigure(len(rows) + 2, weight=1)

        self.root.after(100, self.poll_events)

    def start_analysis(self) -> None:
        if self.worker and self.worker.is_alive():
            return

        try:
            settings = self.read_settings()
        except ValueError as exc:
            messagebox.showerror("Bledne ustawienia", str(exc))
            return

        self.append_log("Start analizy...")
        self.set_busy(True)
        self.worker = threading.Thread(target=self.run_worker, args=(settings,), daemon=True)
        self.worker.start()

    def read_settings(self) -> GuiSettings:
        default_min = parse_positive_int(self.default_min_var.get(), "Opis min slow")
        default_max = parse_positive_int(self.default_max_var.get(), "Opis max slow")
        jewelry_min = parse_positive_int(self.jewelry_min_var.get(), "Bizuteria min slow")
        jewelry_max = parse_positive_int(self.jewelry_max_var.get(), "Bizuteria max slow")

        return GuiSettings(
            base_url=self.base_url_var.get().strip(),
            model=self.model_var.get().strip(),
            to_analyze=Path(self.to_analyze_var.get().strip()),
            analyzed=Path(self.analyzed_var.get().strip()),
            default_min_words=default_min,
            default_max_words=default_max,
            jewelry_min_words=jewelry_min,
            jewelry_max_words=jewelry_max,
            stop_on_error=self.stop_on_error_var.get(),
        )

    def run_worker(self, settings: GuiSettings) -> None:
        try:
            client = LMStudioClient(base_url=settings.base_url)
            self.events.put(("log", f"Ladowanie modelu '{settings.model}'..."))
            load_result = client.ensure_model_loaded(settings.model)
            active_model = load_result.model

            if load_result.already_loaded:
                self.events.put(("log", "Model byl juz zaladowany. Pomijam ponowne ladowanie."))
            else:
                self.events.put(("log", "Model zaladowany i gotowy."))

            if active_model != settings.model:
                self.events.put(("log", f"Uzyto dopasowanego modelu: {active_model}"))

            pipeline = ImageAnalysisPipeline(
                client=client,
                model=active_model,
                to_analyze=settings.to_analyze,
                analyzed=settings.analyzed,
                default_min_words=settings.default_min_words,
                default_max_words=settings.default_max_words,
                jewelry_min_words=settings.jewelry_min_words,
                jewelry_max_words=settings.jewelry_max_words,
                stop_on_error=settings.stop_on_error,
            )

            processed = pipeline.run(progress=lambda message: self.events.put(("log", message)))
            self.events.put(("done", len(processed)))
        except (LMStudioClientError, ValueError) as exc:
            self.events.put(("error", str(exc)))
        except Exception as exc:
            self.events.put(("error", f"Nieoczekiwany blad: {exc}"))

    def poll_events(self) -> None:
        try:
            while True:
                event_type, payload = self.events.get_nowait()
                if event_type == "log":
                    self.append_log(str(payload))
                elif event_type == "done":
                    self.append_log(f"Zakonczono. Przetworzono {payload} plik(ow).")
                    self.set_busy(False)
                elif event_type == "error":
                    self.append_log(f"BLAD: {payload}")
                    self.set_busy(False)
                    messagebox.showerror("Blad analizy", str(payload))
        except queue.Empty:
            pass

        self.root.after(100, self.poll_events)

    def append_log(self, message: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", message + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def set_busy(self, busy: bool) -> None:
        self.analyze_button.configure(state="disabled" if busy else "normal")


def parse_positive_int(raw_value: str, field_name: str) -> int:
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{field_name}: podaj liczbe calkowita") from exc

    if value <= 0:
        raise ValueError(f"{field_name}: wartosc musi byc > 0")
    return value


def main() -> None:
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
