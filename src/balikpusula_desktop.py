import re
import sys
import threading
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from PIL import Image, ImageOps, ImageTk

ROOT = Path(__file__).resolve().parents[1]
PREDICT = ROOT / "src" / "predict_balikpusula.py"

# Sadece görünüm değişir. Tahmin motoru ve karar kuralları predict_balikpusula.py
# içinde kalır ve bu dosya tarafından değiştirilmez.

COLORS = {
    "background": "#F4F2EA",
    "card": "#FFFFFF",
    "green": "#183D33",
    "green_soft": "#E7EFEA",
    "green_hover": "#245646",
    "text": "#24332D",
    "muted": "#78837C",
    "border": "#E2E6DF",
    "warning_bg": "#F7F0DF",
    "warning_text": "#765B22",
}


def parse_final_result(output):
    """Eski tahmin motorunun SİSTEM SONUCU bölümünden tek sonucu okur."""
    if "Model geçerli bir tahmin üretemedi." in output:
        return None

    marker = "SİSTEM SONUCU"
    if marker in output:
        section = output.split(marker, 1)[1]
    else:
        section = output

    # Sonraki bölümlerde galeri/Fishial alternatifleri bulunur; onları gösterme.
    stop_markers = (
        "FISHIAL İLK 5 ADAYI",
        "TÜRKİYE KATALOĞUNDAKİ EN YAKIN ALTERNATİF",
        "Bilgi: Model skoru",
    )
    for stop in stop_markers:
        if stop in section:
            section = section.split(stop, 1)[0]

    common_name = None
    scientific_name = None

    for line in section.splitlines():
        line = line.strip()
        if line.startswith("Türkçe adı:") and common_name is None:
            common_name = line.partition(":")[2].strip()
        elif line.startswith("Bilimsel adı:") and scientific_name is None:
            scientific_name = line.partition(":")[2].strip()

    if not common_name and not scientific_name:
        return None

    return {
        "common_name": common_name or "Türkçe adı bulunamadı",
        "scientific_name": scientific_name or "Bilimsel adı bulunamadı",
    }


class BalikPusula:
    def __init__(self, root):
        self.root = root
        self.root.title("BalıkPusula | Balık Tanıma")
        self.root.geometry("1040x700")
        self.root.minsize(900, 620)
        self.root.configure(bg=COLORS["background"])

        self.image_path = None
        self.preview = None
        self.busy = False

        self._build_ui()

    def _build_ui(self):
        page = tk.Frame(self.root, bg=COLORS["background"], padx=28, pady=22)
        page.pack(fill="both", expand=True)

        header = tk.Frame(page, bg=COLORS["background"])
        header.pack(fill="x", pady=(0, 20))

        tk.Label(
            header,
            text="BALIKPUSULA",
            bg=COLORS["background"],
            fg=COLORS["green"],
            font=("Georgia", 25, "bold"),
        ).pack(anchor="w")
        tk.Label(
            header,
            text="FOTOĞRAFTAN BALIK TÜRÜ TANIMA",
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Arial", 9, "bold"),
        ).pack(anchor="w", pady=(3, 0))

        content = tk.Frame(page, bg=COLORS["background"])
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=11, uniform="columns")
        content.columnconfigure(1, weight=10, uniform="columns")
        content.rowconfigure(0, weight=1)

        # Fotoğraf paneli
        image_card = tk.Frame(
            content, bg=COLORS["card"], highlightthickness=1,
            highlightbackground=COLORS["border"], padx=18, pady=18
        )
        image_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        image_card.rowconfigure(1, weight=1)
        image_card.columnconfigure(0, weight=1)

        tk.Label(
            image_card,
            text="BALIK FOTOĞRAFI",
            bg=COLORS["card"], fg=COLORS["muted"],
            font=("Arial", 9, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 12))

        self.preview_frame = tk.Frame(
            image_card, bg="#F1F3EF", highlightthickness=1,
            highlightbackground=COLORS["border"]
        )
        self.preview_frame.grid(row=1, column=0, sticky="nsew")
        self.preview_frame.rowconfigure(0, weight=1)
        self.preview_frame.columnconfigure(0, weight=1)

        self.preview_label = tk.Label(
            self.preview_frame,
            text="Balık fotoğrafını buraya ekle",
            bg="#F1F3EF", fg=COLORS["muted"],
            font=("Arial", 13),
        )
        self.preview_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)

        self.filename_label = tk.Label(
            image_card, text="Henüz fotoğraf seçilmedi",
            bg=COLORS["card"], fg=COLORS["muted"],
            font=("Arial", 9), anchor="w"
        )
        self.filename_label.grid(row=2, column=0, sticky="ew", pady=(10, 12))

        buttons = tk.Frame(image_card, bg=COLORS["card"])
        buttons.grid(row=3, column=0, sticky="ew")
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)

        self.choose_button = tk.Button(
            buttons, text="Fotoğraf Seç", command=self.choose_photo,
            bg=COLORS["green_soft"], fg=COLORS["green"],
            activebackground="#D8E5DC", activeforeground=COLORS["green"],
            relief="flat", bd=0, cursor="hand2",
            font=("Arial", 10, "bold"), padx=12, pady=12,
        )
        self.choose_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.predict_button = tk.Button(
            buttons, text="Balığı Tanı", command=self.predict,
            bg=COLORS["green"], fg="#FFFFFF",
            activebackground=COLORS["green_hover"], activeforeground="#FFFFFF",
            disabledforeground="#D7DFD9", relief="flat", bd=0,
            cursor="hand2", font=("Arial", 10, "bold"),
            padx=12, pady=12, state="disabled",
        )
        self.predict_button.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # Tek sonuç paneli
        result_card = tk.Frame(
            content, bg=COLORS["card"], highlightthickness=1,
            highlightbackground=COLORS["border"], padx=24, pady=22
        )
        result_card.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        result_card.columnconfigure(0, weight=1)

        tk.Label(
            result_card, text="TANIMA SONUCU",
            bg=COLORS["card"], fg=COLORS["muted"],
            font=("Arial", 9, "bold"),
        ).grid(row=0, column=0, sticky="w")

        self.result_icon = tk.Label(
            result_card, text="🐟", bg=COLORS["card"],
            fg=COLORS["green"], font=("Arial", 38),
        )
        self.result_icon.grid(row=1, column=0, sticky="w", pady=(42, 14))

        self.result_heading = tk.Label(
            result_card, text="Balığını tanımaya hazırız",
            bg=COLORS["card"], fg=COLORS["green"],
            font=("Georgia", 22, "bold"), justify="left", anchor="w",
            wraplength=360,
        )
        self.result_heading.grid(row=2, column=0, sticky="ew")

        self.scientific_label = tk.Label(
            result_card, text="Fotoğrafını seç ve Balığı Tanı düğmesine bas.",
            bg=COLORS["card"], fg=COLORS["muted"],
            font=("Arial", 11), justify="left", anchor="w",
            wraplength=360,
        )
        self.scientific_label.grid(row=3, column=0, sticky="ew", pady=(10, 0))

        self.result_divider = tk.Frame(result_card, bg=COLORS["border"], height=1)
        self.result_divider.grid(row=4, column=0, sticky="ew", pady=(28, 18))

        self.result_note = tk.Label(
            result_card,
            text="BalıkPusula, fotoğraftaki balık için tek bir sonuç sunar.",
            bg=COLORS["card"], fg=COLORS["muted"],
            font=("Arial", 9), justify="left", anchor="w", wraplength=360,
        )
        self.result_note.grid(row=5, column=0, sticky="ew")

        self.status = tk.StringVar(value="Başlamak için bir balık fotoğrafı seç.")
        status_bar = tk.Frame(page, bg=COLORS["background"])
        status_bar.pack(fill="x", pady=(14, 0))
        self.status_label = tk.Label(
            status_bar, textvariable=self.status,
            bg=COLORS["background"], fg=COLORS["muted"],
            font=("Arial", 9), anchor="w",
        )
        self.status_label.pack(side="left", fill="x", expand=True)
        tk.Label(
            status_bar, text="FOTOĞRAFTAN TÜR TANIMA",
            bg=COLORS["background"], fg=COLORS["green"],
            font=("Arial", 8, "bold"),
        ).pack(side="right")

    def choose_photo(self):
        path = filedialog.askopenfilename(
            title="Balık fotoğrafı seç",
            filetypes=[
                ("Fotoğraflar", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"),
                ("Tüm dosyalar", "*.*"),
            ],
        )
        if not path:
            return

        self.image_path = Path(path)
        try:
            with Image.open(self.image_path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((520, 440))
                self.preview = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=self.preview, text="")
            self.filename_label.configure(text=self.image_path.name)
            self.predict_button.configure(state="normal")
            self._set_waiting_result("Fotoğraf hazır", "Balığı tanımak için düğmeye bas.")
            self.status.set("Fotoğraf hazır. Tanıma işlemini başlatabilirsin.")
        except Exception as exc:
            self.status.set(f"Fotoğraf açılamadı: {type(exc).__name__}: {exc}")

    def _set_waiting_result(self, heading, note):
        self.result_icon.configure(text="🐟")
        self.result_heading.configure(text=heading)
        self.scientific_label.configure(text="")
        self.result_note.configure(text=note)

    def predict(self):
        if not self.image_path or self.busy:
            return

        self.busy = True
        self.predict_button.configure(state="disabled")
        self.choose_button.configure(state="disabled")
        self._set_waiting_result("Balık analiz ediliyor...", "Fotoğraf inceleniyor. Bu işlem biraz sürebilir.")
        self.status.set("Balık tespit ediliyor ve türü değerlendiriliyor...")

        image_path = self.image_path
        thread = threading.Thread(
            target=self.run_prediction, args=(image_path,), daemon=True
        )
        thread.start()

    def run_prediction(self, image_path):
        try:
            result = subprocess.run(
                [sys.executable, str(PREDICT), str(image_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=300,
            )

            if result.returncode != 0:
                details = (result.stderr or result.stdout or "Beklenmeyen tanıma hatası.").strip()
                # Kullanıcıya terminal yığını yerine kısa ve anlaşılır hata ver.
                lines = [line.strip() for line in details.splitlines() if line.strip()]
                message = lines[-1] if lines else "Tanıma işlemi tamamlanamadı."
                payload = ("error", message)
            else:
                parsed = parse_final_result(result.stdout)
                if parsed is None:
                    payload = ("unknown", None)
                else:
                    payload = ("success", parsed)

            self.root.after(0, self.show_result, payload)
        except subprocess.TimeoutExpired:
            self.root.after(0, self.show_result, ("error", "Tanıma işlemi zaman aşımına uğradı. Yeniden deneyebilirsin."))
        except Exception as exc:
            self.root.after(0, self.show_result, ("error", f"{type(exc).__name__}: {exc}"))

    def show_result(self, payload):
        state, data = payload
        self.busy = False
        self.choose_button.configure(state="normal")
        self.predict_button.configure(state="normal" if self.image_path else "disabled")

        if state == "success":
            self.result_icon.configure(text="🐟")
            self.result_heading.configure(text=data["common_name"])
            self.scientific_label.configure(
                text=data["scientific_name"],
                font=("Arial", 11, "italic"),
                fg=COLORS["muted"],
            )
            self.result_note.configure(text="BalıkPusula'nın fotoğraf için ürettiği nihai tür sonucu.")
            self.status.set("Tanıma tamamlandı.")
        elif state == "unknown":
            self.result_icon.configure(text="?")
            self.result_heading.configure(text="Balık tanımlanamadı")
            self.scientific_label.configure(text="")
            self.result_note.configure(text="Bu fotoğraftan güvenilir bir tür sonucu alınamadı. Daha net, balığın tamamının göründüğü bir fotoğraf deneyebilirsin.")
            self.status.set("Güvenilir bir tanıma sonucu üretilemedi.")
        else:
            self.result_icon.configure(text="!")
            self.result_heading.configure(text="Tanıma tamamlanamadı")
            self.scientific_label.configure(text="")
            self.result_note.configure(text=str(data))
            self.status.set("Bir hata oluştu. Yeniden deneyebilirsin.")


if __name__ == "__main__":
    window = tk.Tk()
    app = BalikPusula(window)
    window.mainloop()
