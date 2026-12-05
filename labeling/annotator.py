"""A small, cross-platform Tkinter app for Track A clothing annotations.

Run from the project root with:
  python labeling/annotator.py                           # default CSV
  python labeling/annotator.py data/labels_p1.csv        # person 1
  python labeling/annotator.py data/labels_p2.csv        # person 2

Expected inputs:
  data/labels_template.csv (or the CSV given as argument)
  data/cropped/<image_id>.jpg
"""

from __future__ import annotations

import csv
import os
import shutil
import sys
import tempfile
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk


ROOT = Path(__file__).resolve().parent.parent
# CSV path from command-line argument, defaulting to data/labels_template.csv
CSV_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "labels_template.csv"
IMAGE_DIR = ROOT / "data" / "cropped"

# Display labels are also the labels saved in the CSV.
TAXONOMY = {
    "short sleeve top": (["short", "elbow"], ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
    "long sleeve top": (["¾", "long"], ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
    "short sleeve outwear": (["short", "elbow"], ["hip", "above knee", "knee", "midi", "maxi", "floor"]),
    "long sleeve outwear": (["¾", "long"], ["hip", "above knee", "knee", "midi", "maxi", "floor"]),
    "vest": (["sleeveless"], ["cropped", "waist", "above hip", "hip", "above knee", "knee"]),
    "sling": (["sleeveless"], ["cropped", "waist", "above hip", "hip"]),
    "shorts": (None, ["above knee", "knee"]),
    "trousers": (None, ["midi", "maxi", "floor"]),
    "skirt": (None, ["above knee", "knee", "midi", "maxi", "floor"]),
    "short sleeve dress": (["short", "elbow"], ["above knee", "knee", "midi", "maxi", "floor"]),
    "long sleeve dress": (["¾", "long"], ["above knee", "knee", "midi", "maxi", "floor"]),
    "vest dress": (["sleeveless"], ["above knee", "knee", "midi", "maxi", "floor"]),
    "sling dress": (["sleeveless"], ["above knee", "knee", "midi", "maxi", "floor"]),
}


def norm(value: str | None) -> str:
    """Normalize a category for matching without changing what is displayed."""
    return " ".join((value or "").strip().casefold().replace("_", " ").split())


class Annotator(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Clothing Annotator — Track A")
        self.minsize(800, 700)
        self.rows, self.fields = self.read_csv()
        self.index = 0
        self.photo = None  # keep a reference so Tkinter does not discard the image

        self.category_var = tk.StringVar()
        self.image_var = tk.StringVar()
        self.status_var = tk.StringVar()
        self.sleeve_var = tk.StringVar()
        self.length_var = tk.StringVar()
        self.sleeve_box: ttk.Combobox
        self.length_box: ttk.Combobox
        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        if self.rows:
            self.index = self.first_incomplete(0, 1)
            self.show_row()
        else:
            self.status_var.set("The CSV has no data rows.")

    def read_csv(self):
        if not CSV_PATH.exists():
            raise FileNotFoundError(f"Could not find {CSV_PATH}")
        with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            required = {"image_id", "sleeve_length", "garment_length"}
            missing = required - set(fields)
            if missing:
                raise ValueError(
                    "CSV is missing required columns: " + ", ".join(sorted(missing))
                )

            if "df2_class" in fields:
                self.category_column = "df2_class"
            elif "category" in fields:
                self.category_column = "category"
            else:
                raise ValueError(
                    "CSV must contain either 'df2_class' or 'category'."
                )

            return list(reader), fields

    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=14)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(2, weight=1)

        ttk.Label(outer, textvariable=self.status_var, font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(outer, textvariable=self.category_var).grid(row=1, column=0, sticky="w", pady=(5, 8))

        image_frame = ttk.LabelFrame(outer, text="Image", padding=8)
        image_frame.grid(row=2, column=0, sticky="nsew")
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(0, weight=1)
        self.image_label = ttk.Label(image_frame, textvariable=self.image_var, anchor="center", justify="center")
        self.image_label.grid(row=0, column=0, sticky="nsew")

        form = ttk.Frame(outer)
        form.grid(row=3, column=0, sticky="ew", pady=12)
        form.columnconfigure(1, weight=1)
        ttk.Label(form, text="Sleeve length:").grid(row=0, column=0, sticky="w", padx=(0, 10))
        self.sleeve_box = ttk.Combobox(form, textvariable=self.sleeve_var, state="readonly")
        self.sleeve_box.grid(row=0, column=1, sticky="ew")
        ttk.Label(form, text="Garment length:").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=(8, 0))
        self.length_box = ttk.Combobox(form, textvariable=self.length_var, state="readonly")
        self.length_box.grid(row=1, column=1, sticky="ew", pady=(8, 0))

        controls = ttk.Frame(outer)
        controls.grid(row=4, column=0, sticky="ew")
        controls.columnconfigure(1, weight=1)
        ttk.Button(controls, text="← Previous", command=self.previous).grid(row=0, column=0, sticky="w")
        self.save_button = ttk.Button(controls, text="Save and Next →", command=self.save_next)
        self.save_button.grid(row=0, column=2, sticky="e")

    def taxonomy_for(self, row):
        return TAXONOMY.get(norm(row[self.category_column]))

    def is_complete(self, row) -> bool:
        rule = self.taxonomy_for(row)
        if rule is None:
            return False  # unknown category needs a human decision, never silently skip it
        sleeve_choices, length_choices = rule
        length_ok = row["garment_length"].strip() in length_choices
        sleeve_ok = sleeve_choices is None or row["sleeve_length"].strip() in sleeve_choices
        return sleeve_ok and length_ok

    def first_incomplete(self, start: int, step: int) -> int:
        if not self.rows:
            return 0
        i = start
        while 0 <= i < len(self.rows):
            if not self.is_complete(self.rows[i]):
                return i
            i += step
        return max(0, min(start, len(self.rows) - 1))

    def show_row(self) -> None:
        row = self.rows[self.index]
        image_id = row["image_id"].strip()
        self.category_var.set(f"Category: {row[self.category_column]}    •    Image ID: {image_id}")
        done = sum(self.is_complete(r) for r in self.rows)
        self.status_var.set(f"Item {self.index + 1} of {len(self.rows)} — {done}/{len(self.rows)} applicable rows complete")
        # Normally completed rows are skipped.  If all rows are complete, show the
        # first one as read-only rather than risking an accidental overwrite.
        all_complete = done == len(self.rows)
        self.save_button.configure(state="disabled" if all_complete else "normal")
        rule = self.taxonomy_for(row)
        if rule is None:
            self.sleeve_var.set(row["sleeve_length"])
            self.length_var.set(row["garment_length"])
            self.sleeve_box.configure(values=(), state="disabled")
            self.length_box.configure(values=(), state="disabled")
            self.image_var.set("Unknown category. This row is not editable or skipped.\nAdd it to TAXONOMY after confirming its assignment rules.")
            self.image_label.configure(image="")
            return

        sleeve_choices, length_choices = rule
        if sleeve_choices is None:
            # Categories with no sleeve attribute use N/A; existing N/A is retained.
            self.sleeve_var.set("N/A")
            self.sleeve_box.configure(values=("N/A",), state="disabled")
        else:
            saved = row["sleeve_length"].strip()
            self.sleeve_var.set(saved if saved in sleeve_choices else "")
            self.sleeve_box.configure(values=sleeve_choices, state="readonly")
        saved_length = row["garment_length"].strip()
        self.length_var.set(saved_length if saved_length in length_choices else "")
        self.length_box.configure(values=length_choices, state="readonly")
        if all_complete:
            self.sleeve_box.configure(state="disabled")
            self.length_box.configure(state="disabled")
        self.load_image(image_id)

    def load_image(self, image_id: str) -> None:
        path = IMAGE_DIR / f"{image_id}.jpg"
        if not path.exists():
            self.photo = None
            self.image_label.configure(image="")
            self.image_var.set(f"Image not found:\n{path}\n\nYou can still annotate this row or move on.")
            return
        try:
            # Tk's built-in reader supports PNG/GIF/PPM, while Pillow (if installed)
            # adds JPEG support and sensible preview resizing.
            from PIL import Image, ImageTk
            image = Image.open(path)
            image.thumbnail((700, 440))
            self.photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.photo)
            self.image_var.set("")
        except ImportError:
            self.photo = None
            self.image_label.configure(image="")
            self.image_var.set("JPEG preview needs Pillow. Install it with: pip install pillow\n\n" + str(path))
        except Exception as exc:
            self.photo = None
            self.image_label.configure(image="")
            self.image_var.set(f"Could not open image:\n{path}\n\n{exc}")

    def save_next(self) -> None:
        row = self.rows[self.index]
        rule = self.taxonomy_for(row)
        if rule is None:
            self.next_item()
            return
        sleeve_choices, length_choices = rule
        sleeve = "N/A" if sleeve_choices is None else self.sleeve_var.get().strip()
        length = self.length_var.get().strip()
        if (sleeve_choices is not None and sleeve not in sleeve_choices) or length not in length_choices:
            messagebox.showwarning("Choose valid labels", "Please select every applicable label before saving.")
            return
        # Only the two Track A fields are changed; all other CSV values remain untouched.
        row["sleeve_length"] = sleeve
        row["garment_length"] = length
        self.write_csv_safely()
        self.next_item()

    def write_csv_safely(self) -> None:
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix="labels_", suffix=".csv", dir=CSV_PATH.parent)
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=self.fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(self.rows)
                f.flush()
                os.fsync(f.fileno())
            shutil.copy2(CSV_PATH, CSV_PATH.with_suffix(CSV_PATH.suffix + ".bak"))
            os.replace(temp_name, CSV_PATH)
        except Exception:
            if os.path.exists(temp_name):
                os.unlink(temp_name)
            raise

    def next_item(self) -> None:
        next_index = self.first_incomplete(self.index + 1, 1)
        if next_index == self.index and self.is_complete(self.rows[self.index]):
            messagebox.showinfo("Complete", "All applicable rows are complete.")
            self.show_row()
            return
        self.index = next_index
        self.show_row()

    def previous(self) -> None:
        self.index = self.first_incomplete(self.index - 1, -1)
        self.show_row()

    def on_close(self) -> None:
        self.destroy()


if __name__ == "__main__":
    try:
        Annotator().mainloop()
    except Exception as error:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Clothing Annotator", str(error))
        root.destroy()
