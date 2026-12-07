"""Dataset loading.

Supported formats:
  * CSV with a header row containing the columns ``label`` and ``text``
  * UCI "SMS Spam Collection" file: one message per line, ``label<TAB>text``

Labels are ``spam`` / ``ham``; they are returned as 1 / 0.
"""
import csv
from pathlib import Path

LABEL_MAP = {"spam": 1, "ham": 0}


def load_dataset(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    texts, labels = [], []
    with open(path, encoding="utf-8", errors="ignore", newline="") as f:
        first_line = f.readline()
        f.seek(0)
        is_tsv = "\t" in first_line and not first_line.lower().startswith("label,")

        if is_tsv:
            rows = ((r[0], r[1]) for r in csv.reader(f, delimiter="\t") if len(r) >= 2)
        else:
            rows = ((r.get("label", ""), r.get("text", "")) for r in csv.DictReader(f))

        for label, text in rows:
            label = label.strip().lower()
            text = text.strip()
            if label in LABEL_MAP and text:
                labels.append(LABEL_MAP[label])
                texts.append(text)

    if not texts:
        raise ValueError(f"No usable rows found in {path}")
    return texts, labels
