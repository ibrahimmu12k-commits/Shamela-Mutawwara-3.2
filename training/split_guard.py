"""Derive training and selection subsets without changing the original datasets."""
import json
import os
import re
import unicodedata
from pathlib import Path

from audit_book import read_reference
from model_checks import WARAQA_SPLITS, require_dataset


def tokens(text):
    plain = "".join(c for c in unicodedata.normalize("NFC", text)
                    if not unicodedata.combining(c) and c != "ـ")
    return tuple(re.findall(r"\w+", plain))


def spans(words):
    return zip(*(words[i:] for i in range(8)))


class Exclusions:
    def __init__(self, reference):
        self.windows = set(spans(tokens(reference)))
        self.lines = set()

    def add(self, text):
        self.windows.update(spans(tokens(text)))
        self.lines.update(filter(None, map(tokens, text.splitlines())))

    def excludes(self, text):
        return (any(tokens(line) in self.lines for line in text.splitlines())
                or not self.windows.isdisjoint(spans(tokens(text))))


def selection_guards(root):
    default = Path.home() / "OneDrive" / "Documents" / "Skydive" / "تواتر القرآن.txt"
    guard = Exclusions(read_reference(Path(os.environ.get("OCR_REFERENCE", default))))
    counts = {"waraqa": {}, "nuqta": {}}

    def labels(split):
        for name in ("waraqa", "nuqta"):
            parts = WARAQA_SPLITS[1:] if name == "waraqa" and split == "test" else (split,)
            for part in parts:
                path = root / name
                if name == "waraqa":
                    path = path / part / "labels.tsv"
                else:
                    path = path / (part + ".jsonl")
                lines = [s for s in path.read_text("utf-8-sig").splitlines() if s.strip()]
                counts[name][part] = len(lines)
                for line in lines:
                    yield line.split("\t", 1)[1] if name == "waraqa" else json.loads(line)["text"]

    for label in labels("test"):
        guard.add(label)
    validation = Exclusions("")
    validation.lines = guard.lines.copy()
    validation.windows = guard.windows.copy()
    for label in labels("val"):
        guard.add(label)
    for _ in labels("train"):
        pass
    for name in counts:
        require_dataset(name, counts[name])
    return guard, validation


def filtered_training(folder, rows, guard):
    """Use absolute paths in the local TSV so no images need to be duplicated."""
    folder.mkdir(parents=True, exist_ok=True)
    selected = [(p, t) for p, t in rows if not guard.excludes(t)]
    if not selected:
        raise ValueError("No disjoint training data")
    tmp = folder / "labels.tsv.tmp"
    tmp.write_text("".join(f"{p.resolve()}\t{t}\n" for p, t in selected), encoding="utf-8")
    tmp.replace(folder / "labels.tsv")
    return selected
