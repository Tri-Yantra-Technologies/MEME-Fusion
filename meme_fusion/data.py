"""Read combined or separate shared-task CSVs without changing their order."""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

LABELS = {"A": ("non-hate", "hate"), "B": ("negative", "neutral", "positive")}
preprocess = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def read_rows(path, required):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"{path} needs unique columns including {sorted(required)}")
        for row in reader:
            name = row["index"]
            if None in row or None in row.values():
                raise ValueError(f"{path} has a malformed row at line {reader.line_num}")
            if not name or name != Path(name).name or "\\" in name or name in (".", ".."):
                raise ValueError(f"Invalid filename at {path} line {reader.line_num}")
            if name in rows:
                raise ValueError(f"Duplicate index {name} in {path}")
            rows[name] = row
    if not rows:
        raise ValueError(f"No records in {path}")
    return rows


class Memes(Dataset):
    def __init__(self, csv_path, model, task, images=None, ablated_images=None,
                 labels=None, training=True):
        needs_text = model not in ("M2", "M3")
        if model in ("M3", "M8"):
            if not ablated_images or images:
                raise ValueError("M3 and M8 require --ablated-images only")
            images = ablated_images
        elif ablated_images or (model != "M1" and not images):
            raise ValueError("Use --images for original images")
        self.images = None if model == "M1" else images
        required = {"index"}
        if needs_text:
            required.add("text")
        if training and not labels:
            required.add("label")
        rows = read_rows(csv_path, required)
        self.names = list(rows)
        self.texts = [row.get("text", "") for row in rows.values()]
        if self.images:
            for name in self.names:
                if not (self.images / name).is_file():
                    raise FileNotFoundError(self.images / name)
        self.labels = []
        if training:
            if labels and "label" in rows[self.names[0]]:
                raise ValueError("Supply labels in the input CSV or --labels, only once")
            targets = read_rows(labels, {"index", "label"}) if labels else rows
            if rows.keys() != targets.keys():
                raise ValueError("Text and label CSVs must contain the same set of indices")
            for name in self.names:
                value = targets[name]["label"]
                if value not in {str(i) for i in range(len(LABELS[task]))}:
                    raise ValueError(f"Invalid task {task} label for {name}")
                self.labels.append(int(value))
        self.tokenizer = None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        sample = {}
        if self.images:
            with Image.open(self.images / self.names[i]) as image:
                sample["pixels"] = preprocess(image.convert("RGB"))
        if self.tokenizer is not None:
            tokens = self.tokenizer(self.texts[i], padding="max_length", max_length=77,
                                    truncation=True, return_tensors="pt")
            for key in ("input_ids", "attention_mask"):
                sample[key] = tokens[key].squeeze(0)
        if self.labels:
            sample["labels"] = self.labels[i]
        return sample
