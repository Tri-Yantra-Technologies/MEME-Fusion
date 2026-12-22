"""Blur Tesseract word boxes for M3 and M8, leaving the originals intact."""

import argparse
import csv
import io
from pathlib import Path
import subprocess

from PIL import Image, ImageFilter

from .data import read_rows


def blur_words(image, tsv):
    blurred = image.filter(ImageFilter.GaussianBlur(radius=12))
    output = image.copy()
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not (row["text"] or "").strip():
            continue
        x, y, w, h = (int(row[key]) for key in ("left", "top", "width", "height"))
        box = (x, y, x + w, y + h)
        output.paste(blurred.crop(box), box)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = read_rows(args.csv, {"index"})
    args.output.mkdir(parents=True, exist_ok=False)
    for name in names:
        source = args.images / name
        result = subprocess.run(
            ["tesseract", str(source.resolve()), "stdout", "-l", "nep+eng", "tsv"],
            check=True, capture_output=True, encoding="utf-8",
        )
        if "Failed loading language" in result.stderr:
            raise RuntimeError(result.stderr)
        with Image.open(source) as image:
            blur_words(image.convert("RGB"), result.stdout).save(args.output / name)


if __name__ == "__main__":
    main()
