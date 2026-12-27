"""Edit text on the supplied schematic. Each CSV row controls one PDF label.

Keep original and id intact. Use printable ASCII for replacement text.
Offsets are points, positive to the right and up. A blank size keeps the
original size. Artwork, equations and untouched text keep their original fonts.
"""
import csv
from pathlib import Path
import shutil

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DictionaryObject, NameObject, FloatObject, TextStringObject

HERE = Path(__file__).resolve().parent


def labels(stream):
    for i, (args, op) in enumerate(stream.operations):
        if op == b"Tf":
            font, size = args
        elif op == b"TJ" and font in ("/F1", "/F5"):
            yield i, "".join(c for c in args[0] if isinstance(c, str)), font, size


def main():
    source = HERE / "reference.pdf"
    target = HERE / "schematic.pdf"
    page = PdfReader(source).pages[0]
    stream = page.get_contents()
    fonts = page["/Resources"]["/Font"]
    for key, face in [("/Regular", "/Helvetica"), ("/Bold", "/Helvetica-Bold")]:
        fonts[NameObject(key)] = DictionaryObject({
            NameObject(k): NameObject(v) for k, v in
            {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": face}.items()
        })
    edits = []
    with (HERE / "labels.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        for n, ((index, text, font, size), row) in enumerate(zip(labels(stream), rows, strict=True), 1):
            if int(row["id"]) != n or text != row["original"]:
                raise ValueError(f"Unexpected label {n}, check original and id")
            dx, dy = float(row["dx"]), float(row["dy"])
            new = row["replacement"] or text
            if not (row["size"] or dx or dy or new != text):
                continue
            if not new.isascii() or not new.isprintable():
                raise ValueError(f"Label {n} needs printable ASCII")
            face = "/Bold" if font == "/F1" else "/Regular"
            edits.append((index, [
                ([NameObject(face), FloatObject(float(row["size"] or size))], b"Tf"),
                ([FloatObject(dx), FloatObject(dy)], b"Td"),
                ([TextStringObject(new)], b"Tj"),
            ]))
    if not edits:
        shutil.copyfile(source, target)
        return
    ops = stream.operations
    for i, replacement in reversed(edits):
        ops[i:i + 1] = replacement
    stream.operations = ops
    writer = PdfWriter()
    out = writer.add_page(page)
    out.replace_contents(stream)
    writer.write(target)


if __name__ == "__main__":
    main()
