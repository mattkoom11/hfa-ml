"""Build the CollectiveAccess update that adds colors and materials to garments already in CA.

The workbook has no color or material columns; they appear only in the
descriptions. The Phase 1 keyword method (hfa.attr_keyword, test micro-F1
0.991 color / 0.952 material) reads them from there, as decided 2026-10-11.
Two later decisions (2026-12-13): ivory is a list code, and colors that only
describe buttons, zippers and other hardware are dropped.

Reads data/ca_import/ca_import_sheet.xlsx (the rows that were imported, so the
accession numbers and descriptions match CA exactly) and writes, under
data/ca_import/:
  ca_attributes_sheet.xlsx     idno, colors, materials: one row per garment with at least one
  ca_attributes_test.xlsx      about 20 of those rows, picked to cover the awkward cases
  ca_attributes_mapping.xlsx   CA mapping: updates existing records only, never creates one

Only accession numbers and list codes go in these files: no donor data.
Run:  .venv/bin/python -m hfa.ca_attributes
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from openpyxl import Workbook, load_workbook

from hfa.attr_keyword import predict
from hfa.ca_import import _style
from hfa.clean import ROOT
from hfa.rubric import load_vocab

SRC = ROOT / "data/ca_import/ca_import_sheet.xlsx"
OUT = ROOT / "data/ca_import"
COLUMNS = ["idno", "colors", "materials"]
DELIMITER = ";"

# merge_on_idno_with_skip: a row whose idno is not in CA is skipped, so this
# import can only add to existing garments. ignoreType: garments have many
# types (dr, acs, ens...), and the match must not depend on the mapping's type.
SETTINGS = [
    ("name", "UVA colors and materials"),
    ("code", "uva_attributes"),
    ("table", "ca_objects"),
    ("type", "garment"),
    ("inputFormats", "XLSX"),
    ("numInitialRowsToSkip", 1),
    ("existingRecordPolicy", "merge_on_idno_with_skip"),
    ("ignoreTypeForExistingRecordPolicy", 1),
    ("errorPolicy", "stop"),
    ("locale", "en_US"),
]


def read_import_sheet(path: Path = SRC) -> pd.DataFrame:
    ws = load_workbook(path, read_only=True).active
    rows = ws.iter_rows(values_only=True)
    head = list(next(rows))
    return pd.DataFrame(list(rows), columns=head)[["idno", "description"]]


# Hardware colors don't count (decided 2026-10-11, applied here 2026-12-13):
# "white glass buttons" says nothing about the shirt's color. A color is
# dropped when every mention of it is followed, within two words, by one of these.
HARDWARE_NOUN = (r"(?:\w+\s+){0,2}(?:buttons?|zippers?|zip|buckles?|snaps?|hooks?|clasps?|frames?|studs?|"
                 r"closures?|chains?|handles?|clips?|stitching|thread|trim|piping)\b")


def color_pattern(code: str) -> str:
    return r"\bgr[ae]ys?\b" if code == "gray" else r"\b" + re.escape(code) + r"s?\b"


def drop_hardware_colors(colors: list[str], text: str) -> list[str]:
    t = text.lower()
    keep = []
    for code in colors:
        hits = list(re.finditer(color_pattern(code), t))
        if hits and all(re.match(r"[\s,/-]+" + HARDWARE_NOUN, t[m.end():]) for m in hits):
            continue
        keep.append(code)
    return keep


def build(sheet: pd.DataFrame, vocab: dict | None = None) -> pd.DataFrame:
    """One row per garment whose description names a color or a material."""
    vocab = vocab or load_vocab()
    out = []
    for idno, desc in zip(sheet["idno"], sheet["description"]):
        if not isinstance(desc, str) or not desc.strip():
            continue
        p = predict(desc, vocab)
        p["color"] = drop_hardware_colors(p["color"], desc)
        if p["color"] or p["material"]:
            out.append({"idno": idno, "colors": DELIMITER.join(p["color"]) or None,
                        "materials": DELIMITER.join(p["material"]) or None})
    return pd.DataFrame(out, columns=COLUMNS)


def test_slice(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """About n rows covering: many colors, many materials, color only, material only, each prefix."""
    n_col = df["colors"].fillna("").str.count(DELIMITER) + df["colors"].notna()
    n_mat = df["materials"].fillna("").str.count(DELIMITER) + df["materials"].notna()
    picks: list[int] = []
    for mask in [n_col >= 4, n_col == 3, n_mat >= 3, n_mat == 2, df["materials"].isna(), df["colors"].isna(),
                 (n_col == 1) & (n_mat == 1)]:
        picks += [i for i in df.index[mask] if i not in picks][:2]
    prefix = df["idno"].str.split(".").str[0]
    for p in sorted(prefix.unique()):
        if len(picks) >= n:
            break
        picks += [i for i in df.index[prefix == p] if i not in picks][:1]
    return df.loc[sorted(picks[:n])]


test_slice.__test__ = False  # not a pytest test


def write_sheet(df: pd.DataFrame, path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Import"
    ws.append(COLUMNS)
    for row in df.itertuples(index=False):
        ws.append([None if pd.isna(v) else str(v) for v in row])
    for cells in ws.iter_rows(min_row=2):
        for c in cells:
            c.number_format = "@"
    _style(ws, [18, 40, 40])
    wb.save(path)


def mapping_rows() -> list[tuple]:
    """(source column, target, options, note). Sources are 1-based columns."""
    each = f'{{"skipIfEmpty": 1, "delimiter": "{DELIMITER}", "replace": 1}}'
    return [
        (1, "ca_objects.idno", '{"skipIfEmpty": 1}', "Matches the existing garment"),
        (2, "ca_objects.color_location.color_name", each, "Replaces existing colors, so a rerun does not duplicate"),
        (3, "ca_objects.material_location.material", each, "Replaces existing materials"),
    ]


def write_mapping(path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Mapping"
    ws.append(["Rule type", "Source", "CA table.element", "Group", "Options", "Refinery", "Refinery parameters",
               "Original values", "Replacement values", "Source description", "Notes"])
    for source, target, options, note in mapping_rows():
        ws.append(["Mapping", str(source), target, None, options, None, None, None, None, COLUMNS[source - 1], note])
    ws.append([])
    for key, value in SETTINGS:
        ws.append(["Setting", key, value])
    _style(ws, [12, 10, 42, 8, 56, 10, 10, 10, 10, 18, 50])
    wb.save(path)


def main() -> None:
    sheet = read_import_sheet()
    df = build(sheet)
    OUT.mkdir(parents=True, exist_ok=True)
    write_sheet(df, OUT / "ca_attributes_sheet.xlsx")
    write_sheet(test_slice(df), OUT / "ca_attributes_test.xlsx")
    write_mapping(OUT / "ca_attributes_mapping.xlsx")
    print(f"{len(sheet)} imported rows; {len(df)} get values: "
          f"{df['colors'].notna().sum()} with colors, {df['materials'].notna().sum()} with materials")


if __name__ == "__main__":
    main()
