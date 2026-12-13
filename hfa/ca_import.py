"""Build the CollectiveAccess import files from the collection workbook.

Outputs, all under data/ca_import/ (git ignores data/, and these hold donor names):
  ca_import_sheet.xlsx     one row per garment that is safe to import
  ca_import_test.xlsx      about 20 of those rows, picked to cover the hard cases
  ca_import_mapping.xlsx   tells CollectiveAccess which column goes in which field
  problem_rows.xlsx        rows that need a cataloguer's decision; no donor details

Donor emails are in none of them. The source workbook is never modified.
Run:  .venv/bin/python -m hfa.ca_import
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from hfa.accession import normalize_accession
from hfa.clean import ROOT, clean, load_sheets

OUT = ROOT / "data/ca_import"

IMPORT_COLUMNS = [
    "idno", "type", "title", "storage_location", "date_range", "date_display", "description",
    "maker_label", "other_number", "condition", "gender", "age_group", "image_status",
    "donor", "donation_date", "source",
]

# The ML tables keep the profile's original code for Ensemble; the installed profile uses "ens".
CA_TYPES = {"end": "ens"}

# Accessions a person has to settle, found by reading the records (2026-10-11 audit).
HOLD = {"JKT.2022.56": ("Description says the donor asked for it back",
                        "Is it still in the collection?")}
DROP_DESCRIPTION = {"SW.2023.499": ("Sweater has the same description as robe RB.2023.498; imported without it",
                                    "Write the sweater's own description")}
# Scanned garments on the website that the workbook has no row for.
MISSING = ["DR.2026.118", "ENS.2026.124", "BD.2026.125", "JKT.2023.155"]

ID_PROBLEMS = {
    "no_prefix": ("Accession number has no type prefix", "Which prefix (DR, ACS, ...)?"),
    "range": ("One row covers a range of numbers", "Split into one row per object, each with a prefix"),
    "bad_year": ("Accession year is mistyped", "Confirm the correct number"),
    "blank": ("No accession number", "Assign one"),
    "unparseable": ("Accession number can't be read", "Correct it"),
}


def _text(v: object) -> str | None:
    if v is None or pd.isna(v):
        return None
    s = str(v).strip()
    return s if s and s.lower() != "none" else None


def iso_date(text: object) -> str | None:
    """'11/2021' -> '2021-11'. Returns None for anything that isn't a real date."""
    s = _text(text)
    if not s:
        return None
    s = re.sub(r"\s+", " ", s.replace(",", " ").replace(".", " ")).strip()
    s = re.sub(r"^sept\b", "Sep", s, flags=re.IGNORECASE)
    s = re.sub(r"^febuary\b", "February", s, flags=re.IGNORECASE)  # spelled this way in the workbook
    for fmt, out in (("%m/%d/%Y", "%Y-%m-%d"), ("%B %d %Y", "%Y-%m-%d"), ("%b %d %Y", "%Y-%m-%d"),
                     ("%m/%Y", "%Y-%m"), ("%B %Y", "%Y-%m"), ("%b %Y", "%Y-%m"), ("%Y", "%Y")):
        try:
            return datetime.strptime(s, fmt).strftime(out)
        except ValueError:
            pass
    return None


def build(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a cleaned table into rows to import and a list of problems."""
    rows, problems = [], []
    dup = df["accession"].notna() & df["accession"].duplicated(keep=False)

    for i, r in df.iterrows():
        acc = normalize_accession(r["accession_raw"])

        def note(imported: bool, problem: str, question: str) -> None:
            problems.append({
                "tab": r["source_sheet"], "row": r["source_row"], "accession": _text(r["accession_raw"]),
                "object_name": _text(r["object_name_raw"]), "problem": problem, "question": question,
                "imported": "Yes" if imported else "No"})

        held = False
        if acc.value is None:
            issue = next((x for x in ID_PROBLEMS if x in acc.issues and x != "no_prefix"), "no_prefix")
            note(False, *ID_PROBLEMS[issue])
            held = True
        elif dup[i]:
            note(False, f"{acc.value} is used on more than one row", "Same object twice, or does one need a new number?")
            held = True
        elif acc.value in HOLD:
            note(False, *HOLD[acc.value])
            held = True
        elif r["ca_type"] is None or pd.isna(r["ca_type"]):
            note(False, f"Unknown prefix {acc.prefix}", "Which garment type is it?")
            held = True
        if held:
            continue

        if "uncertain" in acc.issues:
            note(True, "Accession number has a question mark", f"Is {acc.value} right?")
        if "sub_number" in acc.issues:
            note(True, "Sub-numbered; imported as its own record", "Should it be part of the main record?")
        if "punctuation_fixed" in acc.issues:
            note(True, f"Typing slip, imported as {acc.value}", f"Is {acc.value} right?")

        lo, hi = r["date_earliest"], r["date_latest"]
        date = None if pd.isna(lo) else (str(lo) if lo == hi else f"{lo} - {hi}")
        if date is None:
            raw = _text(r["date_raw"])
            note(True, f'Date "{raw}" can\'t be read as years' if raw else "No date", "What is the date range?")
        if _text(r["condition"]) is None:
            raw = _text(r["condition_raw"])
            note(True, f'Condition "{raw}" isn\'t a grade' if raw else "No condition",
                 "Excellent, Very Good, Good, Fair or Poor?")
        title = _text(r["title"])
        if title is None:
            note(True, "No object name; imported as [Untitled]", "What is it?")
        description = _text(r["description"])
        if acc.value in DROP_DESCRIPTION:
            note(True, *DROP_DESCRIPTION[acc.value])
            description = None
        donated = iso_date(r["donation_date_text"])
        if _text(r["donation_date_text"]) and donated is None:
            note(True, "Donation date can't be read; left out", "What is the donation date?")
        donor = _text(r["donor_name"])
        if donor and re.search(r"\d", donor):
            # These cells hold notes, and one holds a phone number, so nothing from them is imported.
            note(True, "Donor cell has more than a name in it; imported without a donor", "Who is the donor?")
            donor = None

        rows.append({
            "idno": acc.value, "type": CA_TYPES.get(r["ca_type"], r["ca_type"]), "title": title or "[Untitled]",
            "storage_location": _text(r["storage_location"]), "date_range": date,
            "date_display": _text(r["date_raw"]), "description": description,
            "maker_label": _text(r["maker_label"]), "other_number": _text(r["old_number"]),
            "condition": _text(r["condition"]), "gender": _text(r["gender"]), "age_group": _text(r["age_group"]),
            "image_status": "complete" if (_text(r.get("photographed")) or "").lower() == "yes" else None,
            "donor": donor, "donation_date": donated if donor else None,
            "source": f"{r['source_sheet']} row {r['source_row']}"})

    return (pd.DataFrame(rows, columns=IMPORT_COLUMNS),
            pd.DataFrame(problems, columns=["tab", "row", "accession", "object_name", "problem", "question", "imported"]))


def mapping_rows() -> list[tuple]:
    """(kind, source, target, refinery, refinery options, note). Sources are 1-based columns."""
    def m(column: str, target: str, refinery=None, options=None, note=None):
        return ("Mapping", IMPORT_COLUMNS.index(column) + 1, target, refinery, options, note)

    donation = IMPORT_COLUMNS.index("donation_date") + 1
    return [
        m("idno", "ca_objects.idno"),
        m("idno", "ca_objects.accession_number"),
        m("type", "ca_objects.type_id", note="From the accession prefix"),
        m("title", "ca_objects.preferred_labels.name"),
        m("storage_location", "ca_objects.storage_location"),
        m("date_range", "ca_objects.date_range"),
        m("date_display", "ca_objects.date_display", note="Original wording"),
        m("description", "ca_objects.description"),
        m("maker_label", "ca_objects.label_info.label_text"),
        m("other_number", "ca_objects.other_number"),
        m("condition", "ca_objects.condition"),
        m("gender", "ca_objects.gender"),
        m("age_group", "ca_objects.age_group"),
        m("image_status", "ca_objects.digitization_status.image_status"),
        m("donor", "ca_entities", "entitySplitter",
          '{"relationshipType": "donor", "entityType": "ind", "doNotParse": 1, '
          f'"interstitial": {{"effective_date": "^{donation}"}}}}',
          "Staff only"),
        ("Constant", 0, "ca_objects.access", None, None, "Not public until reviewed"),
        ("Constant", 0, "ca_objects.status", None, None, "New"),
    ]


SETTINGS = [
    ("name", "UVA collection inventory"),
    ("code", "uva_inventory"),
    ("table", "ca_objects"),
    ("type", "garment"),
    ("inputFormats", "XLSX"),
    ("numInitialRowsToSkip", 1),
    ("existingRecordPolicy", "skip_on_idno"),
    ("errorPolicy", "stop"),
    ("locale", "en_US"),
]


def write_mapping(path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Mapping"
    ws.append(["Rule type", "Source", "CA table.element", "Group", "Options", "Refinery", "Refinery parameters",
               "Original values", "Replacement values", "Source description", "Notes"])
    for kind, source, target, refinery, options, note in mapping_rows():
        described = IMPORT_COLUMNS[source - 1] if kind == "Mapping" else None
        skip = '{"skipIfEmpty": 1}' if kind == "Mapping" else None
        ws.append([kind, str(source), target, None, skip, refinery, options, None, None, described, note])
    ws.append([])
    for key, value in SETTINGS:
        ws.append(["Setting", key, value])
    _style(ws, [12, 24, 46, 8, 20, 16, 60, 14, 18, 20, 28])
    wb.save(path)


def _style(ws, widths) -> None:
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="E7E6E6")
    ws.freeze_panes = "A2"
    for i, w in enumerate(widths):
        ws.column_dimensions[ws.cell(1, i + 1).column_letter].width = w


def write_sheet(df: pd.DataFrame, path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Import"
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append([None if pd.isna(v) else str(v) for v in row])
    for cells in ws.iter_rows(min_row=2):
        for c in cells:
            c.data_type = "s" if c.value is not None else c.data_type  # text beginning "=" is not a formula
            c.number_format = "@"
    _style(ws, [16, 8, 28, 24, 14, 28, 50, 30, 14, 12, 10, 10, 14, 28, 14, 16])
    wb.save(path)


def write_problems(problems: pd.DataFrame, path: Path) -> None:
    wb = Workbook()
    head = ["Year tab", "Row", "Accession #", "Object name", "Problem", "Question", "Decision"]
    parts = [("Left out - decide first", problems[problems["imported"] == "No"]),
             ("Imported - please check", problems[problems["imported"] == "Yes"])]
    wb.remove(wb.active)
    for title, part in parts:
        ws = wb.create_sheet(title)
        ws.append(head)
        for p in part.itertuples(index=False):
            ws.append([p.tab, p.row, p.accession, p.object_name, p.problem, p.question])
        _style(ws, [10, 7, 18, 26, 48, 52, 40])
    ws = wb.create_sheet("Missing from the workbook")
    ws.append(["Accession #", "Problem", "Question", "Decision"])
    for a in MISSING:
        ws.append([a, "Scanned and on the website, but has no row", "Add a row to the workbook"])
    _style(ws, [18, 48, 40, 40])
    for ws in wb:
        ws.auto_filter.ref = ws.dimensions
        for cells in ws.iter_rows(min_row=2):
            for c in cells:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def test_slice(sheet: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """About n rows that between them use every column and the awkward cases."""
    picks: list[int] = []
    for mask in [sheet["type"] == "ens", sheet["type"] == "acs", sheet["gender"] == "male", sheet["gender"] == "female",
                 sheet["age_group"] == "child", sheet["date_range"].isna(), sheet["date_range"].str.len() == 4,
                 sheet["date_range"].str.endswith("99", na=False), sheet["image_status"].notna(), sheet["condition"].isna(),
                 sheet["donation_date"].str.len() == 10, sheet["donation_date"].str.len() == 7, sheet["donation_date"].str.len() == 4,
                 sheet["donor"].str.contains("&", na=False), sheet["maker_label"].str.contains("[&\"']", na=False),
                 sheet["other_number"].notna(), sheet["description"].str.len() > 400, sheet["idno"].str.count(r"\.") == 3]:
        picks += [i for i in sheet.index[mask] if i not in picks][:1]
    picks += [i for i in sheet.index[:: max(1, len(sheet) // n)] if i not in picks][: max(0, n - len(picks))]
    return sheet.loc[sorted(picks)]


test_slice.__test__ = False  # not a pytest test


def main() -> None:
    sheet, problems = build(clean(load_sheets())[0])
    OUT.mkdir(parents=True, exist_ok=True)
    write_sheet(sheet, OUT / "ca_import_sheet.xlsx")
    write_sheet(test_slice(sheet), OUT / "ca_import_test.xlsx")
    write_mapping(OUT / "ca_import_mapping.xlsx")
    write_problems(problems, OUT / "problem_rows.xlsx")
    left_out = problems[problems["imported"] == "No"]
    print(f"to import: {len(sheet)}  left out: {len(left_out)}  imported but to check: {len(problems) - len(left_out)}")
    print(problems.groupby(["imported", "problem"]).size().sort_values(ascending=False).head(15).to_string())


if __name__ == "__main__":
    main()
