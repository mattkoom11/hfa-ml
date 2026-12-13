import openpyxl
import pandas as pd

from hfa.ca_import import IMPORT_COLUMNS, build, iso_date, mapping_rows, write_mapping
from hfa.clean import COLUMNS, clean


def _run(rows):
    df = pd.DataFrame([{**{c: None for c in COLUMNS.values()}, **r} for r in rows])
    df["source_sheet"] = "2023"
    df["source_row"] = range(2, len(df) + 2)
    return build(clean(df)[0])


def test_good_row_uses_profile_codes():
    sheet, problems = _run([{
        "accession_raw": "CENS.2023.5", "object_name_raw": "C Suit", "date_raw": "Mid 20thc, 1960-1980",
        "condition_raw": "Good", "description": "Wool.", "donor_raw": "Jane Doe 11/2021", "email": "j@x.org",
        "photographed": "Yes"}])
    r = sheet.iloc[0]
    assert (r["idno"], r["type"], r["title"], r["age_group"]) == ("CENS.2023.5", "ens", "Suit", "child")
    assert (r["date_range"], r["date_display"]) == ("1960 - 1980", "Mid 20thc, 1960-1980")
    assert (r["donor"], r["donation_date"], r["image_status"]) == ("Jane Doe", "2021-11", "complete")
    assert problems.empty


def test_email_never_reaches_any_output():
    sheet, problems = _run([{"accession_raw": "2023.5", "email": "j@x.org", "donor_raw": "Jane Doe"},
                            {"accession_raw": "DR.2023.6", "email": "j@x.org"}])
    assert "@" not in sheet.to_csv() + problems.to_csv()
    assert "Jane" not in problems.to_csv()


def test_unclear_ids_and_duplicates_are_held_out():
    sheet, problems = _run([{"accession_raw": a} for a in
                            ["2023.214", "2023.760-779", "PJ.20205.780", "ACS.2025.207 ??", "ACS.2025.207", "DR.2023.1"]])
    assert list(sheet["idno"]) == ["DR.2023.1"]
    held = problems[problems["imported"] == "No"]
    assert set(held["accession"]) == {"2023.214", "2023.760-779", "PJ.20205.780", "ACS.2025.207 ??", "ACS.2025.207"}


def test_punctuation_slips_are_fixed_and_reported():
    sheet, problems = _run([{"accession_raw": "SK.2023,34", "condition_raw": "Good", "date_raw": "1920", "object_name_raw": "Skirt"}])
    assert list(sheet["idno"]) == ["SK.2023.34"]
    assert problems.iloc[0]["imported"] == "Yes"


def test_donation_dates():
    assert iso_date("11/2021") == "2021-11"
    assert iso_date("Jan 22, 2024") == "2024-01-22"
    assert iso_date("November, 2025") == "2025-11"
    assert iso_date("3/7/2022") == "2022-03-07"
    assert iso_date("2020") == "2020"
    assert iso_date("Febuary 2025") == "2025-02"
    assert iso_date("13/45/2020") is None
    assert iso_date(None) is None


def test_mapping_points_at_the_right_columns(tmp_path):
    for kind, source, target, *_ in mapping_rows():
        if kind == "Mapping":
            assert 1 <= source <= len(IMPORT_COLUMNS), target
    targets = {t: IMPORT_COLUMNS[s - 1] for k, s, t, *_ in mapping_rows() if k == "Mapping"}
    assert targets["ca_objects.preferred_labels.name"] == "title"
    assert targets["ca_objects.date_range"] == "date_range"
    assert targets["ca_objects.gender"] == "gender"
    write_mapping(tmp_path / "m.xlsx")
    ws = openpyxl.load_workbook(tmp_path / "m.xlsx").active
    settings = {r[1]: r[2] for r in ws.iter_rows(values_only=True) if r[0] == "Setting"}
    assert settings["code"].isidentifier() and settings["existingRecordPolicy"] == "skip_on_idno"


def test_donor_cell_with_a_phone_number_is_left_out():
    sheet, problems = _run([{"accession_raw": "DR.2023.7", "donor_raw": "Jane Doe (434.555-0100)VA"}])
    assert pd.isna(sheet.iloc[0]["donor"])
    assert "555" not in sheet.to_csv() + problems.to_csv()
    assert problems["problem"].str.contains("Donor cell").any()
