import re

import openpyxl
import pandas as pd

from hfa.ca_attributes import SETTINGS, build, mapping_rows, test_slice, write_mapping
from hfa.rubric import load_vocab


def _sheet(rows):
    return pd.DataFrame(rows, columns=["idno", "description"])


def test_reads_colors_and_materials_from_the_description():
    df = build(_sheet([("ENS.2023.293", "Purple silk velvet sleeveless dress with jacket.")]))
    r = df.iloc[0]
    assert (r["idno"], r["colors"], r["materials"]) == ("ENS.2023.293", "purple", "silk;velvet")


def test_rows_without_any_value_or_description_are_left_out():
    df = build(_sheet([("DR.1", "A dress with a bow."), ("DR.2", None), ("DR.3", "  "), ("DR.4", "Black wool coat.")]))
    assert list(df["idno"]) == ["DR.4"]


def test_one_field_can_be_empty():
    df = build(_sheet([("DR.1", "Printed dress, pink.")]))
    assert df.iloc[0]["colors"] == "pink" and pd.isna(df.iloc[0]["materials"])


def test_every_value_is_a_code_on_the_ca_list():
    vocab = load_vocab()
    allowed = {f: {i["code"] for i in vocab[f]} for f in ("color", "material")}
    df = build(_sheet([("A.1", "Red, white and blue cotton bib with lace and a gold metal clasp."),
                       ("A.2", "Navy silk satin and velvet gown with beaded chiffon overlay.")]))
    for col, field in (("colors", "color"), ("materials", "material")):
        for cell in df[col].dropna():
            assert set(cell.split(";")) <= allowed[field]


def test_mapping_only_updates_existing_records(tmp_path):
    settings = dict(SETTINGS)
    assert settings["existingRecordPolicy"] == "merge_on_idno_with_skip"
    assert settings["ignoreTypeForExistingRecordPolicy"] == 1
    targets = [t for _, t, _, _ in mapping_rows()]
    assert targets == ["ca_objects.idno", "ca_objects.color_location.color_name", "ca_objects.material_location.material"]
    write_mapping(tmp_path / "m.xlsx")
    ws = openpyxl.load_workbook(tmp_path / "m.xlsx").active
    assert ws["A2"].value == "Mapping" and ws["C3"].value.endswith("color_name")


def test_nothing_in_the_output_could_be_donor_data():
    df = build(_sheet([("DR.1", "Black silk dress. Donated by Jane Doe, jane@x.org")]))
    assert not re.search(r"@|jane|doe", df.to_csv(), re.I)


def test_test_slice_covers_the_awkward_cases():
    df = build(_sheet([
        ("DR.1", "Red, white, blue and green cotton dress."), ("DR.2", "Black dress."),
        ("ACS.1", "Silk, wool and cotton scarf."), ("JKT.1", "Printed velvet jacket."), ("OTW.1", "Brown wool coat."),
    ]))
    picked = set(test_slice(df)["idno"])
    assert {"DR.1", "DR.2", "ACS.1", "JKT.1"} <= picked


def test_ivory_is_read_as_its_own_color():
    df = build(_sheet([("SH.2021.17", "Ivory with Blue/Orange/Black Stripe silk shirt.")]))
    assert df.iloc[0]["colors"] == "black;blue;ivory;orange"


def test_hardware_colors_do_not_count():
    df = build(_sheet([
        ("SH.1", "Cotton twill shirt that closes with four white glass buttons."),
        ("TR.1", "Green and navy wool trousers with black suspender buttons."),
        ("DR.1", "White silk dress with white pearl buttons."),
        ("ACS.1", "Pink beaded reticule. A gold metal clasp and chain."),
    ])).set_index("idno")
    assert pd.isna(df.loc["SH.1", "colors"])
    assert df.loc["TR.1", "colors"] == "green;navy"
    assert df.loc["DR.1", "colors"] == "white"  # the dress itself is white too
    assert df.loc["ACS.1", "colors"] == "pink"
