import inspect
from pathlib import Path

import pandas as pd
import pytest

from aidm_semantic_query.sem_ops.common import check_image_columns
from tests.image_fixtures import real_png_bytes

PNG_BYTES: bytes = real_png_bytes()


def write_png(path: Path) -> str:
    path.write_bytes(PNG_BYTES)
    return str(path)


def test_all_good_paths_pass(tmp_path: Path) -> None:
    png: str = write_png(tmp_path / "a.png")
    df: pd.DataFrame = pd.DataFrame({"ImagePath": [png]})

    check_image_columns(df, frozenset({"ImagePath"}))


def test_missing_file_in_middle_reports_row_1(tmp_path: Path) -> None:
    png: str = write_png(tmp_path / "a.png")
    missing: str = str(tmp_path / "missing.png")
    df: pd.DataFrame = pd.DataFrame({"ImagePath": [png, missing, png]})

    with pytest.raises(FileNotFoundError) as info:
        check_image_columns(df, frozenset({"ImagePath"}))
    assert str(info.value).startswith("row 1:")


def test_txt_value_raises_value_error_at_row_0(tmp_path: Path) -> None:
    text_file: Path = tmp_path / "notes.txt"
    text_file.write_text("not an image")
    df: pd.DataFrame = pd.DataFrame({"ImagePath": [str(text_file)]})

    with pytest.raises(ValueError) as info:
        check_image_columns(df, frozenset({"ImagePath"}))
    assert str(info.value).startswith("row 0:")


def test_no_marked_columns_skips_validation() -> None:
    df: pd.DataFrame = pd.DataFrame({"ImagePath": ["/no/such/file.png"]})

    check_image_columns(df, frozenset())


def test_signature_takes_no_client() -> None:
    # No LLM client parameter means the check cannot make an LLM call.
    parameters: list[str] = list(inspect.signature(check_image_columns).parameters)

    assert parameters == ["df", "image_columns"]
