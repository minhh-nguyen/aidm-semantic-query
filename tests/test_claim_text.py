"""The claim sent to the model must not name image columns."""

from pathlib import Path
from typing import Any

import pandas as pd

from aidm_semantic_query.sem_ops.sem_filter import sem_filter
from tests.client.fake_client import FakeClient
from tests.image_fixtures import real_png_bytes

#: PNG signature plus filler; it is only base64-encoded, never decoded.
PNG_BYTES: bytes = real_png_bytes()


def test_image_column_name_is_not_in_claim_text(tmp_path: Path) -> None:
    image: Path = tmp_path / "zebra.png"
    image.write_bytes(PNG_BYTES)
    df: pd.DataFrame = pd.DataFrame({"ImagePath": [str(image)], "name": ["Alice"]})
    client: FakeClient = FakeClient(answer="False")

    sem_filter(df, "Does this image contain a zebra? {ImagePath:image} {name}", client)

    content: list[dict[str, Any]] = client.requests[0][1]["content"]
    text: str = content[0]["text"]
    # The Context block legitimately labels the image row, so only the claim is checked.
    claim: str = text.split("Claim: ", 1)[1]
    assert "ImagePath" not in claim
    assert "Claim: Does this image contain a zebra?" in text
