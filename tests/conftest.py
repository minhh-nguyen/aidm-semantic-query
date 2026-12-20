"""Shared pytest fixtures."""

import pytest

from tests.client.fake_client import FakeClient


@pytest.fixture
def client() -> FakeClient:
    """Return a fake client so tests never call the API."""
    return FakeClient()
