"""No test reaches a data service: a request that is not replaced by the test fails it."""

import pytest
import requests


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(url, *args, **kwargs):
        raise AssertionError(f"a test made a real request to {url}")

    monkeypatch.setattr(requests, "get", refuse)
