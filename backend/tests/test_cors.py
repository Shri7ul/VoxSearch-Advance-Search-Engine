"""Tests for the M0 browser CORS allow-list.

These are transport-level tests against the real FastAPI app. They do not need
a database, Redis, or any external service.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.main import app

ALLOWED_ORIGIN = "http://localhost:3000"
DISALLOWED_ORIGIN = "http://evil.example"


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def test_allowed_origin_receives_cors_header(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": ALLOWED_ORIGIN})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN


def test_disallowed_origin_receives_no_cors_header(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": DISALLOWED_ORIGIN})
    assert response.status_code == 200
    assert "access-control-allow-origin" not in response.headers


def test_preflight_for_search_post_is_allowed(client: TestClient) -> None:
    response = client.options(
        "/api/v1/search",
        headers={
            "Origin": ALLOWED_ORIGIN,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN
    assert "POST" in response.headers["access-control-allow-methods"]
    assert "content-type" in response.headers["access-control-allow-headers"].lower()


def test_comma_separated_origins_are_parsed() -> None:
    settings = Settings(
        cors_allow_origins="http://a.example, http://b.example",
        _env_file=None,
    )
    assert settings.cors_origins == ["http://a.example", "http://b.example"]


def test_wildcard_origin_is_rejected_by_config_validation() -> None:
    with pytest.raises(ValidationError):
        Settings(cors_allow_origins="*", _env_file=None)


def test_empty_origin_list_is_rejected_by_config_validation() -> None:
    with pytest.raises(ValidationError):
        Settings(cors_allow_origins=" , ", _env_file=None)
