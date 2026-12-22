"""API health, system info, OpenAPI, middleware, and error handling tests."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.exceptions import DatabaseError
from backend.app.main import create_app


def test_liveness_endpoint_and_request_id_propagation(api_client: TestClient) -> None:
    """GET /health/live returns 200 with structured payload and X-Request-ID."""
    response = api_client.get("/health/live", headers={"X-Request-ID": "req-test-123"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req-test-123"

    body = response.json()
    assert body["success"] is True
    assert body["request_id"] == "req-test-123"
    assert "timestamp" in body
    assert body["data"] == {
        "status": "alive",
        "app_name": "visual-search-ai",
        "app_version": "0.1.0",
        "environment": "test",
    }


def test_invalid_request_id_header_is_replaced(api_client: TestClient) -> None:
    """Unsafe or malformed X-Request-ID headers are replaced with a generated UUID."""
    response = api_client.get("/health/live", headers={"X-Request-ID": "bad header!"})
    assert response.status_code == 200
    generated = response.headers["x-request-id"]
    assert generated != "bad header!"
    assert len(generated) == 32
    assert response.json()["request_id"] == generated


def test_readiness_endpoint_healthy(api_client: TestClient) -> None:
    """GET /health/ready reports ready when storage and SQLite are operational."""
    response = api_client.get("/health/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["data"] == {
        "status": "ready",
        "checks": {
            "storage": "ok",
            "database": "ok",
            "foreign_keys_enabled": True,
        },
    }


def test_readiness_endpoint_returns_503_when_db_unavailable(
    isolated_settings: Settings,
    monkeypatch: object,
) -> None:
    """GET /health/ready returns 503 structured error when SQLite check fails."""
    application = create_app(isolated_settings)
    with TestClient(application) as client:

        def _fail_db() -> None:
            raise DatabaseError("Simulated DB outage")

        application.state.db.verify_connectivity = _fail_db  # type: ignore[method-assign]
        response = client.get("/health/ready")
        assert response.status_code == 503
        body = response.json()
        assert body["success"] is False
        assert body["error"]["code"] == "service_unavailable"
        assert body["error"]["details"] == {
            "storage": "ok",
            "database": "error",
            "foreign_keys_enabled": False,
        }


def test_readiness_endpoint_returns_503_when_storage_missing(
    isolated_settings: Settings,
) -> None:
    """GET /health/ready returns 503 when required storage directories are missing."""
    application = create_app(isolated_settings)
    with TestClient(application) as client:
        shutil.rmtree(application.state.storage_paths.images_dir)
        response = client.get("/health/ready")
        assert response.status_code == 503
        assert response.json()["error"]["details"]["storage"] == "error"


def test_system_info_returns_safe_metadata_without_host_paths(
    api_client: TestClient,
    tmp_path: Path,
) -> None:
    """GET /v1/system/info exposes safe status without local filesystem paths."""
    response = api_client.get("/v1/system/info")
    assert response.status_code == 200
    raw_text = response.text
    assert str(tmp_path) not in raw_text
    assert str(tmp_path.as_posix()) not in raw_text

    data = response.json()["data"]
    assert data["application"]["name"] == "visual-search-ai"
    assert data["server"]["host"] == "127.0.0.1"
    assert data["server"]["port"] == 8000
    assert data["server"]["local_bind_only"] is True
    assert data["execution"]["device_preference"] == "cpu"
    assert data["execution"]["selected_device"] == "cpu"
    assert data["hardware"]["cpu_logical_cores"] >= 1
    assert data["hardware"]["memory_total_gb"] > 0
    assert data["storage"] == {
        "initialized": True,
        "database_connected": True,
        "foreign_keys_enabled": True,
    }


def test_openapi_docs_and_local_cors(api_client: TestClient) -> None:
    """OpenAPI schema, docs UI, and local frontend CORS headers are available."""
    schema_resp = api_client.get("/openapi.json")
    assert schema_resp.status_code == 200
    paths = schema_resp.json()["paths"]
    assert "/health/live" in paths
    assert "/health/ready" in paths
    assert "/v1/system/info" in paths

    docs_resp = api_client.get("/docs")
    assert docs_resp.status_code == 200

    cors_resp = api_client.options(
        "/v1/system/info",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert cors_resp.status_code == 200
    assert cors_resp.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_structured_error_handlers_for_404_422_and_500(
    isolated_settings: Settings,
) -> None:
    """HTTP 404, validation 422, and unhandled 500 errors use ErrorResponse cleanly."""
    application = create_app(isolated_settings)

    @application.get("/_test/items/{item_id}")
    def _validate_item(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    @application.get("/_test/crash")
    def _trigger_crash() -> None:
        raise RuntimeError(r"Secret internal path C:\Users\private\secret.db")

    with TestClient(application, raise_server_exceptions=False) as client:
        not_found = client.get("/nonexistent-endpoint")
        assert not_found.status_code == 404
        nf_body = not_found.json()
        assert nf_body["success"] is False
        assert nf_body["error"]["code"] == "http_404"
        assert "x-request-id" in not_found.headers

        invalid = client.get("/_test/items/not-an-integer")
        assert invalid.status_code == 422
        inv_body = invalid.json()
        assert inv_body["success"] is False
        assert inv_body["error"]["code"] == "validation_error"
        assert isinstance(inv_body["error"]["details"], list)

        crashed = client.get("/_test/crash")
        assert crashed.status_code == 500
        crash_body = crashed.json()
        assert crash_body["success"] is False
        assert crash_body["error"]["code"] == "internal_server_error"
        assert "Secret internal path" not in crashed.text
        assert "C:\\Users" not in crashed.text
