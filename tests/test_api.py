"""
test_api.py — Integration tests for Phase 1 REST API.
Uses FastAPI TestClient with SQLite (no Postgres/Pinecone needed).
Run: pytest tests/test_api.py -v
"""

import pytest, io
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from unittest.mock import patch

from app.main import app
from app.core.database import Base, get_db

# ── In-memory SQLite test database ──────────────────────────────────────────
engine_test = create_engine("sqlite:///./test.db", connect_args={"check_same_thread": False})
TestingSessionLocal = sessionmaker(bind=engine_test, autocommit=False, autoflush=False)

def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db; db.commit()
    except Exception: db.rollback(); raise
    finally: db.close()

app.dependency_overrides[get_db] = override_get_db

@pytest.fixture(autouse=True)
def reset_db():
    Base.metadata.drop_all(bind=engine_test)
    Base.metadata.create_all(bind=engine_test)
    yield

@pytest.fixture
def client(): return TestClient(app)

@pytest.fixture
def tenant_data(client):
    resp = client.post("/api/v1/tenants/", json={"name": "Test Airport", "slug": "test-airport"})
    assert resp.status_code == 201
    return resp.json()

@pytest.fixture
def auth_headers(tenant_data):
    return {"Authorization": f"Bearer {tenant_data['access_token']}"}

@pytest.fixture
def agent_id(client, auth_headers):
    resp = client.post("/api/v1/agents/", json={
        "name": "Terminal Concierge",
        "system_prompt": "You are a helpful airport concierge for Terminal 1.",
    }, headers=auth_headers)
    assert resp.status_code == 201
    return resp.json()["id"]

# ── Health ───────────────────────────────────────────────────────────────────

def test_health_check(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert "status" in resp.json()

def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "phase" in resp.json()

# ── Tenants ──────────────────────────────────────────────────────────────────

def test_create_tenant(client):
    resp = client.post("/api/v1/tenants/", json={"name": "Airport Co", "slug": "airport-co"})
    assert resp.status_code == 201
    data = resp.json()
    assert "access_token" in data
    assert data["tenant"]["slug"] == "airport-co"

def test_duplicate_slug_rejected(client, tenant_data):
    resp = client.post("/api/v1/tenants/", json={"name": "Another", "slug": "test-airport"})
    assert resp.status_code == 409

def test_get_current_tenant(client, auth_headers):
    resp = client.get("/api/v1/tenants/me", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["slug"] == "test-airport"

def test_unauthenticated_rejected(client):
    resp = client.get("/api/v1/tenants/me")
    assert resp.status_code in (401, 403)

# ── Agents ───────────────────────────────────────────────────────────────────

def test_create_agent(client, auth_headers):
    resp = client.post("/api/v1/agents/", json={
        "name": "Baggage Helpdesk",
        "system_prompt": "You assist passengers with baggage queries.",
    }, headers=auth_headers)
    assert resp.status_code == 201
    assert resp.json()["status"] == "draft"

def test_list_agents(client, auth_headers, agent_id):
    resp = client.get("/api/v1/agents/", headers=auth_headers)
    assert resp.status_code == 200
    assert len(resp.json()) >= 1

def test_get_agent(client, auth_headers, agent_id):
    resp = client.get(f"/api/v1/agents/{agent_id}", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["id"] == agent_id

def test_update_agent(client, auth_headers, agent_id):
    resp = client.patch(f"/api/v1/agents/{agent_id}",
        json={"description": "Updated description"}, headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["description"] == "Updated description"

def test_activate_agent(client, auth_headers, agent_id):
    resp = client.post(f"/api/v1/agents/{agent_id}/activate", headers=auth_headers)
    assert resp.status_code == 200
    assert resp.json()["status"] == "active"

def test_agent_not_found(client, auth_headers):
    resp = client.get("/api/v1/agents/nonexistent-id", headers=auth_headers)
    assert resp.status_code == 404

def test_delete_agent(client, auth_headers, agent_id):
    resp = client.delete(f"/api/v1/agents/{agent_id}", headers=auth_headers)
    assert resp.status_code == 200
    # Confirm gone
    resp2 = client.get(f"/api/v1/agents/{agent_id}", headers=auth_headers)
    assert resp2.status_code == 404

# ── Documents ────────────────────────────────────────────────────────────────

@patch("app.api.documents._run_indexing_task")
def test_upload_txt_document(mock_task, client, auth_headers, agent_id):
    content = b"Welcome to Test Airport. Terminal opens at 5am."
    resp = client.post(
        f"/api/v1/agents/{agent_id}/documents/upload",
        headers=auth_headers,
        files={"file": ("welcome.txt", io.BytesIO(content), "text/plain")},
    )
    assert resp.status_code == 202
    data = resp.json()
    assert data["filename"] == "welcome.txt"
    assert data["file_type"] == "txt"
    assert data["status"] == "pending"

@patch("app.api.documents._run_indexing_task")
def test_upload_csv_document(mock_task, client, auth_headers, agent_id):
    csv_content = b"Flight,Destination,Departure\nBA442,New York,10:30\n"
    resp = client.post(
        f"/api/v1/agents/{agent_id}/documents/upload",
        headers=auth_headers,
        files={"file": ("flights.csv", io.BytesIO(csv_content), "text/csv")},
    )
    assert resp.status_code == 202
    assert resp.json()["file_type"] == "csv"

@patch("app.api.documents._run_indexing_task")
def test_unsupported_type_rejected(mock_task, client, auth_headers, agent_id):
    resp = client.post(
        f"/api/v1/agents/{agent_id}/documents/upload",
        headers=auth_headers,
        files={"file": ("doc.docx", io.BytesIO(b"fake"), "application/msword")},
    )
    assert resp.status_code == 415

@patch("app.api.documents._run_indexing_task")
def test_list_documents(mock_task, client, auth_headers, agent_id):
    # Upload one first
    client.post(
        f"/api/v1/agents/{agent_id}/documents/upload",
        headers=auth_headers,
        files={"file": ("info.txt", io.BytesIO(b"some info"), "text/plain")},
    )
    resp = client.get(f"/api/v1/agents/{agent_id}/documents/", headers=auth_headers)
    assert resp.status_code == 200
    assert len(resp.json()) >= 1
