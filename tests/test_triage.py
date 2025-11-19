"""
Tests for the triage agent and API endpoint.
"""
import pytest
from fastapi.testclient import TestClient
from agent.triage_agent import TriageAgent
from kb.search import KBSearchTool
from app.main import app


@pytest.fixture
def kb_tool():
    """Create a KB search tool for testing."""
    return KBSearchTool()


@pytest.fixture
def agent(kb_tool):
    """Create a triage agent for testing."""
    return TriageAgent(kb_tool=kb_tool)


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


def test_triage_basic_request(client):
    """Test basic triage request/response shape."""
    response = client.post(
        "/triage",
        json={"description": "Checkout keeps failing with error 500 on mobile."}
    )
    
    assert response.status_code == 200
    data = response.json()
    
    # Check required fields
    assert "summary" in data
    assert "category" in data
    assert "severity" in data
    assert "is_known_issue" in data
    assert "related_issues" in data
    assert "next_action" in data
    
    # Check field types
    assert isinstance(data["summary"], str)
    assert isinstance(data["category"], str)
    assert isinstance(data["severity"], str)
    assert isinstance(data["is_known_issue"], bool)
    assert isinstance(data["related_issues"], list)
    assert isinstance(data["next_action"], str)
    
    # Check valid category
    assert data["category"] in ["Billing", "Login", "Performance", "Bug", "Question/How-To"]
    
    # Check valid severity
    assert data["severity"] in ["Low", "Medium", "High", "Critical"]


def test_triage_empty_description(client):
    """Test edge case: empty description."""
    response = client.post(
        "/triage",
        json={"description": ""}
    )
    
    assert response.status_code == 200
    data = response.json()
    
    # Should handle empty description gracefully
    assert "summary" in data
    assert data["category"] in ["Billing", "Login", "Performance", "Bug", "Question/How-To"]


def test_triage_very_long_description(client):
    """Test edge case: very long description."""
    long_description = "This is a very long ticket description. " * 100
    
    response = client.post(
        "/triage",
        json={"description": long_description}
    )
    
    assert response.status_code == 200
    data = response.json()
    
    # Should handle long descriptions
    assert "summary" in data
    assert len(data["summary"]) > 0


def test_triage_known_issue(agent):
    """Test that known issues are detected."""
    # This should match ISSUE-101 from the KB
    result = agent.triage("Checkout keeps failing with error 500 on mobile")
    
    assert result["is_known_issue"] is True or len(result["related_issues"]) > 0
    assert result["category"] in ["Billing", "Login", "Performance", "Bug", "Question/How-To"]


def test_triage_new_issue(agent):
    """Test that new issues are handled."""
    # This should not match any KB entry
    result = agent.triage("My custom widget is displaying purple instead of blue on Wednesdays")
    
    assert result["is_known_issue"] is False or len(result["related_issues"]) == 0
    assert "next_action" in result


def test_kb_search_tool(kb_tool):
    """Test KB search functionality."""
    results = kb_tool.search("checkout error 500", top_k=3)
    
    assert len(results) <= 3
    if results:
        assert "id" in results[0]
        assert "title" in results[0]
        assert "similarity_score" in results[0]
        assert 0 <= results[0]["similarity_score"] <= 1


def test_health_endpoint(client):
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_root_endpoint(client):
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "endpoints" in data


def test_invalid_request(client):
    """Test invalid request (missing description)."""
    response = client.post("/triage", json={})
    assert response.status_code == 422  # Validation error


def test_category_classification(agent):
    """Test category classification for different ticket types."""
    # Billing
    result = agent.triage("My invoice shows wrong amount")
    assert result["category"] == "Billing"
    
    # Login
    result = agent.triage("I forgot my password")
    assert result["category"] == "Login"
    
    # Performance
    result = agent.triage("The dashboard is loading very slowly")
    assert result["category"] == "Performance"


def test_severity_classification(agent):
    """Test severity classification."""
    # Critical
    result = agent.triage("System is down, cannot access anything")
    assert result["severity"] in ["Critical", "High"]
    
    # Question should be Low
    result = agent.triage("How do I export my data?")
    assert result["severity"] in ["Low", "Medium"]

