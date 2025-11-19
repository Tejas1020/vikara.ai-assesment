"""
FastAPI application for Support Ticket Triage Agent
"""
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, RedirectResponse, HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import logging

from agent.triage_agent import TriageAgent
from kb.search import KBSearchTool
from app.middleware import RateLimitMiddleware

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Support Ticket Triage Agent",
    description="AI agent for triaging support tickets",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add rate limiting middleware (optional, can be disabled)
if os.getenv("ENABLE_RATE_LIMITING", "true").lower() == "true":
    rate_limit = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))
    app.add_middleware(RateLimitMiddleware, requests_per_minute=rate_limit)

# Serve static files (for the HTML frontend)
try:
    static_dir = os.path.join(os.path.dirname(__file__), "static")
    if os.path.exists(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")
        
        @app.get("/ui")
        async def serve_ui():
            """Serve the HTML UI."""
            return FileResponse(os.path.join(static_dir, "index.html"))
except Exception as e:
    logger.warning(f"Could not mount static files: {e}")

# Initialize agent (lazy loading to avoid startup delays)
_agent: Optional[TriageAgent] = None
_kb_tool: Optional[KBSearchTool] = None


def get_agent() -> TriageAgent:
    """Get or create the triage agent instance."""
    global _agent, _kb_tool
    if _agent is None:
        logger.info("Initializing Triage Agent...")
        _kb_tool = KBSearchTool()
        model_name = os.getenv("MODEL_NAME", "google/flan-t5-base")
        _agent = TriageAgent(model_name=model_name, kb_tool=_kb_tool)
        logger.info(f"Agent initialized with model: {model_name}")
    return _agent


# Request/Response models
class TriageRequest(BaseModel):
    """Request model for triage endpoint."""
    description: str = Field(..., description="Free-text ticket description", min_length=1)


class RelatedIssue(BaseModel):
    """Model for related KB issue."""
    id: str
    title: str
    similarity_score: float


class TriageResponse(BaseModel):
    """Response model for triage endpoint."""
    summary: str = Field(..., description="1-2 line summary of the ticket")
    category: str = Field(..., description="Ticket category")
    severity: str = Field(..., description="Ticket severity level")
    is_known_issue: bool = Field(..., description="Whether this is likely a known issue")
    related_issues: List[RelatedIssue] = Field(..., description="Related issues from KB")
    next_action: str = Field(..., description="Recommended next action")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint - redirects to UI or shows API info."""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Support Ticket Triage Agent</title>
        <style>
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                max-width: 800px;
                margin: 50px auto;
                padding: 20px;
                background: #f5f5f5;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 8px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1 {
                color: #667eea;
                margin-bottom: 10px;
            }
            .button {
                display: inline-block;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 12px 24px;
                text-decoration: none;
                border-radius: 6px;
                margin: 10px 10px 10px 0;
                font-weight: 600;
            }
            .button:hover {
                opacity: 0.9;
            }
            .endpoints {
                background: #f8f9fa;
                padding: 15px;
                border-radius: 6px;
                margin-top: 20px;
            }
            .endpoints h3 {
                margin-top: 0;
            }
            code {
                background: #e9ecef;
                padding: 2px 6px;
                border-radius: 3px;
                font-family: 'Courier New', monospace;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎫 Support Ticket Triage Agent</h1>
            <p>Version 1.0.0</p>
            
            <h2>Quick Links</h2>
            <a href="/ui" class="button">Open Web UI</a>
            <a href="/docs" class="button">API Documentation</a>
            <a href="/health" class="button">Health Check</a>
            
            <div class="endpoints">
                <h3>API Endpoints</h3>
                <ul>
                    <li><strong>POST</strong> <code>/triage</code> - Triage a support ticket</li>
                    <li><strong>GET</strong> <code>/health</code> - Health check</li>
                    <li><strong>GET</strong> <code>/docs</code> - Interactive API documentation</li>
                    <li><strong>GET</strong> <code>/ui</code> - Web UI for testing</li>
                </ul>
            </div>
            
            <div class="endpoints">
                <h3>Example Request</h3>
                <pre style="background: #e9ecef; padding: 15px; border-radius: 6px; overflow-x: auto;">
curl -X POST "http://localhost:8000/triage" \\
  -H "Content-Type: application/json" \\
  -d '{"description": "Checkout keeps failing with error 500 on mobile."}'
                </pre>
            </div>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/triage", response_model=TriageResponse)
async def triage_ticket(request: TriageRequest):
    """
    Triage a support ticket.
    
    This endpoint:
    1. Extracts key fields (summary, category, severity)
    2. Searches the knowledge base for related issues
    3. Determines if it's a known or new issue
    4. Proposes a next action
    """
    try:
        agent = get_agent()
        result = agent.triage(request.description)
        
        logger.info(f"Triage completed: category={result['category']}, severity={result['severity']}")
        
        return TriageResponse(**result)
    
    except Exception as e:
        logger.error(f"Error during triage: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host=host, port=port)

