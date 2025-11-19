"""
Middleware for rate limiting and request validation.
"""
import time
from collections import defaultdict
from fastapi import Request, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
import logging

logger = logging.getLogger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Simple in-memory rate limiter.
    
    For production, use Redis or a distributed rate limiter.
    """
    
    def __init__(self, app, requests_per_minute: int = 60):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.requests = defaultdict(list)
        self.cleanup_interval = 60  # Clean up old entries every 60 seconds
        self.last_cleanup = time.time()
    
    def _cleanup_old_entries(self):
        """Remove entries older than 1 minute."""
        current_time = time.time()
        if current_time - self.last_cleanup > self.cleanup_interval:
            cutoff_time = current_time - 60
            for key in list(self.requests.keys()):
                self.requests[key] = [
                    req_time for req_time in self.requests[key]
                    if req_time > cutoff_time
                ]
                if not self.requests[key]:
                    del self.requests[key]
            self.last_cleanup = current_time
    
    def _get_client_id(self, request: Request) -> str:
        """Get client identifier (IP address or API key)."""
        # In production, you might want to use API keys from headers
        api_key = request.headers.get("X-API-Key")
        if api_key:
            return f"api_key:{api_key}"
        return f"ip:{request.client.host if request.client else 'unknown'}"
    
    async def dispatch(self, request: Request, call_next):
        # Only rate limit /triage endpoint
        if request.url.path == "/triage" and request.method == "POST":
            self._cleanup_old_entries()
            client_id = self._get_client_id(request)
            current_time = time.time()
            
            # Count requests in the last minute
            recent_requests = [
                req_time for req_time in self.requests[client_id]
                if req_time > current_time - 60
            ]
            
            if len(recent_requests) >= self.requests_per_minute:
                logger.warning(f"Rate limit exceeded for {client_id}")
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded: {self.requests_per_minute} requests per minute",
                    headers={"Retry-After": "60"}
                )
            
            # Record this request
            self.requests[client_id].append(current_time)
        
        response = await call_next(request)
        return response

