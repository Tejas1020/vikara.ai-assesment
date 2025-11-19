# Support Ticket Triage Agent

An AI-powered agent that automatically triages support tickets by extracting key information, searching a knowledge base, and recommending next actions.

## Prerequisites

- Python 3.11+
- pip
- (Optional) Docker and Docker Compose

## Quick Start

### Method 1: Local Installation

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Run the service:**

   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

3. **Access the application:**
   - Home: `http://localhost:8000`
   - Web UI: `http://localhost:8000/ui`
   - API Docs: `http://localhost:8000/docs`

**Note**: First run will download the Hugging Face model (~250MB), which may take a few minutes.

### Method 2: Docker

**Using Docker Compose (Recommended):**

```bash
docker-compose up -d
```

**Using Docker directly:**

```bash
# Build the image
docker build -t triage-agent .

# Run the container
docker run -d --name triage-agent -p 8000:8000 triage-agent
```

Access at `http://localhost:8000`

## Testing the API

**Using curl:**

```bash
curl -X POST "http://localhost:8000/triage" \
  -H "Content-Type: application/json" \
  -d '{"description": "Checkout keeps failing with error 500 on mobile."}'
```

**Using the Web UI:**

1. Open `http://localhost:8000/ui`
2. Enter a ticket description
3. Click "Triage Ticket"

## Project Structure

```
.
├── app/                # FastAPI application
│   ├── main.py        # Main API endpoint
│   ├── middleware.py  # Rate limiting
│   └── static/        # Web UI
├── agent/             # Triage agent logic
│   └── triage_agent.py
├── kb/                # Knowledge base
│   ├── knowledge_base.json
│   └── search.py      # Semantic search
└── tests/             # Unit tests
```

## Configuration

Environment variables (optional):

- `MODEL_NAME`: Hugging Face model (default: `google/flan-t5-base`)
- `HOST`: Server host (default: `0.0.0.0`)
- `PORT`: Server port (default: `8000`)
- `ENABLE_RATE_LIMITING`: Enable rate limiting (default: `true`)
- `RATE_LIMIT_PER_MINUTE`: Requests per minute (default: `60`)

## Running Tests

```bash
pytest tests/
```

## Docker Commands

```bash
# Start service
docker-compose up -d

# View logs
docker-compose logs -f

# Stop service
docker-compose down

# Rebuild
docker-compose build --no-cache
```

## Troubleshooting

- **Port already in use**: Change port with `--port 8001`
- **Model download fails**: Check internet connection
- **Import errors**: Run `pip install -r requirements.txt`
