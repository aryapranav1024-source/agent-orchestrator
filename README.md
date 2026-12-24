# agent-orchestrator

Lightweight, framework-free multi-agent orchestration engine in Python 3.11 with Gemini/Groq fallback, AST-safe calculator, workspace-scoped file tools, `ddgs` web search, critic review loop, human approval gates, SQLite persistence/traces, MCP client support, and a FastAPI dashboard.

## Local Setup

1. Copy `.env.example` to `.env` and fill in your API keys (`GEMINI_API_KEY`, `GROQ_API_KEY`, and optional `GEMINI_MODEL` / `GROQ_MODEL`).
2. Create a virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Run tests:
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
4. Start the API and dashboard (127.0.0.1 only):
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_api.py
   ```
   Open `http://127.0.0.1:8000`.

## Run with Docker

Make sure `.env` exists locally (it is loaded at **runtime** via `env_file` and excluded from the image by `.dockerignore`).

```powershell
# Build and start in the background
docker compose up --build -d

# View logs
docker compose logs -f

# Stop and remove the container (keeps ./data and ./workspace volumes)
docker compose down
```

- The app listens on `0.0.0.0:8000` inside the container, and the port is published **only** on `127.0.0.1:8000`.
- Open `http://127.0.0.1:8000` in your browser.
- The SQLite database (`./data`) and agent workspace (`./workspace`) are mounted as persistent volumes.
