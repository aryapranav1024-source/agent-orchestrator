FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml mcp_servers.json ./
COPY src ./src
COPY scripts ./scripts

RUN mkdir -p /app/data /app/workspace

EXPOSE 8000

CMD ["uvicorn", "orchestrator.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
