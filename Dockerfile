FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Cache pip layer separately from app code
COPY requirements.txt .

# Install deps (skip heavy ML packages by default; add them in a separate build target)
RUN pip install --no-cache-dir fastapi>=0.104.0 uvicorn[standard]>=0.24.0 \
    pydantic>=2.5.0 openenv numpy>=1.24.0 wbgapi pandas requests \
    openai matplotlib && \
    pip install --no-cache-dir -r requirements.txt || true

# Copy application code
COPY . .

# Create assets directory
RUN mkdir -p assets

# HuggingFace Spaces uses port 7860
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Run the FastAPI server
CMD ["python", "-m", "uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
