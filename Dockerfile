FROM python:3.12-slim

WORKDIR /app

# Prevent Python from creating .pyc files.
ENV PYTHONDONTWRITEBYTECODE=1

# Make Python logs appear immediately.
ENV PYTHONUNBUFFERED=1

COPY pyproject.toml .

COPY src ./src
COPY mcp_servers ./mcp_servers

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

EXPOSE 9000

CMD ["uvicorn", "research_agent.api.app:app", "--host", "0.0.0.0", "--port", "9000"]