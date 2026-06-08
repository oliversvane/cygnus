FROM python:3.13-slim AS base
WORKDIR /app
RUN pip install uv

FROM base AS deps
COPY pyproject.toml ./
RUN uv sync --no-dev

FROM base AS development
COPY pyproject.toml ./
RUN uv sync
ENV PATH="/app/.venv/bin:$PATH"
COPY app/ ./app/
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

FROM base AS prod
COPY --from=deps /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"
COPY app/ ./app/
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
