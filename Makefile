.PHONY: dev db-reset db-migrate backend frontend install lint test build up down

dev:
	supabase start && \
	cd backend && uv run uvicorn app.main:app --reload --port 8000 & \
	cd frontend && npm run dev

db-reset:
	supabase db reset

db-migrate:
	supabase db push

backend:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

install:
	cd backend && uv sync
	cd frontend && npm install

lint:
	cd backend && uv run ruff check .
	cd frontend && npm run lint
	cd frontend && npx tsc --noEmit

test:
	cd backend && uv run pytest
	cd frontend && npx vitest run

build:
	docker compose build

up:
	docker compose up

down:
	docker compose down
