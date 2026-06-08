# Cygnus v1 Release Checklist

## Environment Setup
- [ ] `supabase start` running (provides Postgres, Auth, Storage, Realtime)
- [ ] Copy `.env.example` to `.env` and fill in values from `supabase status`
- [ ] `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_JWT_SECRET`
- [ ] `DATABASE_URL` pointing to local Supabase Postgres (port 54322)

## Database
- [ ] `supabase db reset` applies all migrations cleanly
- [ ] Seed data creates default workspace, project, workflow, board

## Backend
- [ ] `cd backend && uvicorn app.main:app --reload` starts without errors
- [ ] `GET /api/v1/health` returns 200
- [ ] `ruff check app/` reports no errors (or only baselined line-length)

## Frontend
- [ ] `cd frontend && npm run dev` starts Vite dev server
- [ ] `npm run build` produces dist/ without errors
- [ ] `npx tsc --noEmit` passes with zero errors
- [ ] `npm run lint` runs without parsing errors

## Worker
- [ ] `cd backend && python -m app.worker` starts polling loop
- [ ] Email notifications are sent when SMTP is configured on a workspace

## Email (SMTP)
- [ ] SMTP is configured per-workspace in Workspace Settings > Email (SMTP)
- [ ] No external email provider (e.g. Resend) is required
- [ ] Without SMTP configured, only in-app notifications are delivered
- [ ] Worker checks email preferences before sending

## Docker (Production)
- [ ] `docker compose up --build` starts all services
- [ ] Backend healthcheck passes at /api/v1/health
- [ ] Frontend accessible at localhost:3000
- [ ] nginx proxies /api/* to backend, /* to frontend

## Functional Smoke Test
- [ ] Register user, create workspace, create project
- [ ] Configure SMTP in workspace settings (optional)
- [ ] Create issues with different types (Bug, Task, Story)
- [ ] Drag issues on Kanban board
- [ ] Open issue detail, edit fields, add comments, log time
- [ ] Check timesheets page shows logged time
- [ ] Check reports show data
- [ ] Verify notifications appear in-app
- [ ] Verify email notifications arrive (if SMTP configured)
