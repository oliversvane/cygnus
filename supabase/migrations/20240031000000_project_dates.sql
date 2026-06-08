-- Add start_date and end_date to projects for timeline planning
alter table public.projects add column start_date date;
alter table public.projects add column end_date date;
