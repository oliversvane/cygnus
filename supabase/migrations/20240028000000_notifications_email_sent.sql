-- Add email_sent_at to track which notifications have been emailed
alter table public.notifications add column email_sent_at timestamptz;

create index notifications_email_pending_idx
  on public.notifications(created_at)
  where email_sent_at is null and read_at is null;
