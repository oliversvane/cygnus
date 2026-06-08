import { useQuery } from '@tanstack/react-query'
import { api } from '@/lib/api'

export interface CalendarIssue {
  id: string
  key: string
  title: string
  due_date: string
  priority?: string
  status_name?: string
  status_color?: string
  issue_type_name?: string
  assignee_email?: string
}

export interface CalendarRelease {
  id: string
  name: string
  release_date?: string
  status?: string
}

export interface CalendarMilestone {
  id: string
  name: string
  due_date?: string
}

export interface CalendarSprint {
  id: string
  name: string
  start_date?: string
  end_date?: string
  status: string
}

export interface CalendarData {
  issues: CalendarIssue[]
  releases: CalendarRelease[]
  milestones: CalendarMilestone[]
  sprints: CalendarSprint[]
}

export function useCalendar(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
  start: string,
  end: string,
  filters: { q?: string; priority?: string; assignee_id?: string } = {},
) {
  const params = new URLSearchParams()
  params.set('start', start)
  params.set('end', end)
  if (filters.q) params.set('q', filters.q)
  if (filters.priority) params.set('priority', filters.priority)
  if (filters.assignee_id) params.set('assignee_id', filters.assignee_id)

  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'calendar', start, end, filters],
    queryFn: () =>
      api.get<CalendarData>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/calendar?${params}`,
      ),
    enabled: !!workspaceSlug && !!projectKey,
  })
}
