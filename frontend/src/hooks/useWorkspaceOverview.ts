import { useQuery } from '@tanstack/react-query'
import { api } from '@/lib/api'

export interface MyWorkIssue {
  id: string
  key: string
  title: string
  priority: string
  due_date?: string
  created_at: string
  project_key: string
  project_name: string
  status_name?: string
  status_color?: string
  status_category?: string
  sprint_name?: string
}

export function useMyWork(workspaceSlug: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'my-work'],
    queryFn: () =>
      api.get<MyWorkIssue[]>(`/workspaces/${workspaceSlug}/my-work`),
    enabled: !!workspaceSlug,
  })
}

export interface WorkspaceCalendarIssue {
  id: string
  key: string
  title: string
  due_date: string
  priority?: string
  project_key: string
  project_name: string
  status_name?: string
  status_color?: string
  status_category?: string
}

export interface WorkspaceCalendarProject {
  id: string
  key: string
  name: string
  start_date?: string
  end_date?: string
  description?: string
}

export interface WorkspaceCalendarData {
  issues: WorkspaceCalendarIssue[]
  projects: WorkspaceCalendarProject[]
}

export function useWorkspaceCalendar(
  workspaceSlug: string | undefined,
  start: string,
  end: string,
) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'calendar', start, end],
    queryFn: () =>
      api.get<WorkspaceCalendarData>(
        `/workspaces/${workspaceSlug}/calendar?start=${start}&end=${end}`,
      ),
    enabled: !!workspaceSlug,
  })
}
