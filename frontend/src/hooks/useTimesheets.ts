import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'

export interface TimesheetEntry {
  id: string
  issue_id: string
  issue_key: string
  issue_title: string
  user_id: string
  user_email: string
  user_display_name?: string
  duration_seconds: number
  description?: string
  logged_at: string
  created_at: string
  can_delete: boolean
}

export interface TimesheetListResponse {
  items: TimesheetEntry[]
  total: number
  page: number
  page_size: number
}

export interface TimesheetUserTotal {
  user_id: string
  user_email: string
  user_display_name?: string
  total_seconds: number
  entry_count: number
}

export interface TimesheetDayTotal {
  date: string
  total_seconds: number
  entry_count: number
}

export interface TimesheetSummary {
  total_seconds: number
  entry_count: number
  active_users: number
  average_seconds_per_day: number
  by_user: TimesheetUserTotal[]
  by_day: TimesheetDayTotal[]
}

export function useTimesheetEntries(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
  filters: {
    start: string
    end: string
    user_id?: string
    q?: string
    page?: number
    page_size?: number
  },
) {
  const params = new URLSearchParams()
  params.set('start', filters.start)
  params.set('end', filters.end)
  if (filters.user_id) params.set('user_id', filters.user_id)
  if (filters.q) params.set('q', filters.q)
  if (filters.page) params.set('page', String(filters.page))
  if (filters.page_size) params.set('page_size', String(filters.page_size))

  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'timesheets', 'entries', filters],
    queryFn: () =>
      api.get<TimesheetListResponse>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/timesheets?${params}`,
      ),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useTimesheetSummary(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
  filters: {
    start: string
    end: string
    user_id?: string
    q?: string
  },
) {
  const params = new URLSearchParams()
  params.set('start', filters.start)
  params.set('end', filters.end)
  if (filters.user_id) params.set('user_id', filters.user_id)
  if (filters.q) params.set('q', filters.q)

  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'timesheets', 'summary', filters],
    queryFn: () =>
      api.get<TimesheetSummary>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/timesheets/summary?${params}`,
      ),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useDeleteTimesheetEntry(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (worklogId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/timesheets/${worklogId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'timesheets'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues'] })
    },
  })
}
