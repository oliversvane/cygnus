import { useQuery } from '@tanstack/react-query'
import { api } from '@/lib/api'

// ── Types ─────────────────────────────────────────────────────────────────────

export interface BurndownPoint {
  date: string
  remaining_points: number
  completed_points: number
}

export interface VelocityItem {
  sprint_id: string
  sprint_name: string
  committed: number
  completed: number
}

export interface CfdPoint {
  date: string
  status_name: string
  count: number
}

export interface CycleTimeItem {
  issue_key: string
  title: string
  started_at?: string
  completed_at?: string
  cycle_time_days?: number
}

export interface WorkloadItem {
  user_id: string
  email: string
  display_name?: string
  assigned_count: number
  in_progress_count: number
}

// ── Hooks ─────────────────────────────────────────────────────────────────────

export function useBurndown(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
  sprintId: string | undefined,
) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'reports', 'burndown', sprintId],
    queryFn: () =>
      api.get<BurndownPoint[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/reports/burndown?sprint_id=${sprintId}`,
      ),
    enabled: !!workspaceSlug && !!projectKey && !!sprintId,
  })
}

export function useVelocity(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
  n = 10,
) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'reports', 'velocity', n],
    queryFn: () =>
      api.get<VelocityItem[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/reports/velocity?n=${n}`,
      ),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useCfd(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
  start: string | undefined,
  end: string | undefined,
) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'reports', 'cfd', start, end],
    queryFn: () =>
      api.get<CfdPoint[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/reports/cumulative-flow?start=${start}&end=${end}`,
      ),
    enabled: !!workspaceSlug && !!projectKey && !!start && !!end,
  })
}

export function useCycleTime(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
  start: string | undefined,
  end: string | undefined,
) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'reports', 'cycle-time', start, end],
    queryFn: () =>
      api.get<CycleTimeItem[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/reports/cycle-time?start=${start}&end=${end}`,
      ),
    enabled: !!workspaceSlug && !!projectKey && !!start && !!end,
  })
}

export function useWorkload(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'reports', 'workload'],
    queryFn: () =>
      api.get<WorkloadItem[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/reports/workload`,
      ),
    enabled: !!workspaceSlug && !!projectKey,
  })
}
