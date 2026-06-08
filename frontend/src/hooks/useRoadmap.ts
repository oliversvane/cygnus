import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'

// ── Types ─────────────────────────────────────────────────────────────────────

export interface EpicTimelineItem {
  issue_id: string
  issue_key: string
  title: string
  start_date?: string
  end_date?: string
  color?: string
  row_position?: number
  status?: string
  status_id?: string
  assignees: Array<{ user_id: string; email: string; display_name?: string }>
}

export interface ReleaseResponse {
  id: string
  project_id: string
  name: string
  description?: string
  release_date?: string
  status?: string
}

export interface MilestoneResponse {
  id: string
  project_id: string
  name: string
  description?: string
  due_date?: string
}

export interface RoadmapResponse {
  epics: EpicTimelineItem[]
  releases: ReleaseResponse[]
  milestones: MilestoneResponse[]
}

export interface EpicTimelinePatch {
  start_date?: string
  end_date?: string
  color?: string
  row_position?: number
}

export interface ReleaseCreate {
  name: string
  description?: string
  release_date?: string
  status?: string
}

export interface MilestoneCreate {
  name: string
  description?: string
  due_date?: string
}

// ── Hooks ─────────────────────────────────────────────────────────────────────

export function useRoadmap(workspaceSlug: string | undefined, projectKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'roadmap'],
    queryFn: () =>
      api.get<RoadmapResponse>(`/workspaces/${workspaceSlug}/projects/${projectKey}/roadmap/`),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useUpdateEpicTimeline(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ issueKey, data }: { issueKey: string; data: EpicTimelinePatch }) =>
      api.patch<EpicTimelineItem>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/roadmap/epics/${issueKey}/timeline`,
        data,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'roadmap'] }),
  })
}

export function useCreateRelease(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: ReleaseCreate) =>
      api.post<ReleaseResponse>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/roadmap/releases`,
        data,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'roadmap'] }),
  })
}

export function useCreateMilestone(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: MilestoneCreate) =>
      api.post<MilestoneResponse>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/roadmap/milestones`,
        data,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'roadmap'] }),
  })
}
