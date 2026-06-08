import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import type { Project } from '@/types/project'

export interface ProjectStatus {
  id: string
  name: string
  color: string
  category: 'todo' | 'in_progress' | 'done' | 'cancelled'
  position: number
}

export function useProjects(workspaceSlug: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'projects'],
    queryFn: () => api.get<Project[]>(`/workspaces/${workspaceSlug}/projects`),
    enabled: !!workspaceSlug,
  })
}

export function useProject(workspaceSlug: string | undefined, projectKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey],
    queryFn: () => api.get<Project>(`/workspaces/${workspaceSlug}/projects/${projectKey}`),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useProjectStatuses(workspaceSlug: string | undefined, projectKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'statuses'],
    queryFn: () =>
      api.get<ProjectStatus[]>(`/workspaces/${workspaceSlug}/projects/${projectKey}/statuses`),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export interface IssueType {
  id: string
  name: string
  icon?: string
  color?: string
  is_subtask: boolean
  is_default: boolean
  position: number
}

export function useIssueTypes(workspaceSlug: string | undefined, projectKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue-types'],
    queryFn: () =>
      api.get<IssueType[]>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issue-types`),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useCreateIssueType(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name: string; icon?: string; color?: string; is_subtask?: boolean }) =>
      api.post<IssueType>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issue-types`, data),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue-types'] }),
  })
}

export function useUpdateIssueType(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ typeId, data }: { typeId: string; data: Partial<IssueType> }) =>
      api.patch<IssueType>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issue-types/${typeId}`, data),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue-types'] }),
  })
}

export function useDeleteIssueType(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (typeId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/issue-types/${typeId}`),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue-types'] }),
  })
}

// Workflow statuses
export interface WorkflowStatus {
  id: string
  workflow_id: string
  name: string
  color: string
  category: 'todo' | 'in_progress' | 'done' | 'cancelled'
  position: number
}

export interface WorkflowTransition {
  id: string
  workflow_id: string
  from_status_id: string | null
  to_status_id: string
}

export function useWorkflowStatuses(workspaceSlug: string | undefined, projectKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'workflow', 'statuses'],
    queryFn: () =>
      api.get<WorkflowStatus[]>(`/workspaces/${workspaceSlug}/projects/${projectKey}/workflow/statuses`),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useCreateWorkflowStatus(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name: string; color?: string; category?: string; position?: number }) =>
      api.post<WorkflowStatus>(`/workspaces/${workspaceSlug}/projects/${projectKey}/workflow/statuses`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'workflow'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'statuses'] })
    },
  })
}

export function useUpdateWorkflowStatus(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ statusId, data }: { statusId: string; data: Partial<WorkflowStatus> }) =>
      api.patch<WorkflowStatus>(`/workspaces/${workspaceSlug}/projects/${projectKey}/workflow/statuses/${statusId}`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'workflow'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'statuses'] })
    },
  })
}

export function useDeleteWorkflowStatus(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (statusId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/workflow/statuses/${statusId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'workflow'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'statuses'] })
    },
  })
}

export function useWorkflowTransitions(workspaceSlug: string | undefined, projectKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'workflow', 'transitions'],
    queryFn: () =>
      api.get<WorkflowTransition[]>(`/workspaces/${workspaceSlug}/projects/${projectKey}/workflow/transitions`),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useCreateTransition(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { from_status_id?: string | null; to_status_id: string }) =>
      api.post(`/workspaces/${workspaceSlug}/projects/${projectKey}/workflow/transitions`, data),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'workflow', 'transitions'] }),
  })
}

export function useDeleteTransition(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (transitionId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/workflow/transitions/${transitionId}`),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'workflow', 'transitions'] }),
  })
}

export function useUpdateProject(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name?: string; description?: string; start_date?: string; end_date?: string; settings?: Record<string, unknown> }) =>
      api.patch(`/workspaces/${workspaceSlug}/projects/${projectKey}`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'projects'] })
    },
  })
}

export function useCreateProject(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name: string; key: string; description?: string; privacy?: string }) =>
      api.post<Project>(`/workspaces/${workspaceSlug}/projects`, data),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'projects'] }),
  })
}
