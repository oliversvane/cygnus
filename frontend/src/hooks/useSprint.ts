import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import type { Sprint } from '@/types/sprint'

export function useSprints(workspaceSlug: string, projectKey: string) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'sprints'],
    queryFn: () => api.get<Sprint[]>(`/workspaces/${workspaceSlug}/projects/${projectKey}/sprints`),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useCreateSprint(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: Partial<Sprint> & { name: string }) =>
      api.post<Sprint>(`/workspaces/${workspaceSlug}/projects/${projectKey}/sprints`, data),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'sprints'] }),
  })
}

export function useStartSprint(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (sprintId: string) =>
      api.post(`/workspaces/${workspaceSlug}/projects/${projectKey}/sprints/${sprintId}/start`),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'sprints'] }),
  })
}

export function useCompleteSprint(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (sprintId: string) =>
      api.post(`/workspaces/${workspaceSlug}/projects/${projectKey}/sprints/${sprintId}/complete`),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'sprints'] }),
  })
}

export function useUpdateSprint(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ sprintId, data }: { sprintId: string; data: Partial<Sprint> }) =>
      api.patch<Sprint>(`/workspaces/${workspaceSlug}/projects/${projectKey}/sprints/${sprintId}`, data),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'sprints'] }),
  })
}

export function useDeleteSprint(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (sprintId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/sprints/${sprintId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'sprints'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues'] })
    },
  })
}
