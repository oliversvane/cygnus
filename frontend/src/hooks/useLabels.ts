import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'

export interface Label {
  id: string
  workspace_id: string
  project_id?: string
  name: string
  color: string
  created_at: string
}

export function useLabels(workspaceSlug: string | undefined, projectId?: string) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'labels', projectId],
    queryFn: () =>
      api.get<Label[]>(
        `/workspaces/${workspaceSlug}/labels${projectId ? `?project_id=${projectId}` : ''}`,
      ),
    enabled: !!workspaceSlug,
  })
}

export function useCreateLabel(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name: string; color?: string; project_id?: string }) =>
      api.post<Label>(`/workspaces/${workspaceSlug}/labels`, data),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'labels'] }),
  })
}

export function useUpdateLabel(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ labelId, data }: { labelId: string; data: { name?: string; color?: string } }) =>
      api.patch<Label>(`/workspaces/${workspaceSlug}/labels/${labelId}`, data),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'labels'] }),
  })
}

export function useDeleteLabel(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (labelId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/labels/${labelId}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'labels'] }),
  })
}
