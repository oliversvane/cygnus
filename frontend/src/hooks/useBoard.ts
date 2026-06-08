import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import type { Board } from '@/types/board'
import type { Issue } from '@/types/issue'

export function useBoards(workspaceSlug: string, projectKey: string) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'boards'],
    queryFn: () => api.get<Board[]>(`/workspaces/${workspaceSlug}/projects/${projectKey}/boards`),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useBoard(workspaceSlug: string, projectKey: string, boardId: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'board', boardId],
    queryFn: () =>
      api.get<Board & { issues: Record<string, Issue[]> }>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/boards/${boardId}`,
      ),
    enabled: !!boardId,
  })
}

export function useCreateBoard(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name: string; board_type?: 'kanban' | 'scrum' }) =>
      api.post<Board>(`/workspaces/${workspaceSlug}/projects/${projectKey}/boards`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'boards'] })
    },
  })
}

export function useUpdateBoardColumn(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ boardId, columnId, data }: { boardId: string; columnId: string; data: { name?: string; color?: string; wip_limit?: number; position?: number } }) =>
      api.patch(`/workspaces/${workspaceSlug}/projects/${projectKey}/boards/${boardId}/columns/${columnId}`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey] })
    },
  })
}

export function useAddBoardColumn(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ boardId, data }: { boardId: string; data: { status_id: string; position: number } }) =>
      api.post(`/workspaces/${workspaceSlug}/projects/${projectKey}/boards/${boardId}/columns`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'statuses'] })
    },
  })
}

export function useDeleteBoardColumn(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ boardId, columnId }: { boardId: string; columnId: string }) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/boards/${boardId}/columns/${columnId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey] })
      // Also invalidate statuses since they're derived from board columns
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'statuses'] })
    },
  })
}

export function useUpdateSwimlane(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ boardId, swimlaneBy }: { boardId: string; swimlaneBy: string | null }) =>
      api.patch(`/workspaces/${workspaceSlug}/projects/${projectKey}/boards/${boardId}/swimlane`, { swimlane_by: swimlaneBy }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey] })
    },
  })
}
