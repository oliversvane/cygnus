import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import type { Comment } from '@/types/issue'

export function useComments(workspaceSlug: string, projectKey: string, issueKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'comments'],
    queryFn: () =>
      api.get<Comment[]>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/comments`),
    enabled: !!issueKey,
  })
}

export function useCreateComment(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (body: Record<string, unknown>) =>
      api.post<Comment>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/comments`, { body }),
    onSuccess: () =>
      qc.invalidateQueries({
        queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'comments'],
      }),
  })
}

export function useUpdateComment(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ commentId, body }: { commentId: string; body: Record<string, unknown> }) =>
      api.patch<Comment>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/comments/${commentId}`, { body }),
    onSuccess: () =>
      qc.invalidateQueries({
        queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'comments'],
      }),
  })
}

export function useDeleteComment(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (commentId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/comments/${commentId}`),
    onSuccess: () =>
      qc.invalidateQueries({
        queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'comments'],
      }),
  })
}
