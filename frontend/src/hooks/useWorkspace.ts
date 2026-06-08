import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import type { Workspace } from '@/types/workspace'

export interface WorkspaceMember {
  user_id: string
  email: string
  display_name?: string
  avatar_url?: string
  role: string
}

export function useWorkspaces() {
  return useQuery({
    queryKey: ['workspaces'],
    queryFn: () => api.get<Workspace[]>('/workspaces'),
  })
}

export function useWorkspace(slug: string | undefined) {
  return useQuery({
    queryKey: ['workspace', slug],
    queryFn: () => api.get<Workspace>(`/workspaces/${slug}`),
    enabled: !!slug,
  })
}

export function useWorkspaceMembers(workspaceSlug: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'members'],
    queryFn: () => api.get<WorkspaceMember[]>(`/workspaces/${workspaceSlug}/members`),
    enabled: !!workspaceSlug,
  })
}

export function useUpdateWorkspace(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name?: string; logo_url?: string; settings?: Record<string, unknown> }) =>
      api.patch<Workspace>(`/workspaces/${workspaceSlug}`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug] })
      qc.invalidateQueries({ queryKey: ['workspaces'] })
    },
  })
}

export function useDeleteWorkspace(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: () => api.delete(`/workspaces/${workspaceSlug}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspaces'] }),
  })
}

export function useUpdateMemberRole(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ userId, role }: { userId: string; role: string }) =>
      api.patch(`/workspaces/${workspaceSlug}/members/${userId}`, { role }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'members'] }),
  })
}

export function useRemoveMember(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (userId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/members/${userId}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'members'] }),
  })
}

export interface Invite {
  id: string
  email: string
  role: string
  token: string
  expires_at: string
  created_at: string
}

export function useInvites(workspaceSlug: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'invites'],
    queryFn: () => api.get<Invite[]>(`/workspaces/${workspaceSlug}/invites`),
    enabled: !!workspaceSlug,
  })
}

export function useCreateInvite(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { email: string; role?: string }) =>
      api.post<Invite>(`/workspaces/${workspaceSlug}/invites`, data),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'invites'] }),
  })
}

export function useRevokeInvite(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (inviteId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/invites/${inviteId}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'invites'] }),
  })
}

export function useCreateWorkspace() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name: string; slug: string }) =>
      api.post<Workspace>('/workspaces', data),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspaces'] }),
  })
}
