import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import type { Notification } from '@/types/notification'
import type { PaginatedResponse } from '@/types/api'

export function useNotifications(unreadOnly = false) {
  return useQuery({
    queryKey: ['notifications', { unreadOnly }],
    queryFn: () =>
      api.get<PaginatedResponse<Notification>>(
        `/notifications?unread_only=${unreadOnly}`,
      ),
  })
}

export function useMarkRead() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (id: string) => api.post(`/notifications/${id}/read`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['notifications'] }),
  })
}

export function useMarkAllRead() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: () => api.post('/notifications/read-all'),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['notifications'] }),
  })
}

export interface NotificationPref {
  channel: string
  event_type: string
  enabled: boolean
  digest_enabled: boolean
}

export function useNotificationPrefs(workspaceSlug: string | undefined) {
  return useQuery({
    queryKey: ['notification-prefs', workspaceSlug],
    queryFn: () =>
      api.get<NotificationPref[]>(`/notifications/preferences/${workspaceSlug}`),
    enabled: !!workspaceSlug,
  })
}

export function useUpdateNotificationPref(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { channel: string; event_type: string; enabled: boolean; digest_enabled?: boolean }) =>
      api.patch(`/notifications/preferences/${workspaceSlug}?channel=${data.channel}&event_type=${data.event_type}`, {
        enabled: data.enabled,
        digest_enabled: data.digest_enabled ?? false,
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['notification-prefs', workspaceSlug] }),
  })
}
