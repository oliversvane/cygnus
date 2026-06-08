import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'

export interface UserProfile {
  id: string
  email: string
  display_name?: string
  avatar_url?: string
}

export function useProfile() {
  return useQuery({
    queryKey: ['profile'],
    queryFn: () => api.get<UserProfile>('/auth/me'),
  })
}

export function useUpdateProfile() {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { display_name?: string; avatar_url?: string }) =>
      api.patch<UserProfile>('/auth/me', data),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['profile'] }),
  })
}
