import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import { useFilterStore } from '@/stores/filterStore'
import { useMemo } from 'react'

export interface SavedFilter {
  id: string
  name: string
  filter_definition: Record<string, unknown>
  is_shared: boolean
  owner_id: string
  project_id?: string
}

// ---------------------------------------------------------------------------
// Saved filters — backed by the API
// ---------------------------------------------------------------------------

export function useFilters(workspaceSlug: string | undefined, projectId?: string) {
  const params = projectId ? `?project_id=${projectId}` : ''
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'filters', projectId],
    queryFn: () => api.get<SavedFilter[]>(`/workspaces/${workspaceSlug}/filters${params}`),
    enabled: !!workspaceSlug,
  })
}

export function useCreateFilter(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: {
      name: string
      filter_definition: Record<string, unknown>
      is_shared?: boolean
      project_id?: string
    }) => api.post<SavedFilter>(`/workspaces/${workspaceSlug}/filters`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'filters'] })
    },
  })
}

export function useDeleteFilter(workspaceSlug: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (filterId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/filters/${filterId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'filters'] })
    },
  })
}

// ---------------------------------------------------------------------------
// Local filter rules — backed by the Zustand filterStore
// ---------------------------------------------------------------------------

export function useFilterRules() {
  const { rules, addRule, removeRule, updateRule, clearRules } = useFilterStore()

  const addFilter = (field: string, operator: string, value: unknown) => {
    addRule({ id: crypto.randomUUID(), field, operator, value })
  }

  const toQueryParams = useMemo(() => {
    const params: Record<string, string | string[]> = {}
    for (const rule of rules) {
      if (rule.field === 'priority') params.priority = rule.value as string[]
      else if (rule.field === 'status_id') params.status_id = rule.value as string
      else if (rule.field === 'assignee_id') params.assignee_id = rule.value as string
      else if (rule.field === 'label_ids') params.label_ids = rule.value as string[]
    }
    return params
  }, [rules])

  return { rules, addFilter, removeRule, updateRule, clearRules, toQueryParams }
}
