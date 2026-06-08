import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'

export interface CustomFieldDefinition {
  id: string
  project_id: string
  name: string
  field_type: 'text' | 'number' | 'select' | 'multi_select' | 'date' | 'user'
  config?: Record<string, unknown>  // for select: { options: string[] }
  position: number
}

function customFieldsKey(ws: string, pk: string) {
  return ['workspace', ws, 'project', pk, 'custom-fields']
}

export function useCustomFields(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
) {
  return useQuery({
    queryKey: customFieldsKey(workspaceSlug ?? '', projectKey ?? ''),
    queryFn: () =>
      api.get<CustomFieldDefinition[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/custom-fields`,
      ),
    enabled: !!workspaceSlug && !!projectKey,
  })
}

export function useCreateCustomField(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: {
      name: string
      field_type: string
      config?: Record<string, unknown>
      position?: number
    }) =>
      api.post<CustomFieldDefinition>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/custom-fields`,
        data,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: customFieldsKey(workspaceSlug, projectKey) }),
  })
}

export function useUpdateCustomField(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({
      fieldId,
      data,
    }: {
      fieldId: string
      data: { name?: string; config?: Record<string, unknown>; position?: number }
    }) =>
      api.patch<CustomFieldDefinition>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/custom-fields/${fieldId}`,
        data,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: customFieldsKey(workspaceSlug, projectKey) }),
  })
}

export function useDeleteCustomField(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (fieldId: string) =>
      api.delete(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/custom-fields/${fieldId}`,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: customFieldsKey(workspaceSlug, projectKey) }),
  })
}

export function useSetCustomFieldValue(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({
      issueKey,
      fieldId,
      value,
    }: {
      issueKey: string
      fieldId: string
      value: unknown
    }) =>
      api.put(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/custom-fields/${fieldId}`,
        { value },
      ),
    onSuccess: (_data, variables) => {
      // Invalidate the specific issue so custom_fields dict refreshes
      qc.invalidateQueries({
        queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', variables.issueKey],
      })
    },
  })
}
