import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import type { Issue, IssueDetail, IssuePatch, ActivityEvent, Attachment } from '@/types/issue'
import type { PaginatedResponse } from '@/types/api'

interface IssueFilters {
  status_id?: string
  priority?: string[]
  assignee_id?: string
  sprint_id?: string
  label_ids?: string[]
  q?: string
  page?: number
  page_size?: number
}

export function useIssues(
  workspaceSlug: string | undefined,
  projectKey: string | undefined,
  filters: IssueFilters = {},
) {
  const params = new URLSearchParams()
  if (filters.status_id) params.set('status_id', filters.status_id)
  if (filters.sprint_id) params.set('sprint_id', filters.sprint_id)
  if (filters.assignee_id) params.set('assignee_id', filters.assignee_id)
  if (filters.q) params.set('q', filters.q)
  if (filters.page) params.set('page', String(filters.page))
  if (filters.page_size) params.set('page_size', String(filters.page_size))
  if (filters.priority) filters.priority.forEach((p) => params.append('priority', p))
  if (filters.label_ids) filters.label_ids.forEach((id) => params.append('label_ids', id))

  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues', filters],
    queryFn: () =>
      api.get<PaginatedResponse<Issue>>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues?${params}`,
      ),
    enabled: !!workspaceSlug && !!projectKey,
    placeholderData: (prev) => prev,
  })
}

export function useChildIssues(workspaceSlug: string, projectKey: string, parentKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues', { parent: parentKey }],
    queryFn: () =>
      api.get<PaginatedResponse<Issue>>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues?parent_key=${parentKey}&page_size=50`,
      ),
    enabled: !!parentKey,
  })
}

export function useIssue(workspaceSlug: string, projectKey: string, issueKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey],
    queryFn: () =>
      api.get<IssueDetail>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}`),
    enabled: !!issueKey,
  })
}

export function useCreateIssue(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: Partial<Issue> & { title: string; assignee_ids?: string[]; label_ids?: string[] }) =>
      api.post<Issue>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues'] })
    },
  })
}

export function useUpdateIssue(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ issueKey, data }: { issueKey: string; data: IssuePatch }) =>
      api.patch<Issue>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}`, data),
    onSuccess: (_, { issueKey }) => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'calendar'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'calendar'] })
    },
  })
}

export function useDeleteIssue(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (issueKey: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues'] })
    },
  })
}

export function useMoveIssue(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ issueKey, status_id, rank }: { issueKey: string; status_id: string; rank?: string }) =>
      api.patch<Issue>(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/move`, { status_id, rank }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues'] })
    },
  })
}

export function useAddAssignee(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ issueKey, userId }: { issueKey: string; userId: string }) =>
      api.post(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/assignees`, {
        user_id: userId,
        is_primary: false,
      }),
    onSuccess: (_, { issueKey }) => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues'] })
    },
  })
}

export function useRemoveAssignee(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ issueKey, userId }: { issueKey: string; userId: string }) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/assignees/${userId}`),
    onSuccess: (_, { issueKey }) => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issues'] })
    },
  })
}

export function useActivity(workspaceSlug: string, projectKey: string, issueKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'activity'],
    queryFn: () =>
      api.get<ActivityEvent[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/activity`,
      ),
    enabled: !!issueKey,
  })
}

export function useAttachments(workspaceSlug: string, projectKey: string, issueKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'attachments'],
    queryFn: () =>
      api.get<Attachment[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/attachments`,
      ),
    enabled: !!issueKey,
  })
}

export function useUploadAttachment(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (file: File) => {
      const form = new FormData()
      form.append('file', file)
      return api.upload<Attachment>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/attachments`,
        form,
      )
    },
    onSuccess: () => {
      qc.invalidateQueries({
        queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'attachments'],
      })
    },
  })
}

// Checklists
export interface ChecklistItem {
  id: string
  checklist_id: string
  text: string
  checked: boolean
  position: number
}

export interface Checklist {
  id: string
  issue_id: string
  title: string
  position: number
  items: ChecklistItem[]
}

export function useChecklists(workspaceSlug: string, projectKey: string, issueKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'checklists'],
    queryFn: () =>
      api.get<Checklist[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/checklists`,
      ),
    enabled: !!issueKey,
  })
}

export function useCreateChecklist(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { title: string }) =>
      api.post<Checklist>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/checklists`, data,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'checklists'] }),
  })
}

export function useDeleteChecklist(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (checklistId: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/checklists/${checklistId}`),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'checklists'] }),
  })
}

export function useAddChecklistItem(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ checklistId, text }: { checklistId: string; text: string }) =>
      api.post(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/checklists/${checklistId}/items`,
        { text },
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'checklists'] }),
  })
}

export function useUpdateChecklistItem(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ checklistId, itemId, data }: { checklistId: string; itemId: string; data: { text?: string; checked?: boolean } }) =>
      api.patch(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/checklists/${checklistId}/items/${itemId}`,
        data,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'checklists'] }),
  })
}

export function useDeleteChecklistItem(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ checklistId, itemId }: { checklistId: string; itemId: string }) =>
      api.delete(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/checklists/${checklistId}/items/${itemId}`,
      ),
    onSuccess: () =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'checklists'] }),
  })
}

// Watchers
export function useIsWatching(workspaceSlug: string, projectKey: string, issueKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'watching'],
    queryFn: () =>
      api.get<{ watching: boolean }>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/watching`,
      ),
    enabled: !!issueKey,
  })
}

export function useWatchIssue(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (issueKey: string) =>
      api.post(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/watch`),
    onSuccess: (_, issueKey) =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'watching'] }),
  })
}

export function useUnwatchIssue(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (issueKey: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/watch`),
    onSuccess: (_, issueKey) =>
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'watching'] }),
  })
}

// Relations/Dependencies
export function useAddRelation(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ issueKey, targetKey, relationType }: { issueKey: string; targetKey: string; relationType: string }) =>
      api.post(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/relations`,
        { target_key: targetKey, relation_type: relationType },
      ),
    onSuccess: (_, { issueKey }) => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey] })
    },
  })
}

export function useRemoveRelation(workspaceSlug: string, projectKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ issueKey, relationId }: { issueKey: string; relationId: string }) =>
      api.delete(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/relations/${relationId}`,
      ),
    onSuccess: (_, { issueKey }) => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey] })
    },
  })
}

// Worklogs
export interface Worklog {
  id: string
  issue_id: string
  user_id: string
  duration_seconds: number
  description?: string
  logged_at: string
  created_at: string
}

export function useWorklogs(workspaceSlug: string, projectKey: string, issueKey: string | undefined) {
  return useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'worklogs'],
    queryFn: () =>
      api.get<Worklog[]>(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/worklogs`,
      ),
    enabled: !!issueKey,
  })
}

export function useLogWork(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { duration_seconds: number; description?: string; logged_at?: string }) =>
      api.post(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/worklogs`,
        data,
      ),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'worklogs'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'timesheets'] })
    },
  })
}

export function useDeleteWorklog(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (worklogId: string) =>
      api.delete(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/worklogs/${worklogId}`,
      ),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'worklogs'] })
      qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'timesheets'] })
    },
  })
}

export function useDeleteAttachment(workspaceSlug: string, projectKey: string, issueKey: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (attachmentId: string) =>
      api.delete(
        `/workspaces/${workspaceSlug}/projects/${projectKey}/issues/${issueKey}/attachments/${attachmentId}`,
      ),
    onSuccess: () => {
      qc.invalidateQueries({
        queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'issue', issueKey, 'attachments'],
      })
    },
  })
}
