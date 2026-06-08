import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface ProjectFolder {
  id: string
  project_id: string
  parent_id?: string
  name: string
  created_by?: string
  created_at: string
}

export interface ProjectFileItem {
  id: string
  project_id: string
  folder_id?: string
  name: string
  description?: string
  owner_id?: string
  mime_type: string
  size_bytes: number
  download_url: string
  version_number: number
  created_at: string
}

export interface FileVersion {
  id: string
  version_number: number
  mime_type: string
  size_bytes: number
  version_note?: string
  uploaded_by?: string
  download_url: string
  created_at: string
}

export interface FileDetail {
  id: string
  project_id: string
  folder_id?: string
  name: string
  description?: string
  owner_id?: string
  owner_email?: string
  mime_type: string
  size_bytes: number
  download_url: string
  current_version_id?: string
  versions: FileVersion[]
  linked_issues: Array<{ issue_id: string; issue_key: string; issue_title: string }>
  created_at: string
  updated_at: string
}

export interface BreadcrumbItem {
  id?: string
  name: string
}

export interface FilesListResponse {
  folder?: ProjectFolder
  breadcrumb: BreadcrumbItem[]
  folders: ProjectFolder[]
  files: ProjectFileItem[]
  total_files: number
  total_size_bytes: number
}

// ---------------------------------------------------------------------------
// Query keys helper
// ---------------------------------------------------------------------------

function filesKey(ws: string, pk: string) {
  return ['workspace', ws, 'project', pk, 'files']
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

interface UseProjectFilesOptions {
  folder_id?: string
  q?: string
  sort?: string
}

export function useProjectFiles(
  ws: string | undefined,
  pk: string | undefined,
  options: UseProjectFilesOptions = {},
) {
  const params = new URLSearchParams()
  if (options.folder_id) params.set('folder_id', options.folder_id)
  if (options.q) params.set('q', options.q)
  if (options.sort) params.set('sort', options.sort)

  return useQuery({
    queryKey: [...filesKey(ws!, pk!), options],
    queryFn: () =>
      api.get<FilesListResponse>(
        `/workspaces/${ws}/projects/${pk}/files?${params}`,
      ),
    enabled: !!ws && !!pk,
    placeholderData: (prev) => prev,
  })
}

export function useProjectFile(
  ws: string | undefined,
  pk: string | undefined,
  fileId: string | undefined,
) {
  return useQuery({
    queryKey: [...filesKey(ws!, pk!), 'detail', fileId],
    queryFn: () =>
      api.get<FileDetail>(`/workspaces/${ws}/projects/${pk}/files/${fileId}`),
    enabled: !!ws && !!pk && !!fileId,
  })
}

// ---------------------------------------------------------------------------
// Folder mutations
// ---------------------------------------------------------------------------

export function useCreateFolder(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (data: { name: string; parent_id?: string }) =>
      api.post<ProjectFolder>(`/workspaces/${ws}/projects/${pk}/files/folders`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}

export function useUpdateFolder(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ folderId, data }: { folderId: string; data: { name?: string; parent_id?: string } }) =>
      api.patch<ProjectFolder>(`/workspaces/${ws}/projects/${pk}/files/folders/${folderId}`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}

export function useDeleteFolder(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (folderId: string) =>
      api.delete(`/workspaces/${ws}/projects/${pk}/files/folders/${folderId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}

// ---------------------------------------------------------------------------
// File mutations
// ---------------------------------------------------------------------------

export function useUploadProjectFile(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ file, folder_id }: { file: File; folder_id?: string }) => {
      const form = new FormData()
      form.append('files', file)
      if (folder_id) form.append('folder_id', folder_id)
      return api.upload<ProjectFileItem[]>(`/workspaces/${ws}/projects/${pk}/files`, form)
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}

export function useUpdateProjectFile(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ fileId, data }: { fileId: string; data: { name?: string; description?: string; folder_id?: string } }) =>
      api.patch<FileDetail>(`/workspaces/${ws}/projects/${pk}/files/${fileId}`, data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}

export function useUploadNewVersion(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ fileId, file, version_note }: { fileId: string; file: File; version_note?: string }) => {
      const form = new FormData()
      form.append('file', file)
      if (version_note) form.append('version_note', version_note)
      return api.upload<FileVersion>(`/workspaces/${ws}/projects/${pk}/files/${fileId}/versions`, form)
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}

export function useDeleteProjectFile(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: (fileId: string) =>
      api.delete(`/workspaces/${ws}/projects/${pk}/files/${fileId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}

// ---------------------------------------------------------------------------
// Issue linking mutations
// ---------------------------------------------------------------------------

export function useLinkFileToIssue(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ fileId, issueKey }: { fileId: string; issueKey: string }) =>
      api.post(`/workspaces/${ws}/projects/${pk}/files/${fileId}/links/issues`, { issue_key: issueKey }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}

export function useUnlinkFileFromIssue(ws: string, pk: string) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: ({ fileId, issueId }: { fileId: string; issueId: string }) =>
      api.delete(`/workspaces/${ws}/projects/${pk}/files/${fileId}/links/issues/${issueId}`),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: filesKey(ws, pk) })
    },
  })
}
