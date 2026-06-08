import { useState, useRef, useEffect, useCallback } from 'react'
import { useParams } from 'react-router-dom'
import { toast } from 'sonner'
import {
  FolderOpen,
  Folder,
  Upload,
  Search,
  X,
  ChevronRight,
  Home,
  MoreHorizontal,
  Download,
  Trash2,
  Pencil,
  FolderPlus,
  FileText,
  Image,
  Film,
  File,
  Loader2,
  Plus,
  Link2,
  ArrowUpFromLine,
  ChevronDown,
} from 'lucide-react'
import {
  useProjectFiles,
  useProjectFile,
  useCreateFolder,
  useUpdateFolder,
  useDeleteFolder,
  useUploadProjectFile,
  useUpdateProjectFile,
  useUploadNewVersion,
  useDeleteProjectFile,
  useLinkFileToIssue,
  useUnlinkFileFromIssue,
} from '@/hooks/useProjectFiles'
import type { ProjectFolder, ProjectFileItem } from '@/hooks/useProjectFiles'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Skeleton } from '@/components/ui/skeleton'
import { Separator } from '@/components/ui/separator'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import { cn, formatDate, formatRelativeTime } from '@/lib/utils'

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`
}

function getMimeCategory(mime: string): 'image' | 'video' | 'pdf' | 'text' | 'other' {
  if (mime.startsWith('image/')) return 'image'
  if (mime.startsWith('video/')) return 'video'
  if (mime === 'application/pdf') return 'pdf'
  if (mime.startsWith('text/') || mime.includes('json') || mime.includes('xml') || mime.includes('javascript')) return 'text'
  return 'other'
}

function FileTypeIcon({ mime, className }: { mime: string; className?: string }) {
  const cat = getMimeCategory(mime)
  const cls = cn('flex-shrink-0', className)
  if (cat === 'image') return <Image className={cn(cls, 'text-blue-500')} />
  if (cat === 'video') return <Film className={cn(cls, 'text-purple-500')} />
  if (cat === 'pdf') return <FileText className={cn(cls, 'text-red-500')} />
  if (cat === 'text') return <FileText className={cn(cls, 'text-green-500')} />
  return <File className={cn(cls, 'text-muted-foreground')} />
}

// ---------------------------------------------------------------------------
// File Preview
// ---------------------------------------------------------------------------

function FilePreview({ url, mime, name }: { url: string; mime: string; name: string }) {
  const cat = getMimeCategory(mime)
  const [textContent, setTextContent] = useState<string | null>(null)
  const [textLoading, setTextLoading] = useState(false)

  useEffect(() => {
    if (cat !== 'text') return
    setTextLoading(true)
    fetch(url)
      .then(r => r.text())
      .then(t => setTextContent(t))
      .catch(() => setTextContent(null))
      .finally(() => setTextLoading(false))
  }, [url, cat])

  if (cat === 'image') {
    return (
      <div className="rounded-md overflow-hidden border bg-muted/30 flex items-center justify-center min-h-[160px]">
        <img src={url} alt={name} className="max-w-full max-h-[320px] object-contain" />
      </div>
    )
  }

  if (cat === 'pdf') {
    return (
      <div className="rounded-md overflow-hidden border bg-muted/30" style={{ height: 320 }}>
        <embed src={url} type="application/pdf" width="100%" height="100%" />
      </div>
    )
  }

  if (cat === 'text') {
    if (textLoading) return <Skeleton className="h-32 w-full" />
    if (textContent === null) {
      return (
        <div className="flex flex-col items-center justify-center gap-2 py-8 text-muted-foreground">
          <File className="h-8 w-8" />
          <p className="text-xs">Could not load preview</p>
        </div>
      )
    }
    return (
      <pre className="rounded-md border bg-muted/30 text-xs p-3 overflow-auto max-h-[300px] whitespace-pre-wrap break-words">
        {textContent.slice(0, 10000)}
        {textContent.length > 10000 && '\n…[truncated]'}
      </pre>
    )
  }

  return (
    <div className="flex flex-col items-center justify-center gap-3 py-10 text-muted-foreground border rounded-md bg-muted/20">
      <File className="h-10 w-10" />
      <p className="text-sm">No preview available</p>
      <a href={url} target="_blank" rel="noopener noreferrer">
        <Button variant="outline" size="sm" className="gap-1.5 text-xs">
          <Download className="h-3.5 w-3.5" /> Download to view
        </Button>
      </a>
    </div>
  )
}

// ---------------------------------------------------------------------------
// File Detail Panel
// ---------------------------------------------------------------------------

interface FileDetailPanelProps {
  fileId: string
  ws: string
  pk: string
  onClose: () => void
}

function FileDetailPanel({ fileId, ws, pk, onClose }: FileDetailPanelProps) {
  const { data: file, isLoading } = useProjectFile(ws, pk, fileId)
  const { mutateAsync: updateFile } = useUpdateProjectFile(ws, pk)
  const { mutateAsync: uploadVersion } = useUploadNewVersion(ws, pk)
  const { mutate: linkIssue } = useLinkFileToIssue(ws, pk)
  const { mutate: unlinkIssue } = useUnlinkFileFromIssue(ws, pk)
  const { mutateAsync: deleteFile } = useDeleteProjectFile(ws, pk)

  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [linkIssueInput, setLinkIssueInput] = useState('')
  const [versionNote, setVersionNote] = useState('')
  const [showNewVersion, setShowNewVersion] = useState(false)
  const [showVersions, setShowVersions] = useState(false)
  const [uploadingVersion, setUploadingVersion] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const versionFileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (file) {
      setName(file.name)
      setDescription(file.description ?? '')
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [file?.id]) // only reset when file ID changes

  useEffect(() => {
    const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [onClose])

  const handleSaveName = () => {
    if (!file || !name.trim() || name === file.name) return
    updateFile({ fileId, data: { name: name.trim() } }).catch(e => toast.error(e.message))
  }

  const handleSaveDesc = () => {
    if (!file) return
    const current = file.description ?? ''
    if (description === current) return
    updateFile({ fileId, data: { description } }).catch(e => toast.error(e.message))
  }

  const handleUploadVersion = async (f: File) => {
    setUploadingVersion(true)
    try {
      await uploadVersion({ fileId, file: f, version_note: versionNote.trim() || undefined })
      setVersionNote('')
      setShowNewVersion(false)
      toast.success('New version uploaded')
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : 'Upload failed')
    } finally {
      setUploadingVersion(false)
    }
  }

  const handleLinkIssue = () => {
    if (!linkIssueInput.trim()) return
    linkIssue({ fileId, issueKey: linkIssueInput.trim() }, {
      onSuccess: () => { setLinkIssueInput(''); toast.success('Issue linked') },
      onError: (e) => toast.error(e.message),
    })
  }

  const handleDelete = async () => {
    try {
      await deleteFile(fileId)
      toast.success('File deleted')
      onClose()
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : 'Delete failed')
    }
  }

  if (isLoading) {
    return (
      <>
        <div className="fixed inset-0 bg-black/20 z-40" onClick={onClose} />
        <div className="fixed inset-y-0 right-0 w-[520px] bg-background border-l shadow-2xl z-50 flex flex-col p-6 gap-4">
          <Skeleton className="h-8 w-48" />
          <Skeleton className="h-32 w-full" />
          <Skeleton className="h-6 w-full" />
          <Skeleton className="h-6 w-3/4" />
        </div>
      </>
    )
  }

  if (!file) {
    return (
      <>
        <div className="fixed inset-0 bg-black/20 z-40" onClick={onClose} />
        <div className="fixed inset-y-0 right-0 w-[520px] bg-background border-l shadow-2xl z-50 flex flex-col items-center justify-center gap-3 p-6">
          <p className="text-sm text-muted-foreground">File not found</p>
          <button className="text-xs underline text-muted-foreground" onClick={onClose}>Close</button>
        </div>
      </>
    )
  }

  return (
    <>
      <div className="fixed inset-0 bg-black/20 z-40" onClick={onClose} />

      <div className="fixed inset-y-0 right-0 w-[520px] bg-background border-l shadow-2xl z-50 flex flex-col overflow-hidden">
        {/* Header */}
        <div className="flex items-center gap-3 px-5 py-3 border-b flex-shrink-0">
          <FileTypeIcon mime={file.mime_type} className="h-5 w-5" />
          <span className="flex-1 text-sm font-medium truncate">{file.name}</span>
          <a href={file.download_url} target="_blank" rel="noopener noreferrer">
            <Button variant="ghost" size="icon" className="h-7 w-7" title="Download">
              <Download className="h-4 w-4" />
            </Button>
          </a>
          <button className="text-muted-foreground hover:text-foreground" onClick={onClose}>
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-5">
          {/* Preview */}
          <FilePreview url={file.download_url} mime={file.mime_type} name={file.name} />

          {/* Name */}
          <div className="space-y-1.5">
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide">Name</p>
            <Input
              value={name}
              onChange={e => setName(e.target.value)}
              onBlur={handleSaveName}
              className="h-8 text-sm"
            />
          </div>

          {/* Description */}
          <div className="space-y-1.5">
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide">Description</p>
            <Textarea
              value={description}
              onChange={e => setDescription(e.target.value)}
              onBlur={handleSaveDesc}
              placeholder="Add a description…"
              className="text-sm resize-none min-h-[72px]"
            />
          </div>

          {/* Current version info */}
          <div className="space-y-1.5">
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide">Current Version</p>
            <div className="flex items-center gap-3 px-3 py-2 rounded-md bg-muted/40 text-sm">
              <span className="font-semibold text-primary">v{file.versions[0]?.version_number ?? 1}</span>
              <span className="text-muted-foreground text-xs">{formatBytes(file.size_bytes)}</span>
              <span className="text-muted-foreground text-xs ml-auto">{formatRelativeTime(file.updated_at)}</span>
            </div>
          </div>

          {/* Version history */}
          <div className="space-y-1.5">
            <button
              className="flex items-center gap-1 text-xs font-medium text-muted-foreground uppercase tracking-wide hover:text-foreground transition-colors"
              onClick={() => setShowVersions(v => !v)}
            >
              <ChevronDown className={cn('h-3.5 w-3.5 transition-transform', showVersions && 'rotate-180')} />
              Version History ({file.versions.length})
            </button>
            {showVersions && (
              <div className="space-y-1 border rounded-md divide-y">
                {file.versions.map(v => (
                  <div key={v.id} className="flex items-start gap-3 px-3 py-2.5 text-xs hover:bg-muted/30">
                    <span className="font-semibold text-primary w-8 flex-shrink-0">v{v.version_number}</span>
                    <div className="flex-1 min-w-0">
                      {v.version_note && (
                        <p className="text-foreground mb-0.5 truncate">{v.version_note}</p>
                      )}
                      <p className="text-muted-foreground">
                        {formatBytes(v.size_bytes)} · {formatDate(v.created_at, 'MMM d, yyyy HH:mm')}
                        {v.uploaded_by && ` · ${v.uploaded_by}`}
                      </p>
                    </div>
                    <a href={v.download_url} target="_blank" rel="noopener noreferrer"
                      className="text-muted-foreground hover:text-foreground flex-shrink-0"
                    >
                      <Download className="h-3.5 w-3.5" />
                    </a>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Upload new version */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide">New Version</p>
              <Button
                variant="ghost" size="sm" className="h-6 text-xs gap-1"
                onClick={() => setShowNewVersion(v => !v)}
              >
                <ArrowUpFromLine className="h-3 w-3" />
                {showNewVersion ? 'Cancel' : 'Upload'}
              </Button>
            </div>
            {showNewVersion && (
              <div className="space-y-2 border rounded-md p-3 bg-muted/20">
                <Input
                  placeholder="Version note (optional)"
                  value={versionNote}
                  onChange={e => setVersionNote(e.target.value)}
                  className="h-8 text-xs"
                />
                <input
                  ref={versionFileRef}
                  type="file"
                  className="hidden"
                  onChange={e => {
                    const f = e.target.files?.[0]
                    if (f) handleUploadVersion(f)
                    e.target.value = ''
                  }}
                />
                <Button
                  size="sm"
                  className="w-full h-8 text-xs gap-1"
                  disabled={uploadingVersion}
                  onClick={() => versionFileRef.current?.click()}
                >
                  {uploadingVersion ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
                  Select File
                </Button>
              </div>
            )}
          </div>

          <Separator />

          {/* Linked issues */}
          <div className="space-y-2">
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
              Linked Issues ({file.linked_issues.length})
            </p>
            {file.linked_issues.length > 0 && (
              <div className="space-y-1">
                {file.linked_issues.map(li => (
                  <div key={li.issue_id} className="flex items-center gap-2 px-2 py-1.5 rounded-md bg-muted/30 text-sm group">
                    <Link2 className="h-3.5 w-3.5 text-muted-foreground flex-shrink-0" />
                    <span className="font-mono text-xs text-muted-foreground flex-shrink-0">{li.issue_key}</span>
                    <span className="flex-1 truncate text-xs">{li.issue_title}</span>
                    <button
                      className="opacity-0 group-hover:opacity-100 text-muted-foreground hover:text-destructive transition-opacity flex-shrink-0"
                      onClick={() => unlinkIssue({ fileId, issueId: li.issue_id }, {
                        onError: e => toast.error(e.message),
                      })}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
            <div className="flex gap-1.5">
              <Input
                className="h-7 text-xs flex-1"
                placeholder="Issue key (e.g. ACME-5)"
                value={linkIssueInput}
                onChange={e => setLinkIssueInput(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter') handleLinkIssue() }}
              />
              <Button size="sm" variant="outline" className="h-7 text-xs gap-1 flex-shrink-0" onClick={handleLinkIssue}>
                <Plus className="h-3 w-3" /> Link
              </Button>
            </div>
          </div>

          <Separator />

          {/* Actions */}
          <div className="space-y-2">
            <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide">Actions</p>
            <a href={file.download_url} target="_blank" rel="noopener noreferrer" className="block">
              <Button variant="outline" size="sm" className="w-full h-8 text-xs gap-1.5 justify-start">
                <Download className="h-3.5 w-3.5" /> Download file
              </Button>
            </a>
            <Button
              variant="outline" size="sm"
              className="w-full h-8 text-xs gap-1.5 justify-start text-destructive hover:text-destructive hover:bg-destructive/10"
              onClick={() => setConfirmDelete(true)}
            >
              <Trash2 className="h-3.5 w-3.5" /> Delete file
            </Button>
          </div>

          {/* Owner / metadata */}
          {(file.owner_email || file.created_at) && (
            <div className="text-xs text-muted-foreground space-y-0.5 pt-2 border-t">
              {file.owner_email && <p>Owner: {file.owner_email}</p>}
              <p>Uploaded: {formatDate(file.created_at, 'MMM d, yyyy HH:mm')}</p>
            </div>
          )}
        </div>
      </div>

      {/* Delete confirmation */}
      <Dialog open={confirmDelete} onOpenChange={setConfirmDelete}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle>Delete file?</DialogTitle>
          </DialogHeader>
          <p className="text-sm text-muted-foreground">
            "{file.name}" and all its versions will be permanently deleted. This cannot be undone.
          </p>
          <DialogFooter>
            <Button variant="outline" size="sm" onClick={() => setConfirmDelete(false)}>Cancel</Button>
            <Button variant="destructive" size="sm" onClick={handleDelete}>Delete</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}

// ---------------------------------------------------------------------------
// Folder row / card
// ---------------------------------------------------------------------------

interface FolderCardProps {
  folder: ProjectFolder
  onOpen: (id: string) => void
  onRename: (folder: ProjectFolder) => void
  onDelete: (folder: ProjectFolder) => void
}

function FolderCard({ folder, onOpen, onRename, onDelete }: FolderCardProps) {
  return (
    <div
      className="group flex items-center gap-3 px-3 py-2.5 rounded-lg border bg-card hover:bg-accent/40 cursor-pointer transition-colors"
      onDoubleClick={() => onOpen(folder.id)}
    >
      <Folder className="h-5 w-5 text-amber-500 flex-shrink-0" />
      <button
        className="flex-1 text-left text-sm font-medium truncate"
        onClick={() => onOpen(folder.id)}
      >
        {folder.name}
      </button>
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button
            variant="ghost" size="icon"
            className="h-6 w-6 opacity-0 group-hover:opacity-100 flex-shrink-0 transition-opacity"
            onClick={e => e.stopPropagation()}
          >
            <MoreHorizontal className="h-3.5 w-3.5" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-36">
          <DropdownMenuItem onClick={() => onRename(folder)}>
            <Pencil className="mr-2 h-3.5 w-3.5" /> Rename
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem
            className="text-destructive focus:text-destructive"
            onClick={() => onDelete(folder)}
          >
            <Trash2 className="mr-2 h-3.5 w-3.5" /> Delete
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  )
}

// ---------------------------------------------------------------------------
// File row / card
// ---------------------------------------------------------------------------

interface FileCardProps {
  file: ProjectFileItem
  onSelect: (id: string) => void
}

function FileCard({ file, onSelect }: FileCardProps) {
  return (
    <button
      className="group flex items-center gap-3 px-3 py-2.5 rounded-lg border bg-card hover:bg-accent/40 cursor-pointer transition-colors text-left w-full"
      onClick={() => onSelect(file.id)}
    >
      <FileTypeIcon mime={file.mime_type} className="h-5 w-5" />
      <div className="flex-1 min-w-0">
        <p className="text-sm font-medium truncate">{file.name}</p>
        <p className="text-xs text-muted-foreground">{formatBytes(file.size_bytes)} · v{file.version_number}</p>
      </div>
      <div className="text-right flex-shrink-0 hidden group-hover:block">
        <a
          href={file.download_url}
          target="_blank"
          rel="noopener noreferrer"
          onClick={e => e.stopPropagation()}
          className="text-muted-foreground hover:text-foreground"
        >
          <Download className="h-4 w-4" />
        </a>
      </div>
      <div className="text-right flex-shrink-0 group-hover:hidden">
        <p className="text-xs text-muted-foreground">{formatRelativeTime(file.created_at)}</p>
      </div>
    </button>
  )
}

// ---------------------------------------------------------------------------
// Main FilesPage
// ---------------------------------------------------------------------------

export function FilesPage() {
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey: string }>()
  const ws = workspaceSlug!
  const pk = projectKey!

  // State
  const [currentFolderId, setCurrentFolderId] = useState<string | undefined>(undefined)
  const [searchQuery, setSearchQuery] = useState('')
  const [debouncedSearch, setDebouncedSearch] = useState('')
  const [selectedFileId, setSelectedFileId] = useState<string | null>(null)
  const [sortOrder, setSortOrder] = useState('updated_desc')

  // Folder dialogs
  const [newFolderOpen, setNewFolderOpen] = useState(false)
  const [newFolderName, setNewFolderName] = useState('')
  const [renameFolderTarget, setRenameFolderTarget] = useState<ProjectFolder | null>(null)
  const [renameFolderName, setRenameFolderName] = useState('')
  const [deleteFolderTarget, setDeleteFolderTarget] = useState<ProjectFolder | null>(null)

  // Upload / drag state
  const [dragOver, setDragOver] = useState(false)
  const [uploading, setUploading] = useState(false)
  const uploadInputRef = useRef<HTMLInputElement>(null)

  // Debounce search
  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(searchQuery), 350)
    return () => clearTimeout(t)
  }, [searchQuery])

  // Queries
  const { data, isLoading } = useProjectFiles(ws, pk, {
    folder_id: debouncedSearch ? undefined : currentFolderId,
    q: debouncedSearch || undefined,
    sort: sortOrder,
  })

  // Mutations
  const { mutateAsync: createFolder } = useCreateFolder(ws, pk)
  const { mutateAsync: updateFolder } = useUpdateFolder(ws, pk)
  const { mutateAsync: deleteFolder } = useDeleteFolder(ws, pk)
  const { mutateAsync: uploadFile } = useUploadProjectFile(ws, pk)

  // ---------------------------------------------------------------------------
  // Handlers
  // ---------------------------------------------------------------------------

  const handleUploadFiles = useCallback(async (files: FileList | File[]) => {
    setUploading(true)
    const arr = Array.from(files)
    try {
      await Promise.all(arr.map(f => uploadFile({ file: f, folder_id: currentFolderId })))
      toast.success(`${arr.length} file${arr.length > 1 ? 's' : ''} uploaded`)
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : 'Upload failed')
    } finally {
      setUploading(false)
    }
  }, [uploadFile, currentFolderId])

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    if (e.dataTransfer.files.length) handleUploadFiles(e.dataTransfer.files)
  }

  const handleCreateFolder = async () => {
    if (!newFolderName.trim()) return
    try {
      await createFolder({ name: newFolderName.trim(), parent_id: currentFolderId })
      toast.success('Folder created')
      setNewFolderName('')
      setNewFolderOpen(false)
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : 'Failed to create folder')
    }
  }

  const handleRenameFolder = async () => {
    if (!renameFolderTarget || !renameFolderName.trim()) return
    try {
      await updateFolder({ folderId: renameFolderTarget.id, data: { name: renameFolderName.trim() } })
      toast.success('Folder renamed')
      setRenameFolderTarget(null)
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : 'Failed to rename folder')
    }
  }

  const handleDeleteFolder = async () => {
    if (!deleteFolderTarget) return
    try {
      await deleteFolder(deleteFolderTarget.id)
      toast.success('Folder deleted')
      setDeleteFolderTarget(null)
    } catch (e: unknown) {
      toast.error(e instanceof Error ? e.message : 'Failed to delete folder')
    }
  }

  const navigateToFolder = (id: string | undefined) => {
    setCurrentFolderId(id)
    setSelectedFileId(null)
    setSearchQuery('')
    setDebouncedSearch('')
  }

  // ---------------------------------------------------------------------------
  // Derived
  // ---------------------------------------------------------------------------

  const breadcrumb = data?.breadcrumb ?? []
  const folders = data?.folders ?? []
  const files = data?.files ?? []
  const totalFiles = data?.total_files ?? 0
  const totalSize = data?.total_size_bytes ?? 0
  const isEmpty = !isLoading && folders.length === 0 && files.length === 0

  // ---------------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------------

  return (
    <div
      className="flex flex-col h-full"
      onDragOver={e => { e.preventDefault(); setDragOver(true) }}
      onDragLeave={e => {
        if (!e.currentTarget.contains(e.relatedTarget as Node)) setDragOver(false)
      }}
      onDrop={handleDrop}
    >
      {/* Header */}
      <div className="flex items-center gap-3 px-6 py-3 border-b bg-background flex-shrink-0 flex-wrap">
        <div className="flex items-center gap-2">
          <FolderOpen className="h-5 w-5 text-primary" />
          <h1 className="text-lg font-semibold">Files</h1>
        </div>

        <div className="flex-1 min-w-0" />

        {/* Storage summary */}
        <span className="text-xs text-muted-foreground hidden sm:block">
          {totalFiles} file{totalFiles !== 1 ? 's' : ''} · {formatBytes(totalSize)}
        </span>

        <Separator orientation="vertical" className="h-5 hidden sm:block" />

        {/* Sort */}
        <select
          className="text-xs border rounded-md px-2 py-1 bg-background h-8"
          value={sortOrder}
          onChange={e => setSortOrder(e.target.value)}
        >
          <option value="updated_desc">Last updated</option>
          <option value="name_asc">Name A–Z</option>
          <option value="name_desc">Name Z–A</option>
          <option value="size_desc">Largest first</option>
          <option value="created_desc">Newest first</option>
        </select>

        {/* Search */}
        <div className="relative w-48">
          <Search className="absolute left-2 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-muted-foreground" />
          <Input
            className="pl-7 h-8 text-xs"
            placeholder="Search files…"
            value={searchQuery}
            onChange={e => setSearchQuery(e.target.value)}
          />
          {searchQuery && (
            <button
              className="absolute right-2 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
              onClick={() => { setSearchQuery(''); setDebouncedSearch('') }}
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>

        {/* New folder */}
        <Button
          variant="outline" size="sm" className="h-8 text-xs gap-1.5"
          onClick={() => setNewFolderOpen(true)}
        >
          <FolderPlus className="h-3.5 w-3.5" /> New folder
        </Button>

        {/* Upload */}
        <Button
          size="sm" className="h-8 text-xs gap-1.5"
          disabled={uploading}
          onClick={() => uploadInputRef.current?.click()}
        >
          {uploading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Upload className="h-3.5 w-3.5" />}
          Upload
        </Button>
        <input
          ref={uploadInputRef}
          type="file"
          multiple
          className="hidden"
          onChange={e => {
            if (e.target.files?.length) handleUploadFiles(e.target.files)
            e.target.value = ''
          }}
        />
      </div>

      {/* Breadcrumb */}
      {!debouncedSearch && (
        <div className="flex items-center gap-1 px-6 py-2 border-b text-xs text-muted-foreground flex-shrink-0 flex-wrap">
          <button
            className={cn(
              'flex items-center gap-1 hover:text-foreground transition-colors',
              !currentFolderId && 'text-foreground font-medium',
            )}
            onClick={() => navigateToFolder(undefined)}
          >
            <Home className="h-3.5 w-3.5" />
            <span>Root</span>
          </button>
          {breadcrumb.filter(b => b.id).map(crumb => (
            <span key={crumb.id} className="flex items-center gap-1">
              <ChevronRight className="h-3 w-3 flex-shrink-0" />
              <button
                className={cn(
                  'hover:text-foreground transition-colors',
                  currentFolderId === crumb.id && 'text-foreground font-medium',
                )}
                onClick={() => crumb.id && navigateToFolder(crumb.id)}
              >
                {crumb.name}
              </button>
            </span>
          ))}
        </div>
      )}

      {debouncedSearch && (
        <div className="flex items-center gap-2 px-6 py-2 border-b text-xs flex-shrink-0">
          <Search className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="text-muted-foreground">
            Search results for <span className="font-medium text-foreground">"{debouncedSearch}"</span> across all folders
          </span>
          <button
            className="ml-auto text-muted-foreground hover:text-foreground flex items-center gap-1"
            onClick={() => { setSearchQuery(''); setDebouncedSearch('') }}
          >
            <X className="h-3.5 w-3.5" /> Clear
          </button>
        </div>
      )}

      {/* Content area */}
      <div
        className={cn(
          'flex-1 overflow-y-auto px-6 py-4 relative transition-colors',
          dragOver && 'bg-primary/5 ring-2 ring-inset ring-primary',
        )}
      >
        {/* Drag-over overlay */}
        {dragOver && (
          <div className="absolute inset-0 z-10 flex items-center justify-center pointer-events-none">
            <div className="flex flex-col items-center gap-2 text-primary">
              <Upload className="h-10 w-10" />
              <p className="text-sm font-semibold">Drop files to upload</p>
            </div>
          </div>
        )}

        {isLoading ? (
          <div className="space-y-2">
            {[1, 2, 3, 4, 5].map(i => (
              <Skeleton key={i} className="h-12 w-full rounded-lg" />
            ))}
          </div>
        ) : isEmpty ? (
          <div className="flex flex-col items-center justify-center h-full gap-4 text-center py-16">
            <div className="rounded-full bg-muted p-5">
              <FolderOpen className="h-10 w-10 text-muted-foreground" />
            </div>
            <div>
              <p className="font-medium text-sm">No files yet</p>
              <p className="text-xs text-muted-foreground mt-1">
                Upload files or drag and drop them here
              </p>
            </div>
            <Button
              variant="outline" size="sm" className="gap-1.5"
              onClick={() => uploadInputRef.current?.click()}
            >
              <Upload className="h-4 w-4" /> Upload files
            </Button>
          </div>
        ) : (
          <div className="space-y-4">
            {/* Folders section */}
            {folders.length > 0 && (
              <div className="space-y-2">
                <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                  Folders ({folders.length})
                </p>
                <div className="grid gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
                  {folders.map(folder => (
                    <FolderCard
                      key={folder.id}
                      folder={folder}
                      onOpen={navigateToFolder}
                      onRename={f => { setRenameFolderTarget(f); setRenameFolderName(f.name) }}
                      onDelete={setDeleteFolderTarget}
                    />
                  ))}
                </div>
              </div>
            )}

            {/* Files section */}
            {files.length > 0 && (
              <div className="space-y-2">
                {folders.length > 0 && <Separator />}
                <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
                  Files ({files.length})
                </p>
                <div className="grid gap-1.5 sm:grid-cols-2 lg:grid-cols-3">
                  {files.map(file => (
                    <FileCard
                      key={file.id}
                      file={file}
                      onSelect={setSelectedFileId}
                    />
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* File detail panel */}
      {selectedFileId && (
        <FileDetailPanel
          key={selectedFileId}
          fileId={selectedFileId}
          ws={ws}
          pk={pk}
          onClose={() => setSelectedFileId(null)}
        />
      )}

      {/* New Folder dialog */}
      <Dialog open={newFolderOpen} onOpenChange={setNewFolderOpen}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle>New folder</DialogTitle>
          </DialogHeader>
          <Input
            autoFocus
            placeholder="Folder name"
            value={newFolderName}
            onChange={e => setNewFolderName(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter') handleCreateFolder() }}
          />
          <DialogFooter>
            <Button variant="outline" size="sm" onClick={() => { setNewFolderOpen(false); setNewFolderName('') }}>Cancel</Button>
            <Button size="sm" onClick={handleCreateFolder} disabled={!newFolderName.trim()}>Create</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Rename Folder dialog */}
      <Dialog open={!!renameFolderTarget} onOpenChange={open => { if (!open) setRenameFolderTarget(null) }}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle>Rename folder</DialogTitle>
          </DialogHeader>
          <Input
            autoFocus
            value={renameFolderName}
            onChange={e => setRenameFolderName(e.target.value)}
            onKeyDown={e => { if (e.key === 'Enter') handleRenameFolder() }}
          />
          <DialogFooter>
            <Button variant="outline" size="sm" onClick={() => setRenameFolderTarget(null)}>Cancel</Button>
            <Button size="sm" onClick={handleRenameFolder} disabled={!renameFolderName.trim()}>Rename</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Delete Folder confirmation */}
      <Dialog open={!!deleteFolderTarget} onOpenChange={open => { if (!open) setDeleteFolderTarget(null) }}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle>Delete folder?</DialogTitle>
          </DialogHeader>
          <p className="text-sm text-muted-foreground">
            "{deleteFolderTarget?.name}" will be permanently deleted. The folder must be empty (no files or subfolders).
          </p>
          <DialogFooter>
            <Button variant="outline" size="sm" onClick={() => setDeleteFolderTarget(null)}>Cancel</Button>
            <Button variant="destructive" size="sm" onClick={handleDeleteFolder}>Delete</Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
