import { useState, useEffect, useRef } from 'react'
import { useParams, useNavigate, useSearchParams } from 'react-router-dom'
import {
  X, Paperclip, MessageSquare, Activity, Loader2, Trash2,
  UserPlus, Download, FileText, Image, Film,
  Plus, GitBranch, Eye, EyeOff, CheckSquare,
  Link2, Clock,
} from 'lucide-react'
import { toast } from 'sonner'
import { useIssue, useUpdateIssue, useAddAssignee, useRemoveAssignee, useActivity, useAttachments, useUploadAttachment, useDeleteAttachment, useChildIssues, useChecklists, useCreateChecklist, useAddChecklistItem, useUpdateChecklistItem, useDeleteChecklistItem, useDeleteChecklist, useIsWatching, useWatchIssue, useUnwatchIssue, useAddRelation, useRemoveRelation, useWorklogs, useLogWork } from '@/hooks/useIssues'
import { useComments, useCreateComment, useDeleteComment } from '@/hooks/useComments'
import { useProjectStatuses, useIssueTypes } from '@/hooks/useProject'
import { useWorkspaceMembers } from '@/hooks/useWorkspace'
import { useSprints } from '@/hooks/useSprint'
import { useCustomFields, useSetCustomFieldValue } from '@/hooks/useCustomFields'
import { Button } from '@/components/ui/button'
import { Textarea } from '@/components/ui/textarea'
import { Input } from '@/components/ui/input'
import { Checkbox } from '@/components/ui/checkbox'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { Separator } from '@/components/ui/separator'
import { useUiStore } from '@/stores/uiStore'
import { PriorityIcon } from './PriorityIcon'
import { IssueTypeIcon } from './IssueTypeIcon'
import { StatusBadge } from './StatusBadge'
import { cn, formatDate } from '@/lib/utils'
import type { ActivityEvent, Comment } from '@/types/issue'

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function extractText(doc: Record<string, unknown> | undefined): string {
  if (!doc) return ''
  try {
    const nodes = (doc.content as Array<Record<string, unknown>>) ?? []
    return nodes.map(node => {
      const content = (node.content as Array<Record<string, unknown>>) ?? []
      return content.map(c => (c.text as string) ?? '').join('')
    }).join('\n')
  } catch {
    return ''
  }
}

function wrapText(text: string): Record<string, unknown> {
  return {
    type: 'doc',
    content: text.split('\n').map(line => ({
      type: 'paragraph',
      content: line ? [{ type: 'text', text: line }] : [],
    })),
  }
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function fileIcon(mime: string) {
  if (mime.startsWith('image/')) return <Image className="h-4 w-4 text-blue-500" />
  if (mime.startsWith('video/')) return <Film className="h-4 w-4 text-purple-500" />
  return <FileText className="h-4 w-4 text-muted-foreground" />
}

const PRIORITIES = ['none', 'low', 'medium', 'high', 'urgent'] as const

// ---------------------------------------------------------------------------
// Small sub-components
// ---------------------------------------------------------------------------

function SidebarField({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="space-y-1.5">
      <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide">{label}</p>
      {children}
    </div>
  )
}

function ActivityItem({ event }: { event: ActivityEvent }) {
  const label = event.event_type.replace('field_changed:', '').replace(/_/g, ' ')
  const newVal = event.new_value
    ? typeof event.new_value === 'object'
      ? JSON.stringify(event.new_value)
      : String(event.new_value)
    : '—'
  return (
    <div className="flex gap-2 text-xs py-1.5">
      <Activity className="h-3.5 w-3.5 text-muted-foreground flex-shrink-0 mt-0.5" />
      <div className="flex-1 min-w-0">
        <span className="font-medium capitalize">{label}</span>
        {' changed to '}
        <span className="font-mono bg-muted px-1 rounded text-[11px] break-all">{newVal}</span>
        <span className="text-muted-foreground ml-2">{formatDate(event.created_at, 'MMM d, HH:mm')}</span>
      </div>
    </div>
  )
}

function CommentItem({
  comment,
  currentUserId,
  onDelete,
}: {
  comment: Comment
  currentUserId?: string
  onDelete: (id: string) => void
}) {
  const text = extractText(comment.body)
  return (
    <div className="flex gap-2 py-2 group">
      <div className="h-7 w-7 rounded-full bg-primary/10 flex items-center justify-center flex-shrink-0 text-xs font-semibold text-primary">
        {comment.author_email.charAt(0).toUpperCase()}
      </div>
      <div className="flex-1 min-w-0">
        <div className="flex items-baseline gap-2">
          <span className="text-xs font-semibold">{comment.author_email}</span>
          <span className="text-xs text-muted-foreground">{formatDate(comment.created_at, 'MMM d, HH:mm')}</span>
          {comment.author_id === currentUserId && (
            <button
              className="ml-auto opacity-0 group-hover:opacity-100 text-muted-foreground hover:text-destructive transition-opacity"
              onClick={() => onDelete(comment.id)}
            >
              <Trash2 className="h-3 w-3" />
            </button>
          )}
        </div>
        <p className="text-sm mt-0.5 whitespace-pre-wrap break-words">{text}</p>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// IssueDetailPanel
// ---------------------------------------------------------------------------

interface IssueDetailPanelProps {
  issueKey: string
  onClose: () => void
}

export function IssueDetailPanel({ issueKey, onClose }: IssueDetailPanelProps) {
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey: string }>()
  const ws = workspaceSlug!
  const pk = projectKey!

  // Queries
  const { data: issue, isLoading, isError } = useIssue(ws, pk, issueKey)
  const { data: statuses = [] } = useProjectStatuses(ws, pk)
  const { data: members = [] } = useWorkspaceMembers(ws)
  const { data: sprints = [] } = useSprints(ws, pk)
  const { data: comments = [] } = useComments(ws, pk, issueKey)
  const { data: activity = [] } = useActivity(ws, pk, issueKey)
  const { data: attachments = [] } = useAttachments(ws, pk, issueKey)
  const { data: childIssuesData } = useChildIssues(ws, pk, issueKey)
  const { data: issueTypes = [] } = useIssueTypes(ws, pk)
  const { data: checklists = [] } = useChecklists(ws, pk, issueKey)
  const { data: watchingData } = useIsWatching(ws, pk, issueKey)
  const { data: customFieldDefs = [] } = useCustomFields(ws, pk)
  const { openModal } = useUiStore()

  const childIssues = childIssuesData?.items ?? []

  // Mutations
  const { mutateAsync: updateIssue } = useUpdateIssue(ws, pk)
  const { mutate: addAssignee } = useAddAssignee(ws, pk)
  const { mutate: removeAssignee } = useRemoveAssignee(ws, pk)
  const { mutate: createComment } = useCreateComment(ws, pk, issueKey)
  const { mutate: deleteComment } = useDeleteComment(ws, pk, issueKey)
  const { mutate: uploadAttachment, isPending: uploading } = useUploadAttachment(ws, pk, issueKey)
  const { mutate: deleteAttachment } = useDeleteAttachment(ws, pk, issueKey)
  const { mutate: createChecklist } = useCreateChecklist(ws, pk, issueKey)
  const { mutate: addChecklistItem } = useAddChecklistItem(ws, pk, issueKey)
  const { mutate: updateChecklistItem } = useUpdateChecklistItem(ws, pk, issueKey)
  const { mutate: deleteChecklistItem } = useDeleteChecklistItem(ws, pk, issueKey)
  const { mutate: delChecklist } = useDeleteChecklist(ws, pk, issueKey)
  const { mutate: watchIssue } = useWatchIssue(ws, pk)
  const { mutate: unwatchIssue } = useUnwatchIssue(ws, pk)
  const { mutate: setCustomFieldValue } = useSetCustomFieldValue(ws, pk)
  const { mutateAsync: addRelation } = useAddRelation(ws, pk)
  const { mutate: removeRelation } = useRemoveRelation(ws, pk)
  const { data: worklogs = [] } = useWorklogs(ws, pk, issueKey)
  const { mutateAsync: logWork } = useLogWork(ws, pk, issueKey)

  // Local state
  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const [commentText, setCommentText] = useState('')
  const [assigneePopoverOpen, setAssigneePopoverOpen] = useState(false)
  const [memberSearch, setMemberSearch] = useState('')
  const [newChecklistTitle, setNewChecklistTitle] = useState('')
  const [newItemTexts, setNewItemTexts] = useState<Record<string, string>>({})
  const [relationTarget, setRelationTarget] = useState('')
  const [relationType, setRelationType] = useState('relates_to')
  const [showRelationForm, setShowRelationForm] = useState(false)
  const [logHours, setLogHours] = useState('')
  const [logDesc, setLogDesc] = useState('')
  const [logDate, setLogDate] = useState(() => new Date().toISOString().slice(0, 10))
  const fileInputRef = useRef<HTMLInputElement>(null)

  const isWatching = watchingData?.watching ?? false

  // Sync local state when issue loads
  useEffect(() => {
    if (issue) {
      setTitle(issue.title)
      setDescription(extractText(issue.description))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [issue?.id]) // only reset when switching issues

  // Close on Escape
  useEffect(() => {
    const handler = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [onClose])

  if (isLoading) {
    return (
      <>
        <div className="fixed inset-0 bg-black/20 z-40" onClick={onClose} />
        <div className="fixed inset-y-0 right-0 w-[720px] bg-background border-l shadow-2xl z-50 flex flex-col p-6 gap-4">
          <Skeleton className="h-8 w-48" />
          <Skeleton className="h-6 w-full" />
          <Skeleton className="h-40 w-full" />
        </div>
      </>
    )
  }

  if (isError || !issue) {
    return (
      <>
        <div className="fixed inset-0 bg-black/20 z-40" onClick={onClose} />
        <div className="fixed inset-y-0 right-0 w-[720px] bg-background border-l shadow-2xl z-50 flex flex-col items-center justify-center gap-3 text-center p-6">
          <p className="text-sm font-medium">Could not load issue</p>
          <p className="text-xs text-muted-foreground">{issueKey}</p>
          <button className="text-xs text-muted-foreground hover:text-foreground underline" onClick={onClose}>Close</button>
        </div>
      </>
    )
  }

  const patch = (data: Parameters<typeof updateIssue>[0]['data']) =>
    updateIssue({ issueKey, data }).catch(e => toast.error(e.message))

  const activeSprints = sprints.filter(s => s.status !== 'completed')
  const currentStatus = statuses.find(s => s.id === issue.status_id) ?? issue.status
  const assigneeIds = new Set(issue.assignees.map(a => a.user_id))
  const filteredMembers = members.filter(m =>
    !assigneeIds.has(m.user_id) &&
    (memberSearch === '' ||
      m.email.toLowerCase().includes(memberSearch.toLowerCase()) ||
      (m.display_name ?? '').toLowerCase().includes(memberSearch.toLowerCase()))
  )

  return (
    <>
      {/* Backdrop */}
      <div className="fixed inset-0 bg-black/20 z-40" onClick={onClose} />

      {/* Panel */}
      <div className="fixed inset-y-0 right-0 w-[720px] bg-background border-l shadow-2xl z-50 flex flex-col overflow-hidden">
        {/* ── Header ── */}
        <div className="flex items-center gap-3 px-5 py-3 border-b flex-shrink-0">
          <IssueTypeIcon name={issue.issue_type?.name} icon={issue.issue_type?.icon} color={issue.issue_type?.color} />
          <span className="text-xs font-mono font-semibold text-muted-foreground">{issue.key}</span>
          <div className="flex-1" />
          <button
            className={cn('text-muted-foreground hover:text-foreground transition-colors', isWatching && 'text-primary')}
            onClick={() => isWatching ? unwatchIssue(issueKey) : watchIssue(issueKey)}
            title={isWatching ? 'Stop watching' : 'Watch this issue'}
          >
            {isWatching ? <Eye className="h-4 w-4" /> : <EyeOff className="h-4 w-4" />}
          </button>
          <button className="text-muted-foreground hover:text-foreground" onClick={onClose}>
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* ── Body ── */}
        <div className="flex flex-1 min-h-0 overflow-hidden">
          {/* Left — main content */}
          <div className="flex-1 flex flex-col min-w-0 overflow-y-auto p-5 gap-4">
            {/* Title */}
            <input
              className="text-xl font-semibold w-full bg-transparent border-none outline-none focus:ring-0 placeholder:text-muted-foreground resize-none"
              value={title}
              onChange={e => setTitle(e.target.value)}
              onBlur={() => title.trim() && title !== issue.title && patch({ title: title.trim() })}
              placeholder="Issue title"
            />

            {/* Description */}
            <div className="space-y-1">
              <p className="text-xs font-medium text-muted-foreground">Description</p>
              <Textarea
                className="min-h-[120px] text-sm resize-none"
                placeholder="Add a description…"
                value={description}
                onChange={e => setDescription(e.target.value)}
                onBlur={() => {
                  const current = extractText(issue.description)
                  if (description !== current) patch({ description: wrapText(description) as Record<string, unknown> })
                }}
              />
            </div>

            {/* Attachments */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <p className="text-xs font-medium text-muted-foreground">Attachments</p>
                <Button
                  variant="ghost" size="sm" className="h-6 text-xs gap-1"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={uploading}
                >
                  {uploading ? <Loader2 className="h-3 w-3 animate-spin" /> : <Paperclip className="h-3 w-3" />}
                  Add file
                </Button>
              </div>
              <input
                ref={fileInputRef} type="file" multiple className="hidden"
                onChange={e => {
                  for (const file of Array.from(e.target.files ?? [])) {
                    uploadAttachment(file, {
                      onError: err => toast.error(`Upload failed: ${err.message}`),
                    })
                  }
                  e.target.value = ''
                }}
              />
              {attachments.length > 0 && (
                <div className="space-y-1">
                  {attachments.map(att => (
                    <div key={att.id} className="flex items-center gap-2 px-2 py-1.5 rounded-md hover:bg-muted/50 group text-sm">
                      {fileIcon(att.mime_type)}
                      <span className="flex-1 truncate text-xs">{att.filename}</span>
                      <span className="text-xs text-muted-foreground flex-shrink-0">{formatFileSize(att.size_bytes)}</span>
                      <a href={att.download_url} target="_blank" rel="noopener noreferrer"
                        className="opacity-0 group-hover:opacity-100 text-muted-foreground hover:text-foreground"
                      >
                        <Download className="h-3.5 w-3.5" />
                      </a>
                      <button
                        className="opacity-0 group-hover:opacity-100 text-muted-foreground hover:text-destructive"
                        onClick={() => deleteAttachment(att.id, { onError: e => toast.error(e.message) })}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Sub-items */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <p className="text-xs font-medium text-muted-foreground flex items-center gap-1">
                  <GitBranch className="h-3 w-3" /> Sub-items ({childIssues.length})
                </p>
                <Button
                  variant="ghost" size="sm" className="h-6 text-xs gap-1"
                  onClick={() => openModal('create-issue', {
                    workspaceSlug: ws,
                    projectKey: pk,
                    parentId: issue.id,
                    parentKey: issue.key,
                  })}
                >
                  <Plus className="h-3 w-3" /> Add
                </Button>
              </div>
              {childIssues.length > 0 && (
                <div className="space-y-0.5">
                  {childIssues.map(child => (
                    <button
                      key={child.id}
                      className="w-full flex items-center gap-2 px-2 py-1.5 rounded-md hover:bg-muted/50 text-left text-sm"
                      onClick={() => {
                        const next = new URLSearchParams(window.location.search)
                        next.set('issue', child.key)
                        window.history.pushState(null, '', `?${next.toString()}`)
                        window.dispatchEvent(new PopStateEvent('popstate'))
                      }}
                    >
                      <IssueTypeIcon name={child.issue_type?.name} icon={child.issue_type?.icon} color={child.issue_type?.color} />
                      <span className="text-xs font-mono text-muted-foreground">{child.key}</span>
                      <span className="flex-1 truncate text-xs">{child.title}</span>
                      {child.status && (
                        <StatusBadge name={child.status.name} color={child.status.color} category={child.status.category} />
                      )}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Dependencies/Relations */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <p className="text-xs font-medium text-muted-foreground flex items-center gap-1">
                  <Link2 className="h-3 w-3" /> Dependencies ({issue.relations?.length ?? 0})
                </p>
                <Button variant="ghost" size="sm" className="h-6 text-xs gap-1"
                  onClick={() => setShowRelationForm(!showRelationForm)}
                >
                  <Plus className="h-3 w-3" /> Add
                </Button>
              </div>
              {showRelationForm && (
                <div className="flex gap-1 items-end">
                  <select
                    className="text-xs border rounded px-1.5 py-1 bg-background h-7"
                    value={relationType}
                    onChange={e => setRelationType(e.target.value)}
                  >
                    <option value="blocks">Blocks</option>
                    <option value="blocked_by">Blocked by</option>
                    <option value="relates_to">Relates to</option>
                    <option value="duplicates">Duplicates</option>
                  </select>
                  <Input
                    className="h-7 text-xs flex-1"
                    placeholder="Issue key (e.g. ACME-5)"
                    value={relationTarget}
                    onChange={e => setRelationTarget(e.target.value)}
                    onKeyDown={async e => {
                      if (e.key === 'Enter' && relationTarget.trim()) {
                        await addRelation({ issueKey, targetKey: relationTarget.trim(), relationType })
                        setRelationTarget('')
                        setShowRelationForm(false)
                      }
                    }}
                  />
                </div>
              )}
              {(issue.relations ?? []).length > 0 && (
                <div className="space-y-0.5">
                  {(issue.relations ?? []).map(rel => (
                    <div key={rel.id} className="flex items-center gap-2 px-2 py-1 rounded hover:bg-muted/50 group text-xs">
                      <span className={cn(
                        'px-1.5 py-0.5 rounded text-[10px] font-medium',
                        rel.relation_type === 'blocks' ? 'bg-red-100 text-red-700' :
                        rel.relation_type === 'blocked_by' ? 'bg-orange-100 text-orange-700' :
                        rel.relation_type === 'duplicates' ? 'bg-purple-100 text-purple-700' :
                        'bg-muted text-muted-foreground',
                      )}>
                        {rel.relation_type.replace('_', ' ')}
                      </span>
                      <span className="font-mono text-muted-foreground">{rel.target_key}</span>
                      <span className="flex-1 truncate">{rel.target_title}</span>
                      <button
                        className="opacity-0 group-hover:opacity-100 text-muted-foreground hover:text-destructive"
                        onClick={() => removeRelation({ issueKey, relationId: rel.id })}
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Time Logging */}
            <div className="space-y-2">
              <p className="text-xs font-medium text-muted-foreground flex items-center gap-1">
                <Clock className="h-3 w-3" /> Time logged ({worklogs.length} entries)
              </p>
              <div className="space-y-2 rounded-md border p-2.5 bg-muted/30">
                <div className="grid grid-cols-2 gap-2">
                  <div className="space-y-1">
                    <label className="text-[10px] text-muted-foreground">Hours *</label>
                    <Input
                      className="h-7 text-xs"
                      type="number" min="0" step="0.25" placeholder="e.g. 2.5"
                      value={logHours}
                      onChange={e => setLogHours(e.target.value)}
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="text-[10px] text-muted-foreground">Date</label>
                    <Input
                      className="h-7 text-xs"
                      type="date"
                      value={logDate}
                      onChange={e => setLogDate(e.target.value)}
                    />
                  </div>
                </div>
                <div className="space-y-1">
                  <label className="text-[10px] text-muted-foreground">Description</label>
                  <Input
                    className="h-7 text-xs"
                    placeholder="What did you work on?"
                    value={logDesc}
                    onChange={e => setLogDesc(e.target.value)}
                    onKeyDown={async e => {
                      if (e.key === 'Enter' && logHours) {
                        await logWork({
                          duration_seconds: Math.round(Number(logHours) * 3600),
                          description: logDesc || undefined,
                          logged_at: logDate,
                        })
                        setLogHours('')
                        setLogDesc('')
                        setLogDate(new Date().toISOString().slice(0, 10))
                      }
                    }}
                  />
                </div>
                <Button
                  size="sm"
                  className="w-full h-7 text-xs"
                  disabled={!logHours || Number(logHours) <= 0}
                  onClick={async () => {
                    if (!logHours || Number(logHours) <= 0) return
                    await logWork({
                      duration_seconds: Math.round(Number(logHours) * 3600),
                      description: logDesc || undefined,
                      logged_at: logDate,
                    })
                    setLogHours('')
                    setLogDesc('')
                    setLogDate(new Date().toISOString().slice(0, 10))
                  }}
                >
                  Log time
                </Button>
              </div>
              {issue.time_logged != null && issue.time_logged > 0 && (
                <p className="text-xs text-muted-foreground">
                  Total: {(issue.time_logged / 3600).toFixed(1)}h logged
                </p>
              )}
            </div>

            {/* Checklists */}
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <p className="text-xs font-medium text-muted-foreground flex items-center gap-1">
                  <CheckSquare className="h-3 w-3" /> Checklists ({checklists.length})
                </p>
              </div>

              {checklists.map(cl => {
                const doneCount = cl.items.filter(i => i.checked).length
                const totalCount = cl.items.length
                return (
                  <div key={cl.id} className="border rounded-lg p-3 space-y-2">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold flex-1">{cl.title}</span>
                      {totalCount > 0 && (
                        <span className="text-xs text-muted-foreground">{doneCount}/{totalCount}</span>
                      )}
                      <button className="text-muted-foreground hover:text-destructive" onClick={() => delChecklist(cl.id)}>
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                    {totalCount > 0 && (
                      <div className="h-1 rounded-full bg-border overflow-hidden">
                        <div className="h-full bg-primary rounded-full transition-all" style={{ width: `${totalCount > 0 ? (doneCount / totalCount) * 100 : 0}%` }} />
                      </div>
                    )}
                    <div className="space-y-1">
                      {cl.items.map(item => (
                        <div key={item.id} className="flex items-center gap-2 group">
                          <Checkbox
                            checked={item.checked}
                            onCheckedChange={checked =>
                              updateChecklistItem({ checklistId: cl.id, itemId: item.id, data: { checked: !!checked } })
                            }
                          />
                          <span className={cn('text-xs flex-1', item.checked && 'line-through text-muted-foreground')}>
                            {item.text}
                          </span>
                          <button
                            className="opacity-0 group-hover:opacity-100 text-muted-foreground hover:text-destructive"
                            onClick={() => deleteChecklistItem({ checklistId: cl.id, itemId: item.id })}
                          >
                            <X className="h-3 w-3" />
                          </button>
                        </div>
                      ))}
                    </div>
                    {/* Add item */}
                    <div className="flex gap-1">
                      <Input
                        className="h-6 text-xs flex-1"
                        placeholder="Add item..."
                        value={newItemTexts[cl.id] ?? ''}
                        onChange={e => setNewItemTexts(prev => ({ ...prev, [cl.id]: e.target.value }))}
                        onKeyDown={e => {
                          if (e.key === 'Enter' && (newItemTexts[cl.id] ?? '').trim()) {
                            addChecklistItem({ checklistId: cl.id, text: newItemTexts[cl.id].trim() })
                            setNewItemTexts(prev => ({ ...prev, [cl.id]: '' }))
                          }
                        }}
                      />
                    </div>
                  </div>
                )
              })}

              {/* Add checklist */}
              <div className="flex gap-1">
                <Input
                  className="h-6 text-xs flex-1"
                  placeholder="New checklist title..."
                  value={newChecklistTitle}
                  onChange={e => setNewChecklistTitle(e.target.value)}
                  onKeyDown={e => {
                    if (e.key === 'Enter' && newChecklistTitle.trim()) {
                      createChecklist({ title: newChecklistTitle.trim() })
                      setNewChecklistTitle('')
                    }
                  }}
                />
                <Button
                  variant="ghost" size="sm" className="h-6 text-xs px-2"
                  disabled={!newChecklistTitle.trim()}
                  onClick={() => {
                    if (newChecklistTitle.trim()) {
                      createChecklist({ title: newChecklistTitle.trim() })
                      setNewChecklistTitle('')
                    }
                  }}
                >
                  <Plus className="h-3 w-3" />
                </Button>
              </div>
            </div>

            <Separator />

            {/* Tabs: Comments / Activity */}
            <Tabs defaultValue="comments" className="flex-1 flex flex-col min-h-0">
              <TabsList className="w-fit">
                <TabsTrigger value="comments" className="gap-1.5 text-xs">
                  <MessageSquare className="h-3.5 w-3.5" /> Comments ({comments.length})
                </TabsTrigger>
                <TabsTrigger value="activity" className="gap-1.5 text-xs">
                  <Activity className="h-3.5 w-3.5" /> Activity ({activity.length})
                </TabsTrigger>
              </TabsList>

              <TabsContent value="comments" className="flex-1 flex flex-col gap-3 mt-3">
                {/* Comment input */}
                <div className="space-y-2">
                  <Textarea
                    placeholder="Add a comment…"
                    value={commentText}
                    onChange={e => setCommentText(e.target.value)}
                    className="text-sm min-h-[80px] resize-none"
                    onKeyDown={e => {
                      if (e.key === 'Enter' && (e.metaKey || e.ctrlKey) && commentText.trim()) {
                        createComment(wrapText(commentText))
                        setCommentText('')
                      }
                    }}
                  />
                  <Button
                    size="sm" className="h-7 text-xs"
                    disabled={!commentText.trim()}
                    onClick={() => {
                      if (!commentText.trim()) return
                      createComment(wrapText(commentText))
                      setCommentText('')
                    }}
                  >
                    Comment
                  </Button>
                </div>
                <div className="divide-y divide-border/50">
                  {comments.map(c => (
                    <CommentItem
                      key={c.id}
                      comment={c}
                      onDelete={id => deleteComment(id, { onError: e => toast.error(e.message) })}
                    />
                  ))}
                  {comments.length === 0 && (
                    <p className="text-xs text-muted-foreground py-4 text-center">No comments yet.</p>
                  )}
                </div>
              </TabsContent>

              <TabsContent value="activity" className="mt-3">
                <div className="divide-y divide-border/30">
                  {activity.map(ev => <ActivityItem key={ev.id} event={ev} />)}
                  {activity.length === 0 && (
                    <p className="text-xs text-muted-foreground py-4 text-center">No activity yet.</p>
                  )}
                </div>
              </TabsContent>
            </Tabs>
          </div>

          {/* Right — sidebar */}
          <div className="w-56 flex-shrink-0 border-l bg-muted/20 overflow-y-auto p-4 space-y-5">
            {/* Issue Type */}
            {issueTypes.length > 0 && (
              <SidebarField label="Type">
                <select
                  className="w-full text-xs border rounded-md px-2 py-1.5 bg-background"
                  value={issue.issue_type_id ?? ''}
                  onChange={e => patch({ issue_type_id: e.target.value || undefined })}
                >
                  <option value="">None</option>
                  {issueTypes.map(t => (
                    <option key={t.id} value={t.id}>{t.name}</option>
                  ))}
                </select>
              </SidebarField>
            )}

            {/* Status */}
            <SidebarField label="Status">
              <div className="flex flex-wrap gap-1">
                {statuses.map(s => (
                  <button
                    key={s.id}
                    onClick={() => patch({ status_id: s.id })}
                    className={cn(
                      'inline-flex items-center gap-1.5 px-2 py-1 rounded-md text-xs font-medium border transition-colors',
                      s.id === issue.status_id
                        ? 'border-transparent text-white'
                        : 'border-border bg-background hover:bg-muted text-muted-foreground',
                    )}
                    style={s.id === issue.status_id ? { backgroundColor: s.color } : undefined}
                  >
                    <span
                      className="h-1.5 w-1.5 rounded-full flex-shrink-0"
                      style={{ backgroundColor: s.id === issue.status_id ? 'white' : s.color }}
                    />
                    {s.name}
                  </button>
                ))}
                {statuses.length === 0 && currentStatus && (
                  <span className="text-xs text-muted-foreground">{(currentStatus as {name:string}).name}</span>
                )}
              </div>
            </SidebarField>

            {/* Priority */}
            <SidebarField label="Priority">
              <div className="flex gap-1 flex-wrap">
                {PRIORITIES.map(p => (
                  <button
                    key={p}
                    onClick={() => patch({ priority: p })}
                    className={cn(
                      'inline-flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium border transition-colors capitalize',
                      p === issue.priority
                        ? 'border-primary bg-primary/10 text-primary'
                        : 'border-border bg-background hover:bg-muted text-muted-foreground',
                    )}
                  >
                    <PriorityIcon priority={p} className="h-3 w-3" />
                    {p}
                  </button>
                ))}
              </div>
            </SidebarField>

            {/* Assignees */}
            <SidebarField label="Assignees">
              <div className="space-y-1">
                {issue.assignees.map(a => (
                  <div key={a.user_id} className="flex items-center gap-2 group">
                    <div className="h-6 w-6 rounded-full bg-primary/10 flex items-center justify-center text-xs font-semibold text-primary flex-shrink-0">
                      {(a.display_name ?? a.email).charAt(0).toUpperCase()}
                    </div>
                    <span className="text-xs flex-1 truncate">{a.display_name ?? a.email}</span>
                    <button
                      className="opacity-0 group-hover:opacity-100 text-muted-foreground hover:text-destructive"
                      onClick={() => removeAssignee({ issueKey, userId: a.user_id })}
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ))}
                <Popover open={assigneePopoverOpen} onOpenChange={setAssigneePopoverOpen}>
                  <PopoverTrigger asChild>
                    <Button variant="ghost" size="sm" className="h-6 text-xs gap-1 w-full justify-start px-1">
                      <UserPlus className="h-3 w-3" /> Add assignee
                    </Button>
                  </PopoverTrigger>
                  <PopoverContent className="w-52 p-2" align="start">
                    <Input
                      placeholder="Search members…"
                      className="h-7 text-xs mb-2"
                      value={memberSearch}
                      onChange={e => setMemberSearch(e.target.value)}
                      autoFocus
                    />
                    <div className="max-h-48 overflow-y-auto space-y-0.5">
                      {filteredMembers.length === 0 && (
                        <p className="text-xs text-muted-foreground text-center py-2">No members found</p>
                      )}
                      {filteredMembers.map(m => (
                        <button
                          key={m.user_id}
                          className="w-full flex items-center gap-2 px-2 py-1.5 rounded hover:bg-muted text-left"
                          onClick={() => {
                            addAssignee({ issueKey, userId: m.user_id })
                            setAssigneePopoverOpen(false)
                            setMemberSearch('')
                          }}
                        >
                          <div className="h-5 w-5 rounded-full bg-primary/10 flex items-center justify-center text-xs font-semibold text-primary flex-shrink-0">
                            {(m.display_name ?? m.email).charAt(0).toUpperCase()}
                          </div>
                          <span className="text-xs truncate">{m.display_name ?? m.email}</span>
                        </button>
                      ))}
                    </div>
                  </PopoverContent>
                </Popover>
              </div>
            </SidebarField>

            {/* Sprint */}
            <SidebarField label="Sprint">
              <select
                className="w-full text-xs border rounded-md px-2 py-1.5 bg-background"
                value={issue.sprint_id ?? ''}
                onChange={e => patch({ sprint_id: e.target.value || null })}
              >
                <option value="">No sprint</option>
                {activeSprints.map(s => (
                  <option key={s.id} value={s.id}>{s.name}</option>
                ))}
              </select>
            </SidebarField>

            {/* Due date */}
            <SidebarField label="Due date">
              <Input
                type="date"
                className="h-7 text-xs"
                value={issue.due_date ?? ''}
                onChange={e => patch({ due_date: e.target.value || undefined })}
              />
            </SidebarField>

            {/* Estimate */}
            <SidebarField label="Story points">
              <Input
                type="number"
                min="0"
                className="h-7 text-xs"
                placeholder="0"
                defaultValue={issue.estimate_points ?? ''}
                onBlur={e => {
                  const val = e.target.value === '' ? undefined : Number(e.target.value)
                  if (val !== issue.estimate_points) patch({ estimate_points: val })
                }}
              />
            </SidebarField>

            {/* Time estimate */}
            <SidebarField label="Time estimate (h)">
              <Input
                type="number"
                min="0"
                step="0.5"
                className="h-7 text-xs"
                placeholder="0"
                defaultValue={issue.estimate_time != null ? Math.round(issue.estimate_time / 3600) : ''}
                onBlur={e => {
                  const hours = e.target.value === '' ? undefined : Number(e.target.value)
                  const secs = hours != null ? Math.round(hours * 3600) : undefined
                  if (secs !== issue.estimate_time) patch({ estimate_time: secs })
                }}
              />
            </SidebarField>

            {/* Custom fields */}
            {customFieldDefs.length > 0 && (
              <>
                {customFieldDefs.map(cf => {
                  const rawValue = (issue as { custom_fields?: Record<string, unknown> }).custom_fields?.[cf.id]
                  return (
                    <SidebarField key={cf.id} label={cf.name}>
                      {cf.field_type === 'text' && (
                        <Input
                          className="h-7 text-xs"
                          defaultValue={(rawValue as string | undefined) ?? ''}
                          placeholder="—"
                          onBlur={e => {
                            const val = e.target.value || null
                            if (val !== (rawValue ?? null)) {
                              setCustomFieldValue({ issueKey, fieldId: cf.id, value: val })
                            }
                          }}
                        />
                      )}
                      {cf.field_type === 'number' && (
                        <Input
                          type="number"
                          className="h-7 text-xs"
                          defaultValue={(rawValue as number | undefined) ?? ''}
                          placeholder="—"
                          onBlur={e => {
                            const val = e.target.value === '' ? null : Number(e.target.value)
                            if (val !== (rawValue ?? null)) {
                              setCustomFieldValue({ issueKey, fieldId: cf.id, value: val })
                            }
                          }}
                        />
                      )}
                      {cf.field_type === 'date' && (
                        <Input
                          type="date"
                          className="h-7 text-xs"
                          defaultValue={(rawValue as string | undefined) ?? ''}
                          onChange={e => {
                            setCustomFieldValue({ issueKey, fieldId: cf.id, value: e.target.value || null })
                          }}
                        />
                      )}
                      {cf.field_type === 'select' && (
                        <select
                          className="w-full text-xs border rounded-md px-2 py-1.5 bg-background"
                          value={(rawValue as string | undefined) ?? ''}
                          onChange={e => {
                            setCustomFieldValue({ issueKey, fieldId: cf.id, value: e.target.value || null })
                          }}
                        >
                          <option value="">—</option>
                          {((cf.config?.options as string[] | undefined) ?? []).map(opt => (
                            <option key={opt} value={opt}>{opt}</option>
                          ))}
                        </select>
                      )}
                      {cf.field_type === 'user' && (
                        <select
                          className="w-full text-xs border rounded-md px-2 py-1.5 bg-background"
                          value={(rawValue as string | undefined) ?? ''}
                          onChange={e => {
                            setCustomFieldValue({ issueKey, fieldId: cf.id, value: e.target.value || null })
                          }}
                        >
                          <option value="">—</option>
                          {members.map(m => (
                            <option key={m.user_id} value={m.user_id}>
                              {m.display_name ?? m.email}
                            </option>
                          ))}
                        </select>
                      )}
                    </SidebarField>
                  )
                })}
              </>
            )}

            {/* Bug fields — show when issue type is Bug */}
            {issue.issue_type?.name?.toLowerCase() === 'bug' && (
              <>
                <SidebarField label="Severity">
                  <select
                    className="w-full text-xs border rounded-md px-2 py-1.5 bg-background"
                    value={issue.severity ?? 'none'}
                    onChange={e => patch({ severity: e.target.value })}
                  >
                    {['none', 'critical', 'major', 'minor', 'trivial'].map(s => (
                      <option key={s} value={s}>{s}</option>
                    ))}
                  </select>
                </SidebarField>
                <SidebarField label="Triage status">
                  <select
                    className="w-full text-xs border rounded-md px-2 py-1.5 bg-background"
                    value={issue.triage_status ?? 'untriaged'}
                    onChange={e => patch({ triage_status: e.target.value })}
                  >
                    {['untriaged', 'needs_info', 'confirmed', 'wont_fix', 'deferred'].map(s => (
                      <option key={s} value={s}>{s.replace('_', ' ')}</option>
                    ))}
                  </select>
                </SidebarField>
                <SidebarField label="Environment">
                  <Input
                    className="h-7 text-xs"
                    placeholder="e.g. Production, Staging"
                    defaultValue={issue.environment ?? ''}
                    onBlur={e => {
                      const val = e.target.value.trim() || undefined
                      if (val !== (issue.environment ?? undefined)) patch({ environment: val })
                    }}
                  />
                </SidebarField>
                <SidebarField label="Affected version">
                  <Input
                    className="h-7 text-xs"
                    placeholder="e.g. 2.1.0"
                    defaultValue={issue.affected_version ?? ''}
                    onBlur={e => {
                      const val = e.target.value.trim() || undefined
                      if (val !== (issue.affected_version ?? undefined)) patch({ affected_version: val })
                    }}
                  />
                </SidebarField>
              </>
            )}

            {/* Dates */}
            <SidebarField label="Created">
              <p className="text-xs text-muted-foreground">{formatDate(issue.created_at, 'MMM d, yyyy')}</p>
            </SidebarField>
            {issue.updated_at && (
              <SidebarField label="Updated">
                <p className="text-xs text-muted-foreground">{formatDate(issue.updated_at, 'MMM d, yyyy')}</p>
              </SidebarField>
            )}
          </div>
        </div>
      </div>
    </>
  )
}

// ---------------------------------------------------------------------------
// Container — reads ?issue= from URL
// ---------------------------------------------------------------------------

export function IssueDetailPanelContainer() {
  const [searchParams] = useSearchParams()
  const navigate = useNavigate()
  const { projectKey } = useParams<{ projectKey?: string }>()
  const issueKey = searchParams.get('issue')

  // Only render when we're inside a project route (have a projectKey)
  if (!issueKey || !projectKey) return null

  const handleClose = () => {
    const next = new URLSearchParams(searchParams)
    next.delete('issue')
    navigate({ search: next.toString() }, { replace: true })
  }

  return <IssueDetailPanel issueKey={issueKey} onClose={handleClose} />
}
