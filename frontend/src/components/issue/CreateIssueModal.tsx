import { useState, useRef } from 'react'
import { Loader2, Paperclip, X } from 'lucide-react'
import { useUiStore } from '@/stores/uiStore'
import { api } from '@/lib/api'
import { useCreateIssue } from '@/hooks/useIssues'
import { useIssueTypes, useProjectStatuses } from '@/hooks/useProject'
import { useWorkspaceMembers } from '@/hooks/useWorkspace'
import { useSprints } from '@/hooks/useSprint'
import { PriorityIcon } from './PriorityIcon'
import { IssueTypeIcon } from './IssueTypeIcon'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { Separator } from '@/components/ui/separator'

type Priority = 'none' | 'low' | 'medium' | 'high' | 'urgent'

const PRIORITIES: { value: Priority; label: string }[] = [
  { value: 'none', label: 'None' },
  { value: 'low', label: 'Low' },
  { value: 'medium', label: 'Medium' },
  { value: 'high', label: 'High' },
  { value: 'urgent', label: 'Urgent' },
]

export function CreateIssueModal() {
  const { modal, closeModal } = useUiStore()
  const open = modal.type === 'create-issue'
  const props = modal.props as {
    workspaceSlug?: string
    projectKey?: string
    parentId?: string
    parentKey?: string
    dueDate?: string
  } | undefined

  const ws = props?.workspaceSlug ?? ''
  const pk = props?.projectKey ?? ''

  const [title, setTitle] = useState('')
  const [description, setDescription] = useState('')
  const [priority, setPriority] = useState<Priority>('none')
  const [issueTypeId, setIssueTypeId] = useState<string>('')
  const [statusId, setStatusId] = useState<string>('')
  const [assigneeId, setAssigneeId] = useState<string>('')
  const [sprintId, setSprintId] = useState<string>('')
  const [estimatePoints, setEstimatePoints] = useState<string>('')
  const [dueDate, setDueDate] = useState<string>(props?.dueDate ?? '')
  const [showMore, setShowMore] = useState(!!props?.dueDate)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const [files, setFiles] = useState<File[]>([])

  const { data: issueTypes = [] } = useIssueTypes(ws || undefined, pk || undefined)
  const { data: statuses = [] } = useProjectStatuses(ws || undefined, pk || undefined)
  const { data: members = [] } = useWorkspaceMembers(ws || undefined)
  const { data: sprints = [] } = useSprints(ws, pk)
  const { mutateAsync: createIssue, isPending } = useCreateIssue(ws, pk)

  const activeSprints = sprints.filter(s => s.status !== 'completed')
  const defaultType = issueTypes.find(t => t.is_default) ?? issueTypes[0]
  const isSubItem = !!props?.parentId

  const resetForm = () => {
    setTitle('')
    setDescription('')
    setPriority('none')
    setIssueTypeId('')
    setStatusId('')
    setAssigneeId('')
    setSprintId('')
    setEstimatePoints('')
    setDueDate('')
    setFiles([])
    setShowMore(false)
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    const typeId = issueTypeId || defaultType?.id
    const effectiveAssigneeId = assigneeId === '__none' ? undefined : assigneeId || undefined
    const effectiveSprintId = sprintId === '__none' ? undefined : sprintId || undefined
    const created = await createIssue({
      title,
      issue_type_id: typeId || undefined,
      status_id: statusId || undefined,
      priority: priority === 'none' ? undefined : priority,
      description: description
        ? { type: 'doc', content: [{ type: 'paragraph', content: [{ type: 'text', text: description }] }] }
        : undefined,
      assignee_ids: effectiveAssigneeId ? [effectiveAssigneeId] : [],
      sprint_id: effectiveSprintId,
      estimate_points: estimatePoints ? Number(estimatePoints) : undefined,
      due_date: dueDate || undefined,
      parent_id: props?.parentId || undefined,
    })
    // Upload attachments after issue creation
    if (files.length > 0 && created?.key) {
      for (const file of files) {
        const form = new FormData()
        form.append('file', file)
        try {
          await api.upload(`/workspaces/${ws}/projects/${pk}/issues/${created.key}/attachments`, form)
        } catch {
          // Best-effort — don't block issue creation
        }
      }
    }
    resetForm()
    closeModal()
  }

  const handleOpenChange = (v: boolean) => {
    if (!v) { resetForm(); closeModal() }
  }

  const removeFile = (index: number) => setFiles(prev => prev.filter((_, i) => i !== index))

  // Filter issue types: show subtask types when creating sub-items, normal types otherwise
  const filteredTypes = issueTypes.filter(t => isSubItem ? t.is_subtask : !t.is_subtask)

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="max-w-lg max-h-[85vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>
            {isSubItem ? `Add sub-item to ${props?.parentKey}` : 'Create issue'}
            {!isSubItem && pk && (
              <span className="ml-2 text-sm font-normal text-muted-foreground">in {pk}</span>
            )}
          </DialogTitle>
        </DialogHeader>
        <form onSubmit={handleSubmit} className="space-y-4">
          {/* Row: Issue Type + Title */}
          <div className="flex gap-2">
            {filteredTypes.length > 0 && (
              <Select value={issueTypeId || defaultType?.id || ''} onValueChange={setIssueTypeId}>
                <SelectTrigger className="w-[130px] flex-shrink-0">
                  <SelectValue placeholder="Type" />
                </SelectTrigger>
                <SelectContent>
                  {filteredTypes.map(t => (
                    <SelectItem key={t.id} value={t.id}>
                      <span className="flex items-center gap-1.5">
                        <IssueTypeIcon name={t.name} icon={t.icon} color={t.color} />
                        {t.name}
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
            <Input
              placeholder="What needs to be done?"
              value={title}
              onChange={e => setTitle(e.target.value)}
              required
              autoFocus
              className="flex-1"
            />
          </div>

          {/* Description */}
          <Textarea
            placeholder="Add more details..."
            value={description}
            onChange={e => setDescription(e.target.value)}
            rows={3}
            className="resize-none"
          />

          {/* Row: Status + Priority */}
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <Label className="text-xs">Status</Label>
              <Select value={statusId} onValueChange={setStatusId}>
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue placeholder="Default" />
                </SelectTrigger>
                <SelectContent>
                  {statuses.map(s => (
                    <SelectItem key={s.id} value={s.id}>
                      <span className="flex items-center gap-1.5">
                        <span className="h-2 w-2 rounded-full flex-shrink-0" style={{ backgroundColor: s.color }} />
                        {s.name}
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-1.5">
              <Label className="text-xs">Priority</Label>
              <Select value={priority} onValueChange={v => setPriority(v as Priority)}>
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {PRIORITIES.map(p => (
                    <SelectItem key={p.value} value={p.value}>
                      <span className="flex items-center gap-1.5">
                        <PriorityIcon priority={p.value} className="h-3.5 w-3.5" />
                        {p.label}
                      </span>
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          {/* Row: Assignee + Sprint */}
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <Label className="text-xs">Assignee</Label>
              <Select value={assigneeId} onValueChange={setAssigneeId}>
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue placeholder="Unassigned" />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="__none">Unassigned</SelectItem>
                  {members.map(m => (
                    <SelectItem key={m.user_id} value={m.user_id}>
                      {m.display_name ?? m.email}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
            {!isSubItem && (
              <div className="space-y-1.5">
                <Label className="text-xs">Sprint</Label>
                <Select value={sprintId} onValueChange={setSprintId}>
                  <SelectTrigger className="h-8 text-xs">
                    <SelectValue placeholder="No sprint" />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="__none">No sprint</SelectItem>
                    {activeSprints.map(s => (
                      <SelectItem key={s.id} value={s.id}>{s.name}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}
          </div>

          {/* Toggle more fields */}
          {!showMore ? (
            <button
              type="button"
              className="text-xs text-muted-foreground hover:text-foreground"
              onClick={() => setShowMore(true)}
            >
              + More fields (estimate, due date, attachments)
            </button>
          ) : (
            <>
              <Separator />
              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1.5">
                  <Label className="text-xs">Story points</Label>
                  <Input
                    type="number" min="0" step="0.5" placeholder="0"
                    className="h-8 text-xs"
                    value={estimatePoints}
                    onChange={e => setEstimatePoints(e.target.value)}
                  />
                </div>
                <div className="space-y-1.5">
                  <Label className="text-xs">Due date</Label>
                  <Input
                    type="date" className="h-8 text-xs"
                    value={dueDate}
                    onChange={e => setDueDate(e.target.value)}
                  />
                </div>
              </div>

              {/* Attachments */}
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <Label className="text-xs">Attachments</Label>
                  <Button
                    type="button" variant="ghost" size="sm" className="h-5 text-xs gap-1 px-1"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Paperclip className="h-3 w-3" /> Add
                  </Button>
                </div>
                <input
                  ref={fileInputRef} type="file" multiple className="hidden"
                  onChange={e => {
                    setFiles(prev => [...prev, ...Array.from(e.target.files ?? [])])
                    e.target.value = ''
                  }}
                />
                {files.length > 0 && (
                  <div className="space-y-1">
                    {files.map((f, i) => (
                      <div key={i} className="flex items-center gap-2 text-xs text-muted-foreground px-2 py-1 bg-muted/50 rounded">
                        <Paperclip className="h-3 w-3 flex-shrink-0" />
                        <span className="flex-1 truncate">{f.name}</span>
                        <span className="flex-shrink-0">{(f.size / 1024).toFixed(0)} KB</span>
                        <button type="button" onClick={() => removeFile(i)}>
                          <X className="h-3 w-3 hover:text-destructive" />
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}

          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => handleOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={isPending || !title.trim()}>
              {isPending && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Create
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
