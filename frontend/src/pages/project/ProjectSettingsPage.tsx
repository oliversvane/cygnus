import { useState, useEffect, useRef } from 'react'
import { useParams } from 'react-router-dom'
import { useIssueTypes, useCreateIssueType, useUpdateIssueType, useDeleteIssueType, useProject, useUpdateProject, useWorkflowStatuses, useCreateWorkflowStatus, useUpdateWorkflowStatus, useDeleteWorkflowStatus, useWorkflowTransitions, useCreateTransition, useDeleteTransition } from '@/hooks/useProject'
import { ALL_PROJECT_VIEWS } from '@/types/project'
import type { ProjectView } from '@/types/project'
import { Checkbox } from '@/components/ui/checkbox'
import { useLabels, useCreateLabel, useUpdateLabel, useDeleteLabel } from '@/hooks/useLabels'
import {
  useCustomFields,
  useCreateCustomField,
  useUpdateCustomField,
  useDeleteCustomField,
} from '@/hooks/useCustomFields'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { IssueTypeIcon } from '@/components/issue/IssueTypeIcon'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import { Plus, Pencil, Trash2 } from 'lucide-react'
import { cn } from '@/lib/utils'
import type { IssueType, WorkflowStatus } from '@/hooks/useProject'
import type { CustomFieldDefinition } from '@/hooks/useCustomFields'

// ---------------------------------------------------------------------------
// Field type options
// ---------------------------------------------------------------------------

const FIELD_TYPES = [
  { value: 'text', label: 'Text' },
  { value: 'number', label: 'Number' },
  { value: 'select', label: 'Single select' },
  { value: 'multi_select', label: 'Multi-select' },
  { value: 'date', label: 'Date' },
  { value: 'user', label: 'User' },
] as const

// ---------------------------------------------------------------------------
// Custom Field Form Dialog
// ---------------------------------------------------------------------------

function CustomFieldFormDialog({
  open,
  onClose,
  initial,
  onSave,
}: {
  open: boolean
  onClose: () => void
  initial?: Partial<CustomFieldDefinition>
  onSave: (data: {
    name: string
    field_type: string
    config?: Record<string, unknown>
    position?: number
  }) => Promise<unknown>
}) {
  const [name, setName] = useState(initial?.name ?? '')
  const [fieldType, setFieldType] = useState<string>(initial?.field_type ?? 'text')
  const [optionsStr, setOptionsStr] = useState(
    () => ((initial?.config?.options as string[] | undefined) ?? []).join(', '),
  )
  const [loading, setLoading] = useState(false)

  const isSelectType = fieldType === 'select' || fieldType === 'multi_select'

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    try {
      const config: Record<string, unknown> | undefined = isSelectType
        ? { options: optionsStr.split(',').map(s => s.trim()).filter(Boolean) }
        : undefined
      await onSave({ name: name.trim(), field_type: fieldType, config })
      onClose()
    } finally {
      setLoading(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={v => !v && onClose()}>
      <DialogContent className="max-w-sm">
        <DialogHeader>
          <DialogTitle>{initial?.id ? 'Edit custom field' : 'New custom field'}</DialogTitle>
        </DialogHeader>
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-2">
            <Label>Name *</Label>
            <Input
              value={name}
              onChange={e => setName(e.target.value)}
              required
              autoFocus
              placeholder="e.g. Team, Customer, Release"
            />
          </div>
          {!initial?.id && (
            <div className="space-y-2">
              <Label>Type</Label>
              <select
                className="w-full text-sm border rounded-md px-2 py-1.5 bg-background"
                value={fieldType}
                onChange={e => setFieldType(e.target.value)}
              >
                {FIELD_TYPES.map(t => (
                  <option key={t.value} value={t.value}>{t.label}</option>
                ))}
              </select>
            </div>
          )}
          {isSelectType && (
            <div className="space-y-2">
              <Label>Options (comma-separated)</Label>
              <Input
                value={optionsStr}
                onChange={e => setOptionsStr(e.target.value)}
                placeholder="e.g. Frontend, Backend, Design"
              />
            </div>
          )}
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
            <Button type="submit" disabled={loading || !name.trim()}>Save</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

// ---------------------------------------------------------------------------
// Issue Type Form Dialog
// ---------------------------------------------------------------------------

function IssueTypeFormDialog({
  open,
  onClose,
  initial,
  onSave,
}: {
  open: boolean
  onClose: () => void
  initial?: Partial<IssueType>
  onSave: (data: { name: string; icon?: string; color?: string; is_subtask?: boolean }) => Promise<unknown>
}) {
  const [name, setName] = useState(initial?.name ?? '')
  const [icon, setIcon] = useState(initial?.icon ?? '')
  const [color, setColor] = useState(initial?.color ?? '#3b82f6')
  const [isSubtask, setIsSubtask] = useState(initial?.is_subtask ?? false)
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    try {
      await onSave({ name, icon: icon || undefined, color, is_subtask: isSubtask })
      onClose()
    } finally {
      setLoading(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={v => !v && onClose()}>
      <DialogContent className="max-w-sm">
        <DialogHeader>
          <DialogTitle>{initial?.id ? 'Edit issue type' : 'New issue type'}</DialogTitle>
        </DialogHeader>
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-2">
            <Label>Name *</Label>
            <Input value={name} onChange={e => setName(e.target.value)} required autoFocus placeholder="e.g. Bug, Feature, Task" />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-2">
              <Label>Icon (emoji or short)</Label>
              <Input value={icon} onChange={e => setIcon(e.target.value)} placeholder="e.g. bug" />
            </div>
            <div className="space-y-2">
              <Label>Color</Label>
              <div className="flex gap-2 items-center">
                <input type="color" value={color} onChange={e => setColor(e.target.value)} className="h-8 w-10 rounded border cursor-pointer" />
                <Input value={color} onChange={e => setColor(e.target.value)} className="flex-1" />
              </div>
            </div>
          </div>
          <label className="flex items-center gap-2 text-sm cursor-pointer">
            <input type="checkbox" checked={isSubtask} onChange={e => setIsSubtask(e.target.checked)} className="rounded" />
            This is a sub-task type (used for child items)
          </label>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
            <Button type="submit" disabled={loading || !name.trim()}>Save</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

// ---------------------------------------------------------------------------
// ProjectSettingsPage
// ---------------------------------------------------------------------------

export function ProjectSettingsPage() {
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey: string }>()
  const ws = workspaceSlug!
  const pk = projectKey!

  const { data: project } = useProject(ws, pk)
  const { mutateAsync: updateProject } = useUpdateProject(ws, pk)
  const { data: issueTypes, isLoading } = useIssueTypes(ws, pk)
  const { mutateAsync: createType } = useCreateIssueType(ws, pk)
  const { mutateAsync: updateType } = useUpdateIssueType(ws, pk)
  const { mutate: deleteType } = useDeleteIssueType(ws, pk)

  const { data: labels = [] } = useLabels(ws, project?.id)
  const { mutateAsync: createLabel } = useCreateLabel(ws)
  const { mutateAsync: updateLabel } = useUpdateLabel(ws)
  const { mutate: deleteLabel } = useDeleteLabel(ws)

  const { data: customFields = [] } = useCustomFields(ws, pk)
  const { mutateAsync: createCustomField } = useCreateCustomField(ws, pk)
  const { mutateAsync: updateCustomField } = useUpdateCustomField(ws, pk)
  const { mutate: deleteCustomField } = useDeleteCustomField(ws, pk)

  const { data: workflowStatuses = [] } = useWorkflowStatuses(ws, pk)
  const { mutateAsync: createWorkflowStatus } = useCreateWorkflowStatus(ws, pk)
  const { mutateAsync: updateWorkflowStatus } = useUpdateWorkflowStatus(ws, pk)
  const { mutate: deleteWorkflowStatus } = useDeleteWorkflowStatus(ws, pk)

  const { data: transitions = [] } = useWorkflowTransitions(ws, pk)
  const { mutateAsync: createTransition } = useCreateTransition(ws, pk)
  const { mutate: deleteTransition } = useDeleteTransition(ws, pk)

  const [newStatusName, setNewStatusName] = useState('')
  const [newStatusColor, setNewStatusColor] = useState('#6B7280')
  const [newStatusCategory, setNewStatusCategory] = useState<WorkflowStatus['category']>('todo')
  const [editingStatusId, setEditingStatusId] = useState<string | null>(null)
  const [editingStatusName, setEditingStatusName] = useState('')

  const [transitionFrom, setTransitionFrom] = useState<string>('__any__')
  const [transitionTo, setTransitionTo] = useState<string>('')

  const [createOpen, setCreateOpen] = useState(false)
  const [editing, setEditing] = useState<IssueType | null>(null)
  const [newLabelName, setNewLabelName] = useState('')
  const [newLabelColor, setNewLabelColor] = useState('#6B7280')
  const [editingLabel, setEditingLabel] = useState<{ id: string; name: string; color: string } | null>(null)
  const [cfCreateOpen, setCfCreateOpen] = useState(false)
  const [editingCf, setEditingCf] = useState<CustomFieldDefinition | null>(null)

  // Enabled views — local state synced from server, saved on change
  const allViewKeys = ALL_PROJECT_VIEWS.map(v => v.key)
  const serverEnabledViews: ProjectView[] = project?.settings?.enabled_views ?? allViewKeys
  const [enabledViews, setEnabledViews] = useState<ProjectView[]>(serverEnabledViews)
  const viewsSynced = useRef(false)

  // Sync from server once project loads
  useEffect(() => {
    if (project && !viewsSynced.current) {
      setEnabledViews(project.settings?.enabled_views ?? allViewKeys)
      viewsSynced.current = true
    }
  }, [project]) // eslint-disable-line react-hooks/exhaustive-deps

  const toggleView = (viewKey: ProjectView, checked: boolean) => {
    const next = checked
      ? [...enabledViews, viewKey]
      : enabledViews.filter(v => v !== viewKey)
    setEnabledViews(next)
    updateProject({ settings: { ...project?.settings, enabled_views: next } })
  }

  if (isLoading) {
    return (
      <div className="p-6 max-w-2xl mx-auto space-y-4">
        <Skeleton className="h-8 w-48" />
        <Skeleton className="h-40 w-full" />
      </div>
    )
  }

  const types = issueTypes ?? []
  const normalTypes = types.filter(t => !t.is_subtask)
  const subtaskTypes = types.filter(t => t.is_subtask)

  return (
    <div className="p-6 max-w-2xl mx-auto space-y-8">
      <div>
        <h1 className="text-2xl font-bold">Project Settings</h1>
        <p className="text-sm text-muted-foreground mt-1">{pk}</p>
      </div>

      {/* Project Dates */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Project Timeline</h2>
          <p className="text-xs text-muted-foreground">Set the planned start and end dates for this project.</p>
        </div>
        <div className="grid grid-cols-2 gap-3">
          <div className="space-y-1.5">
            <Label className="text-xs">Start date</Label>
            <Input
              type="date"
              className="h-8 text-xs"
              value={project?.start_date ?? ''}
              onChange={e => updateProject({ start_date: e.target.value || undefined })}
            />
          </div>
          <div className="space-y-1.5">
            <Label className="text-xs">End date</Label>
            <Input
              type="date"
              className="h-8 text-xs"
              value={project?.end_date ?? ''}
              onChange={e => updateProject({ end_date: e.target.value || undefined })}
            />
          </div>
        </div>
      </section>

      {/* Enabled Views */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Enabled Views</h2>
          <p className="text-xs text-muted-foreground">Choose which views are available in this project's sidebar.</p>
        </div>
        <div className="grid grid-cols-2 gap-2">
          {ALL_PROJECT_VIEWS.map(view => {
            const isEnabled = enabledViews.includes(view.key)
            return (
              <label
                key={view.key}
                className={cn(
                  'flex items-center gap-3 rounded-lg border px-4 py-3 cursor-pointer transition-colors',
                  isEnabled ? 'border-primary/30 bg-primary/5' : 'border-border hover:bg-muted/50',
                )}
              >
                <Checkbox
                  checked={isEnabled}
                  onCheckedChange={checked => toggleView(view.key, !!checked)}
                />
                <span className="text-sm font-medium">{view.label}</span>
              </label>
            )
          })}
        </div>
        <p className="text-xs text-muted-foreground">Settings is always available. Disabled views are hidden from the sidebar but their data is preserved.</p>
      </section>

      {/* Workflow / Statuses */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Workflow / Statuses</h2>
          <p className="text-xs text-muted-foreground">Define the statuses and allowed transitions for this project's workflow.</p>
        </div>

        {/* Add status form */}
        <div className="flex gap-2 items-end flex-wrap">
          <div className="flex-1 min-w-32 space-y-1">
            <Label className="text-xs">Name</Label>
            <Input
              className="h-8 text-xs"
              placeholder="e.g. In Review, Blocked"
              value={newStatusName}
              onChange={e => setNewStatusName(e.target.value)}
            />
          </div>
          <div className="space-y-1">
            <Label className="text-xs">Color</Label>
            <input
              type="color"
              value={newStatusColor}
              onChange={e => setNewStatusColor(e.target.value)}
              className="h-8 w-10 rounded border cursor-pointer"
            />
          </div>
          <div className="space-y-1">
            <Label className="text-xs">Category</Label>
            <select
              className="h-8 text-xs border rounded-md px-2 bg-background"
              value={newStatusCategory}
              onChange={e => setNewStatusCategory(e.target.value as WorkflowStatus['category'])}
            >
              <option value="todo">Todo</option>
              <option value="in_progress">In progress</option>
              <option value="done">Done</option>
              <option value="cancelled">Cancelled</option>
            </select>
          </div>
          <Button
            size="sm"
            className="h-8"
            disabled={!newStatusName.trim()}
            onClick={async () => {
              await createWorkflowStatus({ name: newStatusName.trim(), color: newStatusColor, category: newStatusCategory })
              setNewStatusName('')
              setNewStatusColor('#6B7280')
              setNewStatusCategory('todo')
            }}
          >
            <Plus className="h-3.5 w-3.5 mr-1" /> Add status
          </Button>
        </div>

        {/* Status list */}
        {workflowStatuses.length > 0 ? (
          <div className="border rounded-lg divide-y">
            {workflowStatuses.map(s => (
              <div key={s.id} className="flex items-center gap-3 px-4 py-2.5 group">
                <span className="h-3.5 w-3.5 rounded-full flex-shrink-0" style={{ backgroundColor: s.color }} />
                {editingStatusId === s.id ? (
                  <div className="flex-1 flex gap-2 items-center">
                    <Input
                      className="h-7 text-xs flex-1"
                      value={editingStatusName}
                      autoFocus
                      onChange={e => setEditingStatusName(e.target.value)}
                      onKeyDown={async e => {
                        if (e.key === 'Enter') {
                          await updateWorkflowStatus({ statusId: s.id, data: { name: editingStatusName } })
                          setEditingStatusId(null)
                        } else if (e.key === 'Escape') {
                          setEditingStatusId(null)
                        }
                      }}
                    />
                    <Button size="sm" className="h-7 text-xs" onClick={async () => {
                      await updateWorkflowStatus({ statusId: s.id, data: { name: editingStatusName } })
                      setEditingStatusId(null)
                    }}>Save</Button>
                    <Button size="sm" variant="ghost" className="h-7 text-xs" onClick={() => setEditingStatusId(null)}>Cancel</Button>
                  </div>
                ) : (
                  <span
                    className="flex-1 text-sm cursor-pointer hover:underline"
                    onClick={() => { setEditingStatusId(s.id); setEditingStatusName(s.name) }}
                  >
                    {s.name}
                  </span>
                )}
                <span className={cn(
                  'text-xs px-1.5 py-0.5 rounded-full font-medium flex-shrink-0',
                  s.category === 'todo' && 'bg-muted text-muted-foreground',
                  s.category === 'in_progress' && 'bg-blue-100 text-blue-700 dark:bg-blue-900/40 dark:text-blue-300',
                  s.category === 'done' && 'bg-green-100 text-green-700 dark:bg-green-900/40 dark:text-green-300',
                  s.category === 'cancelled' && 'bg-red-100 text-red-700 dark:bg-red-900/40 dark:text-red-300',
                )}>
                  {s.category === 'in_progress' ? 'in progress' : s.category}
                </span>
                <Button
                  variant="ghost" size="icon"
                  className="h-7 w-7 text-muted-foreground hover:text-destructive opacity-0 group-hover:opacity-100 transition-opacity"
                  onClick={() => deleteWorkflowStatus(s.id)}
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </Button>
              </div>
            ))}
          </div>
        ) : (
          <div className="border rounded-lg p-6 text-center text-sm text-muted-foreground">
            No statuses yet. Add a status above to get started.
          </div>
        )}

        {/* Transitions */}
        <div className="space-y-3 pt-2">
          <div>
            <h3 className="text-sm font-semibold">Transitions</h3>
            <p className="text-xs text-muted-foreground">Restrict which status changes are allowed. When no transitions are defined, all changes are permitted.</p>
          </div>

          {/* Add transition form */}
          <div className="flex gap-2 items-end flex-wrap">
            <div className="space-y-1">
              <Label className="text-xs">From</Label>
              <select
                className="h-8 text-xs border rounded-md px-2 bg-background"
                value={transitionFrom}
                onChange={e => setTransitionFrom(e.target.value)}
              >
                <option value="__any__">Any status</option>
                {workflowStatuses.map(s => (
                  <option key={s.id} value={s.id}>{s.name}</option>
                ))}
              </select>
            </div>
            <span className="text-sm pb-1">→</span>
            <div className="space-y-1">
              <Label className="text-xs">To</Label>
              <select
                className="h-8 text-xs border rounded-md px-2 bg-background"
                value={transitionTo}
                onChange={e => setTransitionTo(e.target.value)}
              >
                <option value="">Select status</option>
                {workflowStatuses.map(s => (
                  <option key={s.id} value={s.id}>{s.name}</option>
                ))}
              </select>
            </div>
            <Button
              size="sm"
              className="h-8"
              disabled={!transitionTo}
              onClick={async () => {
                await createTransition({
                  from_status_id: transitionFrom === '__any__' ? null : transitionFrom,
                  to_status_id: transitionTo,
                })
                setTransitionFrom('__any__')
                setTransitionTo('')
              }}
            >
              <Plus className="h-3.5 w-3.5 mr-1" /> Add
            </Button>
          </div>

          {transitions.length > 0 && (
            <div className="border rounded-lg divide-y">
              {transitions.map(t => {
                const fromStatus = workflowStatuses.find(s => s.id === t.from_status_id)
                const toStatus = workflowStatuses.find(s => s.id === t.to_status_id)
                return (
                  <div key={t.id} className="flex items-center gap-3 px-4 py-2.5 group">
                    <span className="flex-1 text-sm flex items-center gap-2">
                      {fromStatus ? (
                        <span className="flex items-center gap-1.5">
                          <span className="h-2.5 w-2.5 rounded-full flex-shrink-0" style={{ backgroundColor: fromStatus.color }} />
                          {fromStatus.name}
                        </span>
                      ) : (
                        <span className="text-muted-foreground italic">Any status</span>
                      )}
                      <span className="text-muted-foreground">→</span>
                      {toStatus ? (
                        <span className="flex items-center gap-1.5">
                          <span className="h-2.5 w-2.5 rounded-full flex-shrink-0" style={{ backgroundColor: toStatus.color }} />
                          {toStatus.name}
                        </span>
                      ) : (
                        <span className="text-muted-foreground italic">Unknown</span>
                      )}
                    </span>
                    <Button
                      variant="ghost" size="icon"
                      className="h-7 w-7 text-muted-foreground hover:text-destructive opacity-0 group-hover:opacity-100 transition-opacity"
                      onClick={() => deleteTransition(t.id)}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      </section>

      {/* Issue Types */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold">Issue Types</h2>
            <p className="text-xs text-muted-foreground">Configure the types of issues available in this project.</p>
          </div>
          <Button size="sm" className="gap-1" onClick={() => setCreateOpen(true)}>
            <Plus className="h-3.5 w-3.5" /> New type
          </Button>
        </div>

        {normalTypes.length > 0 && (
          <div className="border rounded-lg divide-y">
            {normalTypes.map(t => (
              <div key={t.id} className="flex items-center gap-3 px-4 py-3 group">
                <IssueTypeIcon name={t.name} icon={t.icon} color={t.color} />
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium">{t.name}</p>
                  {t.is_default && <span className="text-xs text-muted-foreground">Default</span>}
                </div>
                <span className="h-4 w-4 rounded-full border flex-shrink-0" style={{ backgroundColor: t.color ?? undefined }} />
                <div className="flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                  <Button variant="ghost" size="icon" className="h-7 w-7" onClick={() => setEditing(t)}>
                    <Pencil className="h-3.5 w-3.5" />
                  </Button>
                  <Button
                    variant="ghost" size="icon" className="h-7 w-7 text-muted-foreground hover:text-destructive"
                    onClick={() => deleteType(t.id)}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}

        {subtaskTypes.length > 0 && (
          <div>
            <h3 className="text-sm font-medium text-muted-foreground mb-2">Sub-task types</h3>
            <div className="border rounded-lg divide-y">
              {subtaskTypes.map(t => (
                <div key={t.id} className="flex items-center gap-3 px-4 py-3 group">
                  <IssueTypeIcon name={t.name} icon={t.icon} color={t.color} />
                  <p className="text-sm font-medium flex-1">{t.name}</p>
                  <span className="h-4 w-4 rounded-full border flex-shrink-0" style={{ backgroundColor: t.color ?? undefined }} />
                  <div className="flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                    <Button variant="ghost" size="icon" className="h-7 w-7" onClick={() => setEditing(t)}>
                      <Pencil className="h-3.5 w-3.5" />
                    </Button>
                    <Button
                      variant="ghost" size="icon" className="h-7 w-7 text-muted-foreground hover:text-destructive"
                      onClick={() => deleteType(t.id)}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {types.length === 0 && (
          <div className="border rounded-lg p-6 text-center text-sm text-muted-foreground">
            No issue types configured. They are auto-created when you create a project.
          </div>
        )}
      </section>

      {/* Labels */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Labels</h2>
          <p className="text-xs text-muted-foreground">Manage labels for categorizing issues.</p>
        </div>

        {/* Add label */}
        <div className="flex gap-2 items-end">
          <div className="flex-1 space-y-1">
            <Label className="text-xs">Name</Label>
            <Input
              className="h-8 text-xs"
              placeholder="e.g. frontend, urgent, documentation"
              value={newLabelName}
              onChange={e => setNewLabelName(e.target.value)}
            />
          </div>
          <div className="space-y-1">
            <Label className="text-xs">Color</Label>
            <input
              type="color"
              value={newLabelColor}
              onChange={e => setNewLabelColor(e.target.value)}
              className="h-8 w-10 rounded border cursor-pointer"
            />
          </div>
          <Button
            size="sm"
            className="h-8"
            disabled={!newLabelName.trim()}
            onClick={async () => {
              await createLabel({ name: newLabelName.trim(), color: newLabelColor, project_id: project?.id })
              setNewLabelName('')
              setNewLabelColor('#6B7280')
            }}
          >
            <Plus className="h-3.5 w-3.5 mr-1" /> Add
          </Button>
        </div>

        {labels.length > 0 && (
          <div className="border rounded-lg divide-y">
            {labels.map(l => (
              <div key={l.id} className="flex items-center gap-3 px-4 py-2.5 group">
                <span className="h-4 w-4 rounded-full flex-shrink-0" style={{ backgroundColor: l.color }} />
                {editingLabel?.id === l.id ? (
                  <div className="flex-1 flex gap-2 items-center">
                    <Input
                      className="h-7 text-xs flex-1"
                      value={editingLabel.name}
                      onChange={e => setEditingLabel({ ...editingLabel, name: e.target.value })}
                      autoFocus
                      onKeyDown={e => {
                        if (e.key === 'Enter') {
                          updateLabel({ labelId: l.id, data: { name: editingLabel.name, color: editingLabel.color } })
                          setEditingLabel(null)
                        }
                      }}
                    />
                    <input
                      type="color"
                      value={editingLabel.color}
                      onChange={e => setEditingLabel({ ...editingLabel, color: e.target.value })}
                      className="h-7 w-8 rounded border cursor-pointer"
                    />
                    <Button size="sm" className="h-7 text-xs" onClick={() => {
                      updateLabel({ labelId: l.id, data: { name: editingLabel.name, color: editingLabel.color } })
                      setEditingLabel(null)
                    }}>Save</Button>
                    <Button size="sm" variant="ghost" className="h-7 text-xs" onClick={() => setEditingLabel(null)}>Cancel</Button>
                  </div>
                ) : (
                  <>
                    <span className="flex-1 text-sm">{l.name}</span>
                    <div className="flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                      <Button variant="ghost" size="icon" className="h-7 w-7" onClick={() => setEditingLabel({ id: l.id, name: l.name, color: l.color })}>
                        <Pencil className="h-3.5 w-3.5" />
                      </Button>
                      <Button
                        variant="ghost" size="icon" className="h-7 w-7 text-muted-foreground hover:text-destructive"
                        onClick={() => deleteLabel(l.id)}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </Button>
                    </div>
                  </>
                )}
              </div>
            ))}
          </div>
        )}

        {labels.length === 0 && (
          <div className="border rounded-lg p-6 text-center text-sm text-muted-foreground">
            No labels yet. Add labels above to categorize your issues.
          </div>
        )}
      </section>

      {/* Custom Fields */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold">Custom Fields</h2>
            <p className="text-xs text-muted-foreground">Add structured fields to enrich issue data.</p>
          </div>
          <Button size="sm" className="gap-1" onClick={() => setCfCreateOpen(true)}>
            <Plus className="h-3.5 w-3.5" /> Add field
          </Button>
        </div>

        {customFields.length > 0 && (
          <div className="border rounded-lg divide-y">
            {customFields.map(cf => (
              <div key={cf.id} className="flex items-center gap-3 px-4 py-3 group">
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium">{cf.name}</p>
                  <p className="text-xs text-muted-foreground capitalize">
                    {FIELD_TYPES.find(t => t.value === cf.field_type)?.label ?? cf.field_type}
                    {(cf.field_type === 'select' || cf.field_type === 'multi_select') &&
                      cf.config?.options ? (
                        <span className="ml-1">
                          {' — '}{(cf.config.options as string[]).join(', ')}
                        </span>
                      ) : null}
                  </p>
                </div>
                <div className="flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                  <Button
                    variant="ghost" size="icon" className="h-7 w-7"
                    onClick={() => setEditingCf(cf)}
                  >
                    <Pencil className="h-3.5 w-3.5" />
                  </Button>
                  <Button
                    variant="ghost" size="icon" className="h-7 w-7 text-muted-foreground hover:text-destructive"
                    onClick={() => deleteCustomField(cf.id)}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}

        {customFields.length === 0 && (
          <div className="border rounded-lg p-6 text-center text-sm text-muted-foreground">
            No custom fields yet. Add fields to capture extra data on issues.
          </div>
        )}
      </section>

      {/* Create custom field dialog */}
      <CustomFieldFormDialog
        open={cfCreateOpen}
        onClose={() => setCfCreateOpen(false)}
        onSave={data => createCustomField(data)}
      />

      {/* Edit custom field dialog */}
      {editingCf && (
        <CustomFieldFormDialog
          open={!!editingCf}
          onClose={() => setEditingCf(null)}
          initial={editingCf}
          onSave={data => updateCustomField({ fieldId: editingCf.id, data })}
        />
      )}

      {/* Create dialog */}
      <IssueTypeFormDialog
        open={createOpen}
        onClose={() => setCreateOpen(false)}
        onSave={data => createType(data)}
      />

      {/* Edit dialog */}
      {editing && (
        <IssueTypeFormDialog
          open={!!editing}
          onClose={() => setEditing(null)}
          initial={editing}
          onSave={data => updateType({ typeId: editing.id, data })}
        />
      )}
    </div>
  )
}
