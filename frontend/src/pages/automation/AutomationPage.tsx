import { useState } from 'react'
import { useParams } from 'react-router-dom'
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { cn } from '@/lib/utils'
import { Zap, Plus, MoreHorizontal, Play, Pause, Trash2, Loader2, ArrowRight, X } from 'lucide-react'
import { useProjectStatuses } from '@/hooks/useProject'
import { useWorkspaceMembers } from '@/hooks/useWorkspace'
import { useLabels } from '@/hooks/useLabels'

interface AutomationRule {
  id: string
  name: string
  enabled: boolean
  trigger_type: string
  trigger_config: Record<string, unknown>
  conditions: unknown[]
  actions: Array<{ action_type: string; config: Record<string, unknown> }>
  run_count: number
  last_run_at?: string
  created_at: string
}

const TRIGGER_LABELS: Record<string, string> = {
  issue_created: 'Issue created',
  issue_updated: 'Issue updated',
  status_changed: 'Status changed',
  issue_assigned: 'Issue assigned',
  comment_added: 'Comment added',
  sprint_started: 'Sprint started',
  sprint_completed: 'Sprint completed',
}

const ACTION_LABELS: Record<string, string> = {
  set_status: 'Change status',
  set_assignee: 'Assign to user',
  add_label: 'Add label',
  remove_label: 'Remove label',
  send_notification: 'Send notification',
  set_priority: 'Change priority',
  add_comment: 'Add comment',
}

function RuleCard({
  rule,
  onToggle,
  onDelete,
}: {
  rule: AutomationRule
  onToggle: () => void
  onDelete: () => void
}) {
  return (
    <div className={cn(
      'rounded-xl border bg-card p-5 space-y-3 transition-opacity',
      !rule.enabled && 'opacity-60',
    )}>
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <div className={cn(
            'flex-shrink-0 h-9 w-9 rounded-lg flex items-center justify-center',
            rule.enabled ? 'bg-primary/10' : 'bg-muted',
          )}>
            <Zap className={cn('h-5 w-5', rule.enabled ? 'text-primary' : 'text-muted-foreground')} />
          </div>
          <div className="min-w-0">
            <h3 className="font-semibold text-sm truncate">{rule.name}</h3>
            <p className="text-xs text-muted-foreground">
              {rule.run_count > 0 ? `Ran ${rule.run_count} time${rule.run_count !== 1 ? 's' : ''}` : 'Never ran'}
              {rule.last_run_at && ` · Last run recently`}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 flex-shrink-0">
          <span className={cn(
            'inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium',
            rule.enabled ? 'bg-green-100 text-green-700' : 'bg-gray-100 text-gray-600',
          )}>
            {rule.enabled ? 'Active' : 'Disabled'}
          </span>

          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="ghost" size="icon" className="h-7 w-7">
                <MoreHorizontal className="h-4 w-4" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              <DropdownMenuItem onClick={onToggle}>
                {rule.enabled ? (
                  <><Pause className="mr-2 h-4 w-4" /> Disable</>
                ) : (
                  <><Play className="mr-2 h-4 w-4" /> Enable</>
                )}
              </DropdownMenuItem>
              <DropdownMenuItem className="text-destructive" onClick={onDelete}>
                <Trash2 className="mr-2 h-4 w-4" />
                Delete
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>

      {/* Rule summary */}
      <div className="flex items-center gap-2 flex-wrap">
        {/* Trigger */}
        <span className="inline-flex items-center rounded-md bg-blue-50 border border-blue-200 px-2.5 py-1 text-xs font-medium text-blue-700">
          When: {TRIGGER_LABELS[rule.trigger_type] ?? rule.trigger_type}
        </span>

        <ArrowRight className="h-3.5 w-3.5 text-muted-foreground flex-shrink-0" />

        {/* Actions */}
        {rule.actions.map((action, i) => (
          <span
            key={i}
            className="inline-flex items-center rounded-md bg-green-50 border border-green-200 px-2.5 py-1 text-xs font-medium text-green-700"
          >
            Then: {ACTION_LABELS[action.action_type] ?? action.action_type}
          </span>
        ))}
      </div>
    </div>
  )
}

const PRIORITY_OPTIONS = [
  { value: 'urgent', label: 'Urgent' },
  { value: 'high', label: 'High' },
  { value: 'medium', label: 'Medium' },
  { value: 'low', label: 'Low' },
  { value: 'none', label: 'None' },
]

interface Condition {
  field: string
  operator: string
  value: string
}

function CreateRuleDialog({
  open,
  onClose,
  onSave,
}: {
  open: boolean
  onClose: () => void
  onSave: (data: { name: string; trigger_type: string; trigger_config: Record<string, unknown>; conditions: Condition[]; actions: unknown[] }) => Promise<void>
}) {
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey: string }>()

  const [name, setName] = useState('')
  const [triggerType, setTriggerType] = useState('issue_created')
  const [triggerConfig, setTriggerConfig] = useState<Record<string, string>>({})
  const [actionType, setActionType] = useState('set_status')
  const [actionConfig, setActionConfig] = useState<Record<string, string>>({})
  const [conditions, setConditions] = useState<Condition[]>([])
  const [loading, setLoading] = useState(false)

  const { data: statuses } = useProjectStatuses(workspaceSlug, projectKey)
  const { data: members } = useWorkspaceMembers(workspaceSlug)
  const { data: labels } = useLabels(workspaceSlug)

  const resetForm = () => {
    setName('')
    setTriggerType('issue_created')
    setTriggerConfig({})
    setActionType('set_status')
    setActionConfig({})
    setConditions([])
  }

  const handleSave = async () => {
    setLoading(true)
    try {
      await onSave({
        name,
        trigger_type: triggerType,
        trigger_config: triggerConfig,
        conditions,
        actions: [{ action_type: actionType, config: actionConfig }],
      })
      resetForm()
      onClose()
    } finally {
      setLoading(false)
    }
  }

  const handleTriggerTypeChange = (value: string) => {
    setTriggerType(value)
    setTriggerConfig({})
  }

  const handleActionTypeChange = (value: string) => {
    setActionType(value)
    setActionConfig({})
  }

  const addCondition = () => {
    setConditions(prev => [...prev, { field: 'status_id', operator: 'equals', value: '' }])
  }

  const removeCondition = (index: number) => {
    setConditions(prev => prev.filter((_, i) => i !== index))
  }

  const updateCondition = (index: number, patch: Partial<Condition>) => {
    setConditions(prev => prev.map((c, i) => i === index ? { ...c, ...patch } : c))
  }

  return (
    <Dialog open={open} onOpenChange={v => !v && onClose()}>
      <DialogContent className="max-w-lg max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Create automation rule</DialogTitle>
        </DialogHeader>

        <div className="space-y-4">
          {/* Rule name */}
          <div className="space-y-2">
            <Label>Rule name</Label>
            <Input
              placeholder="e.g., Auto-assign bugs to QA"
              value={name}
              onChange={e => setName(e.target.value)}
              autoFocus
            />
          </div>

          {/* Trigger */}
          <div className="rounded-lg border p-4 space-y-3">
            <p className="text-xs font-semibold uppercase text-muted-foreground tracking-wider">When</p>
            <Select value={triggerType} onValueChange={handleTriggerTypeChange}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {Object.entries(TRIGGER_LABELS).map(([value, label]) => (
                  <SelectItem key={value} value={value}>{label}</SelectItem>
                ))}
              </SelectContent>
            </Select>

            {/* Trigger config fields */}
            {triggerType === 'issue_updated' && (
              <div className="space-y-2">
                <Label className="text-xs">Field filter (optional)</Label>
                <Input
                  placeholder="e.g., status_id, priority"
                  value={triggerConfig.field_filter ?? ''}
                  onChange={e => setTriggerConfig(prev => ({ ...prev, field_filter: e.target.value }))}
                />
              </div>
            )}
            {triggerType === 'status_changed' && (
              <div className="space-y-2">
                <Label className="text-xs">From status (optional)</Label>
                <Select
                  value={triggerConfig.from_status_id ?? ''}
                  onValueChange={v => setTriggerConfig(prev => ({ ...prev, from_status_id: v }))}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Any status" />
                  </SelectTrigger>
                  <SelectContent>
                    {statuses?.map(s => (
                      <SelectItem key={s.id} value={s.id}>{s.name}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Label className="text-xs">To status (optional)</Label>
                <Select
                  value={triggerConfig.to_status_id ?? ''}
                  onValueChange={v => setTriggerConfig(prev => ({ ...prev, to_status_id: v }))}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Any status" />
                  </SelectTrigger>
                  <SelectContent>
                    {statuses?.map(s => (
                      <SelectItem key={s.id} value={s.id}>{s.name}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}
          </div>

          {/* Conditions */}
          <div className="rounded-lg border p-4 space-y-3">
            <div className="flex items-center justify-between">
              <p className="text-xs font-semibold uppercase text-muted-foreground tracking-wider">Conditions (optional)</p>
              <Button type="button" variant="ghost" size="sm" className="h-7 text-xs gap-1" onClick={addCondition}>
                <Plus className="h-3 w-3" />
                Add
              </Button>
            </div>
            {conditions.length === 0 && (
              <p className="text-xs text-muted-foreground">No conditions — rule runs on every trigger.</p>
            )}
            {conditions.map((condition, i) => (
              <div key={i} className="flex items-center gap-2">
                <Select value={condition.field} onValueChange={v => updateCondition(i, { field: v })}>
                  <SelectTrigger className="w-36">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="status_id">Status</SelectItem>
                    <SelectItem value="priority">Priority</SelectItem>
                    <SelectItem value="assignee_id">Assignee</SelectItem>
                  </SelectContent>
                </Select>
                <Select value={condition.operator} onValueChange={v => updateCondition(i, { operator: v })}>
                  <SelectTrigger className="w-32">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="equals">equals</SelectItem>
                    <SelectItem value="not_equals">not equals</SelectItem>
                    <SelectItem value="is_empty">is empty</SelectItem>
                    <SelectItem value="is_not_empty">is not empty</SelectItem>
                  </SelectContent>
                </Select>
                {condition.operator !== 'is_empty' && condition.operator !== 'is_not_empty' && (
                  condition.field === 'status_id' ? (
                    <Select value={condition.value} onValueChange={v => updateCondition(i, { value: v })}>
                      <SelectTrigger className="flex-1">
                        <SelectValue placeholder="Select status" />
                      </SelectTrigger>
                      <SelectContent>
                        {statuses?.map(s => (
                          <SelectItem key={s.id} value={s.id}>{s.name}</SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  ) : condition.field === 'priority' ? (
                    <Select value={condition.value} onValueChange={v => updateCondition(i, { value: v })}>
                      <SelectTrigger className="flex-1">
                        <SelectValue placeholder="Select priority" />
                      </SelectTrigger>
                      <SelectContent>
                        {PRIORITY_OPTIONS.map(p => (
                          <SelectItem key={p.value} value={p.value}>{p.label}</SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  ) : (
                    <Input
                      className="flex-1"
                      placeholder="Value"
                      value={condition.value}
                      onChange={e => updateCondition(i, { value: e.target.value })}
                    />
                  )
                )}
                <Button type="button" variant="ghost" size="icon" className="h-8 w-8 flex-shrink-0" onClick={() => removeCondition(i)}>
                  <X className="h-4 w-4" />
                </Button>
              </div>
            ))}
          </div>

          {/* Action */}
          <div className="rounded-lg border p-4 space-y-3">
            <p className="text-xs font-semibold uppercase text-muted-foreground tracking-wider">Then</p>
            <Select value={actionType} onValueChange={handleActionTypeChange}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {Object.entries(ACTION_LABELS).map(([value, label]) => (
                  <SelectItem key={value} value={value}>{label}</SelectItem>
                ))}
              </SelectContent>
            </Select>

            {/* Action config fields */}
            {actionType === 'set_status' && (
              <div className="space-y-2">
                <Label className="text-xs">Status</Label>
                <Select
                  value={actionConfig.status_id ?? ''}
                  onValueChange={v => setActionConfig({ status_id: v })}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Select status" />
                  </SelectTrigger>
                  <SelectContent>
                    {statuses?.map(s => (
                      <SelectItem key={s.id} value={s.id}>{s.name}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}

            {actionType === 'set_priority' && (
              <div className="space-y-2">
                <Label className="text-xs">Priority</Label>
                <Select
                  value={actionConfig.priority ?? ''}
                  onValueChange={v => setActionConfig({ priority: v })}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Select priority" />
                  </SelectTrigger>
                  <SelectContent>
                    {PRIORITY_OPTIONS.map(p => (
                      <SelectItem key={p.value} value={p.value}>{p.label}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}

            {actionType === 'assign_user' && (
              <div className="space-y-2">
                <Label className="text-xs">Member</Label>
                <Select
                  value={actionConfig.user_id ?? ''}
                  onValueChange={v => setActionConfig({ user_id: v })}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Select member" />
                  </SelectTrigger>
                  <SelectContent>
                    {members?.map(m => (
                      <SelectItem key={m.user_id} value={m.user_id}>
                        {m.display_name ?? m.email}
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}

            {actionType === 'add_label' && (
              <div className="space-y-2">
                <Label className="text-xs">Label</Label>
                <Select
                  value={actionConfig.label_id ?? ''}
                  onValueChange={v => setActionConfig({ label_id: v })}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Select label" />
                  </SelectTrigger>
                  <SelectContent>
                    {labels?.map(l => (
                      <SelectItem key={l.id} value={l.id}>{l.name}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              </div>
            )}

            {(actionType === 'add_comment' || actionType === 'post_comment') && (
              <div className="space-y-2">
                <Label className="text-xs">Comment text</Label>
                <Input
                  placeholder="Enter comment..."
                  value={actionConfig.text ?? ''}
                  onChange={e => setActionConfig({ text: e.target.value })}
                />
              </div>
            )}

            {actionType === 'send_notification' && (
              <div className="space-y-2">
                <Label className="text-xs">Notification message</Label>
                <Input
                  placeholder="Enter notification message..."
                  value={actionConfig.text ?? ''}
                  onChange={e => setActionConfig({ text: e.target.value })}
                />
              </div>
            )}
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={onClose}>Cancel</Button>
          <Button onClick={handleSave} disabled={!name || loading}>
            {loading && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
            Create rule
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

export function AutomationPage() {
  const { workspaceSlug, projectKey } = useParams<{
    workspaceSlug: string
    projectKey: string
  }>()

  const [createOpen, setCreateOpen] = useState(false)
  const qc = useQueryClient()

  const { data: rules, isLoading } = useQuery({
    queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'automation'],
    queryFn: () => api.get<AutomationRule[]>(
      `/workspaces/${workspaceSlug}/projects/${projectKey}/automation/rules`,
    ),
    enabled: !!workspaceSlug && !!projectKey,
  })

  const { mutate: toggleRule } = useMutation({
    mutationFn: ({ id, enabled }: { id: string; enabled: boolean }) =>
      api.patch(`/workspaces/${workspaceSlug}/projects/${projectKey}/automation/rules/${id}/toggle`, { enabled }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'automation'] }),
  })

  const { mutate: deleteRule } = useMutation({
    mutationFn: (id: string) =>
      api.delete(`/workspaces/${workspaceSlug}/projects/${projectKey}/automation/rules/${id}`),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'automation'] }),
  })

  const { mutateAsync: createRule } = useMutation({
    mutationFn: (data: unknown) =>
      api.post<AutomationRule>(`/workspaces/${workspaceSlug}/projects/${projectKey}/automation/rules`, data),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['workspace', workspaceSlug, 'project', projectKey, 'automation'] }),
  })

  return (
    <div className="p-6 max-w-3xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold flex items-center gap-2">
            <Zap className="h-6 w-6 text-primary" />
            Automation
          </h1>
          <p className="text-muted-foreground text-sm mt-0.5">
            Automate repetitive tasks with trigger-action rules
          </p>
        </div>
        <Button onClick={() => setCreateOpen(true)} className="gap-2">
          <Plus className="h-4 w-4" />
          New rule
        </Button>
      </div>

      {/* Rules list */}
      {isLoading ? (
        <div className="space-y-3">
          {[1, 2, 3].map(i => <Skeleton key={i} className="h-32 w-full rounded-xl" />)}
        </div>
      ) : rules && rules.length > 0 ? (
        <div className="space-y-3">
          {rules.map(rule => (
            <RuleCard
              key={rule.id}
              rule={rule}
              onToggle={() => toggleRule({ id: rule.id, enabled: !rule.enabled })}
              onDelete={() => deleteRule(rule.id)}
            />
          ))}
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center py-24 text-center gap-4">
          <div className="h-20 w-20 rounded-2xl bg-muted flex items-center justify-center">
            <Zap className="h-10 w-10 text-muted-foreground" />
          </div>
          <div>
            <h3 className="text-lg font-semibold">No automation rules</h3>
            <p className="text-muted-foreground text-sm mt-1">
              Create rules to automate repetitive tasks like assigning issues or changing status.
            </p>
          </div>
          <Button onClick={() => setCreateOpen(true)} className="gap-2 mt-2">
            <Plus className="h-4 w-4" />
            Create first rule
          </Button>
        </div>
      )}

      <CreateRuleDialog
        open={createOpen}
        onClose={() => setCreateOpen(false)}
        onSave={async (data) => { await createRule(data) }}
      />
    </div>
  )
}
