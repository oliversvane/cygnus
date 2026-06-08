import { useState, useEffect, useRef } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  DndContext,
  DragOverlay,
  closestCenter,
  PointerSensor,
  KeyboardSensor,
  useSensor,
  useSensors,
  useDroppable,
  type DragEndEvent,
  type DragStartEvent,
} from '@dnd-kit/core'
import {
  SortableContext,
  sortableKeyboardCoordinates,
  useSortable,
  verticalListSortingStrategy,
  arrayMove,
} from '@dnd-kit/sortable'
import { CSS } from '@dnd-kit/utilities'
import { generateKeyBetween } from 'fractional-indexing'
import { useIssues, useUpdateIssue, useDeleteIssue } from '@/hooks/useIssues'
import {
  useSprints,
  useCreateSprint,
  useUpdateSprint,
  useStartSprint,
  useCompleteSprint,
  useDeleteSprint,
} from '@/hooks/useSprint'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Checkbox } from '@/components/ui/checkbox'
import { Skeleton } from '@/components/ui/skeleton'
import { PriorityIcon } from '@/components/issue/PriorityIcon'
import { StatusBadge } from '@/components/issue/StatusBadge'
import { IssueTypeIcon } from '@/components/issue/IssueTypeIcon'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
  DialogDescription,
} from '@/components/ui/dialog'
import { Label } from '@/components/ui/label'
import type { Issue } from '@/types/issue'
import type { Sprint } from '@/types/sprint'
import {
  ChevronDown,
  ChevronRight,
  Plus,
  Play,
  CheckCircle2,
  MoreHorizontal,
  GripVertical,
  Zap,
  Loader2,
  Trash2,
  Pencil,
  AlertTriangle,
} from 'lucide-react'
import { cn, formatDate } from '@/lib/utils'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'

// ---------------------------------------------------------------------------
// Rank helpers
// ---------------------------------------------------------------------------

function rankKey(r: string | null | undefined): string | null {
  return r && r !== '' ? r : null
}

/**
 * Compute a new rank for the item at `newIndex` in the `reordered` list.
 * Items without ranks get sequential virtual ranks so that the new rank
 * lands between the correct neighbors.
 */
function computeNewRank(reordered: Issue[], newIndex: number): string {
  // Assign effective ranks to all items EXCEPT the one being placed (newIndex)
  let gen: string | null = null
  const eff = new Map<string, string>()
  for (let i = 0; i < reordered.length; i++) {
    if (i === newIndex) continue
    const item = reordered[i]
    const r: string = rankKey(item.rank) ?? (generateKeyBetween(gen, null) as string)
    eff.set(item.id, r)
    gen = r
  }

  const prev = newIndex > 0 ? (eff.get(reordered[newIndex - 1].id) ?? null) : null
  const next = newIndex < reordered.length - 1 ? (eff.get(reordered[newIndex + 1].id) ?? null) : null

  // Guard against crossed ranks (shouldn't happen but play safe)
  if (prev !== null && next !== null && prev >= next) {
    return generateKeyBetween(prev, null)
  }
  return generateKeyBetween(prev, next)
}

// ---------------------------------------------------------------------------
// IssueRow
// ---------------------------------------------------------------------------

interface IssueRowProps {
  issue: Issue
  isInSprint: boolean
  selected?: boolean
  onSelect?: (checked: boolean) => void
  onMoveToSprint?: () => void
  onMoveToBacklog?: () => void
  onDelete?: () => void
  onClickTitle?: () => void
  dragHandleProps?: Record<string, unknown>
  isDragging?: boolean
}

function IssueRow({
  issue,
  isInSprint,
  selected,
  onSelect,
  onMoveToSprint,
  onMoveToBacklog,
  onDelete,
  onClickTitle,
  dragHandleProps,
  isDragging,
}: IssueRowProps) {
  return (
    <div
      className={cn(
        'flex items-center gap-2 px-3 py-2 hover:bg-muted/50 rounded-md group transition-colors',
        onClickTitle && 'cursor-pointer',
        isDragging && 'opacity-40',
      )}
      onClick={onClickTitle}
    >
      {onSelect !== undefined && (
        <Checkbox
          checked={selected}
          onCheckedChange={onSelect}
          className="flex-shrink-0 opacity-0 group-hover:opacity-100 data-[state=checked]:opacity-100"
          onClick={e => e.stopPropagation()}
        />
      )}

      <span
        className="text-muted-foreground/30 hover:text-muted-foreground/60 cursor-grab flex-shrink-0 touch-none"
        onClick={e => e.stopPropagation()}
        {...dragHandleProps}
      >
        <GripVertical className="h-4 w-4" />
      </span>

      <IssueTypeIcon
        name={issue.issue_type?.name}
        icon={issue.issue_type?.icon}
        color={issue.issue_type?.color}
      />

      <span className="text-xs font-mono text-muted-foreground w-16 flex-shrink-0">{issue.key}</span>
      {issue.parent_key && (
        <span className="text-[10px] text-muted-foreground/50 flex-shrink-0" title={`Sub-item of ${issue.parent_key}`}>
          ↳ {issue.parent_key}
        </span>
      )}

      <span className="flex-1 text-sm truncate font-medium">{issue.title}</span>

      <div className="flex items-center gap-2 flex-shrink-0" onClick={e => e.stopPropagation()}>
        <PriorityIcon priority={issue.priority} />
        {issue.status && (
          <StatusBadge name={issue.status.name} color={issue.status.color} category={issue.status.category} />
        )}
        {issue.estimate_points != null && (
          <span className="inline-flex items-center justify-center h-5 w-5 rounded-full bg-muted text-xs font-medium text-muted-foreground">
            {issue.estimate_points}
          </span>
        )}
        {issue.due_date && (
          <span className="text-xs text-muted-foreground hidden md:block">{formatDate(issue.due_date, 'MMM d')}</span>
        )}

        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button variant="ghost" size="icon" className="h-7 w-7 opacity-0 group-hover:opacity-100">
              <MoreHorizontal className="h-3.5 w-3.5" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end">
            {isInSprint
              ? <DropdownMenuItem onClick={onMoveToBacklog}>Move to Backlog</DropdownMenuItem>
              : onMoveToSprint && <DropdownMenuItem onClick={onMoveToSprint}>Move to Sprint</DropdownMenuItem>
            }
            {onDelete && (
              <>
                <DropdownMenuSeparator />
                <DropdownMenuItem className="text-destructive focus:text-destructive" onClick={onDelete}>
                  <Trash2 className="mr-2 h-3.5 w-3.5" /> Delete issue
                </DropdownMenuItem>
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </div>
  )
}

function SortableIssueRow(props: IssueRowProps) {
  const { attributes, listeners, setNodeRef, transform, transition, isDragging } = useSortable({ id: props.issue.id })
  return (
    <div ref={setNodeRef} style={{ transform: CSS.Transform.toString(transform), transition }}>
      <IssueRow {...props} dragHandleProps={{ ...attributes, ...listeners }} isDragging={isDragging} />
    </div>
  )
}

// ---------------------------------------------------------------------------
// SprintPanel
// ---------------------------------------------------------------------------

function SprintPanel({
  sprint,
  issues,
  onStartSprint,
  onCompleteSprint,
  onDeleteSprint,
  onEditSprint,
  onMoveToBacklog,
  onDeleteIssue,
  onClickIssue,
}: {
  sprint: Sprint
  issues: Issue[]
  onStartSprint: (id: string) => void
  onCompleteSprint: (id: string) => void
  onDeleteSprint: (id: string) => void
  onEditSprint: (sprint: Sprint) => void
  onMoveToBacklog: (issue: Issue) => void
  onDeleteIssue: (issue: Issue) => void
  onClickIssue: (issue: Issue) => void
}) {
  const [expanded, setExpanded] = useState(true)
  const [confirmComplete, setConfirmComplete] = useState(false)
  const { setNodeRef: setDropRef, isOver: isDropOver } = useDroppable({ id: sprint.id })

  const completedCount = issues.filter(i => i.status?.category === 'done').length
  const incompleteCount = issues.length - completedCount
  const totalPoints = issues.reduce((acc, i) => acc + (i.estimate_points ?? 0), 0)
  const progressPct = issues.length > 0 ? Math.round((completedCount / issues.length) * 100) : 0

  const handleCompleteClick = () => {
    if (incompleteCount > 0) {
      setConfirmComplete(true)
    } else {
      onCompleteSprint(sprint.id)
    }
  }

  return (
    <>
      <div className="border rounded-xl overflow-hidden">
        <div
          className="flex items-center gap-3 px-4 py-3 bg-muted/30 cursor-pointer hover:bg-muted/50 transition-colors"
          onClick={() => setExpanded(!expanded)}
        >
          {expanded
            ? <ChevronDown className="h-4 w-4 text-muted-foreground flex-shrink-0" />
            : <ChevronRight className="h-4 w-4 text-muted-foreground flex-shrink-0" />
          }
          <Zap className="h-4 w-4 text-primary flex-shrink-0" />

          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="font-semibold text-sm">{sprint.name}</h3>
              {sprint.start_date && sprint.end_date && (
                <span className="text-xs text-muted-foreground">
                  {formatDate(sprint.start_date, 'MMM d')} – {formatDate(sprint.end_date, 'MMM d')}
                </span>
              )}
              {(sprint.start_date && !sprint.end_date) && (
                <span className="text-xs text-muted-foreground">Starts {formatDate(sprint.start_date, 'MMM d')}</span>
              )}
              <span className="text-xs text-muted-foreground">
                ({issues.length} issue{issues.length !== 1 ? 's' : ''}){totalPoints > 0 && ` · ${totalPoints} pts`}
              </span>
            </div>
            {sprint.status === 'active' && (
              <div className="flex items-center gap-2 mt-1">
                <div className="h-1.5 w-32 rounded-full bg-border overflow-hidden">
                  <div className="h-full bg-primary rounded-full transition-all" style={{ width: `${progressPct}%` }} />
                </div>
                <span className="text-xs text-muted-foreground">{progressPct}% · {completedCount}/{issues.length} done</span>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2 flex-shrink-0" onClick={e => e.stopPropagation()}>
            {sprint.status === 'planning' && (
              <Button size="sm" className="h-7 text-xs gap-1" onClick={() => onStartSprint(sprint.id)}>
                <Play className="h-3.5 w-3.5" /> Start sprint
              </Button>
            )}
            {sprint.status === 'active' && (
              <Button size="sm" variant="outline" className="h-7 text-xs gap-1" onClick={handleCompleteClick}>
                <CheckCircle2 className="h-3.5 w-3.5" /> Complete sprint
              </Button>
            )}
            <span className={cn(
              'inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium',
              sprint.status === 'active' ? 'bg-green-100 text-green-700' :
              sprint.status === 'planning' ? 'bg-blue-100 text-blue-700' :
              'bg-gray-100 text-gray-600',
            )}>
              {sprint.status}
            </span>

            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button variant="ghost" size="icon" className="h-7 w-7">
                  <MoreHorizontal className="h-3.5 w-3.5" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <DropdownMenuItem onClick={() => onEditSprint(sprint)}>
                  <Pencil className="mr-2 h-3.5 w-3.5" /> Edit sprint
                </DropdownMenuItem>
                {sprint.status === 'planning' && (
                  <DropdownMenuItem onClick={() => onStartSprint(sprint.id)}>
                    <Play className="mr-2 h-3.5 w-3.5" /> Start sprint
                  </DropdownMenuItem>
                )}
                {sprint.status === 'active' && (
                  <DropdownMenuItem onClick={handleCompleteClick}>
                    <CheckCircle2 className="mr-2 h-3.5 w-3.5" /> Complete sprint
                  </DropdownMenuItem>
                )}
                {sprint.status === 'planning' && (
                  <>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem className="text-destructive focus:text-destructive" onClick={() => onDeleteSprint(sprint.id)}>
                      <Trash2 className="mr-2 h-3.5 w-3.5" /> Delete sprint
                    </DropdownMenuItem>
                  </>
                )}
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        </div>

        {expanded && (
          <div
            ref={setDropRef}
            className={cn(
              'divide-y divide-border/50 min-h-[3rem] transition-colors',
              isDropOver && issues.length === 0 && 'bg-primary/5',
            )}
          >
            {issues.length === 0 ? (
              <div className={cn(
                'px-4 py-6 text-center text-sm transition-colors',
                isDropOver ? 'text-primary' : 'text-muted-foreground',
              )}>
                {isDropOver ? 'Drop here to add to sprint' : 'No issues in this sprint. Drag issues from backlog or create new ones.'}
              </div>
            ) : (
              <SortableContext items={issues.map(i => i.id)} strategy={verticalListSortingStrategy}>
                {issues.map(issue => (
                  <SortableIssueRow
                    key={issue.id}
                    issue={issue}
                    isInSprint={true}
                    onMoveToBacklog={() => onMoveToBacklog(issue)}
                    onDelete={() => onDeleteIssue(issue)}
                    onClickTitle={() => onClickIssue(issue)}
                  />
                ))}
              </SortableContext>
            )}
          </div>
        )}
      </div>

      {/* Complete sprint confirmation */}
      <Dialog open={confirmComplete} onOpenChange={setConfirmComplete}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <AlertTriangle className="h-5 w-5 text-amber-500" />
              Complete sprint?
            </DialogTitle>
            <DialogDescription>
              {incompleteCount} issue{incompleteCount !== 1 ? 's are' : ' is'} still open.
              Completing this sprint will move them back to the backlog.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setConfirmComplete(false)}>Cancel</Button>
            <Button onClick={() => { setConfirmComplete(false); onCompleteSprint(sprint.id) }}>
              Complete anyway
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}

// ---------------------------------------------------------------------------
// Sprint dialogs (Create / Edit)
// ---------------------------------------------------------------------------

function SprintFormDialog({
  open,
  title,
  initial,
  onClose,
  onSave,
}: {
  open: boolean
  title: string
  initial?: Partial<Sprint>
  onClose: () => void
  onSave: (data: Partial<Sprint> & { name: string }) => Promise<unknown>
}) {
  const [name, setName] = useState(initial?.name ?? '')
  const [goal, setGoal] = useState(initial?.goal ?? '')
  const [startDate, setStartDate] = useState(initial?.start_date ?? '')
  const [endDate, setEndDate] = useState(initial?.end_date ?? '')
  const [loading, setLoading] = useState(false)

  // Reset when dialog opens with new initial data
  const prevOpen = useRef(false)
  useEffect(() => {
    if (open && !prevOpen.current) {
      setName(initial?.name ?? '')
      setGoal(initial?.goal ?? '')
      setStartDate(initial?.start_date ?? '')
      setEndDate(initial?.end_date ?? '')
    }
    prevOpen.current = open
  }, [open, initial])

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setLoading(true)
    try {
      await onSave({
        name,
        goal: goal || undefined,
        start_date: startDate || undefined,
        end_date: endDate || undefined,
      })
      onClose()
    } finally {
      setLoading(false)
    }
  }

  return (
    <Dialog open={open} onOpenChange={v => !v && onClose()}>
      <DialogContent className="max-w-sm">
        <DialogHeader><DialogTitle>{title}</DialogTitle></DialogHeader>
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="sp-name">Name *</Label>
            <Input id="sp-name" value={name} onChange={e => setName(e.target.value)} required autoFocus />
          </div>
          <div className="space-y-2">
            <Label htmlFor="sp-goal">Goal</Label>
            <Input id="sp-goal" placeholder="What do we want to achieve?" value={goal} onChange={e => setGoal(e.target.value)} />
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-2">
              <Label htmlFor="sp-start">Start date</Label>
              <Input id="sp-start" type="date" value={startDate} onChange={e => setStartDate(e.target.value)} />
            </div>
            <div className="space-y-2">
              <Label htmlFor="sp-end">End date</Label>
              <Input id="sp-end" type="date" value={endDate} onChange={e => setEndDate(e.target.value)} />
            </div>
          </div>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
            <Button type="submit" disabled={loading || !name.trim()}>
              {loading && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Save
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

// ---------------------------------------------------------------------------
// BacklogPage
// ---------------------------------------------------------------------------

export function BacklogPage() {
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey: string }>()
  const navigate = useNavigate()

  const [createSprintOpen, setCreateSprintOpen] = useState(false)
  const [editingSprint, setEditingSprint] = useState<Sprint | null>(null)
  const [backlogExpanded, setBacklogExpanded] = useState(true)
  const [selectedKeys, setSelectedKeys] = useState<Set<string>>(new Set())
  const [activeDragId, setActiveDragId] = useState<string | null>(null)

  // Local order state — keyed by list id ('backlog' or sprint UUID)
  const [localOrder, setLocalOrder] = useState<Record<string, string[]>>({})

  const { data: sprintsData, isLoading: sprintsLoading } = useSprints(workspaceSlug!, projectKey!)
  const { data: issuesData, isLoading: issuesLoading } = useIssues(workspaceSlug, projectKey, { page_size: 500 })
  const { mutateAsync: createSprint } = useCreateSprint(workspaceSlug!, projectKey!)
  const { mutateAsync: updateSprint } = useUpdateSprint(workspaceSlug!, projectKey!)
  const { mutateAsync: startSprint } = useStartSprint(workspaceSlug!, projectKey!)
  const { mutateAsync: completeSprint } = useCompleteSprint(workspaceSlug!, projectKey!)
  const { mutate: deleteSprint } = useDeleteSprint(workspaceSlug!, projectKey!)
  const { mutateAsync: updateIssue } = useUpdateIssue(workspaceSlug!, projectKey!)
  const { mutate: deleteIssue } = useDeleteIssue(workspaceSlug!, projectKey!)

  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 5 } }),
    useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates }),
  )

  const { setNodeRef: setBacklogDropRef, isOver: isBacklogOver } = useDroppable({ id: 'backlog' })

  const sprints = sprintsData ?? []
  const allIssues = issuesData?.items ?? []
  const activeSprints = sprints.filter(s => s.status !== 'completed')

  // Derive server-side ordering for each list
  const serverBacklogIds = allIssues.filter(i => !i.sprint_id).map(i => i.id)
  const serverSprintIds: Record<string, string[]> = {}
  for (const s of activeSprints) {
    serverSprintIds[s.id] = allIssues.filter(i => i.sprint_id === s.id).map(i => i.id)
  }

  // Sync local order from server: preserve user's drags, but add/remove items
  useEffect(() => {
    const sync = (serverIds: string[], listId: string) => {
      setLocalOrder(prev => {
        const current = prev[listId] ?? []
        const serverSet = new Set(serverIds)
        // Keep existing local order, remove gone items, append new items
        const kept = current.filter(id => serverSet.has(id))
        const added = serverIds.filter(id => !kept.includes(id))
        const merged = [...kept, ...added]
        // Only update if changed
        if (merged.length === current.length && merged.every((id, i) => id === current[i])) return prev
        return { ...prev, [listId]: merged }
      })
    }
    sync(serverBacklogIds, 'backlog')
    for (const s of activeSprints) {
      sync(serverSprintIds[s.id] ?? [], s.id)
    }
    // Clean up localOrder keys for sprints that are no longer active
    setLocalOrder(prev => {
      const sprintIdSet = new Set(activeSprints.map(s => s.id))
      const staleKeys = Object.keys(prev).filter(k => k !== 'backlog' && !sprintIdSet.has(k))
      if (staleKeys.length === 0) return prev  // nothing to remove — avoid spurious re-render
      const next = { ...prev }
      for (const k of staleKeys) delete next[k]
      return next
    })
  // Use issuesData?.items (not allIssues) as dep: `allIssues = issuesData?.items ?? []` creates
  // a new [] each render when data is undefined, causing the effect to loop endlessly.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [issuesData?.items, activeSprints.map(s => s.id).join(',')])

  // Build displayed lists from local order + issue map
  const issueById = new Map(allIssues.map(i => [i.id, i]))
  const ordered = (ids: string[]): Issue[] =>
    ids.map(id => issueById.get(id)).filter(Boolean) as Issue[]

  const backlogIssues = ordered(localOrder['backlog'] ?? serverBacklogIds)
  const issuesBySprint: Record<string, Issue[]> = {}
  for (const s of activeSprints) {
    issuesBySprint[s.id] = ordered(localOrder[s.id] ?? serverSprintIds[s.id] ?? [])
  }

  const activeIssue = activeDragId ? issueById.get(activeDragId) : undefined

  // --- DnD helpers -----------------------------------------------------------

  /** Which list (container id) owns this issue id? */
  const findContainer = (issueId: string): string | null => {
    if ((localOrder['backlog'] ?? serverBacklogIds).includes(issueId)) return 'backlog'
    for (const s of activeSprints) {
      if ((localOrder[s.id] ?? serverSprintIds[s.id] ?? []).includes(issueId)) return s.id
    }
    return null
  }

  /** Is this id a container id (not an issue id)? */
  const isContainerId = (id: string) =>
    id === 'backlog' || activeSprints.some(s => s.id === id)

  const getContainerIssues = (cid: string): Issue[] =>
    cid === 'backlog' ? backlogIssues : (issuesBySprint[cid] ?? [])

  // ---------------------------------------------------------------------------

  // Selection
  const toggleSelect = (key: string, checked: boolean) => {
    setSelectedKeys(prev => { const n = new Set(prev); if (checked) n.add(key); else n.delete(key); return n })
  }
  const clearSelection = () => setSelectedKeys(new Set())

  // Mutations
  const handleMoveToSprint = async (issue: Issue, sprintId: string) => {
    await updateIssue({ issueKey: issue.key, data: { sprint_id: sprintId } })
  }

  const handleMoveToBacklog = async (issue: Issue) => {
    await updateIssue({ issueKey: issue.key, data: { sprint_id: null } })
  }

  const handleDeleteIssue = (issue: Issue) => {
    deleteIssue(issue.key)
    setSelectedKeys(prev => { const n = new Set(prev); n.delete(issue.key); return n })
  }

  const handleBulkDelete = () => {
    for (const key of selectedKeys) deleteIssue(key)
    clearSelection()
  }

  // DnD
  const handleDragStart = ({ active }: DragStartEvent) => setActiveDragId(String(active.id))

  const handleDragEnd = ({ active, over }: DragEndEvent) => {
    setActiveDragId(null)
    if (!over || active.id === over.id) return

    const activeId = String(active.id)
    const overId = String(over.id)

    const sourceContainer = findContainer(activeId)
    if (!sourceContainer) return

    // overId is either an issue id (within a SortableContext) or a container id
    // (from useDroppable, when dropped onto empty space / collapsed sprint)
    const targetContainer = findContainer(overId) ?? (isContainerId(overId) ? overId : null)
    if (!targetContainer) return

    const activeIssue = issueById.get(activeId)
    if (!activeIssue) return

    if (sourceContainer === targetContainer) {
      // ── Same list: reorder ─────────────────────────────────────────────────
      const listIssues = getContainerIssues(sourceContainer)
      const activeIdx = listIssues.findIndex(i => i.id === activeId)
      const overIdx = listIssues.findIndex(i => i.id === overId)
      if (overIdx === -1) return

      const reordered = arrayMove(listIssues, activeIdx, overIdx)
      setLocalOrder(prev => ({ ...prev, [sourceContainer]: reordered.map(i => i.id) }))

      try {
        const newRank = computeNewRank(reordered, overIdx)
        updateIssue({ issueKey: activeIssue.key, data: { rank: newRank } })
      } catch { /* rank generation failed; visual order preserved locally */ }
    } else {
      // ── Cross-list: move item to another container ─────────────────────────
      const sourceIssues = getContainerIssues(sourceContainer)
      const targetIssues = getContainerIssues(targetContainer)

      const newSourceIds = sourceIssues.filter(i => i.id !== activeId).map(i => i.id)

      // Insert at the position of the hovered item, or at the end if dropped on container
      const overIdx = targetIssues.findIndex(i => i.id === overId)
      const insertIdx = overIdx === -1 ? targetIssues.length : overIdx
      const newTargetIds = [
        ...targetIssues.slice(0, insertIdx).map(i => i.id),
        activeId,
        ...targetIssues.slice(insertIdx).map(i => i.id),
      ]

      setLocalOrder(prev => ({
        ...prev,
        [sourceContainer]: newSourceIds,
        [targetContainer]: newTargetIds,
      }))

      const newSprintId = targetContainer === 'backlog' ? null : targetContainer
      updateIssue({ issueKey: activeIssue.key, data: { sprint_id: newSprintId } })
    }
  }

  const isLoading = sprintsLoading || issuesLoading
  if (isLoading) {
    return (
      <div className="p-6 space-y-4 max-w-4xl mx-auto">
        <div className="flex items-center justify-between">
          <Skeleton className="h-8 w-32" />
          <Skeleton className="h-9 w-36" />
        </div>
        {[1, 2].map(i => <Skeleton key={i} className="h-48 w-full rounded-xl" />)}
      </div>
    )
  }

  return (
    <DndContext sensors={sensors} collisionDetection={closestCenter} onDragStart={handleDragStart} onDragEnd={handleDragEnd}>
      <div className="p-6 max-w-4xl mx-auto space-y-5">
        {/* Header */}
        <div className="flex items-center justify-between">
          <h1 className="text-2xl font-bold">Backlog</h1>
          <Button onClick={() => setCreateSprintOpen(true)} variant="outline" className="gap-2">
            <Plus className="h-4 w-4" /> Create sprint
          </Button>
        </div>

        {/* Bulk action bar */}
        {selectedKeys.size > 0 && (
          <div className="flex items-center gap-3 px-4 py-2.5 bg-primary/5 border border-primary/20 rounded-lg">
            <span className="text-sm font-medium">{selectedKeys.size} selected</span>
            <Button size="sm" variant="destructive" className="h-7 text-xs gap-1" onClick={handleBulkDelete}>
              <Trash2 className="h-3.5 w-3.5" /> Delete
            </Button>
            {activeSprints.length === 1 && (
              <Button size="sm" variant="outline" className="h-7 text-xs" onClick={() => {
                for (const key of selectedKeys) {
                  const issue = allIssues.find(i => i.key === key)
                  if (issue) handleMoveToSprint(issue, activeSprints[0].id)
                }
                clearSelection()
              }}>
                Move to {activeSprints[0].name}
              </Button>
            )}
            <Button size="sm" variant="ghost" className="h-7 text-xs ml-auto" onClick={clearSelection}>Clear</Button>
          </div>
        )}

        {/* Sprints */}
        {activeSprints.map(sprint => (
          <SprintPanel
            key={sprint.id}
            sprint={sprint}
            issues={issuesBySprint[sprint.id] ?? []}
            onStartSprint={id => startSprint(id)}
            onCompleteSprint={id => completeSprint(id)}
            onDeleteSprint={id => deleteSprint(id)}
            onEditSprint={s => setEditingSprint(s)}
            onMoveToBacklog={issue => handleMoveToBacklog(issue)}
            onDeleteIssue={handleDeleteIssue}
            onClickIssue={issue => navigate(`?issue=${issue.key}`)}
          />
        ))}

        {/* Backlog */}
        <div className="border rounded-xl overflow-hidden">
          <div
            className="flex items-center gap-3 px-4 py-3 bg-muted/30 cursor-pointer hover:bg-muted/50 transition-colors"
            onClick={() => setBacklogExpanded(!backlogExpanded)}
          >
            {backlogExpanded
              ? <ChevronDown className="h-4 w-4 text-muted-foreground" />
              : <ChevronRight className="h-4 w-4 text-muted-foreground" />
            }
            <h3 className="font-semibold text-sm flex-1">
              Backlog <span className="ml-2 text-muted-foreground font-normal">({backlogIssues.length})</span>
            </h3>
            {activeSprints.length > 0 && (
              <DropdownMenu>
                <DropdownMenuTrigger asChild onClick={e => e.stopPropagation()}>
                  <Button variant="ghost" size="sm" className="h-7 text-xs">Move all to sprint</Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent>
                  {activeSprints.map(s => (
                    <DropdownMenuItem key={s.id} onClick={() => {
                      for (const issue of backlogIssues) handleMoveToSprint(issue, s.id)
                    }}>
                      {s.name}
                    </DropdownMenuItem>
                  ))}
                </DropdownMenuContent>
              </DropdownMenu>
            )}
          </div>

          {backlogExpanded && (
            <div
              ref={setBacklogDropRef}
              className={cn(
                'divide-y divide-border/50 min-h-[3rem] transition-colors',
                isBacklogOver && backlogIssues.length === 0 && 'bg-primary/5',
              )}
            >
              {backlogIssues.length === 0 ? (
                <div className={cn(
                  'px-4 py-8 text-center text-sm transition-colors',
                  isBacklogOver ? 'text-primary' : 'text-muted-foreground',
                )}>
                  {isBacklogOver ? 'Drop here to move to backlog' : 'All issues are in sprints. Create new issues to add to the backlog.'}
                </div>
              ) : (
                <SortableContext items={backlogIssues.map(i => i.id)} strategy={verticalListSortingStrategy}>
                  {backlogIssues.map(issue => (
                    <SortableIssueRow
                      key={issue.id}
                      issue={issue}
                      isInSprint={false}
                      selected={selectedKeys.has(issue.key)}
                      onSelect={checked => toggleSelect(issue.key, !!checked)}
                      onMoveToSprint={
                        activeSprints.length === 1
                          ? () => handleMoveToSprint(issue, activeSprints[0].id)
                          : undefined
                      }
                      onDelete={() => handleDeleteIssue(issue)}
                      onClickTitle={() => navigate(`?issue=${issue.key}`)}
                    />
                  ))}
                </SortableContext>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Drag overlay */}
      <DragOverlay>
        {activeIssue && (
          <div className="bg-background border rounded-md shadow-lg opacity-95">
            <IssueRow issue={activeIssue} isInSprint={false} />
          </div>
        )}
      </DragOverlay>

      {/* Create sprint dialog */}
      <SprintFormDialog
        open={createSprintOpen}
        title="Create sprint"
        onClose={() => setCreateSprintOpen(false)}
        onSave={data => createSprint(data)}
      />

      {/* Edit sprint dialog */}
      <SprintFormDialog
        open={!!editingSprint}
        title="Edit sprint"
        initial={editingSprint ?? undefined}
        onClose={() => setEditingSprint(null)}
        onSave={data => updateSprint({ sprintId: editingSprint!.id, data })}
      />
    </DndContext>
  )
}
