import { useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { useBoards, useBoard, useCreateBoard, useUpdateBoardColumn, useAddBoardColumn, useDeleteBoardColumn, useUpdateSwimlane } from '@/hooks/useBoard'
import { useIssues, useMoveIssue, useCreateIssue } from '@/hooks/useIssues'
import { useProject, useProjectStatuses } from '@/hooks/useProject'
import { useProjectRealtime } from '@/hooks/useRealtime'
import { KanbanBoard } from '@/components/board/KanbanBoard'
import { Skeleton } from '@/components/ui/skeleton'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogFooter, DialogDescription } from '@/components/ui/dialog'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import type { Issue } from '@/types/issue'
import type { BoardColumn } from '@/types/board'
import { AlertCircle, ChevronDown, ChevronUp, Plus, Settings2, Trash2 } from 'lucide-react'
import { cn } from '@/lib/utils'

// ---------------------------------------------------------------------------
// Create Board Dialog
// ---------------------------------------------------------------------------

function CreateBoardDialog({
  open,
  onClose,
  onCreate,
}: {
  open: boolean
  onClose: () => void
  onCreate: (name: string, type: 'kanban' | 'scrum') => Promise<void>
}) {
  const [name, setName] = useState('')
  const [type, setType] = useState<'kanban' | 'scrum'>('kanban')
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!name.trim()) return
    setLoading(true)
    try { await onCreate(name.trim(), type); onClose(); setName('') }
    finally { setLoading(false) }
  }

  return (
    <Dialog open={open} onOpenChange={v => !v && onClose()}>
      <DialogContent className="max-w-sm">
        <DialogHeader><DialogTitle>Create board</DialogTitle></DialogHeader>
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="board-name">Name *</Label>
            <Input id="board-name" value={name} onChange={e => setName(e.target.value)} required autoFocus />
          </div>
          <div className="space-y-2">
            <Label>Type</Label>
            <div className="flex gap-2">
              {(['kanban', 'scrum'] as const).map(t => (
                <button
                  key={t} type="button"
                  onClick={() => setType(t)}
                  className={`flex-1 py-2 rounded-md border text-sm capitalize transition-colors ${type === t ? 'border-primary bg-primary/10 text-primary font-medium' : 'border-border hover:bg-muted'}`}
                >{t}</button>
              ))}
            </div>
          </div>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
            <Button type="submit" disabled={loading || !name.trim()}>Create</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

// ---------------------------------------------------------------------------
// Board Settings Dialog (column management)
// ---------------------------------------------------------------------------

const SWIMLANE_OPTIONS = [
  { value: 'none', label: 'No swimlanes' },
  { value: 'assignee', label: 'By assignee' },
  { value: 'priority', label: 'By priority' },
  { value: 'epic', label: 'By epic' },
  { value: 'label', label: 'By label' },
] as const

function BoardSettingsDialog({
  open,
  onClose,
  boardId,
  workspaceSlug,
  projectKey,
}: {
  open: boolean
  onClose: () => void
  boardId: string
  workspaceSlug: string
  projectKey: string
}) {
  const { data: statuses = [] } = useProjectStatuses(workspaceSlug, projectKey)
  const { data: boardData } = useBoard(workspaceSlug, projectKey, boardId)
  const { mutateAsync: updateColumn } = useUpdateBoardColumn(workspaceSlug, projectKey)
  const { mutateAsync: addColumn } = useAddBoardColumn(workspaceSlug, projectKey)
  const { mutateAsync: deleteColumn } = useDeleteBoardColumn(workspaceSlug, projectKey)
  const { mutateAsync: updateSwimlane } = useUpdateSwimlane(workspaceSlug, projectKey)

  const [editingId, setEditingId] = useState<string | null>(null)
  const [editName, setEditName] = useState('')
  const [addStatusId, setAddStatusId] = useState('')
  const [editWipId, setEditWipId] = useState<string | null>(null)
  const [editWipVal, setEditWipVal] = useState('')

  const columns = boardData?.columns ?? []
  const swimlaneBy = boardData?.config?.swimlane_by ?? boardData?.swimlane_config?.swimlane_by ?? 'none'
  const sorted = [...columns].sort((a, b) => a.position - b.position)

  // Statuses already used as columns
  const usedStatusIds = new Set(columns.map(c => c.status_id).filter(Boolean))
  const availableStatuses = statuses.filter(s => !usedStatusIds.has(s.id))

  const handleRename = async (col: BoardColumn) => {
    if (editName.trim() && editName !== col.name) {
      await updateColumn({ boardId, columnId: col.id, data: { name: editName.trim() } })
    }
    setEditingId(null)
  }

  const handleDelete = async (col: BoardColumn) => {
    await deleteColumn({ boardId, columnId: col.id })
  }

  const handleAdd = async () => {
    if (!addStatusId) return
    const maxPos = sorted.length > 0 ? sorted[sorted.length - 1].position + 1 : 0
    await addColumn({ boardId, data: { status_id: addStatusId, position: maxPos } })
    setAddStatusId('')
  }

  const handleMoveUp = async (col: BoardColumn, idx: number) => {
    if (idx === 0) return
    const prev = sorted[idx - 1]
    // Use explicit index-based positions to avoid same-position no-ops
    await Promise.all([
      updateColumn({ boardId, columnId: col.id, data: { position: idx - 1 } }),
      updateColumn({ boardId, columnId: prev.id, data: { position: idx } }),
    ])
  }

  const handleMoveDown = async (col: BoardColumn, idx: number) => {
    if (idx >= sorted.length - 1) return
    const next = sorted[idx + 1]
    await Promise.all([
      updateColumn({ boardId, columnId: col.id, data: { position: idx + 1 } }),
      updateColumn({ boardId, columnId: next.id, data: { position: idx } }),
    ])
  }

  return (
    <Dialog open={open} onOpenChange={v => !v && onClose()}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>Board columns</DialogTitle>
          <DialogDescription>Add, remove, rename, or reorder columns.</DialogDescription>
        </DialogHeader>

        <div className="space-y-1 max-h-[50vh] overflow-y-auto">
          {sorted.map((col, idx) => (
            <div key={col.id} className="flex items-center gap-2 px-2 py-2 rounded-md hover:bg-muted/50 group">
              <div className="flex flex-col flex-shrink-0">
                <button
                  className="p-0.5 text-muted-foreground/50 hover:text-foreground disabled:opacity-20 disabled:cursor-not-allowed"
                  disabled={idx === 0}
                  onClick={() => handleMoveUp(col, idx)}
                  title="Move up"
                >
                  <ChevronUp className="h-3.5 w-3.5" />
                </button>
                <button
                  className="p-0.5 text-muted-foreground/50 hover:text-foreground disabled:opacity-20 disabled:cursor-not-allowed"
                  disabled={idx >= sorted.length - 1}
                  onClick={() => handleMoveDown(col, idx)}
                  title="Move down"
                >
                  <ChevronDown className="h-3.5 w-3.5" />
                </button>
              </div>

              <span className="h-3 w-3 rounded-full flex-shrink-0" style={{ backgroundColor: col.color ?? '#888' }} />

              {editingId === col.id ? (
                <Input
                  className="h-7 text-xs flex-1"
                  value={editName}
                  onChange={e => setEditName(e.target.value)}
                  onBlur={() => handleRename(col)}
                  onKeyDown={e => e.key === 'Enter' && handleRename(col)}
                  autoFocus
                />
              ) : (
                <span
                  className="flex-1 text-sm cursor-pointer hover:underline"
                  onClick={() => { setEditingId(col.id); setEditName(col.name) }}
                >
                  {col.name}
                </span>
              )}

              {/* WIP limit */}
              {editWipId === col.id ? (
                <Input
                  className="h-7 text-xs w-14"
                  type="number" min="0" placeholder="∞"
                  value={editWipVal}
                  onChange={e => setEditWipVal(e.target.value)}
                  onBlur={() => {
                    const val = editWipVal === '' ? null : Number(editWipVal)
                    if (val !== (col.wip_limit ?? null)) {
                      updateColumn({ boardId, columnId: col.id, data: { wip_limit: val as number } })
                    }
                    setEditWipId(null)
                  }}
                  onKeyDown={e => {
                    if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
                  }}
                  autoFocus
                />
              ) : (
                <button
                  className="text-xs text-muted-foreground hover:text-foreground px-1.5 py-0.5 rounded border border-transparent hover:border-border"
                  onClick={() => { setEditWipId(col.id); setEditWipVal(col.wip_limit != null ? String(col.wip_limit) : '') }}
                  title="Set WIP limit"
                >
                  {col.wip_limit != null ? `WIP: ${col.wip_limit}` : 'No limit'}
                </button>
              )}

              <button
                className="opacity-0 group-hover:opacity-100 text-muted-foreground hover:text-destructive transition-opacity"
                onClick={() => handleDelete(col)}
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </div>

        {availableStatuses.length > 0 && (
          <div className="flex gap-2 pt-2 border-t">
            <select
              className="flex-1 text-xs border rounded-md px-2 py-1.5 bg-background"
              value={addStatusId}
              onChange={e => setAddStatusId(e.target.value)}
            >
              <option value="">Add a column...</option>
              {availableStatuses.map(s => (
                <option key={s.id} value={s.id}>{s.name}</option>
              ))}
            </select>
            <Button size="sm" className="h-7 text-xs" disabled={!addStatusId} onClick={handleAdd}>
              <Plus className="h-3 w-3 mr-1" /> Add
            </Button>
          </div>
        )}

        {/* Swimlane config */}
        <div className="pt-3 border-t space-y-2">
          <Label className="text-xs font-medium">Swimlanes</Label>
          <div className="flex gap-1.5 flex-wrap">
            {SWIMLANE_OPTIONS.map(opt => (
              <button
                key={opt.value}
                onClick={() => updateSwimlane({ boardId, swimlaneBy: opt.value === 'none' ? null : opt.value })}
                className={cn(
                  'px-2.5 py-1 rounded-md text-xs border transition-colors',
                  (swimlaneBy || 'none') === opt.value
                    ? 'border-primary bg-primary/10 text-primary font-medium'
                    : 'border-border hover:bg-muted text-muted-foreground',
                )}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={onClose}>Done</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

// ---------------------------------------------------------------------------
// KanbanPage
// ---------------------------------------------------------------------------

export function KanbanPage() {
  const { workspaceSlug, projectKey, boardId: boardIdParam } = useParams<{
    workspaceSlug: string
    projectKey: string
    boardId?: string
  }>()

  const navigate = useNavigate()

  const { data: project } = useProject(workspaceSlug, projectKey)
  const { data: boards, isLoading: boardsLoading } = useBoards(workspaceSlug!, projectKey!)

  // Use first board or the one specified in URL
  const activeBoardId = boardIdParam ?? boards?.find(b => b.is_default)?.id ?? boards?.[0]?.id
  const activeBoard = boards?.find(b => b.id === activeBoardId)

  const { data: boardData, isLoading: boardLoading } = useBoard(
    workspaceSlug!,
    projectKey!,
    activeBoardId,
  )

  const { data: issuesData, isLoading: issuesLoading } = useIssues(
    workspaceSlug,
    projectKey,
    { page_size: 200 },
  )

  const { mutateAsync: moveIssue } = useMoveIssue(workspaceSlug!, projectKey!)
  const { mutateAsync: createIssue } = useCreateIssue(workspaceSlug!, projectKey!)
  const { mutateAsync: createBoard } = useCreateBoard(workspaceSlug!, projectKey!)
  const [createBoardOpen, setCreateBoardOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)

  // Subscribe to realtime updates
  useProjectRealtime(workspaceSlug!, projectKey!, project?.id)

  const isLoading = boardsLoading || boardLoading || issuesLoading

  if (isLoading) {
    return (
      <div className="flex flex-col h-full">
        <div className="flex items-center gap-3 px-4 py-2.5 border-b">
          <Skeleton className="h-8 w-48" />
          <Skeleton className="h-8 w-24" />
          <Skeleton className="h-8 w-24" />
        </div>
        <div className="flex gap-4 p-4 flex-1 overflow-hidden">
          {[1, 2, 3, 4].map(i => (
            <div key={i} className="w-72 flex-shrink-0 space-y-2">
              <Skeleton className="h-10 w-full rounded-t-lg" />
              <Skeleton className="h-32 w-full" />
              <Skeleton className="h-24 w-full" />
              <Skeleton className="h-28 w-full" />
            </div>
          ))}
        </div>
      </div>
    )
  }

  if (!boardData) {
    return (
      <div className="flex flex-col items-center justify-center h-full gap-4 text-center p-6">
        <AlertCircle className="h-12 w-12 text-muted-foreground" />
        <div>
          <h3 className="text-lg font-semibold">No board found</h3>
          <p className="text-muted-foreground text-sm mt-1">
            This project doesn't have a board yet.
          </p>
          <Button className="mt-4" onClick={() => setCreateBoardOpen(true)}>
            <Plus className="mr-2 h-4 w-4" /> Create board
          </Button>
        </div>
      </div>
    )
  }

  // Group issues by status_id -> column id (column.status_id)
  const allIssues = issuesData?.items ?? []
  const issuesByColumn: Record<string, Issue[]> = {}

  // Initialize all columns
  for (const col of boardData.columns) {
    issuesByColumn[col.id] = []
  }

  // Place issues
  for (const issue of allIssues) {
    const col = boardData.columns.find(c => c.status_id === issue.status_id)
    if (col) {
      issuesByColumn[col.id] = [...(issuesByColumn[col.id] ?? []), issue]
    } else {
      // Put in first column if no match
      const firstCol = boardData.columns[0]
      if (firstCol) {
        issuesByColumn[firstCol.id] = [...(issuesByColumn[firstCol.id] ?? []), issue]
      }
    }
  }

  const handleMoveIssue = async (issueId: string, issueKey: string, targetStatusId: string) => {
    await moveIssue({ issueKey, status_id: targetStatusId })
  }

  const handleCreateIssue = async (columnId: string, title: string, statusId?: string) => {
    await createIssue({ title, status_id: statusId })
  }

  const handleClickIssue = (issue: Issue) => {
    navigate(`?issue=${issue.key}`)
  }

  return (
    <div className="h-full flex flex-col">
      {/* Toolbar: board selector dropdown + settings */}
      <div className="flex items-center gap-2 px-4 py-2 border-b bg-background flex-shrink-0">
        <DropdownMenu>
          <DropdownMenuTrigger asChild>
            <Button variant="outline" size="sm" className="h-7 text-xs gap-1.5">
              {activeBoard?.name ?? 'Board'}
              <ChevronDown className="h-3 w-3" />
            </Button>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start">
            {(boards ?? []).map(board => (
              <DropdownMenuItem
                key={board.id}
                className={cn(board.id === activeBoardId && 'bg-accent')}
                onClick={() => navigate(`/ws/${workspaceSlug}/${projectKey}/board/${board.id}`)}
              >
                {board.name}
                <span className="ml-auto text-xs text-muted-foreground capitalize">{board.board_type}</span>
              </DropdownMenuItem>
            ))}
            <DropdownMenuSeparator />
            <DropdownMenuItem onClick={() => setCreateBoardOpen(true)}>
              <Plus className="mr-2 h-3.5 w-3.5" /> New board
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>

        <Button
          variant="ghost" size="icon" className="h-7 w-7"
          onClick={() => setSettingsOpen(true)}
          title="Board settings"
        >
          <Settings2 className="h-3.5 w-3.5" />
        </Button>
      </div>

      <KanbanBoard
        board={boardData}
        issuesByColumn={issuesByColumn}
        onMoveIssue={handleMoveIssue}
        onCreateIssue={handleCreateIssue}
        onClickIssue={handleClickIssue}
      />

      <CreateBoardDialog
        open={createBoardOpen}
        onClose={() => setCreateBoardOpen(false)}
        onCreate={(name, type) => createBoard({ name, board_type: type }).then(b => {
          navigate(`/ws/${workspaceSlug}/${projectKey}/board/${b.id}`)
        })}
      />

      {boardData && (
        <BoardSettingsDialog
          open={settingsOpen}
          onClose={() => setSettingsOpen(false)}
          boardId={boardData.id}
          workspaceSlug={workspaceSlug!}
          projectKey={projectKey!}
        />
      )}
    </div>
  )
}
