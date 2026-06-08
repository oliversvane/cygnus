import { useState, useCallback, useMemo } from 'react'
import { useParams } from 'react-router-dom'
import {
  DndContext,
  DragOverlay,
  PointerSensor,
  useSensor,
  useSensors,
  type DragStartEvent,
  type DragEndEvent,
  closestCorners,
} from '@dnd-kit/core'
import type { Board } from '@/types/board'
import type { Issue } from '@/types/issue'
import { KanbanColumn } from './KanbanColumn'
import { IssueCard } from '@/components/issue/IssueCard'
import { FilterBar } from '@/components/filter/FilterBar'
import { useBoardStore } from '@/stores/boardStore'
import { useWorkspaceMembers } from '@/hooks/useWorkspace'
import { cn } from '@/lib/utils'

// ---------------------------------------------------------------------------
// Swimlane helpers
// ---------------------------------------------------------------------------

const PRIORITY_ORDER = ['urgent', 'high', 'medium', 'low', 'none'] as const

function getSwimlaneKey(issue: Issue, swimlaneBy: string): string {
  switch (swimlaneBy) {
    case 'assignee': {
      const first = issue.assignees[0]
      return first ? first.user_id : '__unassigned__'
    }
    case 'priority':
      return issue.priority ?? 'none'
    case 'epic':
      return issue.epic_id ?? '__no_epic__'
    default:
      return '__all__'
  }
}

function getSwimlaneLabel(key: string, swimlaneBy: string, members: Array<{ user_id: string; email: string; display_name?: string }>): string {
  if (key === '__unassigned__') return 'Unassigned'
  if (key === '__no_epic__') return 'No epic'
  if (key === '__all__') return 'All issues'
  if (swimlaneBy === 'assignee') {
    const member = members.find(m => m.user_id === key)
    return member ? (member.display_name ?? member.email) : key
  }
  if (swimlaneBy === 'priority') {
    const labels: Record<string, string> = { urgent: 'Urgent', high: 'High', medium: 'Medium', low: 'Low', none: 'No priority' }
    return labels[key] ?? key
  }
  return key
}

function orderLaneKeys(keys: string[], swimlaneBy: string): string[] {
  if (swimlaneBy === 'priority') {
    const ordered = PRIORITY_ORDER.filter(p => keys.includes(p))
    const rest = keys.filter(k => !PRIORITY_ORDER.includes(k as typeof PRIORITY_ORDER[number]))
    return [...ordered, ...rest]
  }
  // Put fallback lanes at the end
  const fallbacks = ['__unassigned__', '__no_epic__']
  const main = keys.filter(k => !fallbacks.includes(k)).sort()
  const tail = fallbacks.filter(k => keys.includes(k))
  return [...main, ...tail]
}

// ---------------------------------------------------------------------------
// KanbanBoard
// ---------------------------------------------------------------------------

interface KanbanBoardProps {
  board: Board
  issuesByColumn: Record<string, Issue[]>
  onMoveIssue: (issueId: string, issueKey: string, targetStatusId: string) => Promise<void>
  onCreateIssue?: (columnId: string, title: string, statusId?: string) => Promise<void>
  onClickIssue?: (issue: Issue) => void
}

export function KanbanBoard({
  board,
  issuesByColumn,
  onMoveIssue,
  onCreateIssue,
  onClickIssue,
}: KanbanBoardProps) {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const [activeIssue, setActiveIssue] = useState<Issue | null>(null)
  const [filterState, setFilterState] = useState<Record<string, unknown>>({})
  const { startDrag, commitDrag, revertDrag, clearDrag } = useBoardStore()
  const { data: members = [] } = useWorkspaceMembers(workspaceSlug)

  const sensors = useSensors(
    useSensor(PointerSensor, {
      activationConstraint: { distance: 8 },
    }),
  )

  const handleDragStart = useCallback((event: DragStartEvent) => {
    const issue = event.active.data.current?.issue as Issue | undefined
    if (issue) {
      setActiveIssue(issue)
      const sourceCol = board.columns.find(col =>
        issuesByColumn[col.id]?.some(i => i.id === issue.id)
      )
      startDrag(issue, sourceCol?.id ?? '')
    }
  }, [board.columns, issuesByColumn, startDrag])

  const handleDragEnd = useCallback(async (event: DragEndEvent) => {
    const { active, over } = event
    setActiveIssue(null)
    clearDrag()

    if (!over) return

    const issue = active.data.current?.issue as Issue | undefined
    if (!issue) return

    let targetColumnId = over.id as string
    const targetIssue = over.data.current?.issue as Issue | undefined
    if (targetIssue) {
      const col = board.columns.find(col =>
        issuesByColumn[col.id]?.some(i => i.id === targetIssue.id)
      )
      targetColumnId = col?.id ?? targetColumnId
    }

    const targetColumn = board.columns.find(c => c.id === targetColumnId)
    if (!targetColumn?.status_id) return

    commitDrag(issue.id, targetColumnId)

    try {
      await onMoveIssue(issue.id, issue.key, targetColumn.status_id)
    } catch {
      revertDrag(issue.id)
    }
  }, [board.columns, issuesByColumn, onMoveIssue, commitDrag, revertDrag, clearDrag])

  const searchQuery = (filterState.q as string) ?? ''

  const filteredIssuesByColumn = useMemo(() => {
    const selectedPriorities = new Set((filterState.priority as string[]) ?? [])
    const selectedAssignees = new Set((filterState.assignee_id ? [filterState.assignee_id as string] : []))
    const result: Record<string, Issue[]> = {}
    for (const col of board.columns) {
      let colIssues = issuesByColumn[col.id] ?? []
      if (searchQuery) {
        const q = searchQuery.toLowerCase()
        colIssues = colIssues.filter(
          i => i.title.toLowerCase().includes(q) || i.key.toLowerCase().includes(q)
        )
      }
      if (selectedPriorities.size > 0) {
        colIssues = colIssues.filter(i => selectedPriorities.has(i.priority))
      }
      if (selectedAssignees.size > 0) {
        colIssues = colIssues.filter(i =>
          i.assignees.some(a => selectedAssignees.has(a.user_id))
        )
      }
      result[col.id] = colIssues
    }
    return result
  }, [board.columns, issuesByColumn, searchQuery, filterState])

  const sortedColumns = [...board.columns].sort((a, b) => a.position - b.position)

  const swimlaneBy = board.config?.swimlane_by ?? board.swimlane_config?.swimlane_by ?? 'none'
  const useSwimlanes = swimlaneBy !== 'none'

  // Compute lane keys across all columns
  const laneKeys = useMemo(() => {
    if (!useSwimlanes) return []
    const keySet = new Set<string>()
    for (const col of sortedColumns) {
      for (const issue of filteredIssuesByColumn[col.id] ?? []) {
        keySet.add(getSwimlaneKey(issue, swimlaneBy))
      }
    }
    if (keySet.size === 0) keySet.add('__unassigned__')
    return orderLaneKeys([...keySet], swimlaneBy)
  }, [useSwimlanes, sortedColumns, filteredIssuesByColumn, swimlaneBy])

  return (
    <div className="flex flex-col h-full">
      {/* Toolbar — FilterBar */}
      <FilterBar
        workspaceSlug={workspaceSlug ?? ''}
        filterState={filterState}
        onChange={setFilterState}
      />

      {/* Board */}
      <div className="flex-1 overflow-auto">
        <DndContext
          sensors={sensors}
          collisionDetection={closestCorners}
          onDragStart={handleDragStart}
          onDragEnd={handleDragEnd}
        >
          {useSwimlanes ? (
            /* ---- Swimlane layout ---- */
            <div className="p-4 min-w-max">
              {/* Column headers row */}
              <div className="flex gap-4 mb-2 ml-36">
                {sortedColumns.map((col) => (
                  <div
                    key={col.id}
                    className="w-72 min-w-[280px] max-w-[320px] px-3 py-1.5 flex items-center gap-2"
                  >
                    {col.color && (
                      <span className="h-2.5 w-2.5 rounded-full flex-shrink-0" style={{ backgroundColor: col.color }} />
                    )}
                    <span className="text-sm font-semibold">{col.name}</span>
                  </div>
                ))}
              </div>

              {/* Swimlane rows */}
              {laneKeys.map((laneKey) => (
                <div key={laneKey} className="flex gap-0 mb-3">
                  {/* Lane header */}
                  <div className="w-36 flex-shrink-0 flex items-start pt-2 pr-3">
                    <span
                      className={cn(
                        'text-xs font-semibold px-2 py-1 rounded-md truncate max-w-full',
                        laneKey === '__unassigned__' || laneKey === '__no_epic__'
                          ? 'text-muted-foreground bg-muted'
                          : 'text-foreground bg-muted/60',
                      )}
                      title={getSwimlaneLabel(laneKey, swimlaneBy, members)}
                    >
                      {getSwimlaneLabel(laneKey, swimlaneBy, members)}
                    </span>
                  </div>

                  {/* Columns for this lane */}
                  <div className="flex gap-4">
                    {sortedColumns.map((column) => {
                      const laneIssues = (filteredIssuesByColumn[column.id] ?? []).filter(
                        i => getSwimlaneKey(i, swimlaneBy) === laneKey
                      )
                      return (
                        <KanbanColumn
                          key={column.id}
                          column={column}
                          issues={laneIssues}
                          onClickIssue={onClickIssue}
                          onAddIssue={(colId, title) => onCreateIssue?.(colId, title, column.status_id)}
                          hideHeader
                        />
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            /* ---- Flat column layout ---- */
            <div className="flex gap-4 p-4 items-start min-w-max">
              {sortedColumns.map((column) => (
                <KanbanColumn
                  key={column.id}
                  column={column}
                  issues={filteredIssuesByColumn[column.id] ?? []}
                  onClickIssue={onClickIssue}
                  onAddIssue={(colId, title) => onCreateIssue?.(colId, title, column.status_id)}
                />
              ))}
            </div>
          )}

          <DragOverlay>
            {activeIssue && (
              <IssueCard issue={activeIssue} isDragging className="shadow-2xl rotate-3" />
            )}
          </DragOverlay>
        </DndContext>
      </div>
    </div>
  )
}
