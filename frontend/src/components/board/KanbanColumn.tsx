import { useState } from 'react'
import { useDroppable } from '@dnd-kit/core'
import { SortableContext, verticalListSortingStrategy } from '@dnd-kit/sortable'
import type { BoardColumn as BoardColumnType } from '@/types/board'
import type { Issue } from '@/types/issue'
import { KanbanCard } from './KanbanCard'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Plus, MoreHorizontal, AlertTriangle } from 'lucide-react'
import { cn } from '@/lib/utils'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'

interface KanbanColumnProps {
  column: BoardColumnType
  issues: Issue[]
  onClickIssue?: (issue: Issue) => void
  onAddIssue?: (columnId: string, title: string) => void
  onEditColumn?: () => void
  onDeleteColumn?: () => void
  /** When true, suppresses the column header (used in swimlane rows where headers are shown separately) */
  hideHeader?: boolean
}

export function KanbanColumn({ column, issues, onClickIssue, onAddIssue, onEditColumn, onDeleteColumn, hideHeader = false }: KanbanColumnProps) {
  const [addingIssue, setAddingIssue] = useState(false)
  const [newTitle, setNewTitle] = useState('')

  const { setNodeRef, isOver } = useDroppable({ id: column.id })

  const issueCount = issues.length
  const wipExceeded = column.wip_limit != null && issueCount > column.wip_limit

  const handleAddIssue = () => {
    if (newTitle.trim()) {
      onAddIssue?.(column.id, newTitle.trim())
      setNewTitle('')
      setAddingIssue(false)
    }
  }

  return (
    <div
      className={cn(
        'flex flex-col rounded-lg border bg-muted/30 min-w-[280px] max-w-[320px] w-72',
        isOver && 'border-primary/50 bg-primary/5',
      )}
    >
      {/* Column header */}
      {!hideHeader && (<div className="flex items-center justify-between px-3 py-2.5 border-b">
        <div className="flex items-center gap-2">
          {column.color && (
            <div className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: column.color }} />
          )}
          <h3 className="text-sm font-semibold text-foreground">{column.name}</h3>
          <span className={cn(
            'inline-flex items-center justify-center rounded-full text-xs font-medium px-1.5 py-0.5 min-w-[1.25rem]',
            wipExceeded
              ? 'bg-destructive/10 text-destructive'
              : 'bg-muted text-muted-foreground',
          )}>
            {issueCount}
          </span>
          {column.wip_limit != null && (
            <span className="text-xs text-muted-foreground">/ {column.wip_limit}</span>
          )}
        </div>
        <div className="flex items-center gap-1">
          {wipExceeded && (
            <AlertTriangle className="h-3.5 w-3.5 text-destructive" />
          )}
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="ghost" size="icon" className="h-7 w-7">
                <MoreHorizontal className="h-3.5 w-3.5" />
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end">
              {onEditColumn && <DropdownMenuItem onClick={onEditColumn}>Edit column</DropdownMenuItem>}
              {onDeleteColumn && <DropdownMenuItem className="text-destructive" onClick={onDeleteColumn}>Delete column</DropdownMenuItem>}
              {!onEditColumn && !onDeleteColumn && (
                <DropdownMenuItem disabled className="text-xs text-muted-foreground">Open board settings to edit</DropdownMenuItem>
              )}
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>)}

      {/* Issue list */}
      <ScrollArea className="flex-1 max-h-[calc(100vh-240px)]">
        <SortableContext
          items={issues.map((i) => i.id)}
          strategy={verticalListSortingStrategy}
        >
          <div ref={setNodeRef} className="flex flex-col gap-2 p-2 min-h-[60px]">
            {issues.map((issue) => (
              <KanbanCard
                key={issue.id}
                issue={issue}
                onClickIssue={onClickIssue}
              />
            ))}
            {issues.length === 0 && (
              <div className="flex items-center justify-center h-16 text-xs text-muted-foreground border border-dashed border-border rounded-md">
                Drop issues here
              </div>
            )}
          </div>
        </SortableContext>
      </ScrollArea>

      {/* Add issue */}
      <div className="p-2 border-t">
        {addingIssue ? (
          <div className="space-y-1.5">
            <Input
              autoFocus
              value={newTitle}
              onChange={(e) => setNewTitle(e.target.value)}
              placeholder="Issue title..."
              className="h-8 text-sm"
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleAddIssue()
                if (e.key === 'Escape') { setAddingIssue(false); setNewTitle('') }
              }}
            />
            <div className="flex gap-1">
              <Button size="sm" className="h-7 text-xs flex-1" onClick={handleAddIssue}>
                Add
              </Button>
              <Button size="sm" variant="ghost" className="h-7 text-xs" onClick={() => { setAddingIssue(false); setNewTitle('') }}>
                Cancel
              </Button>
            </div>
          </div>
        ) : (
          <Button
            variant="ghost"
            className="w-full h-8 text-xs text-muted-foreground justify-start gap-1"
            onClick={() => setAddingIssue(true)}
          >
            <Plus className="h-3.5 w-3.5" />
            Add issue
          </Button>
        )}
      </div>
    </div>
  )
}
