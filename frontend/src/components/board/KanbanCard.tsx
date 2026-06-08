import { useSortable } from '@dnd-kit/sortable'
import { CSS } from '@dnd-kit/utilities'
import type { Issue } from '@/types/issue'
import { IssueCard } from '@/components/issue/IssueCard'

interface KanbanCardProps {
  issue: Issue
  onClickIssue?: (issue: Issue) => void
}

export function KanbanCard({ issue, onClickIssue }: KanbanCardProps) {
  const {
    attributes,
    listeners,
    setNodeRef,
    transform,
    transition,
    isDragging,
  } = useSortable({ id: issue.id, data: { issue } })

  const style = {
    transform: CSS.Transform.toString(transform),
    transition,
  }

  return (
    <div ref={setNodeRef} style={style} {...attributes} {...listeners}>
      <IssueCard
        issue={issue}
        isDragging={isDragging}
        onClick={() => onClickIssue?.(issue)}
      />
    </div>
  )
}
