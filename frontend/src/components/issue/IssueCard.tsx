import { cn, formatDate } from '@/lib/utils'
import type { Issue } from '@/types/issue'
import { StatusBadge } from './StatusBadge'
import { PriorityIcon } from './PriorityIcon'
import { IssueTypeIcon } from './IssueTypeIcon'
import { Avatar, AvatarFallback } from '@/components/ui/avatar'
import { GripVertical } from 'lucide-react'

interface IssueCardProps {
  issue: Issue
  onClick?: () => void
  isDragging?: boolean
  className?: string
}

function getInitials(email: string, displayName?: string): string {
  if (displayName) {
    return displayName.split(' ').map(n => n[0]).join('').toUpperCase().slice(0, 2)
  }
  return email.slice(0, 2).toUpperCase()
}

export function IssueCard({ issue, onClick, isDragging, className }: IssueCardProps) {
  const isOverdue = issue.due_date && new Date(issue.due_date) < new Date() && issue.status?.category !== 'done'

  return (
    <div
      className={cn(
        'group relative rounded-md border bg-card p-3 text-card-foreground shadow-sm',
        'hover:border-primary/50 hover:shadow-md transition-all duration-150',
        'cursor-pointer select-none',
        isDragging && 'opacity-50 shadow-lg rotate-2 scale-105',
        className,
      )}
      onClick={onClick}
    >
      {/* Drag handle */}
      <div className="absolute left-1 top-1/2 -translate-y-1/2 opacity-0 group-hover:opacity-40 transition-opacity">
        <GripVertical className="h-4 w-4 text-muted-foreground" />
      </div>

      <div className="space-y-2 pl-1">
        {/* Top row: type icon + key */}
        <div className="flex items-center gap-1.5">
          {issue.issue_type && (
            <IssueTypeIcon
              name={issue.issue_type.name}
              icon={issue.issue_type.icon}
              color={issue.issue_type.color}
            />
          )}
          <span className="text-xs font-mono text-muted-foreground">{issue.key}</span>
          {issue.parent_key && (
            <span className="text-[10px] text-muted-foreground/60 flex items-center gap-0.5" title={`Sub-item of ${issue.parent_key}`}>
              ↳ {issue.parent_key}
            </span>
          )}
          <div className="ml-auto flex items-center gap-1">
            <PriorityIcon priority={issue.priority} />
          </div>
        </div>

        {/* Title */}
        <p className="text-sm font-medium leading-snug line-clamp-2 pr-1">
          {issue.title}
        </p>

        {/* Labels */}
        {issue.labels.length > 0 && (
          <div className="flex flex-wrap gap-1">
            {issue.labels.map((label) => (
              <span
                key={label.id}
                className="inline-flex items-center rounded-full px-1.5 py-0.5 text-xs font-medium"
                style={{ backgroundColor: label.color + '22', color: label.color, border: `1px solid ${label.color}44` }}
              >
                {label.name}
              </span>
            ))}
          </div>
        )}

        {/* Bottom row: status, points, due date, assignees */}
        <div className="flex items-center justify-between gap-2 pt-0.5">
          <div className="flex items-center gap-2 min-w-0">
            {issue.status && (
              <StatusBadge
                name={issue.status.name}
                color={issue.status.color}
                category={issue.status.category}
              />
            )}
          </div>

          <div className="flex items-center gap-2 flex-shrink-0">
            {issue.estimate_points !== undefined && (
              <span className="inline-flex items-center justify-center h-5 w-5 rounded-full bg-muted text-xs font-medium text-muted-foreground">
                {issue.estimate_points}
              </span>
            )}

            {issue.due_date && (
              <span className={cn('text-xs', isOverdue ? 'text-red-500 font-medium' : 'text-muted-foreground')}>
                {formatDate(issue.due_date, 'MMM d')}
              </span>
            )}

            {issue.assignees.length > 0 && (
              <div className="flex -space-x-1">
                {issue.assignees.slice(0, 3).map((a) => (
                  <Avatar key={a.user_id} className="h-5 w-5 ring-1 ring-background">
                    <AvatarFallback className="text-[10px]">
                      {getInitials(a.email, a.display_name)}
                    </AvatarFallback>
                  </Avatar>
                ))}
                {issue.assignees.length > 3 && (
                  <div className="flex h-5 w-5 items-center justify-center rounded-full bg-muted ring-1 ring-background">
                    <span className="text-[10px] font-medium text-muted-foreground">
                      +{issue.assignees.length - 3}
                    </span>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
