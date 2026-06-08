import { useMemo } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { format, isPast, parseISO, isThisWeek } from 'date-fns'
import { useMyWork } from '@/hooks/useWorkspaceOverview'
import { StatusBadge } from '@/components/issue/StatusBadge'
import { PriorityIcon } from '@/components/issue/PriorityIcon'
import { Skeleton } from '@/components/ui/skeleton'
import { LayoutDashboard, AlertCircle, CalendarClock, CheckSquare } from 'lucide-react'
import { cn } from '@/lib/utils'
import type { MyWorkIssue } from '@/hooks/useWorkspaceOverview'

export function MyWorkPage() {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const navigate = useNavigate()
  const { data: issues, isLoading } = useMyWork(workspaceSlug)

  // Compute summary counts
  const summary = useMemo(() => {
    if (!issues) return { total: 0, overdue: 0, dueThisWeek: 0 }
    const today = new Date()
    today.setHours(0, 0, 0, 0)
    let overdue = 0
    let dueThisWeek = 0
    for (const issue of issues) {
      if (issue.due_date) {
        const d = parseISO(issue.due_date)
        if (isPast(d) && format(d, 'yyyy-MM-dd') < format(today, 'yyyy-MM-dd')) {
          overdue++
        } else if (isThisWeek(d, { weekStartsOn: 1 })) {
          dueThisWeek++
        }
      }
    }
    return { total: issues.length, overdue, dueThisWeek }
  }, [issues])

  // Group by project
  const grouped = useMemo(() => {
    if (!issues) return []
    const map = new Map<string, { projectName: string; projectKey: string; items: MyWorkIssue[] }>()
    for (const issue of issues) {
      if (!map.has(issue.project_key)) {
        map.set(issue.project_key, {
          projectName: issue.project_name,
          projectKey: issue.project_key,
          items: [],
        })
      }
      map.get(issue.project_key)!.items.push(issue)
    }
    return Array.from(map.values())
  }, [issues])

  if (isLoading) {
    return (
      <div className="p-6 max-w-4xl mx-auto space-y-4">
        <Skeleton className="h-8 w-48" />
        <Skeleton className="h-24 w-full rounded-xl" />
        <Skeleton className="h-64 w-full rounded-xl" />
      </div>
    )
  }

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex items-center gap-3">
        <LayoutDashboard className="h-6 w-6 text-primary" />
        <div>
          <h1 className="text-2xl font-bold">My Work</h1>
          <p className="text-sm text-muted-foreground mt-0.5">
            Issues assigned to you across all projects
          </p>
        </div>
      </div>

      {/* Summary cards */}
      <div className="grid grid-cols-3 gap-4">
        <div className="rounded-xl border bg-card p-4 flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-primary/10 flex items-center justify-center flex-shrink-0">
            <CheckSquare className="h-5 w-5 text-primary" />
          </div>
          <div>
            <p className="text-2xl font-bold">{summary.total}</p>
            <p className="text-xs text-muted-foreground">Total assigned</p>
          </div>
        </div>
        <div className={cn(
          'rounded-xl border bg-card p-4 flex items-center gap-3',
          summary.overdue > 0 && 'border-red-200 bg-red-50/50 dark:bg-red-950/20',
        )}>
          <div className={cn(
            'h-9 w-9 rounded-lg flex items-center justify-center flex-shrink-0',
            summary.overdue > 0 ? 'bg-red-100 dark:bg-red-900/30' : 'bg-muted',
          )}>
            <AlertCircle className={cn(
              'h-5 w-5',
              summary.overdue > 0 ? 'text-red-600 dark:text-red-400' : 'text-muted-foreground',
            )} />
          </div>
          <div>
            <p className={cn(
              'text-2xl font-bold',
              summary.overdue > 0 && 'text-red-600 dark:text-red-400',
            )}>{summary.overdue}</p>
            <p className="text-xs text-muted-foreground">Overdue</p>
          </div>
        </div>
        <div className="rounded-xl border bg-card p-4 flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-amber-100 dark:bg-amber-900/30 flex items-center justify-center flex-shrink-0">
            <CalendarClock className="h-5 w-5 text-amber-600 dark:text-amber-400" />
          </div>
          <div>
            <p className="text-2xl font-bold">{summary.dueThisWeek}</p>
            <p className="text-xs text-muted-foreground">Due this week</p>
          </div>
        </div>
      </div>

      {/* Issue list grouped by project */}
      {grouped.length === 0 ? (
        <div className="flex flex-col items-center justify-center py-24 text-center space-y-3">
          <div className="h-16 w-16 rounded-2xl bg-muted flex items-center justify-center">
            <CheckSquare className="h-8 w-8 text-muted-foreground" />
          </div>
          <div>
            <h3 className="font-semibold text-lg">No items assigned to you</h3>
            <p className="text-sm text-muted-foreground mt-1">
              Issues assigned to you across all projects will appear here
            </p>
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          {grouped.map(group => (
            <ProjectGroup
              key={group.projectKey}
              projectName={group.projectName}
              projectKey={group.projectKey}
              items={group.items}
              workspaceSlug={workspaceSlug!}
              onNavigate={(issueKey) =>
                navigate(`/ws/${workspaceSlug}/${group.projectKey}/board?issue=${issueKey}`)
              }
            />
          ))}
        </div>
      )}
    </div>
  )
}

function ProjectGroup({
  projectName,
  projectKey,
  items,
  workspaceSlug: _workspaceSlug,
  onNavigate,
}: {
  projectName: string
  projectKey: string
  items: MyWorkIssue[]
  workspaceSlug: string
  onNavigate: (issueKey: string) => void
}) {
  return (
    <div className="space-y-1">
      {/* Project header */}
      <div className="flex items-center gap-2 mb-2">
        <div className="h-5 w-5 rounded text-[10px] font-bold bg-primary/20 text-primary flex items-center justify-center flex-shrink-0">
          {projectKey.slice(0, 2)}
        </div>
        <h2 className="text-sm font-semibold text-foreground">{projectName}</h2>
        <span className="text-xs font-mono text-muted-foreground">{projectKey}</span>
        <span className="ml-auto text-xs text-muted-foreground">{items.length} issue{items.length !== 1 ? 's' : ''}</span>
      </div>

      {/* Issue rows */}
      <div className="rounded-xl border divide-y overflow-hidden">
        {items.map(issue => (
          <IssueRow
            key={issue.id}
            issue={issue}
            onClick={() => onNavigate(issue.key)}
          />
        ))}
      </div>
    </div>
  )
}

function IssueRow({ issue, onClick }: { issue: MyWorkIssue; onClick: () => void }) {
  const today = new Date()
  today.setHours(0, 0, 0, 0)
  const isOverdue = !!issue.due_date &&
    parseISO(issue.due_date) < today &&
    format(parseISO(issue.due_date), 'yyyy-MM-dd') < format(today, 'yyyy-MM-dd')

  return (
    <button
      className="w-full flex items-center gap-3 px-4 py-2.5 bg-card hover:bg-muted/50 transition-colors text-left"
      onClick={onClick}
    >
      {/* Priority */}
      <PriorityIcon priority={issue.priority} className="flex-shrink-0" />

      {/* Key */}
      <span className="font-mono text-xs text-muted-foreground w-20 flex-shrink-0">
        {issue.key}
      </span>

      {/* Title */}
      <span className="flex-1 text-sm truncate">{issue.title}</span>

      {/* Status */}
      {issue.status_name && (
        <StatusBadge
          name={issue.status_name}
          color={issue.status_color ?? '#888'}
          category={issue.status_category}
          className="flex-shrink-0"
        />
      )}

      {/* Sprint */}
      {issue.sprint_name && (
        <span className="text-xs text-muted-foreground hidden md:block flex-shrink-0 max-w-[120px] truncate">
          {issue.sprint_name}
        </span>
      )}

      {/* Due date */}
      {issue.due_date && (
        <span className={cn(
          'text-xs flex-shrink-0',
          isOverdue ? 'text-red-600 dark:text-red-400 font-medium' : 'text-muted-foreground',
        )}>
          {isOverdue ? 'Overdue · ' : ''}
          {format(parseISO(issue.due_date), 'MMM d')}
        </span>
      )}
    </button>
  )
}
