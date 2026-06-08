import { useState, useMemo } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { useIssues } from '@/hooks/useIssues'
import { useSprints } from '@/hooks/useSprint'
import { FilterBar } from '@/components/filter/FilterBar'
import { StatusBadge } from '@/components/issue/StatusBadge'
import { PriorityIcon } from '@/components/issue/PriorityIcon'
import { IssueTypeIcon } from '@/components/issue/IssueTypeIcon'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { formatDate } from '@/lib/utils'
import { cn } from '@/lib/utils'
import { ChevronUp, ChevronDown, ChevronsUpDown, X } from 'lucide-react'
import type { Issue } from '@/types/issue'

// ---------------------------------------------------------------------------
// Sort helpers
// ---------------------------------------------------------------------------

type SortDir = 'asc' | 'desc' | null
type SortField = 'key' | 'title' | 'status' | 'priority' | 'assignee' | 'sprint_id' | 'due_date' | 'estimate_points'

const PRIORITY_RANK: Record<string, number> = {
  urgent: 0,
  high: 1,
  medium: 2,
  low: 3,
  none: 4,
}

function compareIssues(a: Issue, b: Issue, field: SortField, dir: SortDir): number {
  if (!dir) return 0
  const mult = dir === 'asc' ? 1 : -1

  let cmp = 0
  switch (field) {
    case 'key':
      cmp = a.key.localeCompare(b.key, undefined, { numeric: true })
      break
    case 'title':
      cmp = a.title.localeCompare(b.title)
      break
    case 'status':
      cmp = (a.status?.name ?? '').localeCompare(b.status?.name ?? '')
      break
    case 'priority':
      cmp = (PRIORITY_RANK[a.priority] ?? 99) - (PRIORITY_RANK[b.priority] ?? 99)
      break
    case 'assignee': {
      const aName = a.assignees[0]?.display_name ?? a.assignees[0]?.email ?? ''
      const bName = b.assignees[0]?.display_name ?? b.assignees[0]?.email ?? ''
      cmp = aName.localeCompare(bName)
      break
    }
    case 'sprint_id':
      // Sorted by name at call-site — handled in the useMemo below
      cmp = (a.sprint_id ?? '').localeCompare(b.sprint_id ?? '')
      break
    case 'due_date':
      cmp = (a.due_date ?? '').localeCompare(b.due_date ?? '')
      break
    case 'estimate_points':
      cmp = (a.estimate_points ?? 0) - (b.estimate_points ?? 0)
      break
  }
  return cmp * mult
}

// ---------------------------------------------------------------------------
// Sort header
// ---------------------------------------------------------------------------

function SortHeader({
  label,
  field,
  sortField,
  sortDir,
  onSort,
  className,
}: {
  label: string
  field: SortField
  sortField: SortField | null
  sortDir: SortDir
  onSort: (f: SortField) => void
  className?: string
}) {
  const active = sortField === field
  return (
    <th
      className={cn(
        'px-3 py-2 text-left text-xs font-semibold text-muted-foreground uppercase tracking-wide cursor-pointer select-none hover:text-foreground transition-colors whitespace-nowrap',
        className,
      )}
      onClick={() => onSort(field)}
    >
      <span className="inline-flex items-center gap-1">
        {label}
        {active && sortDir === 'asc' ? (
          <ChevronUp className="h-3 w-3" />
        ) : active && sortDir === 'desc' ? (
          <ChevronDown className="h-3 w-3" />
        ) : (
          <ChevronsUpDown className="h-3 w-3 opacity-30" />
        )}
      </span>
    </th>
  )
}

// ---------------------------------------------------------------------------
// TableViewPage
// ---------------------------------------------------------------------------

export function TableViewPage() {
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey: string }>()
  const navigate = useNavigate()

  const [filterState, setFilterState] = useState<Record<string, unknown>>({})
  const [sortField, setSortField] = useState<SortField | null>(null)
  const [sortDir, setSortDir] = useState<SortDir>(null)
  const [sprintFilter, setSprintFilter] = useState<string>('')

  const { data: sprintsData } = useSprints(workspaceSlug!, projectKey!)
  const sprints = sprintsData ?? []
  const sprintNameMap = useMemo(() => {
    const map = new Map<string, string>()
    for (const s of sprintsData ?? []) map.set(s.id, s.name)
    return map
  }, [sprintsData])

  const { data: issuesData, isLoading } = useIssues(workspaceSlug, projectKey, {
    page_size: 500,
    q: filterState.q as string | undefined,
    priority: filterState.priority as string[] | undefined,
    assignee_id: filterState.assignee_id as string | undefined,
    sprint_id: sprintFilter || undefined,
  })

  const handleSort = (field: SortField) => {
    if (sortField !== field) {
      setSortField(field)
      setSortDir('asc')
    } else if (sortDir === 'asc') {
      setSortDir('desc')
    } else {
      setSortField(null)
      setSortDir(null)
    }
  }

  const sortedIssues = useMemo(() => {
    const items = issuesData?.items ?? []
    if (!sortField || !sortDir) return items
    return [...items].sort((a, b) => compareIssues(a, b, sortField, sortDir))
  }, [issuesData, sortField, sortDir])

  const handleRowClick = (issue: Issue) => {
    navigate(`?issue=${issue.key}`)
  }

  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center gap-2 px-4 py-2 border-b bg-background flex-shrink-0">
        <FilterBar
          workspaceSlug={workspaceSlug ?? ''}
          filterState={filterState}
          onChange={setFilterState}
        />
        <select
          className="h-8 text-xs border rounded-md px-2 py-1 bg-background"
          value={sprintFilter}
          onChange={e => setSprintFilter(e.target.value)}
        >
          <option value="">All sprints</option>
          {sprints.map(s => (
            <option key={s.id} value={s.id}>{s.name} ({s.status})</option>
          ))}
        </select>
        {sprintFilter && (
          <Button variant="ghost" size="sm" className="h-8 text-xs gap-1" onClick={() => setSprintFilter('')}>
            <X className="h-3 w-3" /> Clear sprint
          </Button>
        )}
      </div>

      <div className="flex-1 overflow-auto">
        {isLoading ? (
          <div className="p-4 space-y-2">
            {Array.from({ length: 8 }).map((_, i) => (
              <Skeleton key={i} className="h-10 w-full rounded" />
            ))}
          </div>
        ) : (
          <table className="w-full min-w-[720px] text-sm border-collapse">
            <thead className="sticky top-0 bg-background border-b z-10">
              <tr>
                <SortHeader label="Key" field="key" sortField={sortField} sortDir={sortDir} onSort={handleSort} className="w-28" />
                <SortHeader label="Title" field="title" sortField={sortField} sortDir={sortDir} onSort={handleSort} />
                <SortHeader label="Status" field="status" sortField={sortField} sortDir={sortDir} onSort={handleSort} className="w-36" />
                <SortHeader label="Priority" field="priority" sortField={sortField} sortDir={sortDir} onSort={handleSort} className="w-28" />
                <SortHeader label="Assignee" field="assignee" sortField={sortField} sortDir={sortDir} onSort={handleSort} className="w-40" />
                <SortHeader label="Sprint" field="sprint_id" sortField={sortField} sortDir={sortDir} onSort={handleSort} className="w-32" />
                <SortHeader label="Due date" field="due_date" sortField={sortField} sortDir={sortDir} onSort={handleSort} className="w-32" />
                <SortHeader label="Points" field="estimate_points" sortField={sortField} sortDir={sortDir} onSort={handleSort} className="w-20 text-right" />
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {sortedIssues.length === 0 ? (
                <tr>
                  <td colSpan={8} className="text-center py-16 text-muted-foreground text-sm">
                    No issues found
                  </td>
                </tr>
              ) : (
                sortedIssues.map((issue) => {
                  const primaryAssignee = issue.assignees[0]
                  return (
                    <tr
                      key={issue.id}
                      className="hover:bg-muted/40 cursor-pointer transition-colors"
                      onClick={() => handleRowClick(issue)}
                    >
                      {/* Key + type icon */}
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        <span className="inline-flex items-center gap-1.5">
                          <IssueTypeIcon
                            name={issue.issue_type?.name}
                            icon={issue.issue_type?.icon}
                            color={issue.issue_type?.color}
                          />
                          <span className="text-xs font-mono text-muted-foreground">{issue.key}</span>
                        </span>
                      </td>

                      {/* Title */}
                      <td className="px-3 py-2.5 max-w-0">
                        <span className="block truncate font-medium text-foreground">
                          {issue.title}
                        </span>
                      </td>

                      {/* Status */}
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        {issue.status ? (
                          <StatusBadge
                            name={issue.status.name}
                            color={issue.status.color}
                            category={issue.status.category}
                          />
                        ) : (
                          <span className="text-xs text-muted-foreground">—</span>
                        )}
                      </td>

                      {/* Priority */}
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        <PriorityIcon priority={issue.priority} showLabel />
                      </td>

                      {/* Assignee */}
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        {primaryAssignee ? (
                          <span className="text-sm truncate max-w-[10rem] block">
                            {primaryAssignee.display_name ?? primaryAssignee.email}
                          </span>
                        ) : (
                          <span className="text-xs text-muted-foreground">Unassigned</span>
                        )}
                      </td>

                      {/* Sprint */}
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        <span className="text-xs text-muted-foreground">
                          {issue.sprint_id ? (sprintNameMap.get(issue.sprint_id) ?? '—') : '—'}
                        </span>
                      </td>

                      {/* Due date */}
                      <td className="px-3 py-2.5 whitespace-nowrap">
                        {issue.due_date ? (
                          <span
                            className={cn(
                              'text-xs',
                              new Date(issue.due_date) < new Date()
                                ? 'text-destructive font-medium'
                                : 'text-muted-foreground',
                            )}
                          >
                            {formatDate(issue.due_date)}
                          </span>
                        ) : (
                          <span className="text-xs text-muted-foreground">—</span>
                        )}
                      </td>

                      {/* Points */}
                      <td className="px-3 py-2.5 whitespace-nowrap text-right">
                        {issue.estimate_points != null ? (
                          <span className="text-xs font-medium tabular-nums">
                            {issue.estimate_points}
                          </span>
                        ) : (
                          <span className="text-xs text-muted-foreground">—</span>
                        )}
                      </td>
                    </tr>
                  )
                })
              )}
            </tbody>
          </table>
        )}
      </div>

      {/* Footer: count */}
      {!isLoading && (
        <div className="px-4 py-2 border-t text-xs text-muted-foreground flex-shrink-0">
          {sortedIssues.length} issue{sortedIssues.length !== 1 ? 's' : ''}
        </div>
      )}
    </div>
  )
}
