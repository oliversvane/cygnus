import { useParams } from 'react-router-dom'
import { useBoards, useBoard } from '@/hooks/useBoard'
import { useIssues, useMoveIssue, useCreateIssue } from '@/hooks/useIssues'
import { useSprints } from '@/hooks/useSprint'
import { useProject } from '@/hooks/useProject'
import { useProjectRealtime } from '@/hooks/useRealtime'
import { KanbanBoard } from '@/components/board/KanbanBoard'
import { Skeleton } from '@/components/ui/skeleton'
import { Button } from '@/components/ui/button'
import type { Issue } from '@/types/issue'
import { AlertCircle, Zap } from 'lucide-react'
import { formatDate } from '@/lib/utils'

export function ScrumPage() {
  const { workspaceSlug, projectKey } = useParams<{
    workspaceSlug: string
    projectKey: string
  }>()

  const { data: project } = useProject(workspaceSlug, projectKey)
  const { data: sprints, isLoading: sprintsLoading } = useSprints(workspaceSlug!, projectKey!)
  const { data: boards, isLoading: boardsLoading } = useBoards(workspaceSlug!, projectKey!)

  const activeSprint = sprints?.find(s => s.status === 'active')
  const scrumBoard = boards?.find(b => b.board_type === 'scrum') ?? boards?.[0]

  const { data: boardData, isLoading: boardLoading } = useBoard(
    workspaceSlug!,
    projectKey!,
    scrumBoard?.id,
  )

  const { data: issuesData, isLoading: issuesLoading } = useIssues(
    workspaceSlug,
    projectKey,
    { sprint_id: activeSprint?.id, page_size: 200 },
  )

  const { mutateAsync: moveIssue } = useMoveIssue(workspaceSlug!, projectKey!)
  const { mutateAsync: createIssue } = useCreateIssue(workspaceSlug!, projectKey!)

  useProjectRealtime(workspaceSlug!, projectKey!, project?.id)

  const isLoading = sprintsLoading || boardsLoading || boardLoading || issuesLoading

  if (isLoading) {
    return (
      <div className="flex flex-col h-full">
        <Skeleton className="h-16 w-full flex-shrink-0" />
        <div className="flex gap-4 p-4 flex-1 overflow-hidden">
          {[1, 2, 3].map(i => (
            <div key={i} className="w-72 flex-shrink-0 space-y-2">
              <Skeleton className="h-10 w-full" />
              <Skeleton className="h-32 w-full" />
              <Skeleton className="h-24 w-full" />
            </div>
          ))}
        </div>
      </div>
    )
  }

  if (!activeSprint) {
    return (
      <div className="flex flex-col items-center justify-center h-full gap-4 text-center p-6">
        <div className="h-20 w-20 rounded-2xl bg-muted flex items-center justify-center">
          <Zap className="h-10 w-10 text-muted-foreground" />
        </div>
        <div>
          <h3 className="text-lg font-semibold">No active sprint</h3>
          <p className="text-muted-foreground text-sm mt-1">
            Start a sprint from the Backlog page to see issues here.
          </p>
        </div>
        <Button variant="outline" onClick={() => history.back()}>Go to Backlog</Button>
      </div>
    )
  }

  if (!boardData) {
    return (
      <div className="flex flex-col items-center justify-center h-full gap-4">
        <AlertCircle className="h-12 w-12 text-muted-foreground" />
        <p className="text-muted-foreground">No board configured</p>
      </div>
    )
  }

  const allIssues = issuesData?.items ?? []
  const issuesByColumn: Record<string, Issue[]> = {}

  for (const col of boardData.columns) {
    issuesByColumn[col.id] = []
  }

  for (const issue of allIssues) {
    const col = boardData.columns.find(c => c.status_id === issue.status_id)
    if (col) {
      issuesByColumn[col.id] = [...(issuesByColumn[col.id] ?? []), issue]
    } else {
      const firstCol = boardData.columns[0]
      if (firstCol) issuesByColumn[firstCol.id] = [...(issuesByColumn[firstCol.id] ?? []), issue]
    }
  }

  const completedCount = allIssues.filter(i => i.status?.category === 'done').length
  const totalCount = allIssues.length
  const progressPct = totalCount > 0 ? Math.round((completedCount / totalCount) * 100) : 0

  return (
    <div className="flex flex-col h-full">
      {/* Sprint info banner */}
      <div className="flex items-center justify-between px-4 py-3 border-b bg-primary/5 flex-shrink-0">
        <div className="flex items-center gap-4">
          <div>
            <h2 className="text-sm font-semibold flex items-center gap-2">
              <Zap className="h-4 w-4 text-primary" />
              {activeSprint.name}
            </h2>
            {activeSprint.start_date && activeSprint.end_date && (
              <p className="text-xs text-muted-foreground">
                {formatDate(activeSprint.start_date, 'MMM d')} – {formatDate(activeSprint.end_date, 'MMM d, yyyy')}
              </p>
            )}
          </div>
          <div className="flex items-center gap-2">
            <div className="h-2 w-32 rounded-full bg-muted overflow-hidden">
              <div
                className="h-full bg-primary rounded-full transition-all"
                style={{ width: `${progressPct}%` }}
              />
            </div>
            <span className="text-xs text-muted-foreground">
              {completedCount}/{totalCount} done
            </span>
          </div>
        </div>
        {activeSprint.goal && (
          <p className="text-xs text-muted-foreground max-w-xs truncate hidden lg:block">
            Goal: {activeSprint.goal}
          </p>
        )}
      </div>

      <KanbanBoard
        board={boardData}
        issuesByColumn={issuesByColumn}
        onMoveIssue={async (_, issueKey, targetStatusId) => {
          await moveIssue({ issueKey, status_id: targetStatusId })
        }}
        onCreateIssue={async (_, title, statusId) => {
          await createIssue({ title, status_id: statusId, sprint_id: activeSprint.id })
        }}
      />
    </div>
  )
}
