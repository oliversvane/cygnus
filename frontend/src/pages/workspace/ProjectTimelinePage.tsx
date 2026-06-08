import { useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  format,
  startOfMonth,
  endOfMonth,
  eachDayOfInterval,
  addMonths,
  subMonths,
  parseISO,
  differenceInCalendarDays,
  isBefore,
  isAfter,
} from 'date-fns'
import { useProjects } from '@/hooks/useProject'
import { useIssues } from '@/hooks/useIssues'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { ChevronLeft, ChevronRight, GanttChart } from 'lucide-react'
import { cn } from '@/lib/utils'
import type { Project } from '@/types/project'

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function getProjectStatus(project: Project): 'on-track' | 'ending-soon' | 'overdue' {
  const now = new Date()
  now.setHours(0, 0, 0, 0)
  if (!project.end_date) return 'on-track'
  const end = parseISO(project.end_date)
  if (isBefore(end, now)) return 'overdue'
  const daysLeft = differenceInCalendarDays(end, now)
  if (daysLeft < 7) return 'ending-soon'
  return 'on-track'
}

const STATUS_COLORS: Record<string, string> = {
  'on-track': 'bg-emerald-500',
  'ending-soon': 'bg-amber-500',
  overdue: 'bg-red-500',
}

const STATUS_LABEL: Record<string, string> = {
  'on-track': 'On track',
  'ending-soon': 'Ending soon',
  overdue: 'Overdue',
}

// ---------------------------------------------------------------------------
// Inline progress hook per project
// ---------------------------------------------------------------------------

function useProjectProgress(
  workspaceSlug: string,
  projectKey: string,
): { done: number; total: number } {
  const { data } = useIssues(workspaceSlug, projectKey, { page_size: 1000 })
  if (!data) return { done: 0, total: 0 }
  const issues = data.items ?? []
  const done = issues.filter(i => i.status?.category === 'done').length
  return { done, total: data.total ?? issues.length }
}

// ---------------------------------------------------------------------------
// Project bar row component
// ---------------------------------------------------------------------------

function ProjectBar({
  project,
  viewStart,
  viewEnd,
  totalDays,
  workspaceSlug,
}: {
  project: Project
  viewStart: Date
  viewEnd: Date
  totalDays: number
  workspaceSlug: string
}) {
  const navigate = useNavigate()
  const { done, total } = useProjectProgress(workspaceSlug, project.key)
  const progressPct = total > 0 ? Math.round((done / total) * 100) : 0
  const statusKey = getProjectStatus(project)

  if (!project.start_date || !project.end_date) {
    // No dates — show a placeholder chip
    return (
      <div className="flex items-center gap-3 py-2 px-4 border-b last:border-b-0">
        <div className="w-48 flex-shrink-0 flex items-center gap-2">
          <div className="h-5 w-5 rounded text-[10px] font-bold bg-primary/20 text-primary flex items-center justify-center flex-shrink-0">
            {project.key.slice(0, 2)}
          </div>
          <span className="text-sm font-medium truncate">{project.name}</span>
        </div>
        <span className="text-xs text-muted-foreground italic flex-1">No dates set</span>
        <span className="text-xs text-muted-foreground">{progressPct}%</span>
      </div>
    )
  }

  const projStart = parseISO(project.start_date)
  const projEnd = parseISO(project.end_date)

  // Clamp to view range
  const barStart = isBefore(projStart, viewStart) ? viewStart : projStart
  const barEnd = isAfter(projEnd, viewEnd) ? viewEnd : projEnd

  const startOffset = Math.max(0, differenceInCalendarDays(barStart, viewStart))
  const barLength = Math.max(1, differenceInCalendarDays(barEnd, barStart) + 1)

  const leftPct = (startOffset / totalDays) * 100
  const widthPct = (barLength / totalDays) * 100

  // Calculate progress fill relative to the visible bar portion.
  // If the project starts before the view, the progress fill should be offset.
  const fullProjectDays = Math.max(1, differenceInCalendarDays(projEnd, projStart) + 1)
  const progressDays = Math.round((progressPct / 100) * fullProjectDays)
  const progressEndDate = new Date(projStart.getTime() + progressDays * 86400000)
  // How much of the visible bar is filled by progress
  const visibleProgressDays = Math.max(0, Math.min(
    differenceInCalendarDays(progressEndDate, barStart),
    barLength,
  ))
  const visibleProgressPct = barLength > 0 ? (visibleProgressDays / barLength) * 100 : 0

  const isOutOfView = isAfter(projStart, viewEnd) || isBefore(projEnd, viewStart)

  return (
    <div
      className="flex items-center py-2 border-b last:border-b-0 hover:bg-muted/40 transition-colors cursor-pointer"
      onClick={() => navigate(`/ws/${workspaceSlug}/${project.key}/board`)}
    >
      {/* Project label */}
      <div className="w-48 flex-shrink-0 flex items-center gap-2 px-4">
        <div className="h-5 w-5 rounded text-[10px] font-bold bg-primary/20 text-primary flex items-center justify-center flex-shrink-0">
          {project.key.slice(0, 2)}
        </div>
        <div className="min-w-0">
          <p className="text-sm font-medium truncate">{project.name}</p>
          <p className="text-[10px] font-mono text-muted-foreground">{project.key}</p>
        </div>
      </div>

      {/* Gantt track */}
      <div className="flex-1 relative h-7 flex items-center">
        {isOutOfView ? (
          <div className="w-full flex items-center justify-center">
            <span className="text-xs text-muted-foreground italic">
              {isAfter(projStart, viewEnd) ? '→ starts later' : '← ended earlier'}
            </span>
          </div>
        ) : (
          <div
            className="absolute h-5 rounded-full flex items-center overflow-hidden"
            style={{
              left: `${leftPct}%`,
              width: `${widthPct}%`,
            }}
          >
            <div className={cn('absolute inset-0 rounded-full opacity-25', STATUS_COLORS[statusKey])} />
            <div
              className={cn('absolute left-0 top-0 bottom-0 rounded-full', STATUS_COLORS[statusKey])}
              style={{ width: `${Math.min(visibleProgressPct, 100)}%` }}
            />
            <span className="relative text-[10px] font-medium text-white px-2 truncate drop-shadow-sm">
              {progressPct}%
            </span>
          </div>
        )}
      </div>

      {/* Status chip */}
      <div className="w-24 flex-shrink-0 flex justify-end">
        <span className={cn(
          'inline-flex items-center gap-1 text-[10px] font-medium px-1.5 py-0.5 rounded-full border',
          statusKey === 'on-track' && 'bg-emerald-50 text-emerald-700 border-emerald-200',
          statusKey === 'ending-soon' && 'bg-amber-50 text-amber-700 border-amber-200',
          statusKey === 'overdue' && 'bg-red-50 text-red-700 border-red-200',
        )}>
          <span className={cn('h-1.5 w-1.5 rounded-full', STATUS_COLORS[statusKey])} />
          {STATUS_LABEL[statusKey]}
        </span>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Month column header
// ---------------------------------------------------------------------------

function MonthHeader({ days }: { days: Date[] }) {
  return (
    <div className="flex-1 relative h-7 border-b">
      {days.map((day, i) => {
        const widthPct = (1 / days.length) * 100
        const leftPct = (i / days.length) * 100
        const isFirstOfMonth = day.getDate() === 1
        const isWeekStart = day.getDay() === 0
        return (
          <div
            key={day.toISOString()}
            className="absolute top-0 bottom-0 flex items-end justify-start"
            style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
          >
            {isFirstOfMonth && (
              <span className="text-[10px] text-muted-foreground pl-0.5 pb-0.5">
                {format(day, 'MMM d')}
              </span>
            )}
            {!isFirstOfMonth && isWeekStart && (
              <span className="text-[10px] text-muted-foreground/50 pl-0.5 pb-0.5">
                {format(day, 'd')}
              </span>
            )}
          </div>
        )
      })}
    </div>
  )
}

// ---------------------------------------------------------------------------
// Main page
// ---------------------------------------------------------------------------

export function ProjectTimelinePage() {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const { data: projects, isLoading } = useProjects(workspaceSlug)

  const [currentMonth, setCurrentMonth] = useState(new Date())

  // View window: 3 months centred on current
  const viewStart = startOfMonth(subMonths(currentMonth, 0))
  const viewEnd = endOfMonth(addMonths(currentMonth, 2))
  const days = eachDayOfInterval({ start: viewStart, end: viewEnd })
  const totalDays = days.length

  if (isLoading) {
    return (
      <div className="p-6 space-y-4 max-w-6xl mx-auto">
        <Skeleton className="h-8 w-48" />
        <Skeleton className="h-10 w-full" />
        {[1, 2, 3].map(i => <Skeleton key={i} className="h-12 w-full rounded-lg" />)}
      </div>
    )
  }

  return (
    <div className="flex flex-col h-full">
      {/* Toolbar */}
      <div className="flex items-center gap-2 px-4 py-2 border-b bg-background flex-shrink-0">
        <GanttChart className="h-4 w-4 text-muted-foreground" />
        <h2 className="text-sm font-semibold mr-2">Project Timeline</h2>
        <Button
          variant="outline"
          size="icon"
          className="h-7 w-7"
          onClick={() => setCurrentMonth(m => subMonths(m, 1))}
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </Button>
        <Button
          variant="outline"
          size="sm"
          className="h-7 text-xs"
          onClick={() => setCurrentMonth(new Date())}
        >
          Today
        </Button>
        <Button
          variant="outline"
          size="icon"
          className="h-7 w-7"
          onClick={() => setCurrentMonth(m => addMonths(m, 1))}
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </Button>
        <span className="text-xs text-muted-foreground ml-2">
          {format(viewStart, 'MMM yyyy')} – {format(viewEnd, 'MMM yyyy')}
        </span>
        <div className="flex-1" />
        {/* Legend */}
        <div className="hidden md:flex items-center gap-3 text-xs text-muted-foreground">
          <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-emerald-500" />On track</span>
          <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-amber-500" />Ending soon</span>
          <span className="flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-red-500" />Overdue</span>
        </div>
      </div>

      {/* Timeline grid */}
      <div className="flex-1 overflow-auto relative">
        {/* Header row with labels + date ruler */}
        <div className="flex items-center sticky top-0 bg-background z-10 border-b">
          <div className="w-48 flex-shrink-0 px-4 py-1.5">
            <span className="text-xs font-semibold text-muted-foreground uppercase tracking-wider">
              Project
            </span>
          </div>
          <MonthHeader days={days} />
          <div className="w-24 flex-shrink-0" />
        </div>

        {/* Today line — rendered as a row matching the same flex layout */}
        <div className="flex items-center pointer-events-none absolute inset-0 z-20" style={{ top: 0 }}>
          <div className="w-48 flex-shrink-0" />
          <div className="flex-1 relative h-full">
            {(() => {
              const today = new Date()
              today.setHours(0, 0, 0, 0)
              const offset = differenceInCalendarDays(today, viewStart)
              if (offset < 0 || offset >= days.length) return null
              const leftPct = ((offset + 0.5) / days.length) * 100
              return <div className="absolute top-0 bottom-0 w-px bg-primary/60" style={{ left: `${leftPct}%` }} />
            })()}
          </div>
          <div className="w-24 flex-shrink-0" />
        </div>

        {/* Project rows */}
        {!projects || projects.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-24 text-center space-y-3">
            <GanttChart className="h-12 w-12 text-muted-foreground" />
            <div>
              <h3 className="font-semibold">No projects yet</h3>
              <p className="text-sm text-muted-foreground mt-1">
                Create projects with start and end dates to see the timeline
              </p>
            </div>
          </div>
        ) : (
          <div className="rounded-b-lg overflow-hidden border-x border-b mx-4 mt-3">
            {projects.map(project => (
              <ProjectBar
                key={project.id}
                project={project}
                viewStart={viewStart}
                viewEnd={viewEnd}
                totalDays={totalDays}
                workspaceSlug={workspaceSlug!}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

// Today indicator line overlay — rendered as a pseudo-absolute element inside the header
// TodayLine is now inlined in the main component render
