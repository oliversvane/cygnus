import { useState, useMemo, useCallback } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import {
  format,
  startOfMonth,
  endOfMonth,
  startOfWeek,
  endOfWeek,
  eachDayOfInterval,
  addMonths,
  subMonths,
  isSameMonth,
  isSameDay,
  isToday,
  parseISO,
  isWithinInterval,
} from 'date-fns'
import { useWorkspaceCalendar } from '@/hooks/useWorkspaceOverview'
import type { WorkspaceCalendarIssue } from '@/hooks/useWorkspaceOverview'
import { PriorityIcon } from '@/components/issue/PriorityIcon'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { ChevronLeft, ChevronRight, CalendarDays } from 'lucide-react'
import { cn } from '@/lib/utils'

const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
const MAX_VISIBLE_EVENTS = 3

export function WorkspaceCalendarPage() {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const navigate = useNavigate()
  const [currentMonth, setCurrentMonth] = useState(new Date())
  const [selectedDay, setSelectedDay] = useState<Date | null>(null)

  const monthStart = startOfMonth(currentMonth)
  const monthEnd = endOfMonth(currentMonth)
  const calStart = startOfWeek(monthStart)
  const calEnd = endOfWeek(monthEnd)
  const days = eachDayOfInterval({ start: calStart, end: calEnd })

  const rangeStart = format(calStart, 'yyyy-MM-dd')
  const rangeEnd = format(calEnd, 'yyyy-MM-dd')

  const { data: calData, isLoading } = useWorkspaceCalendar(workspaceSlug, rangeStart, rangeEnd)

  // Build events by day (issues)
  const eventsByDay = useMemo(() => {
    const map = new Map<string, WorkspaceCalendarIssue[]>()
    if (!calData) return map
    for (const issue of calData.issues) {
      const key = issue.due_date
      const arr = map.get(key) ?? []
      arr.push(issue)
      map.set(key, arr)
    }
    return map
  }, [calData])

  // Project date spans for background shading
  const projectSpans = useMemo(() => {
    if (!calData) return []
    return calData.projects
      .filter(p => p.start_date && p.end_date)
      .map(p => ({
        ...p,
        start: parseISO(p.start_date!),
        end: parseISO(p.end_date!),
      }))
  }, [calData])

  const getProjectsForDay = useCallback(
    (day: Date) => projectSpans.filter(p => isWithinInterval(day, { start: p.start, end: p.end })),
    [projectSpans],
  )

  const selectedDayEvents = selectedDay
    ? eventsByDay.get(format(selectedDay, 'yyyy-MM-dd')) ?? []
    : []

  const selectedDayProjects = selectedDay ? getProjectsForDay(selectedDay) : []

  if (isLoading) {
    return (
      <div className="flex flex-col h-full">
        <div className="flex items-center gap-3 px-4 py-2.5 border-b">
          <Skeleton className="h-8 w-48" />
          <Skeleton className="h-8 w-24" />
        </div>
        <div className="flex-1 p-4">
          <Skeleton className="h-full w-full rounded-lg" />
        </div>
      </div>
    )
  }

  return (
    <div className="flex flex-col h-full">
      {/* Toolbar */}
      <div className="flex items-center gap-2 px-4 py-2 border-b bg-background flex-shrink-0">
        <CalendarDays className="h-4 w-4 text-muted-foreground" />
        <h2 className="text-sm font-semibold mr-2">{format(currentMonth, 'MMMM yyyy')}</h2>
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
        <div className="flex-1" />
        <span className="text-xs text-muted-foreground">
          {calData?.issues.length ?? 0} issue{(calData?.issues.length ?? 0) !== 1 ? 's' : ''} due this range
        </span>
      </div>

      <div className="flex flex-1 min-h-0 overflow-hidden">
        {/* Calendar grid */}
        <div className="flex-1 flex flex-col overflow-auto">
          {/* Weekday headers */}
          <div className="grid grid-cols-7 border-b flex-shrink-0">
            {WEEKDAYS.map(d => (
              <div key={d} className="px-2 py-1.5 text-xs font-medium text-muted-foreground text-center">
                {d}
              </div>
            ))}
          </div>

          {/* Day grid */}
          <div className="grid grid-cols-7 flex-1 auto-rows-fr">
            {days.map(day => {
              const key = format(day, 'yyyy-MM-dd')
              const dayIssues = eventsByDay.get(key) ?? []
              const dayProjects = getProjectsForDay(day)
              const inCurrentMonth = isSameMonth(day, currentMonth)
              const today = isToday(day)
              const selected = selectedDay && isSameDay(day, selectedDay)
              const visible = dayIssues.slice(0, MAX_VISIBLE_EVENTS)
              const overflow = dayIssues.length - MAX_VISIBLE_EVENTS

              return (
                <div
                  key={key}
                  className={cn(
                    'border-b border-r p-1 min-h-[90px] cursor-pointer transition-colors relative',
                    !inCurrentMonth && 'bg-muted/30 text-muted-foreground',
                    dayProjects.length > 0 && 'bg-violet-50/40 dark:bg-violet-950/20',
                    selected && 'ring-2 ring-primary ring-inset',
                  )}
                  onClick={() => setSelectedDay(day)}
                >
                  {/* Day number */}
                  <div className="flex items-center justify-between mb-0.5">
                    <span className={cn(
                      'text-xs font-medium h-5 w-5 flex items-center justify-center rounded-full',
                      today && 'bg-primary text-primary-foreground',
                    )}>
                      {format(day, 'd')}
                    </span>
                    {/* Show first project bar label on first day of span */}
                    {dayProjects.length > 0 && isSameDay(day, startOfWeek(day)) && (
                      <span className="text-[9px] text-violet-600 dark:text-violet-400 truncate max-w-[70%]">
                        {dayProjects[0].name}
                      </span>
                    )}
                  </div>

                  {/* Events */}
                  <div className="space-y-0.5">
                    {visible.map(issue => (
                      <WorkspaceIssuePill
                        key={issue.id}
                        issue={issue}
                        onClick={e => {
                          e.stopPropagation()
                          navigate(`/ws/${workspaceSlug}/${issue.project_key}/board?issue=${issue.key}`)
                        }}
                      />
                    ))}
                    {overflow > 0 && (
                      <div className="text-[10px] text-muted-foreground px-1">
                        +{overflow} more
                      </div>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        {/* Day agenda panel */}
        {selectedDay && (
          <div className="w-72 border-l bg-muted/20 flex-shrink-0 overflow-y-auto p-4 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold">{format(selectedDay, 'EEEE, MMM d')}</h3>
              <Button
                variant="ghost"
                size="icon"
                className="h-6 w-6"
                onClick={() => setSelectedDay(null)}
              >
                <span className="text-muted-foreground text-xs">×</span>
              </Button>
            </div>

            {selectedDayEvents.length === 0 && selectedDayProjects.length === 0 && (
              <p className="text-xs text-muted-foreground text-center py-4">No events on this day</p>
            )}

            {selectedDayEvents.length > 0 && (
              <div className="space-y-1">
                <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
                  Issues due
                </p>
                {selectedDayEvents.map(issue => (
                  <button
                    key={issue.id}
                    className="w-full text-left flex items-start gap-2 px-2 py-2 rounded-md hover:bg-muted/50 transition-colors"
                    onClick={() =>
                      navigate(`/ws/${workspaceSlug}/${issue.project_key}/board?issue=${issue.key}`)
                    }
                  >
                    <div
                      className="h-2 w-2 rounded-full flex-shrink-0 mt-1.5"
                      style={{ backgroundColor: issue.status_color ?? '#888' }}
                    />
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="text-[10px] font-mono text-muted-foreground">{issue.project_key}</span>
                        <span className="text-[10px] font-mono text-muted-foreground">{issue.key}</span>
                        {issue.priority && issue.priority !== 'none' && (
                          <PriorityIcon priority={issue.priority} className="h-3 w-3" />
                        )}
                      </div>
                      <p className="text-sm truncate">{issue.title}</p>
                    </div>
                  </button>
                ))}
              </div>
            )}

            {selectedDayProjects.length > 0 && (
              <div className="space-y-1 border-t pt-3">
                <p className="text-xs font-medium text-muted-foreground uppercase tracking-wide mb-2">
                  Active projects
                </p>
                {selectedDayProjects.map(p => (
                  <button
                    key={p.id}
                    className="w-full text-left flex items-center gap-2 px-2 py-2 rounded-md hover:bg-muted/50 transition-colors"
                    onClick={() => navigate(`/ws/${workspaceSlug}/${p.key}/board`)}
                  >
                    <div className="h-5 w-5 rounded text-[10px] font-bold bg-violet-100 dark:bg-violet-900/40 text-violet-700 dark:text-violet-300 flex items-center justify-center flex-shrink-0">
                      {p.key.slice(0, 2)}
                    </div>
                    <span className="text-sm truncate">{p.name}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function WorkspaceIssuePill({
  issue,
  onClick,
}: {
  issue: WorkspaceCalendarIssue
  onClick: (e: React.MouseEvent) => void
}) {
  return (
    <div
      className="flex items-center gap-1 px-1 py-0.5 rounded text-[10px] truncate cursor-pointer hover:bg-muted/80 transition-colors"
      style={{ borderLeft: `2px solid ${issue.status_color ?? '#888'}` }}
      onClick={onClick}
    >
      {issue.priority && issue.priority !== 'none' && (
        <PriorityIcon
          priority={issue.priority}
          className="h-2.5 w-2.5 flex-shrink-0"
        />
      )}
      <span className="font-mono text-muted-foreground">{issue.project_key}</span>
      <span className="truncate">{issue.key.replace(issue.project_key + '-', '')}</span>
    </div>
  )
}
