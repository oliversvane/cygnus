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
import { useQueryClient } from '@tanstack/react-query'
import { useCalendar } from '@/hooks/useCalendar'
import type { CalendarIssue } from '@/hooks/useCalendar'
import { useUpdateIssue } from '@/hooks/useIssues'
import { useProject } from '@/hooks/useProject'
import { useUiStore } from '@/stores/uiStore'
import { FilterBar } from '@/components/filter/FilterBar'
import { PriorityIcon } from '@/components/issue/PriorityIcon'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { ChevronLeft, ChevronRight, Calendar, Plus, Flag, Diamond, Zap } from 'lucide-react'
import { cn } from '@/lib/utils'

const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
const MAX_VISIBLE_EVENTS = 3

type CalendarEvent = {
  type: 'issue'
  data: CalendarIssue
  date: Date
} | {
  type: 'release'
  data: { id: string; name: string; release_date?: string; status?: string }
  date: Date
} | {
  type: 'milestone'
  data: { id: string; name: string; due_date?: string }
  date: Date
}

export function CalendarPage() {
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey: string }>()
  const ws = workspaceSlug!
  const pk = projectKey!
  const navigate = useNavigate()
  const { openModal } = useUiStore()
  const { data: project } = useProject(ws, pk)
  const { mutateAsync: updateIssue } = useUpdateIssue(ws, pk)
  const qc = useQueryClient()

  const [currentMonth, setCurrentMonth] = useState(new Date())
  const [selectedDay, setSelectedDay] = useState<Date | null>(null)
  const [filterState, setFilterState] = useState<Record<string, unknown>>({})
  const [dragIssue, setDragIssue] = useState<CalendarIssue | null>(null)

  // Compute calendar range (includes partial weeks at start/end)
  const monthStart = startOfMonth(currentMonth)
  const monthEnd = endOfMonth(currentMonth)
  const calStart = startOfWeek(monthStart)
  const calEnd = endOfWeek(monthEnd)
  const days = eachDayOfInterval({ start: calStart, end: calEnd })

  const rangeStart = format(calStart, 'yyyy-MM-dd')
  const rangeEnd = format(calEnd, 'yyyy-MM-dd')

  const { data: calData, isLoading } = useCalendar(ws, pk, rangeStart, rangeEnd, {
    q: filterState.q as string | undefined,
    priority: (filterState.priorities as string[] | undefined)?.[0],
    assignee_id: filterState.assignee_id as string | undefined,
  })

  // Build events by day
  const eventsByDay = useMemo(() => {
    const map = new Map<string, CalendarEvent[]>()
    if (!calData) return map

    for (const issue of calData.issues) {
      const key = issue.due_date
      const arr = map.get(key) ?? []
      arr.push({ type: 'issue', data: issue, date: parseISO(issue.due_date) })
      map.set(key, arr)
    }
    for (const rel of calData.releases) {
      if (rel.release_date) {
        const key = rel.release_date
        const arr = map.get(key) ?? []
        arr.push({ type: 'release', data: rel, date: parseISO(rel.release_date) })
        map.set(key, arr)
      }
    }
    for (const m of calData.milestones) {
      if (m.due_date) {
        const key = m.due_date
        const arr = map.get(key) ?? []
        arr.push({ type: 'milestone', data: m, date: parseISO(m.due_date) })
        map.set(key, arr)
      }
    }
    return map
  }, [calData])

  // Sprint spans for background rendering
  const sprintSpans = useMemo(() => {
    if (!calData) return []
    return calData.sprints.filter(s => s.start_date && s.end_date).map(s => ({
      ...s,
      start: parseISO(s.start_date!),
      end: parseISO(s.end_date!),
    }))
  }, [calData])

  const isInSprint = useCallback((day: Date) => {
    return sprintSpans.some(s => isWithinInterval(day, { start: s.start, end: s.end }))
  }, [sprintSpans])

  const getSprintName = useCallback((day: Date) => {
    const s = sprintSpans.find(sp => isWithinInterval(day, { start: sp.start, end: sp.end }))
    return s?.name
  }, [sprintSpans])

  // Selected day events
  const selectedDayEvents = selectedDay
    ? eventsByDay.get(format(selectedDay, 'yyyy-MM-dd')) ?? []
    : []

  // Drag and drop handlers
  const handleDragStart = (issue: CalendarIssue) => setDragIssue(issue)

  const handleDrop = async (day: Date) => {
    if (!dragIssue) return
    const newDate = format(day, 'yyyy-MM-dd')
    if (newDate !== dragIssue.due_date) {
      await updateIssue({ issueKey: dragIssue.key, data: { due_date: newDate } })
      qc.invalidateQueries({ queryKey: ['workspace', ws, 'project', pk, 'calendar'] })
    }
    setDragIssue(null)
  }

  const handleCreateOnDay = (day: Date) => {
    openModal('create-issue', {
      workspaceSlug: ws,
      projectKey: pk,
      dueDate: format(day, 'yyyy-MM-dd'),
    })
  }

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
        <Calendar className="h-4 w-4 text-muted-foreground" />
        <h2 className="text-sm font-semibold mr-2">{format(currentMonth, 'MMMM yyyy')}</h2>
        <Button variant="outline" size="icon" className="h-7 w-7" onClick={() => setCurrentMonth(m => subMonths(m, 1))}>
          <ChevronLeft className="h-3.5 w-3.5" />
        </Button>
        <Button variant="outline" size="sm" className="h-7 text-xs" onClick={() => setCurrentMonth(new Date())}>
          Today
        </Button>
        <Button variant="outline" size="icon" className="h-7 w-7" onClick={() => setCurrentMonth(m => addMonths(m, 1))}>
          <ChevronRight className="h-3.5 w-3.5" />
        </Button>
        <div className="flex-1" />
        <FilterBar
          workspaceSlug={ws}
          projectId={project?.id}
          filterState={filterState}
          onChange={setFilterState}
        />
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
              const events = eventsByDay.get(key) ?? []
              const inCurrentMonth = isSameMonth(day, currentMonth)
              const today = isToday(day)
              const selected = selectedDay && isSameDay(day, selectedDay)
              const inSprint = isInSprint(day)
              const sprintName = getSprintName(day)
              const visible = events.slice(0, MAX_VISIBLE_EVENTS)
              const overflow = events.length - MAX_VISIBLE_EVENTS

              return (
                <div
                  key={key}
                  className={cn(
                    'border-b border-r p-1 min-h-[90px] cursor-pointer transition-colors relative',
                    !inCurrentMonth && 'bg-muted/30 text-muted-foreground',
                    inSprint && 'bg-blue-50/40 dark:bg-blue-950/20',
                    selected && 'ring-2 ring-primary ring-inset',
                    dragIssue && 'hover:bg-primary/5',
                  )}
                  onClick={() => setSelectedDay(day)}
                  onDragOver={e => { e.preventDefault(); e.dataTransfer.dropEffect = 'move' }}
                  onDrop={e => { e.preventDefault(); handleDrop(day) }}
                >
                  {/* Day number */}
                  <div className="flex items-center justify-between mb-0.5">
                    <span className={cn(
                      'text-xs font-medium h-5 w-5 flex items-center justify-center rounded-full',
                      today && 'bg-primary text-primary-foreground',
                    )}>
                      {format(day, 'd')}
                    </span>
                    {inSprint && isSameDay(day, startOfWeek(day)) && sprintName && (
                      <span className="text-[9px] text-blue-600 dark:text-blue-400 flex items-center gap-0.5 truncate max-w-[80%]">
                        <Zap className="h-2.5 w-2.5" />{sprintName}
                      </span>
                    )}
                  </div>

                  {/* Events */}
                  <div className="space-y-0.5">
                    {visible.map(ev => (
                      <EventPill key={`${ev.type}-${ev.data.id}`} event={ev} onDragStart={handleDragStart} navigate={navigate} />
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
              <Button variant="ghost" size="icon" className="h-6 w-6" onClick={() => setSelectedDay(null)}>
                <span className="sr-only">Close</span>
                <span className="text-muted-foreground text-xs">×</span>
              </Button>
            </div>

            <Button
              variant="outline" size="sm" className="w-full h-7 text-xs gap-1"
              onClick={() => handleCreateOnDay(selectedDay)}
            >
              <Plus className="h-3 w-3" /> Create issue on this day
            </Button>

            {selectedDayEvents.length === 0 && (
              <p className="text-xs text-muted-foreground text-center py-4">No events on this day</p>
            )}

            <div className="space-y-2">
              {selectedDayEvents.map(ev => (
                <AgendaItem key={`${ev.type}-${ev.data.id}`} event={ev} navigate={navigate} />
              ))}
            </div>

            {/* Sprint info */}
            {isInSprint(selectedDay) && (
              <div className="border-t pt-3">
                <p className="text-xs text-blue-600 dark:text-blue-400 flex items-center gap-1">
                  <Zap className="h-3 w-3" /> Sprint: {getSprintName(selectedDay)}
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Event rendering components
// ---------------------------------------------------------------------------

function EventPill({
  event,
  onDragStart,
  navigate,
}: {
  event: CalendarEvent
  onDragStart: (issue: CalendarIssue) => void
  navigate: ReturnType<typeof useNavigate>
}) {
  if (event.type === 'issue') {
    return (
      <div
        className="flex items-center gap-1 px-1 py-0.5 rounded text-[10px] truncate cursor-grab hover:bg-muted/80 transition-colors"
        style={{ borderLeft: `2px solid ${event.data.status_color ?? '#888'}` }}
        draggable
        onDragStart={() => onDragStart(event.data)}
        onClick={e => { e.stopPropagation(); navigate(`?issue=${event.data.key}`) }}
      >
        {event.data.priority && event.data.priority !== 'none' && (
          <PriorityIcon priority={event.data.priority as 'low'|'medium'|'high'|'urgent'} className="h-2.5 w-2.5 flex-shrink-0" />
        )}
        <span className="truncate">{event.data.key}</span>
      </div>
    )
  }

  if (event.type === 'release') {
    return (
      <div className="flex items-center gap-1 px-1 py-0.5 rounded text-[10px] bg-emerald-50 dark:bg-emerald-950/30 text-emerald-700 dark:text-emerald-400 truncate">
        <Flag className="h-2.5 w-2.5 flex-shrink-0" />
        <span className="truncate">{event.data.name}</span>
      </div>
    )
  }

  return (
    <div className="flex items-center gap-1 px-1 py-0.5 rounded text-[10px] bg-violet-50 dark:bg-violet-950/30 text-violet-700 dark:text-violet-400 truncate">
      <Diamond className="h-2.5 w-2.5 flex-shrink-0" />
      <span className="truncate">{event.data.name}</span>
    </div>
  )
}

function AgendaItem({
  event,
  navigate,
}: {
  event: CalendarEvent
  navigate: ReturnType<typeof useNavigate>
}) {
  if (event.type === 'issue') {
    return (
      <button
        className="w-full text-left flex items-center gap-2 px-2 py-2 rounded-md hover:bg-muted/50 transition-colors"
        onClick={() => navigate(`?issue=${event.data.key}`)}
      >
        <div className="h-2 w-2 rounded-full flex-shrink-0" style={{ backgroundColor: event.data.status_color ?? '#888' }} />
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-1.5">
            <span className="text-xs font-mono text-muted-foreground">{event.data.key}</span>
            {event.data.priority && event.data.priority !== 'none' && (
              <PriorityIcon priority={event.data.priority as 'low'|'medium'|'high'|'urgent'} className="h-3 w-3" />
            )}
          </div>
          <p className="text-sm truncate">{event.data.title}</p>
          {event.data.assignee_email && (
            <p className="text-xs text-muted-foreground truncate">{event.data.assignee_email}</p>
          )}
        </div>
      </button>
    )
  }

  if (event.type === 'release') {
    return (
      <div className="flex items-center gap-2 px-2 py-2 rounded-md bg-emerald-50/50 dark:bg-emerald-950/20">
        <Flag className="h-3.5 w-3.5 text-emerald-600 flex-shrink-0" />
        <div className="flex-1 min-w-0">
          <p className="text-sm font-medium">{event.data.name}</p>
          {event.data.status && <p className="text-xs text-muted-foreground capitalize">{event.data.status}</p>}
        </div>
      </div>
    )
  }

  return (
    <div className="flex items-center gap-2 px-2 py-2 rounded-md bg-violet-50/50 dark:bg-violet-950/20">
      <Diamond className="h-3.5 w-3.5 text-violet-600 flex-shrink-0" />
      <p className="text-sm font-medium">{event.data.name}</p>
    </div>
  )
}
