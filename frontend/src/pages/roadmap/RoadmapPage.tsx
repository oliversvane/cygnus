import { useState, useRef, useCallback } from 'react'
import { useParams } from 'react-router-dom'
import {
  addMonths,
  subMonths,
  startOfMonth,
  endOfMonth,
  eachMonthOfInterval,
  differenceInDays,
  parseISO,
  format,
  addDays,
  isValid,
} from 'date-fns'
import {
  useRoadmap,
  useUpdateEpicTimeline,
  useCreateRelease,
  useCreateMilestone,
} from '@/hooks/useRoadmap'
import type { EpicTimelineItem, ReleaseResponse, MilestoneResponse } from '@/hooks/useRoadmap'
import { Skeleton } from '@/components/ui/skeleton'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { cn, formatDate } from '@/lib/utils'
import { ChevronLeft, ChevronRight, Map, Calendar, Tag, Flag, Plus, X } from 'lucide-react'

// ── Helpers ────────────────────────────────────────────────────────────────────

function pct(offsetDays: number, totalDays: number) {
  return Math.max(0, Math.min(100, (offsetDays / totalDays) * 100))
}

// ── Epic bar (draggable) ──────────────────────────────────────────────────────

interface EpicBarProps {
  epic: EpicTimelineItem
  timelineStart: Date
  totalDays: number
  onUpdate: (issueKey: string, startDate: string, endDate: string) => void
}

function EpicBar({ epic, timelineStart, totalDays, onUpdate }: EpicBarProps) {
  const barRef = useRef<HTMLDivElement>(null)
  const dragState = useRef<{
    type: 'move' | 'resize-left' | 'resize-right'
    startX: number
    origLeft: number
    origWidth: number
  } | null>(null)

  const startDateOrNull = epic.start_date && isValid(parseISO(epic.start_date))
    ? parseISO(epic.start_date)
    : null
  const endDateOrNull = epic.end_date && isValid(parseISO(epic.end_date))
    ? parseISO(epic.end_date)
    : null

  if (!startDateOrNull || !endDateOrNull) {
    return null
  }

  // From here both are guaranteed non-null
  const startDate: Date = startDateOrNull
  const endDate: Date = endDateOrNull

  const offsetDays = differenceInDays(startDate, timelineStart)
  const durationDays = Math.max(1, differenceInDays(endDate, startDate) + 1)
  const leftPct = pct(offsetDays, totalDays)
  const widthPct = pct(durationDays, totalDays)
  const barColor = epic.color ?? '#3b82f6'

  // Convert pixel delta to day delta based on current container width
  function pixelsToDays(px: number, containerWidth: number) {
    return Math.round((px / containerWidth) * totalDays)
  }

  function onMouseDown(e: React.MouseEvent, type: 'move' | 'resize-left' | 'resize-right') {
    e.preventDefault()
    e.stopPropagation()
    const container = barRef.current?.parentElement
    if (!container) return

    dragState.current = {
      type,
      startX: e.clientX,
      origLeft: leftPct,
      origWidth: widthPct,
    }

    function onMouseMove(ev: MouseEvent) {
      if (!dragState.current || !container) return
      const containerWidth = container.getBoundingClientRect().width
      const dayDelta = pixelsToDays(ev.clientX - dragState.current.startX, containerWidth)
      const bar = barRef.current
      if (!bar) return

      if (dragState.current.type === 'move') {
        const newOffsetDays = offsetDays + dayDelta
        const newLeft = pct(newOffsetDays, totalDays)
        bar.style.left = `${newLeft}%`
        bar.style.width = `${widthPct}%`
      } else if (dragState.current.type === 'resize-right') {
        const newDuration = Math.max(1, durationDays + dayDelta)
        bar.style.left = `${leftPct}%`
        bar.style.width = `${pct(newDuration, totalDays)}%`
      } else if (dragState.current.type === 'resize-left') {
        const newOffset = Math.min(offsetDays + dayDelta, offsetDays + durationDays - 1)
        const newDuration = Math.max(1, durationDays - dayDelta)
        bar.style.left = `${pct(newOffset, totalDays)}%`
        bar.style.width = `${pct(newDuration, totalDays)}%`
      }
    }

    function onMouseUp(ev: MouseEvent) {
      window.removeEventListener('mousemove', onMouseMove)
      window.removeEventListener('mouseup', onMouseUp)
      if (!dragState.current || !container) return

      const containerWidth = container.getBoundingClientRect().width
      const dayDelta = pixelsToDays(ev.clientX - dragState.current.startX, containerWidth)

      let newStart = startDate
      let newEnd = endDate

      if (dragState.current.type === 'move') {
        newStart = addDays(startDate, dayDelta)
        newEnd = addDays(endDate, dayDelta)
      } else if (dragState.current.type === 'resize-right') {
        newEnd = addDays(endDate, dayDelta)
        if (newEnd <= newStart) newEnd = addDays(newStart, 1)
      } else if (dragState.current.type === 'resize-left') {
        newStart = addDays(startDate, dayDelta)
        if (newStart >= newEnd) newStart = addDays(newEnd, -1)
      }

      dragState.current = null

      // Reset inline styles — the parent will re-render with new data
      if (barRef.current) {
        barRef.current.style.left = ''
        barRef.current.style.width = ''
      }

      onUpdate(epic.issue_key, format(newStart, 'yyyy-MM-dd'), format(newEnd, 'yyyy-MM-dd'))
    }

    window.addEventListener('mousemove', onMouseMove)
    window.addEventListener('mouseup', onMouseUp)
  }

  return (
    <div
      ref={barRef}
      className="absolute top-1 h-7 rounded-md flex items-center text-white text-xs font-medium select-none group/bar"
      style={{
        left: `${leftPct}%`,
        width: `${Math.max(0.5, widthPct)}%`,
        minWidth: '8px',
        backgroundColor: barColor,
      }}
      title={`${epic.issue_key}: ${epic.title}\n${formatDate(startDate, 'MMM d')} – ${formatDate(endDate, 'MMM d')}`}
      onMouseDown={(e) => onMouseDown(e, 'move')}
    >
      {/* Left resize handle */}
      <div
        className="absolute left-0 top-0 bottom-0 w-2 cursor-ew-resize opacity-0 group-hover/bar:opacity-100 transition-opacity"
        onMouseDown={(e) => { e.stopPropagation(); onMouseDown(e, 'resize-left') }}
      />
      {/* Label */}
      <span className="px-2 truncate cursor-grab active:cursor-grabbing">
        {widthPct > 4 && `${epic.issue_key} ${epic.title}`}
      </span>
      {/* Right resize handle */}
      <div
        className="absolute right-0 top-0 bottom-0 w-2 cursor-ew-resize opacity-0 group-hover/bar:opacity-100 transition-opacity"
        onMouseDown={(e) => { e.stopPropagation(); onMouseDown(e, 'resize-right') }}
      />
    </div>
  )
}

// ── Timeline row ──────────────────────────────────────────────────────────────

function EpicRow({
  epic,
  timelineStart,
  totalDays,
  onUpdate,
}: {
  epic: EpicTimelineItem
  timelineStart: Date
  totalDays: number
  onUpdate: (issueKey: string, startDate: string, endDate: string) => void
}) {
  return (
    <div className="flex items-stretch border-b border-border/50 hover:bg-muted/30 transition-colors h-11">
      {/* Info column */}
      <div className="w-64 flex-shrink-0 px-4 flex items-center gap-2 border-r border-border/50">
        <div className="flex-1 min-w-0">
          <span className="text-xs font-mono text-muted-foreground mr-1.5">{epic.issue_key}</span>
          <span className="text-sm font-medium truncate">{epic.title}</span>
        </div>
      </div>

      {/* Timeline bar area */}
      <div className="relative flex-1 overflow-hidden">
        <EpicBar
          epic={epic}
          timelineStart={timelineStart}
          totalDays={totalDays}
          onUpdate={onUpdate}
        />
      </div>

      {/* Dates */}
      <div className="w-44 flex-shrink-0 px-4 flex items-center text-xs text-muted-foreground hidden lg:flex border-l border-border/50 gap-1">
        {epic.start_date && epic.end_date ? (
          <>
            <span>{formatDate(epic.start_date, 'MMM d')}</span>
            <span className="text-muted-foreground/40">–</span>
            <span>{formatDate(epic.end_date, 'MMM d')}</span>
          </>
        ) : (
          <span className="text-muted-foreground/40">No dates</span>
        )}
      </div>
    </div>
  )
}

// ── Milestone diamond marker on timeline ──────────────────────────────────────

function MilestoneLine({
  milestone,
  timelineStart,
  totalDays,
}: {
  milestone: MilestoneResponse
  timelineStart: Date
  totalDays: number
}) {
  if (!milestone.due_date || !isValid(parseISO(milestone.due_date))) return null
  const date = parseISO(milestone.due_date)
  const offsetDays = differenceInDays(date, timelineStart)
  if (offsetDays < 0 || offsetDays > totalDays) return null
  const leftPct = pct(offsetDays, totalDays)

  return (
    <div
      className="absolute top-0 bottom-0 border-l-2 border-dashed border-violet-400/60 pointer-events-none z-10"
      style={{ left: `${leftPct}%` }}
    >
      <div className="absolute -top-0.5 -left-2 w-3.5 h-3.5 rotate-45 bg-violet-400 border border-white/30" />
    </div>
  )
}

// ── Release line on timeline ──────────────────────────────────────────────────

function ReleaseLine({
  release,
  timelineStart,
  totalDays,
}: {
  release: ReleaseResponse
  timelineStart: Date
  totalDays: number
}) {
  if (!release.release_date || !isValid(parseISO(release.release_date))) return null
  const date = parseISO(release.release_date)
  const offsetDays = differenceInDays(date, timelineStart)
  if (offsetDays < 0 || offsetDays > totalDays) return null
  const leftPct = pct(offsetDays, totalDays)

  return (
    <div
      className="absolute top-0 bottom-0 border-l-2 border-emerald-500/60 pointer-events-none z-10"
      style={{ left: `${leftPct}%` }}
    >
      <div className="absolute -top-0.5 -left-1.5 w-3 h-3 rounded-full bg-emerald-500 border border-white/30" />
    </div>
  )
}

// ── Add-release form ──────────────────────────────────────────────────────────

function AddReleaseForm({
  workspaceSlug,
  projectKey,
  onClose,
}: {
  workspaceSlug: string
  projectKey: string
  onClose: () => void
}) {
  const [name, setName] = useState('')
  const [date, setDate] = useState('')
  const [status, setStatus] = useState('planned')
  const create = useCreateRelease(workspaceSlug, projectKey)

  function submit(e: React.FormEvent) {
    e.preventDefault()
    if (!name.trim()) return
    create.mutate(
      { name: name.trim(), release_date: date || undefined, status },
      { onSuccess: onClose },
    )
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-3 p-4 bg-card border rounded-xl mt-2">
      <div className="flex items-center justify-between mb-1">
        <span className="text-sm font-semibold">New Release</span>
        <button type="button" onClick={onClose} className="text-muted-foreground hover:text-foreground">
          <X className="h-4 w-4" />
        </button>
      </div>
      <Input
        placeholder="Release name"
        value={name}
        onChange={e => setName(e.target.value)}
        required
        autoFocus
      />
      <Input
        type="date"
        value={date}
        onChange={e => setDate(e.target.value)}
        placeholder="Release date (optional)"
      />
      <select
        value={status}
        onChange={e => setStatus(e.target.value)}
        className="h-9 rounded-md border border-input bg-transparent px-3 text-sm"
      >
        <option value="planned">Planned</option>
        <option value="released">Released</option>
        <option value="cancelled">Cancelled</option>
      </select>
      <div className="flex gap-2 justify-end">
        <Button type="button" variant="ghost" size="sm" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" size="sm" disabled={create.isPending}>
          {create.isPending ? 'Saving…' : 'Create'}
        </Button>
      </div>
    </form>
  )
}

// ── Add-milestone form ────────────────────────────────────────────────────────

function AddMilestoneForm({
  workspaceSlug,
  projectKey,
  onClose,
}: {
  workspaceSlug: string
  projectKey: string
  onClose: () => void
}) {
  const [name, setName] = useState('')
  const [date, setDate] = useState('')
  const create = useCreateMilestone(workspaceSlug, projectKey)

  function submit(e: React.FormEvent) {
    e.preventDefault()
    if (!name.trim()) return
    create.mutate(
      { name: name.trim(), due_date: date || undefined },
      { onSuccess: onClose },
    )
  }

  return (
    <form onSubmit={submit} className="flex flex-col gap-3 p-4 bg-card border rounded-xl mt-2">
      <div className="flex items-center justify-between mb-1">
        <span className="text-sm font-semibold">New Milestone</span>
        <button type="button" onClick={onClose} className="text-muted-foreground hover:text-foreground">
          <X className="h-4 w-4" />
        </button>
      </div>
      <Input
        placeholder="Milestone name"
        value={name}
        onChange={e => setName(e.target.value)}
        required
        autoFocus
      />
      <Input
        type="date"
        value={date}
        onChange={e => setDate(e.target.value)}
        placeholder="Due date (optional)"
      />
      <div className="flex gap-2 justify-end">
        <Button type="button" variant="ghost" size="sm" onClick={onClose}>
          Cancel
        </Button>
        <Button type="submit" size="sm" disabled={create.isPending}>
          {create.isPending ? 'Saving…' : 'Create'}
        </Button>
      </div>
    </form>
  )
}

// ── Status badge ──────────────────────────────────────────────────────────────

const STATUS_BADGE: Record<string, string> = {
  planned: 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300',
  released: 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300',
  cancelled: 'bg-red-100 text-red-700 dark:bg-red-900 dark:text-red-300',
}

// ── Page ──────────────────────────────────────────────────────────────────────

export function RoadmapPage() {
  const { workspaceSlug, projectKey } = useParams<{
    workspaceSlug: string
    projectKey: string
  }>()

  const [viewStart, setViewStart] = useState(() => startOfMonth(subMonths(new Date(), 1)))
  const [viewMonths, setViewMonths] = useState(6)
  const [showAddRelease, setShowAddRelease] = useState(false)
  const [showAddMilestone, setShowAddMilestone] = useState(false)

  const viewEnd = endOfMonth(addMonths(viewStart, viewMonths - 1))
  const months = eachMonthOfInterval({ start: viewStart, end: viewEnd })
  const totalDays = differenceInDays(viewEnd, viewStart) + 1

  const { data: roadmap, isLoading } = useRoadmap(workspaceSlug, projectKey)
  const updateEpic = useUpdateEpicTimeline(workspaceSlug!, projectKey!)

  const handleEpicUpdate = useCallback(
    (issueKey: string, startDate: string, endDate: string) => {
      updateEpic.mutate({ issueKey, data: { start_date: startDate, end_date: endDate } })
    },
    [updateEpic],
  )

  const epics = roadmap?.epics ?? []
  const releases = roadmap?.releases ?? []
  const milestones = roadmap?.milestones ?? []

  // Filter epics visible in the current window
  const visibleEpics = epics.filter(epic => {
    if (!epic.start_date && !epic.end_date) return false
    const s = epic.start_date ? parseISO(epic.start_date) : null
    const e = epic.end_date ? parseISO(epic.end_date) : null
    if (!s || !e) return false
    return s <= viewEnd && e >= viewStart
  })

  const navigatePrev = () => setViewStart(prev => subMonths(prev, 1))
  const navigateNext = () => setViewStart(prev => addMonths(prev, 1))
  const goToToday = () => setViewStart(startOfMonth(subMonths(new Date(), 1)))

  if (isLoading) {
    return (
      <div className="p-6 space-y-4 max-w-6xl mx-auto">
        <div className="flex items-center justify-between">
          <Skeleton className="h-8 w-32" />
          <Skeleton className="h-9 w-48" />
        </div>
        <Skeleton className="h-[500px] w-full rounded-xl" />
      </div>
    )
  }

  return (
    <div className="flex flex-col h-full">
      {/* Controls */}
      <div className="flex items-center justify-between px-4 py-3 border-b bg-background flex-shrink-0">
        <h1 className="text-lg font-bold flex items-center gap-2">
          <Map className="h-5 w-5 text-primary" />
          Roadmap
        </h1>

        <div className="flex items-center gap-2">
          <div className="flex items-center rounded-lg border">
            <Button variant="ghost" size="icon" className="h-8 w-8 rounded-r-none" onClick={navigatePrev}>
              <ChevronLeft className="h-4 w-4" />
            </Button>
            <Button variant="ghost" size="sm" className="h-8 rounded-none px-3 text-xs" onClick={goToToday}>
              Today
            </Button>
            <Button variant="ghost" size="icon" className="h-8 w-8 rounded-l-none" onClick={navigateNext}>
              <ChevronRight className="h-4 w-4" />
            </Button>
          </div>

          <div className="flex items-center rounded-lg border">
            {[3, 6, 12].map(m => (
              <Button
                key={m}
                variant={viewMonths === m ? 'default' : 'ghost'}
                size="sm"
                className="h-8 text-xs"
                onClick={() => setViewMonths(m)}
              >
                {m}M
              </Button>
            ))}
          </div>
        </div>
      </div>

      {/* Main scrollable area */}
      <div className="flex-1 overflow-auto">
        <div className="min-w-[800px]">
          {/* Month header row */}
          <div className="flex border-b sticky top-0 bg-background z-10">
            <div className="w-64 flex-shrink-0 px-4 py-2 border-r border-border/50 text-xs font-semibold text-muted-foreground uppercase tracking-wider">
              Epic
            </div>
            <div className="flex-1 flex">
              {months.map(month => (
                <div
                  key={month.getTime()}
                  className="flex-1 px-2 py-2 text-xs font-medium text-muted-foreground border-r border-border/30 text-center min-w-[80px]"
                >
                  <span className={cn(
                    format(month, 'MM-yyyy') === format(new Date(), 'MM-yyyy')
                      ? 'text-primary font-semibold'
                      : '',
                  )}>
                    {format(month, 'MMM')}
                  </span>
                  <span className="ml-1 text-muted-foreground/60">{format(month, 'yyyy')}</span>
                </div>
              ))}
            </div>
            <div className="w-44 flex-shrink-0 px-4 py-2 border-l border-border/50 text-xs font-semibold text-muted-foreground uppercase tracking-wider hidden lg:block">
              Dates
            </div>
          </div>

          {/* Epic rows */}
          {visibleEpics.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-16 text-center gap-4">
              <Calendar className="h-12 w-12 text-muted-foreground" />
              <div>
                <h3 className="font-semibold text-lg">No epics on the timeline</h3>
                <p className="text-muted-foreground text-sm mt-1">
                  Epics with start and end dates will appear here.
                </p>
              </div>
            </div>
          ) : (
            <>
              {/* Milestone + release lines overlay wrapper */}
              <div className="relative">
                {visibleEpics.map(epic => (
                  <EpicRow
                    key={epic.issue_id}
                    epic={epic}
                    timelineStart={viewStart}
                    totalDays={totalDays}
                    onUpdate={handleEpicUpdate}
                  />
                ))}

                {/* Overlay: milestone diamonds */}
                {milestones.map(m => (
                  <div
                    key={m.id}
                    className="absolute top-0 bottom-0 pointer-events-none"
                    style={{ left: 256 /* info column width px */, right: 176 /* dates column */ }}
                  >
                    <MilestoneLine
                      milestone={m}
                      timelineStart={viewStart}
                      totalDays={totalDays}
                    />
                  </div>
                ))}

                {/* Overlay: release lines */}
                {releases.map(r => (
                  <div
                    key={r.id}
                    className="absolute top-0 bottom-0 pointer-events-none"
                    style={{ left: 256, right: 176 }}
                  >
                    <ReleaseLine
                      release={r}
                      timelineStart={viewStart}
                      totalDays={totalDays}
                    />
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        {/* ── Releases section ───────────────────────────────────────────────── */}
        <div className="px-4 py-6 border-t mt-4 max-w-3xl">
          <div className="flex items-center justify-between mb-3">
            <h2 className="font-semibold flex items-center gap-2">
              <Flag className="h-4 w-4 text-emerald-500" />
              Releases
              {releases.length > 0 && (
                <span className="text-xs text-muted-foreground font-normal ml-1">
                  ({releases.length})
                </span>
              )}
            </h2>
            <Button
              size="sm"
              variant="outline"
              className="h-7 text-xs gap-1"
              onClick={() => { setShowAddRelease(true); setShowAddMilestone(false) }}
            >
              <Plus className="h-3.5 w-3.5" />
              Add release
            </Button>
          </div>

          {showAddRelease && workspaceSlug && projectKey && (
            <AddReleaseForm
              workspaceSlug={workspaceSlug}
              projectKey={projectKey}
              onClose={() => setShowAddRelease(false)}
            />
          )}

          {releases.length === 0 && !showAddRelease ? (
            <p className="text-sm text-muted-foreground">No releases yet.</p>
          ) : (
            <div className="space-y-2">
              {releases.map(r => (
                <div
                  key={r.id}
                  className="flex items-center justify-between rounded-lg border px-4 py-2.5 bg-card"
                >
                  <div className="flex items-center gap-3">
                    <div className="h-2 w-2 rounded-full bg-emerald-500" />
                    <span className="text-sm font-medium">{r.name}</span>
                    {r.status && (
                      <span
                        className={cn(
                          'text-xs px-2 py-0.5 rounded-full font-medium',
                          STATUS_BADGE[r.status] ?? STATUS_BADGE.planned,
                        )}
                      >
                        {r.status}
                      </span>
                    )}
                  </div>
                  {r.release_date && (
                    <span className="text-xs text-muted-foreground">
                      {formatDate(r.release_date, 'MMM d, yyyy')}
                    </span>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        {/* ── Milestones section ─────────────────────────────────────────────── */}
        <div className="px-4 py-6 border-t max-w-3xl">
          <div className="flex items-center justify-between mb-3">
            <h2 className="font-semibold flex items-center gap-2">
              <Tag className="h-4 w-4 text-violet-400" />
              Milestones
              {milestones.length > 0 && (
                <span className="text-xs text-muted-foreground font-normal ml-1">
                  ({milestones.length})
                </span>
              )}
            </h2>
            <Button
              size="sm"
              variant="outline"
              className="h-7 text-xs gap-1"
              onClick={() => { setShowAddMilestone(true); setShowAddRelease(false) }}
            >
              <Plus className="h-3.5 w-3.5" />
              Add milestone
            </Button>
          </div>

          {showAddMilestone && workspaceSlug && projectKey && (
            <AddMilestoneForm
              workspaceSlug={workspaceSlug}
              projectKey={projectKey}
              onClose={() => setShowAddMilestone(false)}
            />
          )}

          {milestones.length === 0 && !showAddMilestone ? (
            <p className="text-sm text-muted-foreground">No milestones yet.</p>
          ) : (
            <div className="space-y-2">
              {milestones.map(m => (
                <div
                  key={m.id}
                  className="flex items-center justify-between rounded-lg border px-4 py-2.5 bg-card"
                >
                  <div className="flex items-center gap-3">
                    <div className="h-2.5 w-2.5 rotate-45 bg-violet-400" />
                    <span className="text-sm font-medium">{m.name}</span>
                    {m.description && (
                      <span className="text-xs text-muted-foreground">{m.description}</span>
                    )}
                  </div>
                  {m.due_date && (
                    <span className="text-xs text-muted-foreground">
                      {formatDate(m.due_date, 'MMM d, yyyy')}
                    </span>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
