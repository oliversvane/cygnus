import { useMemo } from 'react'
import { useParams } from 'react-router-dom'
import { format, subDays } from 'date-fns'
import { useSprints } from '@/hooks/useSprint'
import {
  useBurndown,
  useVelocity,
  useCfd,
  useCycleTime,
  useWorkload,
} from '@/hooks/useReports'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { Skeleton } from '@/components/ui/skeleton'
import { BarChart3 } from 'lucide-react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  Legend,
  Cell,
} from 'recharts'
import type { BurndownPoint, VelocityItem, CfdPoint, WorkloadItem } from '@/hooks/useReports'

// ── Sub-charts ─────────────────────────────────────────────────────────────────

function BurndownChart({
  data,
  sprintName,
}: {
  data: BurndownPoint[]
  sprintName: string | undefined
}) {
  if (data.length === 0) {
    return (
      <div className="flex items-center justify-center h-48 text-muted-foreground text-sm">
        No burndown data for this sprint
      </div>
    )
  }

  const totalPoints = data[0]?.remaining_points ?? 0
  const chartData = data.map((pt, i) => {
    const ideal = totalPoints - (totalPoints * i) / (data.length - 1 || 1)
    return {
      date: format(new Date(pt.date), 'MMM d'),
      remaining: pt.remaining_points,
      ideal: Math.round(ideal * 10) / 10,
    }
  })

  return (
    <div className="space-y-4">
      {sprintName && (
        <p className="text-sm text-muted-foreground">Active sprint: {sprintName}</p>
      )}
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={chartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
          <XAxis dataKey="date" tick={{ fontSize: 12 }} />
          <YAxis tick={{ fontSize: 12 }} />
          <Tooltip contentStyle={{ borderRadius: '8px', border: '1px solid hsl(var(--border))' }} />
          <Legend />
          <Line
            type="monotone"
            dataKey="ideal"
            name="Ideal burndown"
            stroke="#94a3b8"
            strokeDasharray="5 5"
            dot={false}
            strokeWidth={2}
          />
          <Line
            type="monotone"
            dataKey="remaining"
            name="Remaining"
            stroke="#3b82f6"
            dot={{ fill: '#3b82f6' }}
            strokeWidth={2}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

function VelocityChart({ data }: { data: VelocityItem[] }) {
  if (data.length === 0) {
    return (
      <div className="flex items-center justify-center h-48 text-muted-foreground text-sm">
        No velocity data available
      </div>
    )
  }

  const chartData = data.map(item => ({
    name: item.sprint_name,
    committed: item.committed,
    completed: item.completed,
  }))

  return (
    <ResponsiveContainer width="100%" height={300}>
      <BarChart data={chartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
        <XAxis dataKey="name" tick={{ fontSize: 12 }} />
        <YAxis tick={{ fontSize: 12 }} />
        <Tooltip contentStyle={{ borderRadius: '8px', border: '1px solid hsl(var(--border))' }} />
        <Legend />
        <Bar dataKey="committed" name="Committed" fill="#94a3b8" radius={[4, 4, 0, 0]} />
        <Bar dataKey="completed" name="Completed" fill="#3b82f6" radius={[4, 4, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  )
}

// Derive latest-date status counts from time-series CFD data
function CfdStatusChart({ data }: { data: CfdPoint[] }) {
  const statusCounts = useMemo(() => {
    if (data.length === 0) return []
    // Find the most recent date
    const latestDate = data.reduce(
      (max, pt) => (pt.date > max ? pt.date : max),
      data[0].date,
    )
    const latestPoints = data.filter(pt => pt.date === latestDate)
    return latestPoints.map(pt => ({
      label: pt.status_name,
      count: pt.count,
    }))
  }, [data])

  if (statusCounts.length === 0) {
    return (
      <div className="flex items-center justify-center h-48 text-muted-foreground text-sm">
        No status distribution data
      </div>
    )
  }

  const PALETTE = ['#94a3b8', '#3b82f6', '#10b981', '#f59e0b', '#8b5cf6', '#ef4444']

  return (
    <div className="space-y-4">
      <ResponsiveContainer width="100%" height={280}>
        <BarChart
          data={statusCounts}
          margin={{ top: 5, right: 20, left: 0, bottom: 5 }}
        >
          <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
          <XAxis dataKey="label" tick={{ fontSize: 12 }} />
          <YAxis tick={{ fontSize: 12 }} />
          <Tooltip contentStyle={{ borderRadius: '8px', border: '1px solid hsl(var(--border))' }} />
          <Bar dataKey="count" name="Issues" radius={[4, 4, 0, 0]}>
            {statusCounts.map((entry, i) => (
              <Cell key={entry.label} fill={PALETTE[i % PALETTE.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      <div className="grid grid-cols-3 gap-3">
        {statusCounts.map((s, i) => (
          <div key={s.label} className="rounded-lg border p-4 text-center">
            <div
              className="text-3xl font-bold"
              style={{ color: PALETTE[i % PALETTE.length] }}
            >
              {s.count}
            </div>
            <div className="text-sm text-muted-foreground mt-1">{s.label}</div>
          </div>
        ))}
      </div>
    </div>
  )
}

function WorkloadChart({ data }: { data: WorkloadItem[] }) {
  if (data.length === 0) {
    return (
      <div className="flex items-center justify-center h-48 text-muted-foreground text-sm">
        No workload data
      </div>
    )
  }

  const chartData = data
    .map(item => ({
      label: item.display_name || item.email.split('@')[0],
      assigned: item.assigned_count,
      in_progress: item.in_progress_count,
    }))
    .sort((a, b) => b.assigned - a.assigned)

  return (
    <ResponsiveContainer width="100%" height={Math.max(300, chartData.length * 48)}>
      <BarChart
        data={chartData}
        layout="vertical"
        margin={{ top: 5, right: 20, left: 100, bottom: 5 }}
      >
        <CartesianGrid strokeDasharray="3 3" className="opacity-30" horizontal={false} />
        <XAxis type="number" tick={{ fontSize: 12 }} />
        <YAxis type="category" dataKey="label" tick={{ fontSize: 12 }} width={100} />
        <Tooltip contentStyle={{ borderRadius: '8px', border: '1px solid hsl(var(--border))' }} />
        <Legend />
        <Bar dataKey="assigned" name="Assigned" fill="#94a3b8" radius={[0, 4, 4, 0]} stackId="a" />
        <Bar dataKey="in_progress" name="In Progress" fill="#3b82f6" radius={[0, 4, 4, 0]} stackId="a" />
      </BarChart>
    </ResponsiveContainer>
  )
}

// ── Page ──────────────────────────────────────────────────────────────────────

export function ReportsPage() {
  const { workspaceSlug, projectKey } = useParams<{
    workspaceSlug: string
    projectKey: string
  }>()

  // Default CFD date range: last 30 days
  const cfdEnd = format(new Date(), 'yyyy-MM-dd')
  const cfdStart = format(subDays(new Date(), 30), 'yyyy-MM-dd')

  const { data: sprintsData, isLoading: sprintsLoading } = useSprints(workspaceSlug!, projectKey!)
  const activeSprint = sprintsData?.find(s => s.status === 'active')

  const { data: burndownData = [], isLoading: burndownLoading } = useBurndown(
    workspaceSlug,
    projectKey,
    activeSprint?.id,
  )
  const { data: velocityData = [], isLoading: velocityLoading } = useVelocity(workspaceSlug, projectKey)
  const { data: cfdData = [], isLoading: cfdLoading } = useCfd(workspaceSlug, projectKey, cfdStart, cfdEnd)
  const { data: workloadData = [], isLoading: workloadLoading } = useWorkload(workspaceSlug, projectKey)
  const { data: cycleTimeData = [], isLoading: cycleTimeLoading } = useCycleTime(workspaceSlug, projectKey, cfdStart, cfdEnd)

  const globalLoading = sprintsLoading || velocityLoading || cfdLoading || workloadLoading

  if (globalLoading) {
    return (
      <div className="p-6 max-w-5xl mx-auto space-y-6">
        <Skeleton className="h-8 w-40" />
        <Skeleton className="h-10 w-80" />
        <Skeleton className="h-80 w-full rounded-xl" />
      </div>
    )
  }

  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">
      <h1 className="text-2xl font-bold flex items-center gap-2">
        <BarChart3 className="h-6 w-6 text-primary" />
        Reports
      </h1>

      <Tabs defaultValue="cfd">
        <TabsList className="w-full sm:w-auto">
          <TabsTrigger value="cfd">Overview</TabsTrigger>
          <TabsTrigger value="burndown">Burndown</TabsTrigger>
          <TabsTrigger value="velocity">Velocity</TabsTrigger>
          <TabsTrigger value="workload">Workload</TabsTrigger>
          <TabsTrigger value="cycletime">Cycle Time</TabsTrigger>
        </TabsList>

        {/* Overview: status distribution from CFD latest date + workload summary */}
        <TabsContent value="cfd" className="mt-6">
          <div className="rounded-xl border bg-card p-6 space-y-4">
            <div>
              <h2 className="text-lg font-semibold">Issue Distribution</h2>
              <p className="text-sm text-muted-foreground">
                Current status breakdown — last 30 days
              </p>
            </div>
            <CfdStatusChart data={cfdData} />
          </div>
        </TabsContent>

        {/* Burndown */}
        <TabsContent value="burndown" className="mt-6">
          <div className="rounded-xl border bg-card p-6 space-y-4">
            <div>
              <h2 className="text-lg font-semibold">Sprint Burndown</h2>
              <p className="text-sm text-muted-foreground">
                {activeSprint ? `Active: ${activeSprint.name}` : 'No active sprint'}
              </p>
            </div>
            {!activeSprint ? (
              <div className="flex items-center justify-center h-48 text-muted-foreground text-sm">
                No active sprint — start a sprint to see burndown data
              </div>
            ) : burndownLoading ? (
              <Skeleton className="h-72 w-full rounded-lg" />
            ) : (
              <BurndownChart data={burndownData} sprintName={activeSprint.name} />
            )}
          </div>
        </TabsContent>

        {/* Velocity */}
        <TabsContent value="velocity" className="mt-6">
          <div className="rounded-xl border bg-card p-6 space-y-4">
            <div>
              <h2 className="text-lg font-semibold">Team Velocity</h2>
              <p className="text-sm text-muted-foreground">
                Story points committed vs completed per sprint
              </p>
            </div>
            <VelocityChart data={velocityData} />
          </div>
        </TabsContent>

        {/* Workload */}
        <TabsContent value="workload" className="mt-6">
          <div className="rounded-xl border bg-card p-6 space-y-4">
            <div>
              <h2 className="text-lg font-semibold">Team Workload</h2>
              <p className="text-sm text-muted-foreground">
                Assigned and in-progress issues per team member
              </p>
            </div>
            <WorkloadChart data={workloadData} />
          </div>
        </TabsContent>

        {/* Cycle Time */}
        <TabsContent value="cycletime" className="mt-6">
          <div className="rounded-xl border bg-card p-6 space-y-4">
            <div>
              <h2 className="text-lg font-semibold">Cycle Time</h2>
              <p className="text-sm text-muted-foreground">
                Time from started to completed per issue (last 30 days)
              </p>
            </div>
            {cycleTimeLoading ? (
              <Skeleton className="h-72 w-full rounded-lg" />
            ) : cycleTimeData.length === 0 ? (
              <div className="flex items-center justify-center h-48 text-muted-foreground text-sm">
                No cycle time data — issues need to move through In Progress to Done
              </div>
            ) : (
              <div className="space-y-4">
                <ResponsiveContainer width="100%" height={300}>
                  <BarChart
                    data={cycleTimeData.filter(d => d.cycle_time_days != null).slice(0, 30)}
                    margin={{ top: 5, right: 20, left: 0, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
                    <XAxis dataKey="issue_key" tick={{ fontSize: 10 }} angle={-45} textAnchor="end" height={60} />
                    <YAxis tick={{ fontSize: 12 }} label={{ value: 'Days', angle: -90, position: 'insideLeft', style: { fontSize: 12 } }} />
                    <Tooltip
                      contentStyle={{ borderRadius: '8px', border: '1px solid hsl(var(--border))' }}
                      formatter={(value: number) => [`${value.toFixed(1)} days`, 'Cycle time']}
                    />
                    <Bar dataKey="cycle_time_days" name="Cycle time" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
                {/* Summary stats */}
                {(() => {
                  const times = cycleTimeData.filter(d => d.cycle_time_days != null).map(d => d.cycle_time_days!)
                  if (times.length === 0) return null
                  const avg = times.reduce((a, b) => a + b, 0) / times.length
                  const med = [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)]
                  const max = Math.max(...times)
                  return (
                    <div className="grid grid-cols-3 gap-3 pt-2 border-t">
                      <div className="rounded-lg border p-4 text-center">
                        <div className="text-2xl font-bold text-primary">{avg.toFixed(1)}</div>
                        <div className="text-xs text-muted-foreground">Avg days</div>
                      </div>
                      <div className="rounded-lg border p-4 text-center">
                        <div className="text-2xl font-bold text-primary">{med.toFixed(1)}</div>
                        <div className="text-xs text-muted-foreground">Median days</div>
                      </div>
                      <div className="rounded-lg border p-4 text-center">
                        <div className="text-2xl font-bold text-primary">{max.toFixed(1)}</div>
                        <div className="text-xs text-muted-foreground">Max days</div>
                      </div>
                    </div>
                  )
                })()}
              </div>
            )}
          </div>
        </TabsContent>
      </Tabs>
    </div>
  )
}
