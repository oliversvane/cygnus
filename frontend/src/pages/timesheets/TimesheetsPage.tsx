import { useState, useMemo } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { format, subDays, startOfMonth, endOfMonth } from 'date-fns'
import { useTimesheetEntries, useTimesheetSummary, useDeleteTimesheetEntry } from '@/hooks/useTimesheets'
import { useWorkspaceMembers } from '@/hooks/useWorkspace'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Clock, Search, Trash2, X } from 'lucide-react'
import { formatDate } from '@/lib/utils'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts'

function formatDuration(seconds: number): string {
  const h = Math.floor(seconds / 3600)
  const m = Math.round((seconds % 3600) / 60)
  if (h === 0) return `${m}m`
  if (m === 0) return `${h}h`
  return `${h}h ${m}m`
}

export function TimesheetsPage() {
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey: string }>()
  const ws = workspaceSlug!
  const pk = projectKey!
  const navigate = useNavigate()

  const now = new Date()
  const [start, setStart] = useState(format(startOfMonth(now), 'yyyy-MM-dd'))
  const [end, setEnd] = useState(format(endOfMonth(now), 'yyyy-MM-dd'))
  const [userId, setUserId] = useState('')
  const [search, setSearch] = useState('')
  const [page, setPage] = useState(1)

  const { data: members = [] } = useWorkspaceMembers(ws)
  const { mutate: deleteEntry } = useDeleteTimesheetEntry(ws, pk)

  const filters = useMemo(() => ({
    start,
    end,
    user_id: userId || undefined,
    q: search || undefined,
  }), [start, end, userId, search])

  const { data: entriesData, isLoading: entriesLoading } = useTimesheetEntries(ws, pk, { ...filters, page, page_size: 50 })
  const { data: summary, isLoading: summaryLoading } = useTimesheetSummary(ws, pk, filters)

  const entries = entriesData?.items ?? []
  const totalPages = entriesData ? Math.ceil(entriesData.total / 50) : 1

  const setPreset = (days: number | 'month') => {
    if (days === 'month') {
      setStart(format(startOfMonth(now), 'yyyy-MM-dd'))
      setEnd(format(endOfMonth(now), 'yyyy-MM-dd'))
    } else {
      setStart(format(subDays(now, days - 1), 'yyyy-MM-dd'))
      setEnd(format(now, 'yyyy-MM-dd'))
    }
    setPage(1)
  }

  const isLoading = entriesLoading || summaryLoading

  return (
    <div className="flex flex-col h-full">
      {/* Header + filters */}
      <div className="px-6 py-4 border-b space-y-3 flex-shrink-0">
        <h1 className="text-2xl font-bold flex items-center gap-2">
          <Clock className="h-6 w-6 text-primary" /> Timesheets
        </h1>

        <div className="flex items-center gap-2 flex-wrap">
          {/* Presets */}
          <div className="flex gap-1">
            {[
              { label: 'Today', value: 1 },
              { label: '7D', value: 7 },
              { label: '30D', value: 30 },
              { label: 'Month', value: 'month' as const },
            ].map(p => (
              <Button
                key={p.label} variant="outline" size="sm" className="h-7 text-xs"
                onClick={() => setPreset(p.value)}
              >
                {p.label}
              </Button>
            ))}
          </div>

          {/* Date range */}
          <Input type="date" className="h-7 text-xs w-32" value={start} onChange={e => { setStart(e.target.value); setPage(1) }} />
          <span className="text-xs text-muted-foreground">to</span>
          <Input type="date" className="h-7 text-xs w-32" value={end} onChange={e => { setEnd(e.target.value); setPage(1) }} />

          {/* Member filter */}
          <select
            className="h-7 text-xs border rounded-md px-2 bg-background"
            value={userId}
            onChange={e => { setUserId(e.target.value); setPage(1) }}
          >
            <option value="">All members</option>
            {members.map(m => (
              <option key={m.user_id} value={m.user_id}>{m.display_name ?? m.email}</option>
            ))}
          </select>

          {/* Search */}
          <div className="relative flex-1 max-w-xs">
            <Search className="absolute left-2 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-muted-foreground" />
            <Input
              className="h-7 text-xs pl-7"
              placeholder="Search issues/descriptions..."
              value={search}
              onChange={e => { setSearch(e.target.value); setPage(1) }}
            />
          </div>

          {(userId || search) && (
            <Button variant="ghost" size="sm" className="h-7 text-xs gap-1" onClick={() => { setUserId(''); setSearch(''); setPage(1) }}>
              <X className="h-3 w-3" /> Clear
            </Button>
          )}
        </div>
      </div>

      {isLoading ? (
        <div className="p-6 space-y-4">
          <div className="grid grid-cols-4 gap-4">
            {[1,2,3,4].map(i => <Skeleton key={i} className="h-20 rounded-lg" />)}
          </div>
          <Skeleton className="h-64 rounded-lg" />
        </div>
      ) : (
        <div className="flex-1 overflow-auto p-6 space-y-6">
          {/* Summary cards */}
          {summary && (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <SummaryCard label="Total logged" value={formatDuration(summary.total_seconds)} />
              <SummaryCard label="Entries" value={String(summary.entry_count)} />
              <SummaryCard label="Active members" value={String(summary.active_users)} />
              <SummaryCard label="Avg / day" value={formatDuration(Math.round(summary.average_seconds_per_day))} />
            </div>
          )}

          <Tabs defaultValue="entries">
            <TabsList>
              <TabsTrigger value="entries">Entries</TabsTrigger>
              <TabsTrigger value="people">People</TabsTrigger>
            </TabsList>

            <TabsContent value="entries" className="mt-4 space-y-4">
              {/* Daily chart */}
              {summary && summary.by_day.length > 0 && (
                <div className="rounded-xl border bg-card p-4">
                  <ResponsiveContainer width="100%" height={180}>
                    <BarChart data={summary.by_day} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" className="opacity-30" />
                      <XAxis dataKey="date" tick={{ fontSize: 10 }} tickFormatter={d => format(new Date(d), 'MMM d')} />
                      <YAxis tick={{ fontSize: 10 }} tickFormatter={v => `${(Number(v) / 3600).toFixed(0)}h`} />
                      <Tooltip formatter={(v: number) => [formatDuration(v), 'Logged']} labelFormatter={d => format(new Date(d as string), 'EEE, MMM d')} />
                      <Bar dataKey="total_seconds" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}

              {/* Entries table */}
              {entries.length === 0 ? (
                <div className="text-center py-12 text-sm text-muted-foreground">
                  No time entries in this range. Log time from the issue detail panel.
                </div>
              ) : (
                <div className="rounded-lg border overflow-hidden">
                  <table className="w-full text-sm">
                    <thead className="bg-muted/50 border-b">
                      <tr>
                        <th className="text-left px-3 py-2 text-xs font-semibold text-muted-foreground">Date</th>
                        <th className="text-left px-3 py-2 text-xs font-semibold text-muted-foreground">Member</th>
                        <th className="text-left px-3 py-2 text-xs font-semibold text-muted-foreground">Issue</th>
                        <th className="text-left px-3 py-2 text-xs font-semibold text-muted-foreground">Description</th>
                        <th className="text-right px-3 py-2 text-xs font-semibold text-muted-foreground">Duration</th>
                        <th className="w-10"></th>
                      </tr>
                    </thead>
                    <tbody className="divide-y">
                      {entries.map(entry => (
                        <tr key={entry.id} className="hover:bg-muted/30">
                          <td className="px-3 py-2 text-xs text-muted-foreground whitespace-nowrap">
                            {formatDate(entry.logged_at, 'MMM d')}
                          </td>
                          <td className="px-3 py-2 text-xs whitespace-nowrap">
                            {entry.user_display_name ?? entry.user_email}
                          </td>
                          <td className="px-3 py-2 whitespace-nowrap">
                            <button
                              className="text-xs font-mono text-primary hover:underline"
                              onClick={() => navigate(`?issue=${entry.issue_key}`)}
                            >
                              {entry.issue_key}
                            </button>
                            <span className="text-xs text-muted-foreground ml-1.5 truncate max-w-[200px] inline-block align-bottom">
                              {entry.issue_title}
                            </span>
                          </td>
                          <td className="px-3 py-2 text-xs text-muted-foreground truncate max-w-[200px]">
                            {entry.description ?? '—'}
                          </td>
                          <td className="px-3 py-2 text-xs font-medium text-right whitespace-nowrap tabular-nums">
                            {formatDuration(entry.duration_seconds)}
                          </td>
                          <td className="px-2 py-2">
                            {entry.can_delete && (
                              <button
                                className="text-muted-foreground hover:text-destructive"
                                onClick={() => deleteEntry(entry.id)}
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                              </button>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Pagination */}
              {totalPages > 1 && (
                <div className="flex items-center justify-center gap-2">
                  <Button variant="outline" size="sm" className="h-7 text-xs" disabled={page <= 1} onClick={() => setPage(p => p - 1)}>
                    Previous
                  </Button>
                  <span className="text-xs text-muted-foreground">Page {page} of {totalPages}</span>
                  <Button variant="outline" size="sm" className="h-7 text-xs" disabled={page >= totalPages} onClick={() => setPage(p => p + 1)}>
                    Next
                  </Button>
                </div>
              )}
            </TabsContent>

            <TabsContent value="people" className="mt-4">
              {summary && summary.by_user.length > 0 ? (
                <div className="space-y-4">
                  <div className="rounded-xl border bg-card p-4">
                    <ResponsiveContainer width="100%" height={Math.max(200, summary.by_user.length * 40)}>
                      <BarChart
                        data={summary.by_user}
                        layout="vertical"
                        margin={{ top: 5, right: 20, left: 100, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" className="opacity-30" horizontal={false} />
                        <XAxis type="number" tick={{ fontSize: 10 }} tickFormatter={v => `${(Number(v) / 3600).toFixed(0)}h`} />
                        <YAxis
                          type="category"
                          dataKey="user_display_name"
                          tick={{ fontSize: 11 }}
                          width={100}
                          tickFormatter={v => v || 'Unknown'}
                        />
                        <Tooltip formatter={(v: number) => [formatDuration(v), 'Logged']} />
                        <Bar dataKey="total_seconds" fill="#8b5cf6" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>

                  <div className="rounded-lg border overflow-hidden">
                    <table className="w-full text-sm">
                      <thead className="bg-muted/50 border-b">
                        <tr>
                          <th className="text-left px-3 py-2 text-xs font-semibold text-muted-foreground">Member</th>
                          <th className="text-right px-3 py-2 text-xs font-semibold text-muted-foreground">Entries</th>
                          <th className="text-right px-3 py-2 text-xs font-semibold text-muted-foreground">Total</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y">
                        {summary.by_user.map(u => (
                          <tr key={u.user_id} className="hover:bg-muted/30">
                            <td className="px-3 py-2 text-sm">{u.user_display_name ?? u.user_email}</td>
                            <td className="px-3 py-2 text-xs text-muted-foreground text-right tabular-nums">{u.entry_count}</td>
                            <td className="px-3 py-2 text-sm font-medium text-right tabular-nums">{formatDuration(u.total_seconds)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : (
                <div className="text-center py-12 text-sm text-muted-foreground">
                  No time logged by any member in this range.
                </div>
              )}
            </TabsContent>
          </Tabs>
        </div>
      )}
    </div>
  )
}

function SummaryCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg border p-4">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="text-2xl font-bold mt-1">{value}</p>
    </div>
  )
}
