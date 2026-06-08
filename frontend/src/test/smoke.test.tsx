import { describe, it, expect } from 'vitest'

describe('Module exports', () => {
  it('exports CalendarPage', async () => {
    const mod = await import('@/pages/calendar/CalendarPage')
    expect(mod.CalendarPage).toBeDefined()
  })
  it('exports TimesheetsPage', async () => {
    const mod = await import('@/pages/timesheets/TimesheetsPage')
    expect(mod.TimesheetsPage).toBeDefined()
  })
  it('exports TableViewPage', async () => {
    const mod = await import('@/pages/issue/TableViewPage')
    expect(mod.TableViewPage).toBeDefined()
  })
  it('exports KanbanPage', async () => {
    const mod = await import('@/pages/board/KanbanPage')
    expect(mod.KanbanPage).toBeDefined()
  })
  it('exports BacklogPage', async () => {
    const mod = await import('@/pages/backlog/BacklogPage')
    expect(mod.BacklogPage).toBeDefined()
  })
  it('exports ReportsPage', async () => {
    const mod = await import('@/pages/reports/ReportsPage')
    expect(mod.ReportsPage).toBeDefined()
  })
  it('exports RoadmapPage', async () => {
    const mod = await import('@/pages/roadmap/RoadmapPage')
    expect(mod.RoadmapPage).toBeDefined()
  })
  it('exports NotificationsPage', async () => {
    const mod = await import('@/pages/notifications/NotificationsPage')
    expect(mod.NotificationsPage).toBeDefined()
  })
})

describe('Hook exports', () => {
  it('exports useTimesheetEntries', async () => {
    const mod = await import('@/hooks/useTimesheets')
    expect(mod.useTimesheetEntries).toBeDefined()
  })
  it('exports useCalendar', async () => {
    const mod = await import('@/hooks/useCalendar')
    expect(mod.useCalendar).toBeDefined()
  })
  it('exports useIssues', async () => {
    const mod = await import('@/hooks/useIssues')
    expect(mod.useIssues).toBeDefined()
  })
  it('exports useAuth', async () => {
    const mod = await import('@/hooks/useAuth')
    expect(mod.useAuth).toBeDefined()
  })
  it('exports useNotifications', async () => {
    const mod = await import('@/hooks/useNotifications')
    expect(mod.useNotifications).toBeDefined()
  })
})

describe('Type exports', () => {
  it('issue module loads', async () => {
    const mod = await import('@/types/issue')
    expect(mod).toBeDefined()
  })
  it('project module loads', async () => {
    const mod = await import('@/types/project')
    expect(mod).toBeDefined()
  })
  it('workspace module loads', async () => {
    const mod = await import('@/types/workspace')
    expect(mod).toBeDefined()
  })
})
