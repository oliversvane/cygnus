import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { Toaster } from 'sonner'
import { ProtectedRoute } from './components/auth/ProtectedRoute'
import { AppShell } from './components/layout/AppShell'
import { LoginPage } from './pages/auth/LoginPage'
import { RegisterPage } from './pages/auth/RegisterPage'
import { CallbackPage } from './pages/auth/CallbackPage'
import { InviteAcceptPage } from './pages/auth/InviteAcceptPage'
import { WorkspaceSelectPage } from './pages/workspace/WorkspaceSelectPage'
import { WorkspaceCreatePage } from './pages/workspace/WorkspaceCreatePage'
import { WorkspaceSettingsPage } from './pages/workspace/WorkspaceSettingsPage'
import { WorkspaceMembersPage } from './pages/workspace/WorkspaceMembersPage'
import { MyWorkPage } from './pages/workspace/MyWorkPage'
import { WorkspaceCalendarPage } from './pages/workspace/WorkspaceCalendarPage'
import { ProjectTimelinePage } from './pages/workspace/ProjectTimelinePage'
import { ProfilePage } from './pages/settings/ProfilePage'
import { NotificationPrefsPage } from './pages/settings/NotificationPrefsPage'
import { ProjectListPage } from './pages/project/ProjectListPage'
import { KanbanPage } from './pages/board/KanbanPage'
import { ScrumPage } from './pages/board/ScrumPage'
import { BacklogPage } from './pages/backlog/BacklogPage'
import { ProjectSettingsPage } from './pages/project/ProjectSettingsPage'
import { RoadmapPage } from './pages/roadmap/RoadmapPage'
import { ReportsPage } from './pages/reports/ReportsPage'
import { AutomationPage } from './pages/automation/AutomationPage'
import { TableViewPage } from './pages/issue/TableViewPage'
import { CalendarPage } from './pages/calendar/CalendarPage'
import { TimesheetsPage } from './pages/timesheets/TimesheetsPage'
import { NotificationsPage } from './pages/notifications/NotificationsPage'
import { NotFoundPage } from './pages/errors/NotFoundPage'
import { FilesPage } from './pages/files/FilesPage'
import { useAuth } from './hooks/useAuth'

function AppRoutes() {
  useAuth() // initializes auth state from Supabase session
  return (
    <Routes>
      {/* Public routes */}
      <Route path="/login" element={<LoginPage />} />
      <Route path="/register" element={<RegisterPage />} />
      <Route path="/auth/callback" element={<CallbackPage />} />
      <Route path="/invite/:token" element={<InviteAcceptPage />} />

      {/* Workspace selection */}
      <Route path="/workspaces" element={<ProtectedRoute />}>
        <Route index element={<WorkspaceSelectPage />} />
        <Route path="new" element={<WorkspaceCreatePage />} />
      </Route>

      {/* App shell + workspace routes */}
      <Route path="/ws/:workspaceSlug" element={<ProtectedRoute />}>
        <Route element={<AppShell />}>
          <Route index element={<Navigate to="my-work" replace />} />
          <Route path="my-work" element={<MyWorkPage />} />
          <Route path="calendar" element={<WorkspaceCalendarPage />} />
          <Route path="timeline" element={<ProjectTimelinePage />} />
          <Route path="projects" element={<ProjectListPage />} />
          <Route path=":projectKey">
            <Route index element={<Navigate to="board" replace />} />
            <Route path="board" element={<KanbanPage />} />
            <Route path="board/:boardId" element={<KanbanPage />} />
            <Route path="scrum" element={<ScrumPage />} />
            <Route path="backlog" element={<BacklogPage />} />
            <Route path="roadmap" element={<RoadmapPage />} />
            <Route path="reports" element={<ReportsPage />} />
            <Route path="automation" element={<AutomationPage />} />
            <Route path="issues" element={<TableViewPage />} />
            <Route path="calendar" element={<CalendarPage />} />
            <Route path="timesheets" element={<TimesheetsPage />} />
            <Route path="files" element={<FilesPage />} />
            <Route path="settings" element={<ProjectSettingsPage />} />
          </Route>
          <Route path="settings" element={<WorkspaceSettingsPage />} />
          <Route path="settings/members" element={<WorkspaceMembersPage />} />
          <Route path="settings/notifications" element={<NotificationPrefsPage />} />
          <Route path="profile" element={<ProfilePage />} />
          <Route path="notifications" element={<NotificationsPage />} />
        </Route>
      </Route>

      {/* Root redirect */}
      <Route path="/" element={<Navigate to="/workspaces" replace />} />

      {/* 404 */}
      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <AppRoutes />
      <Toaster position="bottom-right" richColors />
    </BrowserRouter>
  )
}
