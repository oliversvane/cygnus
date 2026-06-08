import { useEffect } from 'react'
import { Outlet, useParams, Navigate } from 'react-router-dom'
import { Sidebar } from './Sidebar'
import { TopNav } from './TopNav'
import { useAuthStore } from '@/stores/authStore'
import { useWorkspace } from '@/hooks/useWorkspace'
import { useNotificationRealtime } from '@/hooks/useRealtime'
import { Skeleton } from '@/components/ui/skeleton'
import { CreateIssueModal } from '@/components/issue/CreateIssueModal'
import { CreateProjectModal } from '@/components/project/CreateProjectModal'
import { CommandPalette } from './CommandPalette'
import { IssueDetailPanelContainer } from '@/components/issue/IssueDetailPanel'

export function AppShell() {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const user = useAuthStore(s => s.user)
  const setCurrentWorkspace = useAuthStore(s => s.setCurrentWorkspace)

  const { data: workspace, isLoading, isError } = useWorkspace(workspaceSlug)

  useNotificationRealtime(user?.id)

  useEffect(() => {
    if (workspaceSlug) {
      setCurrentWorkspace(workspaceSlug)
    }
  }, [workspaceSlug, setCurrentWorkspace])

  if (!workspaceSlug) {
    return <Navigate to="/workspaces" replace />
  }

  if (isLoading) {
    return (
      <div className="flex h-screen">
        <div className="w-60 bg-sidebar border-r border-sidebar-border p-4 space-y-3">
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-6 w-3/4" />
          <Skeleton className="h-6 w-1/2" />
          <Skeleton className="h-6 w-2/3" />
        </div>
        <div className="flex-1 flex flex-col">
          <Skeleton className="h-14 w-full" />
          <div className="flex-1 p-6">
            <Skeleton className="h-full w-full" />
          </div>
        </div>
      </div>
    )
  }

  if (isError || !workspace) {
    return <Navigate to="/workspaces" replace />
  }

  return (
    <div className="flex h-screen overflow-hidden bg-background">
      <Sidebar workspaceSlug={workspaceSlug} />

      <div className="flex flex-col flex-1 min-w-0 overflow-hidden">
        <TopNav />

        <main className="flex-1 overflow-auto">
          <Outlet />
        </main>
      </div>

      {/* Global modals */}
      <CreateIssueModal />
      <CreateProjectModal />
      <CommandPalette />
      <IssueDetailPanelContainer />
    </div>
  )
}
