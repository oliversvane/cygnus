import { useNavigate } from 'react-router-dom'
import { useWorkspaces } from '@/hooks/useWorkspace'
import { useAuthStore } from '@/stores/authStore'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Building2, Plus, Calendar, ArrowRight } from 'lucide-react'
import { formatDate } from '@/lib/utils'
import type { Workspace } from '@/types/workspace'

const ROLE_COLORS: Record<string, string> = {
  owner: 'text-amber-600 bg-amber-50 border-amber-200',
  admin: 'text-blue-600 bg-blue-50 border-blue-200',
  member: 'text-green-600 bg-green-50 border-green-200',
  viewer: 'text-gray-600 bg-gray-50 border-gray-200',
}

function WorkspaceCard({ workspace }: { workspace: Workspace }) {
  const navigate = useNavigate()
  const setCurrentWorkspace = useAuthStore(s => s.setCurrentWorkspace)

  const handleSelect = () => {
    setCurrentWorkspace(workspace.slug)
    navigate(`/ws/${workspace.slug}`)
  }

  return (
    <div
      onClick={handleSelect}
      className="group relative flex flex-col gap-4 rounded-xl border bg-card p-6 cursor-pointer hover:border-primary/50 hover:shadow-md transition-all duration-150"
    >
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-primary/10">
            {workspace.logo_url ? (
              <img src={workspace.logo_url} alt={workspace.name} className="h-8 w-8 rounded" />
            ) : (
              <Building2 className="h-6 w-6 text-primary" />
            )}
          </div>
          <div>
            <h3 className="font-semibold text-lg text-card-foreground">{workspace.name}</h3>
            <p className="text-sm text-muted-foreground">/{workspace.slug}</p>
          </div>
        </div>
        <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium capitalize ${ROLE_COLORS[workspace.role] ?? ROLE_COLORS.member}`}>
          {workspace.role}
        </span>
      </div>

      <div className="flex items-center gap-4 text-xs text-muted-foreground">
        <span className="flex items-center gap-1">
          <Calendar className="h-3.5 w-3.5" />
          Created {formatDate(workspace.created_at)}
        </span>
      </div>

      <div className="flex items-center justify-between">
        <div />
        <Button
          size="sm"
          variant="ghost"
          className="opacity-0 group-hover:opacity-100 transition-opacity gap-1"
          onClick={handleSelect}
        >
          Open <ArrowRight className="h-3.5 w-3.5" />
        </Button>
      </div>
    </div>
  )
}

export function WorkspaceSelectPage() {
  const navigate = useNavigate()
  const { data: workspaces, isLoading } = useWorkspaces()

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 p-6">
      <div className="max-w-4xl mx-auto space-y-8">
        {/* Header */}
        <div className="text-center space-y-2 pt-8">
          <div className="inline-flex items-center justify-center h-14 w-14 rounded-2xl bg-primary shadow-lg shadow-primary/30 mb-4">
            <svg viewBox="0 0 24 24" className="h-8 w-8 text-primary-foreground" fill="currentColor">
              <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/>
            </svg>
          </div>
          <h1 className="text-3xl font-bold text-white">Your workspaces</h1>
          <p className="text-slate-400">Select a workspace to continue, or create a new one.</p>
        </div>

        {/* Workspace grid */}
        {isLoading ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {[1, 2, 3].map(i => (
              <Skeleton key={i} className="h-40 w-full rounded-xl" />
            ))}
          </div>
        ) : workspaces && workspaces.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {workspaces.map(ws => (
              <WorkspaceCard key={ws.id} workspace={ws} />
            ))}
          </div>
        ) : (
          <div className="text-center py-16 space-y-4">
            <div className="h-20 w-20 rounded-2xl bg-white/10 flex items-center justify-center mx-auto">
              <Building2 className="h-10 w-10 text-white/60" />
            </div>
            <div>
              <h3 className="text-xl font-semibold text-white">No workspaces yet</h3>
              <p className="text-slate-400 mt-1">Create your first workspace to get started</p>
            </div>
          </div>
        )}

        {/* Create button */}
        <div className="flex justify-center">
          <Button
            size="lg"
            className="gap-2 shadow-lg shadow-primary/30"
            onClick={() => navigate('/workspaces/new')}
          >
            <Plus className="h-5 w-5" />
            Create new workspace
          </Button>
        </div>
      </div>
    </div>
  )
}
