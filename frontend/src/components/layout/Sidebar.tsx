import { useState } from 'react'
import { NavLink, useNavigate, useParams } from 'react-router-dom'
import {
  LayoutDashboard,
  ListTodo,
  Map,
  BarChart3,
  Zap,
  Settings,
  ChevronDown,
  ChevronRight,
  Plus,
  Building2,
  FolderKanban,
  PanelLeftClose,
  PanelLeftOpen,
  Users,
  Bell,
  User,
  List,
  CalendarDays,
  Clock,
  FolderOpen,
  GanttChart,
} from 'lucide-react'
import { cn } from '@/lib/utils'
import { useProjects } from '@/hooks/useProject'
import type { ProjectView } from '@/types/project'
import { useWorkspaces } from '@/hooks/useWorkspace'
import { useAuthStore } from '@/stores/authStore'
import { useUiStore } from '@/stores/uiStore'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Skeleton } from '@/components/ui/skeleton'

const PROJECT_NAV_ITEMS = [
  { label: 'Board', to: 'board', icon: LayoutDashboard },
  { label: 'Backlog', to: 'backlog', icon: ListTodo },
  { label: 'Issues', to: 'issues', icon: List },
  { label: 'Timesheets', to: 'timesheets', icon: Clock },
  { label: 'Calendar', to: 'calendar', icon: CalendarDays },
  { label: 'Files', to: 'files', icon: FolderOpen },
  { label: 'Roadmap', to: 'roadmap', icon: Map },
  { label: 'Reports', to: 'reports', icon: BarChart3 },
  { label: 'Automation', to: 'automation', icon: Zap },
  { label: 'Settings', to: 'settings', icon: Settings },
]

function WorkspaceSwitcher() {
  const { workspaceSlug } = useParams()
  const currentSlug = useAuthStore(s => s.currentWorkspaceSlug) ?? workspaceSlug
  const { setCurrentWorkspace } = useAuthStore()
  const { data: workspaces, isLoading } = useWorkspaces()
  const navigate = useNavigate()
  const { openModal } = useUiStore()

  const current = workspaces?.find(w => w.slug === currentSlug)

  if (isLoading) {
    return <Skeleton className="h-10 w-full rounded-md" />
  }

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <button className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left hover:bg-sidebar-accent transition-colors">
          <div className="flex h-7 w-7 items-center justify-center rounded bg-primary/20 flex-shrink-0">
            {current?.logo_url ? (
              <img src={current.logo_url} alt={current.name} className="h-5 w-5 rounded" />
            ) : (
              <Building2 className="h-4 w-4 text-sidebar-primary" />
            )}
          </div>
          <span className="flex-1 text-sm font-semibold text-sidebar-foreground truncate">
            {current?.name ?? 'Select workspace'}
          </span>
          <ChevronDown className="h-3.5 w-3.5 text-sidebar-foreground/60 flex-shrink-0" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent className="w-56" align="start" side="bottom">
        <DropdownMenuLabel>Workspaces</DropdownMenuLabel>
        <DropdownMenuSeparator />
        {workspaces?.map(ws => (
          <DropdownMenuItem
            key={ws.id}
            className={cn(ws.slug === currentSlug && 'bg-accent')}
            onClick={() => {
              setCurrentWorkspace(ws.slug)
              navigate(`/ws/${ws.slug}`)
            }}
          >
            <Building2 className="mr-2 h-4 w-4" />
            {ws.name}
          </DropdownMenuItem>
        ))}
        <DropdownMenuSeparator />
        <DropdownMenuItem onClick={() => openModal('create-workspace')}>
          <Plus className="mr-2 h-4 w-4" />
          New workspace
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

function ProjectList({ workspaceSlug }: { workspaceSlug: string }) {
  const { projectKey: activeProjectKey } = useParams()
  const { data: projects, isLoading } = useProjects(workspaceSlug)
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  const { openModal } = useUiStore()
  const navigate = useNavigate()

  if (isLoading) {
    return (
      <div className="space-y-1.5 px-2">
        {[1, 2, 3].map(i => <Skeleton key={i} className="h-7 w-full" />)}
      </div>
    )
  }

  return (
    <div className="space-y-0.5">
      <div className="flex items-center justify-between px-2 mb-1">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-sidebar-foreground/50">
          Projects
        </span>
        <Button
          variant="ghost"
          size="icon"
          className="h-5 w-5 text-sidebar-foreground/50 hover:text-sidebar-foreground hover:bg-sidebar-accent"
          onClick={() => openModal('create-project', { workspaceSlug })}
        >
          <Plus className="h-3.5 w-3.5" />
        </Button>
      </div>

      {projects?.map(project => {
        const isActive = project.key === activeProjectKey
        const isExpanded = expanded[project.key] ?? isActive

        return (
          <div key={project.id}>
            <button
              className={cn(
                'flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left transition-colors',
                isActive
                  ? 'bg-sidebar-accent text-sidebar-accent-foreground'
                  : 'text-sidebar-foreground/80 hover:bg-sidebar-accent/60 hover:text-sidebar-foreground',
              )}
              onClick={() => {
                setExpanded(prev => ({ ...prev, [project.key]: !isExpanded }))
                navigate(`/ws/${workspaceSlug}/${project.key}/board`)
              }}
            >
              <div className="flex h-5 w-5 items-center justify-center rounded text-[10px] font-bold bg-primary/20 text-sidebar-primary flex-shrink-0">
                {project.key.slice(0, 2)}
              </div>
              <span className="flex-1 text-sm font-medium truncate">{project.name}</span>
              {isExpanded ? (
                <ChevronDown className="h-3.5 w-3.5 flex-shrink-0" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5 flex-shrink-0" />
              )}
            </button>

            {isExpanded && (
              <div className="ml-4 pl-2 border-l border-sidebar-border space-y-0.5 my-0.5">
                {PROJECT_NAV_ITEMS.filter(item => {
                  // Settings is always shown
                  if (item.to === 'settings') return true
                  // If no enabled_views configured, show all
                  const enabled: ProjectView[] = (project as { settings?: { enabled_views?: ProjectView[] } }).settings?.enabled_views ?? []
                  if (enabled.length === 0) return true
                  return enabled.includes(item.to as ProjectView)
                }).map(item => {
                  const Icon = item.icon
                  return (
                    <NavLink
                      key={item.to}
                      to={`/ws/${workspaceSlug}/${project.key}/${item.to}`}
                      className={({ isActive }) =>
                        cn(
                          'flex items-center gap-2 rounded-md px-2 py-1 text-sm transition-colors',
                          isActive
                            ? 'bg-sidebar-primary/20 text-sidebar-primary font-medium'
                            : 'text-sidebar-foreground/70 hover:bg-sidebar-accent/60 hover:text-sidebar-foreground',
                        )
                      }
                    >
                      <Icon className="h-3.5 w-3.5 flex-shrink-0" />
                      {item.label}
                    </NavLink>
                  )
                })}
              </div>
            )}
          </div>
        )
      })}

      {(!projects || projects.length === 0) && (
        <div className="px-2 py-3 text-xs text-sidebar-foreground/40 text-center">
          No projects yet
        </div>
      )}
    </div>
  )
}

interface SidebarProps {
  workspaceSlug: string
}

export function Sidebar({ workspaceSlug }: SidebarProps) {
  const { sidebarOpen, toggleSidebar } = useUiStore()

  return (
    <aside
      className={cn(
        'flex flex-col bg-sidebar border-r border-sidebar-border transition-all duration-200 flex-shrink-0',
        sidebarOpen ? 'w-60' : 'w-14',
      )}
    >
      {/* Header */}
      <div className={cn(
        'flex items-center border-b border-sidebar-border flex-shrink-0',
        sidebarOpen ? 'px-3 py-3' : 'px-2 py-3 justify-center',
      )}>
        {sidebarOpen ? (
          <div className="flex-1 min-w-0">
            <WorkspaceSwitcher />
          </div>
        ) : (
          <div className="flex h-8 w-8 items-center justify-center rounded bg-primary/20">
            <Building2 className="h-4 w-4 text-sidebar-primary" />
          </div>
        )}
        <Button
          variant="ghost"
          size="icon"
          className={cn(
            'flex-shrink-0 text-sidebar-foreground/60 hover:text-sidebar-foreground hover:bg-sidebar-accent h-7 w-7',
            sidebarOpen ? 'ml-1' : 'hidden',
          )}
          onClick={toggleSidebar}
        >
          <PanelLeftClose className="h-4 w-4" />
        </Button>
      </div>

      {!sidebarOpen && (
        <Button
          variant="ghost"
          size="icon"
          className="mx-auto mt-2 h-7 w-7 text-sidebar-foreground/60 hover:text-sidebar-foreground hover:bg-sidebar-accent"
          onClick={toggleSidebar}
        >
          <PanelLeftOpen className="h-4 w-4" />
        </Button>
      )}

      {/* Navigation */}
      {sidebarOpen && (
        <ScrollArea className="flex-1 px-3 py-3">
          {/* Workspace-level views */}
          <div className="space-y-0.5 mb-3">
            {[
              { label: 'My Work', to: `/ws/${workspaceSlug}/my-work`, icon: LayoutDashboard },
              { label: 'Calendar', to: `/ws/${workspaceSlug}/calendar`, icon: CalendarDays },
              { label: 'Timeline', to: `/ws/${workspaceSlug}/timeline`, icon: GanttChart },
              { label: 'Projects', to: `/ws/${workspaceSlug}/projects`, icon: FolderKanban },
            ].map(item => (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  cn(
                    'flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-sm transition-colors',
                    isActive
                      ? 'bg-sidebar-accent text-sidebar-accent-foreground font-medium'
                      : 'text-sidebar-foreground/70 hover:bg-sidebar-accent hover:text-sidebar-foreground',
                  )
                }
              >
                <item.icon className="h-3.5 w-3.5 flex-shrink-0" />
                {item.label}
              </NavLink>
            ))}
          </div>
          <ProjectList workspaceSlug={workspaceSlug} />
        </ScrollArea>
      )}

      {/* Bottom — workspace settings */}
      {sidebarOpen && (
        <div className="border-t border-sidebar-border p-3 space-y-0.5">
          {[
            { label: 'Settings', to: `/ws/${workspaceSlug}/settings`, icon: Settings },
            { label: 'Members', to: `/ws/${workspaceSlug}/settings/members`, icon: Users },
            { label: 'Notifications', to: `/ws/${workspaceSlug}/settings/notifications`, icon: Bell },
            { label: 'Profile', to: `/ws/${workspaceSlug}/profile`, icon: User },
          ].map(item => (
            <NavLink
              key={item.to}
              to={item.to}
              className={({ isActive }) =>
                cn(
                  'flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-sm transition-colors',
                  isActive
                    ? 'bg-sidebar-accent text-sidebar-accent-foreground font-medium'
                    : 'text-sidebar-foreground/70 hover:bg-sidebar-accent hover:text-sidebar-foreground',
                )
              }
            >
              <item.icon className="h-3.5 w-3.5" />
              {item.label}
            </NavLink>
          ))}
        </div>
      )}
    </aside>
  )
}
