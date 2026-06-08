import { useNavigate, useParams } from 'react-router-dom'
import { Bell, Plus, Search, LogOut, Settings, User } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useAuthStore } from '@/stores/authStore'
import { useUiStore } from '@/stores/uiStore'
import { useNotifications } from '@/hooks/useNotifications'
import { useAuth } from '@/hooks/useAuth'
import { cn } from '@/lib/utils'

function getInitials(email: string, displayName?: string): string {
  if (displayName) {
    return displayName.split(' ').map(n => n[0]).join('').toUpperCase().slice(0, 2)
  }
  return email.slice(0, 2).toUpperCase()
}

export function TopNav() {
  const user = useAuthStore((s) => s.user)
  const { openCommandPalette, openModal } = useUiStore()
  const { signOut } = useAuth()
  const navigate = useNavigate()
  const { workspaceSlug, projectKey } = useParams()

  const { data: notifData } = useNotifications(true)
  const unreadCount = notifData?.total ?? 0

  const handleSignOut = async () => {
    await signOut()
    navigate('/login')
  }

  return (
    <header className="flex h-14 items-center justify-between border-b bg-background px-4 gap-3 flex-shrink-0">
      {/* Left side */}
      <div className="flex items-center gap-2 min-w-0">
        <button
          onClick={openCommandPalette}
          className={cn(
            'flex items-center gap-2 rounded-md border border-input bg-muted/50 px-3 py-1.5',
            'text-sm text-muted-foreground hover:bg-muted transition-colors',
            'w-48 lg:w-64',
          )}
        >
          <Search className="h-3.5 w-3.5 flex-shrink-0" />
          <span className="flex-1 text-left truncate">Search...</span>
          <kbd className="hidden sm:inline-flex items-center rounded border border-border px-1 text-[10px] font-mono text-muted-foreground">
            ⌘K
          </kbd>
        </button>
      </div>

      {/* Right side */}
      <div className="flex items-center gap-1.5">
        {/* Create issue button */}
        {projectKey && (
          <Button
            size="sm"
            className="h-8 gap-1.5"
            onClick={() => openModal('create-issue', { projectKey, workspaceSlug })}
          >
            <Plus className="h-4 w-4" />
            <span className="hidden sm:inline">Create</span>
          </Button>
        )}

        {/* Notifications */}
        <Button
          variant="ghost"
          size="icon"
          className="relative h-9 w-9"
          onClick={() => navigate(workspaceSlug ? `/ws/${workspaceSlug}/notifications` : '/notifications')}
        >
          <Bell className="h-4 w-4" />
          {unreadCount > 0 && (
            <span className="absolute -top-0.5 -right-0.5 flex h-4 w-4 items-center justify-center rounded-full bg-destructive text-[10px] font-medium text-destructive-foreground">
              {unreadCount > 9 ? '9+' : unreadCount}
            </span>
          )}
        </Button>

        {/* User menu */}
        {user && (
          <DropdownMenu>
            <DropdownMenuTrigger asChild>
              <Button variant="ghost" className="relative h-9 w-9 rounded-full p-0">
                <Avatar className="h-8 w-8">
                  {user.avatar_url && <AvatarImage src={user.avatar_url} alt={user.email} />}
                  <AvatarFallback className="text-xs bg-primary/10 text-primary">
                    {getInitials(user.email, user.display_name)}
                  </AvatarFallback>
                </Avatar>
              </Button>
            </DropdownMenuTrigger>
            <DropdownMenuContent className="w-56" align="end">
              <DropdownMenuLabel>
                <div className="flex flex-col space-y-1">
                  <p className="text-sm font-medium">{user.display_name || user.email}</p>
                  {user.display_name && (
                    <p className="text-xs text-muted-foreground truncate">{user.email}</p>
                  )}
                </div>
              </DropdownMenuLabel>
              <DropdownMenuSeparator />
              <DropdownMenuItem onClick={() => navigate(workspaceSlug ? `/ws/${workspaceSlug}/profile` : '/workspaces')}>
                <User className="mr-2 h-4 w-4" />
                Profile
              </DropdownMenuItem>
              <DropdownMenuItem onClick={() => navigate(workspaceSlug ? `/ws/${workspaceSlug}/settings` : '/workspaces')}>
                <Settings className="mr-2 h-4 w-4" />
                Settings
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                className="text-destructive focus:text-destructive"
                onClick={handleSignOut}
              >
                <LogOut className="mr-2 h-4 w-4" />
                Sign out
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        )}
      </div>
    </header>
  )
}
