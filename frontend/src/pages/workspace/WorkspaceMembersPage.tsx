import { useState } from 'react'
import { useParams } from 'react-router-dom'
import {
  useWorkspaceMembers,
  useInvites,
  useCreateInvite,
  useRevokeInvite,
  useUpdateMemberRole,
  useRemoveMember,
  type WorkspaceMember,
  type Invite,
} from '@/hooks/useWorkspace'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Separator } from '@/components/ui/separator'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import { Avatar, AvatarFallback } from '@/components/ui/avatar'
import { toast } from 'sonner'
import { cn } from '@/lib/utils'
import { UserPlus, Mail, Trash2 } from 'lucide-react'

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const ROLES = ['owner', 'admin', 'member', 'viewer'] as const
const INVITE_ROLES = ['admin', 'member', 'viewer'] as const

function roleBadgeClass(role: string) {
  switch (role) {
    case 'owner': return 'bg-violet-100 text-violet-700 dark:bg-violet-900/30 dark:text-violet-300'
    case 'admin': return 'bg-blue-100 text-blue-700 dark:bg-blue-900/30 dark:text-blue-300'
    case 'member': return 'bg-green-100 text-green-700 dark:bg-green-900/30 dark:text-green-300'
    default: return 'bg-muted text-muted-foreground'
  }
}

function initials(member: WorkspaceMember) {
  const name = member.display_name ?? member.email
  return name.slice(0, 2).toUpperCase()
}

function formatDate(iso: string) {
  return new Date(iso).toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' })
}

// ---------------------------------------------------------------------------
// WorkspaceMembersPage
// ---------------------------------------------------------------------------

export function WorkspaceMembersPage() {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const slug = workspaceSlug!

  const { data: members, isLoading: membersLoading } = useWorkspaceMembers(slug)
  const { data: invites, isLoading: invitesLoading } = useInvites(slug)
  const { mutateAsync: createInvite } = useCreateInvite(slug)
  const { mutateAsync: revokeInvite } = useRevokeInvite(slug)
  const { mutateAsync: updateRole } = useUpdateMemberRole(slug)
  const { mutateAsync: removeMember } = useRemoveMember(slug)

  // Invite form
  const [inviteEmail, setInviteEmail] = useState('')
  const [inviteRole, setInviteRole] = useState<string>('member')
  const [inviting, setInviting] = useState(false)

  // Remove confirmation
  const [removeTarget, setRemoveTarget] = useState<WorkspaceMember | null>(null)
  const [removing, setRemoving] = useState(false)

  const handleInvite = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!inviteEmail.trim()) return
    setInviting(true)
    try {
      await createInvite({ email: inviteEmail.trim(), role: inviteRole })
      toast.success(`Invite sent to ${inviteEmail.trim()}.`)
      setInviteEmail('')
      setInviteRole('member')
    } catch {
      toast.error('Failed to send invite.')
    } finally {
      setInviting(false)
    }
  }

  const handleRevoke = async (invite: Invite) => {
    try {
      await revokeInvite(invite.id)
      toast.success('Invite revoked.')
    } catch {
      toast.error('Failed to revoke invite.')
    }
  }

  const handleRoleChange = async (member: WorkspaceMember, role: string) => {
    try {
      await updateRole({ userId: member.user_id, role })
      toast.success(`Role updated to ${role}.`)
    } catch {
      toast.error('Failed to update role.')
    }
  }

  const handleRemove = async () => {
    if (!removeTarget) return
    setRemoving(true)
    try {
      await removeMember(removeTarget.user_id)
      toast.success(`${removeTarget.display_name ?? removeTarget.email} removed.`)
      setRemoveTarget(null)
    } catch {
      toast.error('Failed to remove member.')
    } finally {
      setRemoving(false)
    }
  }

  return (
    <div className="p-6 max-w-3xl mx-auto space-y-8">
      <div>
        <h1 className="text-2xl font-bold">Members</h1>
        <p className="text-sm text-muted-foreground mt-1">Manage who has access to this workspace.</p>
      </div>

      {/* Invite member */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Invite member</h2>
          <p className="text-xs text-muted-foreground">Send an email invitation to join this workspace.</p>
        </div>

        <form onSubmit={handleInvite} className="flex gap-2 items-end">
          <div className="flex-1 space-y-2">
            <Label htmlFor="invite-email">Email address</Label>
            <Input
              id="invite-email"
              type="email"
              value={inviteEmail}
              onChange={e => setInviteEmail(e.target.value)}
              placeholder="colleague@example.com"
              required
            />
          </div>
          <div className="w-36 space-y-2">
            <Label>Role</Label>
            <Select value={inviteRole} onValueChange={setInviteRole}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {INVITE_ROLES.map(r => (
                  <SelectItem key={r} value={r} className="capitalize">{r}</SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <Button type="submit" disabled={inviting || !inviteEmail.trim()} className="gap-1.5">
            <UserPlus className="h-4 w-4" />
            {inviting ? 'Sending…' : 'Send invite'}
          </Button>
        </form>
      </section>

      <Separator />

      {/* Pending invites */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Pending invites</h2>
          <p className="text-xs text-muted-foreground">Invitations that have not been accepted yet.</p>
        </div>

        {invitesLoading ? (
          <div className="space-y-2">
            <Skeleton className="h-12 w-full" />
            <Skeleton className="h-12 w-full" />
          </div>
        ) : !invites || invites.length === 0 ? (
          <div className="border rounded-lg p-6 text-center text-sm text-muted-foreground">
            No pending invites.
          </div>
        ) : (
          <div className="border rounded-lg divide-y">
            {invites.map(invite => (
              <div key={invite.id} className="flex items-center gap-3 px-4 py-3">
                <Mail className="h-4 w-4 text-muted-foreground flex-shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium truncate">{invite.email}</p>
                  <p className="text-xs text-muted-foreground">
                    Invited {formatDate(invite.created_at)}
                  </p>
                </div>
                <span className={cn('text-xs font-medium px-2 py-0.5 rounded-full capitalize', roleBadgeClass(invite.role))}>
                  {invite.role}
                </span>
                <Button
                  variant="ghost"
                  size="sm"
                  className="text-muted-foreground hover:text-destructive"
                  onClick={() => handleRevoke(invite)}
                >
                  Revoke
                </Button>
              </div>
            ))}
          </div>
        )}
      </section>

      <Separator />

      {/* Members list */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Members</h2>
          <p className="text-xs text-muted-foreground">All users with access to this workspace.</p>
        </div>

        {membersLoading ? (
          <div className="space-y-2">
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-14 w-full" />
            <Skeleton className="h-14 w-full" />
          </div>
        ) : !members || members.length === 0 ? (
          <div className="border rounded-lg p-6 text-center text-sm text-muted-foreground">
            No members found.
          </div>
        ) : (
          <div className="border rounded-lg divide-y">
            {members.map(member => (
              <div key={member.user_id} className="flex items-center gap-3 px-4 py-3 group">
                <Avatar className="h-8 w-8 flex-shrink-0">
                  <AvatarFallback className="text-xs">{initials(member)}</AvatarFallback>
                </Avatar>
                <div className="flex-1 min-w-0">
                  {member.display_name && (
                    <p className="text-sm font-medium truncate">{member.display_name}</p>
                  )}
                  <p className={cn('truncate', member.display_name ? 'text-xs text-muted-foreground' : 'text-sm font-medium')}>
                    {member.email}
                  </p>
                </div>
                <Select
                  value={member.role}
                  onValueChange={role => handleRoleChange(member, role)}
                >
                  <SelectTrigger className="w-28 h-8 text-xs">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    {ROLES.map(r => (
                      <SelectItem key={r} value={r} className="text-xs capitalize">{r}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7 text-muted-foreground hover:text-destructive opacity-0 group-hover:opacity-100 transition-opacity"
                  onClick={() => setRemoveTarget(member)}
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </Button>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Remove confirmation dialog */}
      <Dialog open={!!removeTarget} onOpenChange={v => !v && setRemoveTarget(null)}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle>Remove member</DialogTitle>
          </DialogHeader>
          <p className="text-sm text-muted-foreground">
            Are you sure you want to remove{' '}
            <span className="font-semibold text-foreground">
              {removeTarget?.display_name ?? removeTarget?.email}
            </span>{' '}
            from this workspace?
          </p>
          <DialogFooter>
            <Button variant="outline" onClick={() => setRemoveTarget(null)}>Cancel</Button>
            <Button variant="destructive" disabled={removing} onClick={handleRemove}>
              {removing ? 'Removing…' : 'Remove'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
