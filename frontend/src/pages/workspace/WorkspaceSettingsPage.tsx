import { useEffect, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { useWorkspace, useUpdateWorkspace, useDeleteWorkspace } from '@/hooks/useWorkspace'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import { Separator } from '@/components/ui/separator'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import { toast } from 'sonner'
import { cn } from '@/lib/utils'

// ---------------------------------------------------------------------------
// WorkspaceSettingsPage
// ---------------------------------------------------------------------------

export function WorkspaceSettingsPage() {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const slug = workspaceSlug!
  const navigate = useNavigate()

  const { data: workspace, isLoading } = useWorkspace(slug)
  const { mutateAsync: updateWorkspace } = useUpdateWorkspace(slug)
  const { mutateAsync: deleteWorkspace } = useDeleteWorkspace(slug)

  const [name, setName] = useState('')
  const [logoUrl, setLogoUrl] = useState('')
  const [saving, setSaving] = useState(false)
  const [smtpHost, setSmtpHost] = useState('')
  const [smtpPort, setSmtpPort] = useState('587')
  const [smtpUser, setSmtpUser] = useState('')
  const [smtpPass, setSmtpPass] = useState('')
  const [smtpFrom, setSmtpFrom] = useState('')
  const [smtpTls, setSmtpTls] = useState(true)
  const [smtpSaving, setSmtpSaving] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [deleteConfirm, setDeleteConfirm] = useState('')
  const [deleting, setDeleting] = useState(false)

  useEffect(() => {
    if (workspace) {
      setName(workspace.name ?? '')
      setLogoUrl(workspace.logo_url ?? '')
      const smtp = (workspace as { settings?: { smtp?: Record<string, unknown> } }).settings?.smtp
      if (smtp) {
        setSmtpHost((smtp.host as string) ?? '')
        setSmtpPort(String(smtp.port ?? 587))
        setSmtpUser((smtp.username as string) ?? '')
        setSmtpPass((smtp.password as string) ?? '')
        setSmtpFrom((smtp.from_address as string) ?? '')
        setSmtpTls(smtp.use_tls !== false)
      }
    }
  }, [workspace])

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault()
    setSaving(true)
    try {
      await updateWorkspace({ name: name.trim(), logo_url: logoUrl.trim() || undefined })
      toast.success('Workspace settings saved.')
    } catch {
      toast.error('Failed to save settings.')
    } finally {
      setSaving(false)
    }
  }

  const handleDelete = async () => {
    setDeleting(true)
    try {
      await deleteWorkspace()
      toast.success('Workspace deleted.')
      navigate('/workspaces')
    } catch {
      toast.error('Failed to delete workspace.')
      setDeleting(false)
    }
  }

  if (isLoading) {
    return (
      <div className="p-6 max-w-2xl mx-auto space-y-4">
        <Skeleton className="h-8 w-48" />
        <Skeleton className="h-40 w-full" />
      </div>
    )
  }

  return (
    <div className="p-6 max-w-2xl mx-auto space-y-8">
      <div>
        <h1 className="text-2xl font-bold">Workspace Settings</h1>
        <p className="text-sm text-muted-foreground mt-1">{slug}</p>
      </div>

      {/* General */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">General</h2>
          <p className="text-xs text-muted-foreground">Basic information about this workspace.</p>
        </div>

        <form onSubmit={handleSave} className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="ws-name">Workspace name</Label>
            <Input
              id="ws-name"
              value={name}
              onChange={e => setName(e.target.value)}
              placeholder="My workspace"
              required
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="ws-logo">Logo URL</Label>
            <Input
              id="ws-logo"
              value={logoUrl}
              onChange={e => setLogoUrl(e.target.value)}
              placeholder="https://example.com/logo.png"
              type="url"
            />
          </div>
          <div className="flex justify-end">
            <Button type="submit" disabled={saving || !name.trim()}>
              {saving ? 'Saving…' : 'Save changes'}
            </Button>
          </div>
        </form>
      </section>

      <Separator />

      {/* Email / SMTP */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold">Email (SMTP)</h2>
          <p className="text-xs text-muted-foreground">Configure outgoing email for notifications. Leave blank to disable email.</p>
        </div>

        <form
          onSubmit={async e => {
            e.preventDefault()
            setSmtpSaving(true)
            try {
              const currentSettings = (workspace as { settings?: Record<string, unknown> }).settings ?? {}
              await updateWorkspace({
                settings: {
                  ...currentSettings,
                  smtp: {
                    host: smtpHost.trim(),
                    port: Number(smtpPort),
                    username: smtpUser.trim(),
                    password: smtpPass,
                    from_address: smtpFrom.trim(),
                    use_tls: smtpTls,
                  },
                },
              })
              toast.success('SMTP settings saved.')
            } catch {
              toast.error('Failed to save SMTP settings.')
            } finally {
              setSmtpSaving(false)
            }
          }}
          className="space-y-4"
        >
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-2">
              <Label>SMTP Host</Label>
              <Input placeholder="smtp.gmail.com" value={smtpHost} onChange={e => setSmtpHost(e.target.value)} />
            </div>
            <div className="space-y-2">
              <Label>Port</Label>
              <Input type="number" placeholder="587" value={smtpPort} onChange={e => setSmtpPort(e.target.value)} />
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-2">
              <Label>Username</Label>
              <Input placeholder="user@example.com" value={smtpUser} onChange={e => setSmtpUser(e.target.value)} />
            </div>
            <div className="space-y-2">
              <Label>Password</Label>
              <Input type="password" placeholder="App password" value={smtpPass} onChange={e => setSmtpPass(e.target.value)} />
            </div>
          </div>
          <div className="space-y-2">
            <Label>From address</Label>
            <Input placeholder="notifications@yourdomain.com" value={smtpFrom} onChange={e => setSmtpFrom(e.target.value)} />
          </div>
          <label className="flex items-center gap-2 text-sm cursor-pointer">
            <input type="checkbox" checked={smtpTls} onChange={e => setSmtpTls(e.target.checked)} className="rounded" />
            Use TLS (STARTTLS)
          </label>
          <div className="flex justify-end">
            <Button type="submit" disabled={smtpSaving}>
              {smtpSaving ? 'Saving…' : 'Save SMTP settings'}
            </Button>
          </div>
        </form>
      </section>

      <Separator />

      {/* Danger zone */}
      <section className="space-y-4">
        <div>
          <h2 className="text-lg font-semibold text-destructive">Danger zone</h2>
          <p className="text-xs text-muted-foreground">These actions are irreversible.</p>
        </div>

        <div className={cn('rounded-lg border border-destructive/40 p-4 flex items-center justify-between gap-4')}>
          <div>
            <p className="text-sm font-medium">Delete workspace</p>
            <p className="text-xs text-muted-foreground">
              Permanently delete this workspace and all of its data.
            </p>
          </div>
          <Button
            variant="destructive"
            size="sm"
            onClick={() => { setDeleteConfirm(''); setDeleteOpen(true) }}
          >
            Delete workspace
          </Button>
        </div>
      </section>

      {/* Delete confirmation dialog */}
      <Dialog open={deleteOpen} onOpenChange={v => !v && setDeleteOpen(false)}>
        <DialogContent className="max-w-sm">
          <DialogHeader>
            <DialogTitle>Delete workspace</DialogTitle>
          </DialogHeader>
          <p className="text-sm text-muted-foreground">
            This action cannot be undone. Type <span className="font-semibold text-foreground">{slug}</span> to confirm.
          </p>
          <Input
            value={deleteConfirm}
            onChange={e => setDeleteConfirm(e.target.value)}
            placeholder={slug}
            autoFocus
          />
          <DialogFooter>
            <Button variant="outline" onClick={() => setDeleteOpen(false)}>Cancel</Button>
            <Button
              variant="destructive"
              disabled={deleteConfirm !== slug || deleting}
              onClick={handleDelete}
            >
              {deleting ? 'Deleting…' : 'Delete'}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  )
}
