import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Loader2 } from 'lucide-react'
import { useUiStore } from '@/stores/uiStore'
import { useCreateProject } from '@/hooks/useProject'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

function generateKey(name: string): string {
  return name
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, '')
    .slice(0, 6)
}

export function CreateProjectModal() {
  const { modal, closeModal } = useUiStore()
  const navigate = useNavigate()
  const open = modal.type === 'create-project'
  const props = modal.props as { workspaceSlug?: string } | undefined
  const ws = props?.workspaceSlug ?? ''

  const [name, setName] = useState('')
  const [key, setKey] = useState('')
  const [keyEdited, setKeyEdited] = useState(false)
  const [description, setDescription] = useState('')

  const { mutateAsync: createProject, isPending } = useCreateProject(ws)

  const handleNameChange = (value: string) => {
    setName(value)
    if (!keyEdited) {
      setKey(generateKey(value))
    }
  }

  const resetForm = () => {
    setName('')
    setKey('')
    setKeyEdited(false)
    setDescription('')
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!name.trim() || !key.trim()) return
    try {
      const project = await createProject({
        name: name.trim(),
        key: key.trim().toUpperCase(),
        description: description.trim() || undefined,
      })
      resetForm()
      closeModal()
      navigate(`/ws/${ws}/${project.key}/board`)
    } catch {
      // Error handled by TanStack Query
    }
  }

  const handleOpenChange = (v: boolean) => {
    if (!v) { resetForm(); closeModal() }
  }

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>Create project</DialogTitle>
        </DialogHeader>
        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="proj-name">Project name *</Label>
            <Input
              id="proj-name"
              placeholder="My Project"
              value={name}
              onChange={e => handleNameChange(e.target.value)}
              required
              autoFocus
            />
          </div>
          <div className="space-y-2">
            <Label htmlFor="proj-key">Key *</Label>
            <Input
              id="proj-key"
              placeholder="PROJ"
              value={key}
              onChange={e => { setKey(e.target.value.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 10)); setKeyEdited(true) }}
              required
              maxLength={10}
            />
            <p className="text-xs text-muted-foreground">
              2-10 uppercase letters/numbers. Used as issue prefix (e.g. {key || 'PROJ'}-1).
            </p>
          </div>
          <div className="space-y-2">
            <Label htmlFor="proj-desc">Description</Label>
            <Input
              id="proj-desc"
              placeholder="What's this project about?"
              value={description}
              onChange={e => setDescription(e.target.value)}
            />
          </div>
          <DialogFooter>
            <Button type="button" variant="outline" onClick={() => handleOpenChange(false)}>
              Cancel
            </Button>
            <Button type="submit" disabled={isPending || !name.trim() || !key.trim()}>
              {isPending && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Create project
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
