import { useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { useProjects, useCreateProject } from '@/hooks/useProject'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Skeleton } from '@/components/ui/skeleton'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import { generateProjectKey, formatDate } from '@/lib/utils'
import { FolderKanban, Plus, Lock, Globe, ArrowRight, Loader2 } from 'lucide-react'
import type { Project } from '@/types/project'

function ProjectCard({ project, workspaceSlug }: { project: Project; workspaceSlug: string }) {
  const navigate = useNavigate()

  return (
    <div
      onClick={() => navigate(`/ws/${workspaceSlug}/${project.key}/board`)}
      className="group flex flex-col gap-3 rounded-xl border bg-card p-6 cursor-pointer hover:border-primary/50 hover:shadow-md transition-all duration-150"
    >
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10">
            {project.avatar_url ? (
              <img src={project.avatar_url} alt={project.name} className="h-8 w-8 rounded" />
            ) : (
              <FolderKanban className="h-5 w-5 text-primary" />
            )}
          </div>
          <div>
            <h3 className="font-semibold text-card-foreground">{project.name}</h3>
            <p className="text-xs font-mono text-muted-foreground">{project.key}</p>
          </div>
        </div>
        <span className="text-muted-foreground">
          {project.privacy === 'private' ? (
            <Lock className="h-4 w-4" />
          ) : (
            <Globe className="h-4 w-4" />
          )}
        </span>
      </div>

      {project.description && (
        <p className="text-sm text-muted-foreground line-clamp-2">{project.description}</p>
      )}

      <div className="flex items-center justify-between mt-auto">
        <span className="text-xs text-muted-foreground">
          Updated {formatDate(project.updated_at)}
        </span>
        <Button
          size="sm"
          variant="ghost"
          className="opacity-0 group-hover:opacity-100 transition-opacity gap-1 h-7"
          onClick={e => {
            e.stopPropagation()
            navigate(`/ws/${workspaceSlug}/${project.key}/board`)
          }}
        >
          Open <ArrowRight className="h-3.5 w-3.5" />
        </Button>
      </div>
    </div>
  )
}

function CreateProjectDialog({
  open,
  onClose,
  workspaceSlug,
}: {
  open: boolean
  onClose: () => void
  workspaceSlug: string
}) {
  const { mutateAsync: createProject, isPending } = useCreateProject(workspaceSlug)
  const navigate = useNavigate()

  const [name, setName] = useState('')
  const [key, setKey] = useState('')
  const [keyEdited, setKeyEdited] = useState(false)
  const [description, setDescription] = useState('')
  const [privacy, setPrivacy] = useState<'public' | 'private'>('public')
  const [error, setError] = useState<string | null>(null)

  const handleNameChange = (value: string) => {
    setName(value)
    if (!keyEdited) setKey(generateProjectKey(value))
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    setError(null)
    try {
      const project = await createProject({ name, key, description, privacy })
      onClose()
      navigate(`/ws/${workspaceSlug}/${project.key}/board`)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create project')
    }
  }

  return (
    <Dialog open={open} onOpenChange={v => !v && onClose()}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>Create project</DialogTitle>
        </DialogHeader>

        {error && (
          <div className="rounded-md bg-destructive/10 border border-destructive/20 px-3 py-2 text-sm text-destructive">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div className="space-y-2">
            <Label htmlFor="pname">Project name</Label>
            <Input
              id="pname"
              placeholder="My Project"
              value={name}
              onChange={e => handleNameChange(e.target.value)}
              required
              autoFocus
            />
          </div>

          <div className="space-y-2">
            <Label htmlFor="pkey">Project key</Label>
            <Input
              id="pkey"
              placeholder="MYPRJ"
              value={key}
              onChange={e => { setKey(e.target.value.toUpperCase().replace(/[^A-Z0-9]/g, '').slice(0, 6)); setKeyEdited(true) }}
              required
              className="font-mono uppercase"
            />
            <p className="text-xs text-muted-foreground">Used to prefix issue IDs (e.g., MYPRJ-123)</p>
          </div>

          <div className="space-y-2">
            <Label htmlFor="pdesc">Description (optional)</Label>
            <Input
              id="pdesc"
              placeholder="What is this project about?"
              value={description}
              onChange={e => setDescription(e.target.value)}
            />
          </div>

          <div className="space-y-2">
            <Label>Privacy</Label>
            <Select value={privacy} onValueChange={v => setPrivacy(v as 'public' | 'private')}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="public">
                  <span className="flex items-center gap-2">
                    <Globe className="h-4 w-4" /> Public — all workspace members
                  </span>
                </SelectItem>
                <SelectItem value="private">
                  <span className="flex items-center gap-2">
                    <Lock className="h-4 w-4" /> Private — invite only
                  </span>
                </SelectItem>
              </SelectContent>
            </Select>
          </div>

          <DialogFooter>
            <Button type="button" variant="outline" onClick={onClose}>Cancel</Button>
            <Button type="submit" disabled={isPending}>
              {isPending && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              Create project
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

export function ProjectListPage() {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const { data: projects, isLoading } = useProjects(workspaceSlug)
  const [createOpen, setCreateOpen] = useState(false)

  return (
    <div className="p-6 max-w-5xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold">Projects</h1>
          <p className="text-muted-foreground text-sm mt-0.5">
            {projects?.length ?? 0} project{(projects?.length ?? 0) !== 1 ? 's' : ''}
          </p>
        </div>
        <Button onClick={() => setCreateOpen(true)} className="gap-2">
          <Plus className="h-4 w-4" />
          Create project
        </Button>
      </div>

      {/* Projects grid */}
      {isLoading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[1, 2, 3, 4].map(i => <Skeleton key={i} className="h-40 rounded-xl" />)}
        </div>
      ) : projects && projects.length > 0 ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {projects.map(project => (
            <ProjectCard key={project.id} project={project} workspaceSlug={workspaceSlug!} />
          ))}
        </div>
      ) : (
        <div className="flex flex-col items-center justify-center py-24 text-center space-y-4">
          <div className="h-20 w-20 rounded-2xl bg-muted flex items-center justify-center">
            <FolderKanban className="h-10 w-10 text-muted-foreground" />
          </div>
          <div>
            <h3 className="text-lg font-semibold">No projects yet</h3>
            <p className="text-muted-foreground text-sm mt-1">Create your first project to start tracking issues</p>
          </div>
          <Button onClick={() => setCreateOpen(true)} className="gap-2 mt-2">
            <Plus className="h-4 w-4" />
            Create project
          </Button>
        </div>
      )}

      {workspaceSlug && (
        <CreateProjectDialog
          open={createOpen}
          onClose={() => setCreateOpen(false)}
          workspaceSlug={workspaceSlug}
        />
      )}
    </div>
  )
}
