import { useState } from 'react'
import { useParams } from 'react-router-dom'
import { toast } from 'sonner'
import { useFilters, useCreateFilter, useDeleteFilter } from '@/hooks/useFilters'
import { useWorkspaceMembers } from '@/hooks/useWorkspace'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from '@/components/ui/popover'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { Checkbox } from '@/components/ui/checkbox'
import { Search, Filter, Users, X, Bookmark, BookmarkPlus, Trash2, ChevronDown } from 'lucide-react'

const PRIORITIES = ['urgent', 'high', 'medium', 'low', 'none'] as const
const PRIORITY_LABELS: Record<string, string> = {
  urgent: 'Urgent',
  high: 'High',
  medium: 'Medium',
  low: 'Low',
  none: 'None',
}

interface FilterBarProps {
  /** Workspace slug — used to load/save filters */
  workspaceSlug: string
  /** Optional project_id to scope saved filters */
  projectId?: string
  /** Current filter state passed from parent */
  filterState: Record<string, unknown>
  /** Called when filters change */
  onChange: (next: Record<string, unknown>) => void
  className?: string
}

export function FilterBar({ workspaceSlug, projectId, filterState, onChange, className }: FilterBarProps) {
  const { workspaceSlug: paramSlug } = useParams<{ workspaceSlug: string }>()
  const ws = workspaceSlug || paramSlug || ''

  const { data: savedFilters = [] } = useFilters(ws, projectId)
  const { mutateAsync: createFilter } = useCreateFilter(ws)
  const { mutateAsync: deleteFilter } = useDeleteFilter(ws)
  const { data: members = [] } = useWorkspaceMembers(ws)

  const [saveOpen, setSaveOpen] = useState(false)
  const [saveName, setSaveName] = useState('')

  const searchQuery = (filterState.q as string) ?? ''
  const selectedPriorities = new Set<string>((filterState.priority as string[]) ?? [])
  const selectedAssignees = new Set<string>(
    filterState.assignee_id ? [filterState.assignee_id as string] : []
  )

  const hasFilters = searchQuery || selectedPriorities.size > 0 || selectedAssignees.size > 0

  const update = (patch: Record<string, unknown>) => onChange({ ...filterState, ...patch })

  const togglePriority = (p: string) => {
    const next = new Set(selectedPriorities)
    if (next.has(p)) next.delete(p); else next.add(p)
    update({ priority: next.size > 0 ? [...next] : undefined })
  }

  const toggleAssignee = (id: string) => {
    const current = filterState.assignee_id as string | undefined
    update({ assignee_id: current === id ? undefined : id })
  }

  const clearFilters = () => onChange({})

  const handleLoadFilter = (filter: { filter_definition: Record<string, unknown> }) => {
    onChange(filter.filter_definition)
  }

  const handleSaveFilter = async () => {
    if (!saveName.trim()) return
    try {
      await createFilter({
        name: saveName.trim(),
        filter_definition: filterState,
        is_shared: false,
        project_id: projectId,
      })
      toast.success('Filter saved')
      setSaveName('')
      setSaveOpen(false)
    } catch {
      toast.error('Failed to save filter')
    }
  }

  const handleDeleteFilter = async (id: string) => {
    try {
      await deleteFilter(id)
      toast.success('Filter deleted')
    } catch {
      toast.error('Failed to delete filter')
    }
  }

  return (
    <div className={`flex items-center gap-2 px-4 py-2 border-b bg-background flex-shrink-0 ${className ?? ''}`}>
      {/* Search */}
      <div className="relative flex-1 max-w-xs">
        <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
        <Input
          className="pl-8 h-8 text-sm"
          placeholder="Search issues..."
          value={searchQuery}
          onChange={(e) => update({ q: e.target.value || undefined })}
        />
      </div>

      {/* Priority filter */}
      <Popover>
        <PopoverTrigger asChild>
          <Button
            variant={selectedPriorities.size > 0 ? 'default' : 'outline'}
            size="sm"
            className="h-8 gap-1.5 text-xs"
          >
            <Filter className="h-3.5 w-3.5" />
            Priority
            {selectedPriorities.size > 0 && (
              <span className="ml-1 rounded-full bg-background/20 px-1.5 text-[10px]">
                {selectedPriorities.size}
              </span>
            )}
          </Button>
        </PopoverTrigger>
        <PopoverContent className="w-40 p-2" align="start">
          <div className="space-y-1">
            {PRIORITIES.map((p) => (
              <label
                key={p}
                className="flex items-center gap-2 px-2 py-1 rounded hover:bg-muted cursor-pointer text-sm"
              >
                <Checkbox
                  checked={selectedPriorities.has(p)}
                  onCheckedChange={() => togglePriority(p)}
                />
                {PRIORITY_LABELS[p]}
              </label>
            ))}
          </div>
        </PopoverContent>
      </Popover>

      {/* Assignee filter */}
      <Popover>
        <PopoverTrigger asChild>
          <Button
            variant={selectedAssignees.size > 0 ? 'default' : 'outline'}
            size="sm"
            className="h-8 gap-1.5 text-xs"
          >
            <Users className="h-3.5 w-3.5" />
            Assignee
            {selectedAssignees.size > 0 && (
              <span className="ml-1 rounded-full bg-background/20 px-1.5 text-[10px]">
                {selectedAssignees.size}
              </span>
            )}
          </Button>
        </PopoverTrigger>
        <PopoverContent className="w-52 p-2" align="start">
          <div className="space-y-1 max-h-48 overflow-y-auto">
            {members.map((m) => (
              <label
                key={m.user_id}
                className="flex items-center gap-2 px-2 py-1 rounded hover:bg-muted cursor-pointer text-sm"
              >
                <Checkbox
                  checked={selectedAssignees.has(m.user_id)}
                  onCheckedChange={() => toggleAssignee(m.user_id)}
                />
                <span className="truncate">{m.display_name ?? m.email}</span>
              </label>
            ))}
            {members.length === 0 && (
              <p className="text-xs text-muted-foreground text-center py-2">No members</p>
            )}
          </div>
        </PopoverContent>
      </Popover>

      {hasFilters && (
        <Button variant="ghost" size="sm" className="h-8 text-xs gap-1" onClick={clearFilters}>
          <X className="h-3 w-3" /> Clear
        </Button>
      )}

      <div className="flex-1" />

      {/* Saved filters dropdown */}
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button variant="outline" size="sm" className="h-8 gap-1.5 text-xs">
            <Bookmark className="h-3.5 w-3.5" />
            Saved filters
            <ChevronDown className="h-3 w-3 ml-0.5" />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-56">
          {savedFilters.length > 0 ? (
            <>
              <DropdownMenuLabel className="text-xs font-semibold text-muted-foreground pb-1">
                Saved filters
              </DropdownMenuLabel>
              {savedFilters.map((f) => (
                <DropdownMenuItem
                  key={f.id}
                  className="flex items-center justify-between pr-1"
                  onSelect={(e) => {
                    e.preventDefault()
                    handleLoadFilter(f)
                  }}
                >
                  <span className="flex-1 truncate text-sm">{f.name}</span>
                  <button
                    className="ml-2 opacity-40 hover:opacity-100 hover:text-destructive transition-opacity flex-shrink-0"
                    onClick={(e) => {
                      e.stopPropagation()
                      handleDeleteFilter(f.id)
                    }}
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </DropdownMenuItem>
              ))}
              <DropdownMenuSeparator />
            </>
          ) : (
            <div className="px-3 py-2 text-xs text-muted-foreground">No saved filters</div>
          )}
          <DropdownMenuItem
            onSelect={(e) => e.preventDefault()}
            className="p-0"
          >
            {/* Save current filter inline */}
            <Popover open={saveOpen} onOpenChange={setSaveOpen}>
              <PopoverTrigger asChild>
                <button className="flex w-full items-center gap-2 px-2 py-1.5 text-sm hover:bg-accent rounded-sm">
                  <BookmarkPlus className="h-3.5 w-3.5" />
                  Save current filter
                </button>
              </PopoverTrigger>
              <PopoverContent className="w-64 p-3" align="end">
                <p className="text-xs font-semibold mb-2">Save filter</p>
                <div className="flex gap-2">
                  <Input
                    autoFocus
                    className="h-7 text-sm flex-1"
                    placeholder="Filter name..."
                    value={saveName}
                    onChange={(e) => setSaveName(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleSaveFilter()
                      if (e.key === 'Escape') setSaveOpen(false)
                    }}
                  />
                  <Button
                    size="sm"
                    className="h-7 text-xs"
                    disabled={!saveName.trim() || !hasFilters}
                    onClick={handleSaveFilter}
                  >
                    Save
                  </Button>
                </div>
                {!hasFilters && (
                  <p className="text-[11px] text-muted-foreground mt-1.5">
                    Set some filters first.
                  </p>
                )}
              </PopoverContent>
            </Popover>
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  )
}
