import { useState, useEffect, useCallback, useRef } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { useUiStore } from '@/stores/uiStore'
import { useIssues } from '@/hooks/useIssues'
import { useProjects } from '@/hooks/useProject'
import {
  Search, FileText, FolderKanban, LayoutDashboard, ListTodo,
  Plus, Settings, User, Calendar, Clock, BarChart3, Map,
} from 'lucide-react'
import { PriorityIcon } from '@/components/issue/PriorityIcon'
import { cn } from '@/lib/utils'

interface CommandItem {
  id: string
  type: 'issue' | 'project' | 'page' | 'action'
  title: string
  subtitle?: string
  icon?: React.ReactNode
  onSelect: () => void
}

export function CommandPalette() {
  const { commandPaletteOpen, closeCommandPalette, openModal } = useUiStore()
  const navigate = useNavigate()
  const { workspaceSlug, projectKey } = useParams<{ workspaceSlug: string; projectKey?: string }>()
  const ws = workspaceSlug ?? ''

  const [query, setQuery] = useState('')
  const [selectedIndex, setSelectedIndex] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLDivElement>(null)

  // Fetch issues matching query (only when there's a search term)
  const { data: issuesData } = useIssues(ws, projectKey, {
    q: query.length >= 2 ? query : undefined,
    page_size: 8,
  })

  const { data: projects } = useProjects(ws)

  // Build results
  const items: CommandItem[] = []
  const itemsRef = useRef(items)

  // Quick actions (always show when query is empty)
  if (!query) {
    items.push({
      id: 'action-create-issue',
      type: 'action',
      title: 'Create issue',
      subtitle: projectKey ? `in ${projectKey}` : undefined,
      icon: <Plus className="h-4 w-4 text-primary" />,
      onSelect: () => {
        if (projectKey) openModal('create-issue', { workspaceSlug: ws, projectKey })
        closeCommandPalette()
      },
    })
    items.push({
      id: 'action-create-project',
      type: 'action',
      title: 'Create project',
      icon: <Plus className="h-4 w-4 text-primary" />,
      onSelect: () => { openModal('create-project', { workspaceSlug: ws }); closeCommandPalette() },
    })

    // Page navigation
    const pages = [
      { label: 'My Work', path: `/ws/${ws}/my-work`, icon: <LayoutDashboard className="h-4 w-4" /> },
      { label: 'Calendar', path: `/ws/${ws}/calendar`, icon: <Calendar className="h-4 w-4" /> },
      { label: 'Timeline', path: `/ws/${ws}/timeline`, icon: <Map className="h-4 w-4" /> },
      { label: 'Projects', path: `/ws/${ws}/projects`, icon: <FolderKanban className="h-4 w-4" /> },
      { label: 'Settings', path: `/ws/${ws}/settings`, icon: <Settings className="h-4 w-4" /> },
      { label: 'Profile', path: `/ws/${ws}/profile`, icon: <User className="h-4 w-4" /> },
    ]
    if (projectKey) {
      pages.unshift(
        { label: 'Board', path: `/ws/${ws}/${projectKey}/board`, icon: <LayoutDashboard className="h-4 w-4" /> },
        { label: 'Backlog', path: `/ws/${ws}/${projectKey}/backlog`, icon: <ListTodo className="h-4 w-4" /> },
        { label: 'Issues', path: `/ws/${ws}/${projectKey}/issues`, icon: <FileText className="h-4 w-4" /> },
        { label: 'Timesheets', path: `/ws/${ws}/${projectKey}/timesheets`, icon: <Clock className="h-4 w-4" /> },
        { label: 'Reports', path: `/ws/${ws}/${projectKey}/reports`, icon: <BarChart3 className="h-4 w-4" /> },
      )
    }
    for (const p of pages) {
      items.push({
        id: `page-${p.path}`,
        type: 'page',
        title: p.label,
        subtitle: 'Go to page',
        icon: p.icon,
        onSelect: () => { navigate(p.path); closeCommandPalette() },
      })
    }
  }

  // Issue search results
  if (query.length >= 2 && issuesData?.items) {
    for (const issue of issuesData.items) {
      items.push({
        id: `issue-${issue.id}`,
        type: 'issue',
        title: `${issue.key}: ${issue.title}`,
        subtitle: issue.status?.name,
        icon: <PriorityIcon priority={issue.priority} className="h-4 w-4" />,
        onSelect: () => {
          // Navigate to the issue's project board with the issue panel open
          const pk = issue.key.split('-')[0]
          navigate(`/ws/${ws}/${pk}/board?issue=${issue.key}`)
          closeCommandPalette()
        },
      })
    }
  }

  // Project search results
  if (query.length >= 1 && projects) {
    const q = query.toLowerCase()
    for (const proj of projects.filter(p => p.name.toLowerCase().includes(q) || p.key.toLowerCase().includes(q))) {
      items.push({
        id: `project-${proj.id}`,
        type: 'project',
        title: proj.name,
        subtitle: proj.key,
        icon: <FolderKanban className="h-4 w-4 text-primary" />,
        onSelect: () => { navigate(`/ws/${ws}/${proj.key}/board`); closeCommandPalette() },
      })
    }
  }

  itemsRef.current = items

  // Reset selection when results change
  useEffect(() => { setSelectedIndex(0) }, [items.length])

  // Keyboard navigation
  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      if (!commandPaletteOpen) return
      const currentItems = itemsRef.current

      if (e.key === 'Escape') {
        closeCommandPalette()
      } else if (e.key === 'ArrowDown') {
        e.preventDefault()
        setSelectedIndex(i => Math.min(i + 1, currentItems.length - 1))
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        setSelectedIndex(i => Math.max(i - 1, 0))
      } else if (e.key === 'Enter') {
        e.preventDefault()
        currentItems[selectedIndex]?.onSelect()
      }
    },
    [commandPaletteOpen, selectedIndex, closeCommandPalette],
  )

  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [handleKeyDown])

  // ⌘K shortcut to open
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault()
        if (commandPaletteOpen) {
          closeCommandPalette()
        } else {
          useUiStore.getState().openCommandPalette()
        }
      }
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [commandPaletteOpen, closeCommandPalette])

  // Focus input when opened
  useEffect(() => {
    if (commandPaletteOpen) {
      setQuery('')
      setSelectedIndex(0)
      setTimeout(() => inputRef.current?.focus(), 50)
    }
  }, [commandPaletteOpen])

  // Scroll selected item into view
  useEffect(() => {
    const el = listRef.current?.children[selectedIndex] as HTMLElement | undefined
    el?.scrollIntoView({ block: 'nearest' })
  }, [selectedIndex])

  if (!commandPaletteOpen) return null

  return (
    <>
      {/* Backdrop */}
      <div className="fixed inset-0 bg-black/40 z-50" onClick={closeCommandPalette} />

      {/* Palette */}
      <div className="fixed top-[20%] left-1/2 -translate-x-1/2 w-full max-w-lg bg-background border rounded-xl shadow-2xl z-50 overflow-hidden">
        {/* Search input */}
        <div className="flex items-center gap-3 px-4 py-3 border-b">
          <Search className="h-4 w-4 text-muted-foreground flex-shrink-0" />
          <input
            ref={inputRef}
            className="flex-1 text-sm bg-transparent outline-none placeholder:text-muted-foreground"
            placeholder="Search issues, projects, or type a command…"
            value={query}
            onChange={e => setQuery(e.target.value)}
          />
          <kbd className="hidden sm:inline-flex items-center rounded border border-border px-1.5 py-0.5 text-[10px] font-mono text-muted-foreground">
            ESC
          </kbd>
        </div>

        {/* Results */}
        <div ref={listRef} className="max-h-[50vh] overflow-y-auto py-2">
          {items.length === 0 && query.length >= 2 && (
            <div className="px-4 py-8 text-center text-sm text-muted-foreground">
              No results for "{query}"
            </div>
          )}
          {items.map((item, i) => (
            <button
              key={item.id}
              className={cn(
                'w-full flex items-center gap-3 px-4 py-2 text-left text-sm transition-colors',
                i === selectedIndex ? 'bg-primary/10 text-primary' : 'hover:bg-muted/50',
              )}
              onClick={item.onSelect}
              onMouseEnter={() => setSelectedIndex(i)}
            >
              <span className="flex-shrink-0">{item.icon}</span>
              <span className="flex-1 truncate">{item.title}</span>
              {item.subtitle && (
                <span className="text-xs text-muted-foreground flex-shrink-0">{item.subtitle}</span>
              )}
              <span className={cn(
                'text-[10px] px-1.5 py-0.5 rounded',
                item.type === 'issue' && 'bg-blue-100 text-blue-700 dark:bg-blue-900 dark:text-blue-300',
                item.type === 'project' && 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300',
                item.type === 'page' && 'bg-muted text-muted-foreground',
                item.type === 'action' && 'bg-primary/10 text-primary',
              )}>
                {item.type}
              </span>
            </button>
          ))}
        </div>

        {/* Footer hint */}
        <div className="border-t px-4 py-2 flex items-center gap-4 text-[10px] text-muted-foreground">
          <span>↑↓ Navigate</span>
          <span>↵ Select</span>
          <span>ESC Close</span>
        </div>
      </div>
    </>
  )
}
