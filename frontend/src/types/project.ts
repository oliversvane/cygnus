export type ProjectView = 'board' | 'backlog' | 'issues' | 'timesheets' | 'calendar' | 'files' | 'roadmap' | 'reports' | 'automation'

export const ALL_PROJECT_VIEWS: { key: ProjectView; label: string }[] = [
  { key: 'board', label: 'Board' },
  { key: 'backlog', label: 'Backlog' },
  { key: 'issues', label: 'Issues' },
  { key: 'timesheets', label: 'Timesheets' },
  { key: 'calendar', label: 'Calendar' },
  { key: 'files', label: 'Files' },
  { key: 'roadmap', label: 'Roadmap' },
  { key: 'reports', label: 'Reports' },
  { key: 'automation', label: 'Automation' },
]

export interface ProjectSettings {
  enabled_views?: ProjectView[]
}

export interface Project {
  id: string
  workspace_id: string
  name: string
  key: string
  description?: string
  privacy: 'public' | 'private'
  avatar_url?: string
  lead_id?: string
  start_date?: string
  end_date?: string
  settings: ProjectSettings
  archived_at?: string
  created_at: string
  updated_at: string
}

export interface IssueType {
  id: string
  name: string
  icon: string
  color: string
  is_subtask: boolean
  is_default: boolean
}

export interface Status {
  id: string
  name: string
  color: string
  category: 'todo' | 'in_progress' | 'done' | 'cancelled'
  position: number
}

export interface Label {
  id: string
  name: string
  color: string
}

export interface CustomFieldDefinition {
  id: string
  name: string
  field_type: 'text' | 'number' | 'select' | 'multi_select' | 'date' | 'user' | 'tag' | 'estimate'
  config: Record<string, unknown>
  position: number
  required: boolean
}
