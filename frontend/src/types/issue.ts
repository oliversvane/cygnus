export interface Issue {
  id: string
  key: string
  title: string
  description?: Record<string, unknown>
  status_id?: string
  status?: { id: string; name: string; color: string; category: string }
  priority: 'none' | 'low' | 'medium' | 'high' | 'urgent'
  severity?: string
  issue_type_id?: string
  issue_type?: { id: string; name: string; icon: string; color: string }
  parent_id?: string
  parent_key?: string
  epic_id?: string
  reporter_id?: string
  sprint_id?: string | null
  assignees: Array<{ user_id: string; email: string; display_name?: string; is_primary: boolean }>
  labels: Array<{ id: string; name: string; color: string }>
  estimate_points?: number
  estimate_time?: number | null
  time_logged?: number | null
  due_date?: string
  triage_status?: string
  environment?: string
  affected_version?: string
  rank: string
  archived_at?: string
  created_at: string
  updated_at: string
}

/** Patch payload — mirrors IssueUpdate on the backend; null explicitly clears nullable fields. */
export type IssuePatch = Partial<Omit<Issue, 'id' | 'key' | 'assignees' | 'labels' | 'status' | 'issue_type' | 'created_at' | 'updated_at'>>

export interface IssueDetail extends Issue {
  custom_fields: Record<string, unknown>
  watchers_count: number
  comments_count: number
  checklists: Checklist[]
  relations: IssueRelation[]
  attachments: Attachment[]
}

export interface Checklist {
  id: string
  title: string
  position: number
  items: ChecklistItem[]
}

export interface ChecklistItem {
  id: string
  text: string
  checked: boolean
  position: number
}

export interface IssueRelation {
  id: string
  source_id: string
  target_id: string
  target_key: string
  target_title: string
  relation_type: 'blocks' | 'blocked_by' | 'relates_to' | 'duplicates' | 'duplicated_by'
}

export interface Attachment {
  id: string
  filename: string
  mime_type: string
  size_bytes: number
  download_url: string
  created_at: string
}

export interface ActivityEvent {
  id: number
  actor_id: string
  actor_email: string
  event_type: string
  old_value?: Record<string, unknown>
  new_value?: Record<string, unknown>
  created_at: string
}

export interface Comment {
  id: string
  issue_id: string
  author_id: string
  author_email: string
  body: Record<string, unknown>
  parent_id?: string
  edited_at?: string
  deleted_at?: string
  reactions: Array<{ emoji: string; count: number; reacted: boolean }>
  created_at: string
  updated_at: string
}
