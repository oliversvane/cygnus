export interface Sprint {
  id: string
  project_id: string
  name: string
  goal?: string
  status: 'planning' | 'active' | 'completed'
  start_date?: string
  end_date?: string
  completed_at?: string
  velocity?: { committed_points: number; completed_points: number }
}
