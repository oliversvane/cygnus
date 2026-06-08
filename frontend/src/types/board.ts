export interface Board {
  id: string
  project_id: string
  name: string
  board_type: 'kanban' | 'scrum'
  is_default: boolean
  columns: BoardColumn[]
  /** Backend returns this as `config` JSON column */
  config?: SwimlaneConfig
  /** Alias — some code uses swimlane_config */
  swimlane_config?: SwimlaneConfig
}

export interface BoardColumn {
  id: string
  board_id: string
  status_id?: string
  name: string
  color?: string
  wip_limit?: number
  position: number
}

export interface SwimlaneConfig {
  swimlane_by: 'none' | 'assignee' | 'epic' | 'priority' | 'label'
}
