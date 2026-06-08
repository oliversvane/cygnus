export interface Notification {
  id: string
  notification_type: string
  resource_type: string
  resource_id: string
  title: string
  body?: string
  actor_id?: string
  read_at?: string
  created_at: string
}
