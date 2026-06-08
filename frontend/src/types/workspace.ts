export interface Workspace {
  id: string
  slug: string
  name: string
  logo_url?: string
  owner_id: string
  role: 'owner' | 'admin' | 'member' | 'viewer'
  created_at: string
}

export interface WorkspaceMember {
  user_id: string
  email: string
  display_name?: string
  avatar_url?: string
  role: 'owner' | 'admin' | 'member' | 'viewer'
  joined_at: string
}

export interface WorkspaceInvite {
  id: string
  email: string
  role: string
  token: string
  expires_at: string
  accepted_at?: string
  created_at: string
}
