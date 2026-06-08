import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { User } from '@/types/auth'

interface AuthState {
  user: User | null
  currentWorkspaceSlug: string | null
  authReady: boolean
  setUser: (user: User | null) => void
  setCurrentWorkspace: (slug: string | null) => void
  setAuthReady: (ready: boolean) => void
  clearAuth: () => void
}

export const useAuthStore = create<AuthState>()(
  persist(
    (set) => ({
      user: null,
      currentWorkspaceSlug: null,
      authReady: false,
      setUser: (user) => set({ user }),
      setCurrentWorkspace: (slug) => set({ currentWorkspaceSlug: slug }),
      setAuthReady: (ready) => set({ authReady: ready }),
      clearAuth: () => set({ user: null, currentWorkspaceSlug: null }),
    }),
    {
      name: 'cygnus-auth',
      // Don't persist authReady — it must be re-determined each page load
      partialize: (state) => ({ user: state.user, currentWorkspaceSlug: state.currentWorkspaceSlug }),
    },
  ),
)
