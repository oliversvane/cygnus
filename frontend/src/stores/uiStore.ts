import { create } from 'zustand'

interface Modal {
  type: 'create-issue' | 'create-project' | 'create-workspace' | 'invite-member' | null
  props?: Record<string, unknown>
}

interface UiState {
  sidebarOpen: boolean
  commandPaletteOpen: boolean
  modal: Modal
  toggleSidebar: () => void
  setSidebarOpen: (open: boolean) => void
  openCommandPalette: () => void
  closeCommandPalette: () => void
  openModal: (type: Modal['type'], props?: Record<string, unknown>) => void
  closeModal: () => void
}

export const useUiStore = create<UiState>()((set) => ({
  sidebarOpen: true,
  commandPaletteOpen: false,
  modal: { type: null },
  toggleSidebar: () => set((s) => ({ sidebarOpen: !s.sidebarOpen })),
  setSidebarOpen: (open) => set({ sidebarOpen: open }),
  openCommandPalette: () => set({ commandPaletteOpen: true }),
  closeCommandPalette: () => set({ commandPaletteOpen: false }),
  openModal: (type, props) => set({ modal: { type, props } }),
  closeModal: () => set({ modal: { type: null } }),
}))
