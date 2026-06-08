import { create } from 'zustand'

export interface FilterRule {
  id: string
  field: string
  operator: string
  value: unknown
}

interface FilterState {
  rules: FilterRule[]
  addRule: (rule: FilterRule) => void
  removeRule: (id: string) => void
  updateRule: (id: string, updates: Partial<FilterRule>) => void
  clearRules: () => void
}

export const useFilterStore = create<FilterState>()((set) => ({
  rules: [],
  addRule: (rule) => set((s) => ({ rules: [...s.rules, rule] })),
  removeRule: (id) => set((s) => ({ rules: s.rules.filter((r) => r.id !== id) })),
  updateRule: (id, updates) =>
    set((s) => ({ rules: s.rules.map((r) => (r.id === id ? { ...r, ...updates } : r)) })),
  clearRules: () => set({ rules: [] }),
}))
