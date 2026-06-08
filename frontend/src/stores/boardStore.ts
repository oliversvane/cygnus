import { create } from 'zustand'
import type { Issue } from '@/types/issue'

interface DragState {
  draggingIssue: Issue | null
  sourceColumnId: string | null
  optimisticMoves: Record<string, string> // issueId → columnStatusId
}

interface BoardState extends DragState {
  startDrag: (issue: Issue, sourceColumnId: string) => void
  commitDrag: (issueId: string, targetColumnId: string) => void
  revertDrag: (issueId: string) => void
  clearDrag: () => void
}

export const useBoardStore = create<BoardState>()((set) => ({
  draggingIssue: null,
  sourceColumnId: null,
  optimisticMoves: {},
  startDrag: (issue, sourceColumnId) => set({ draggingIssue: issue, sourceColumnId }),
  commitDrag: (issueId, targetColumnId) =>
    set((s) => ({
      optimisticMoves: { ...s.optimisticMoves, [issueId]: targetColumnId },
      draggingIssue: null,
      sourceColumnId: null,
    })),
  revertDrag: (issueId) =>
    set((s) => {
      const { [issueId]: _, ...rest } = s.optimisticMoves
      return { optimisticMoves: rest }
    }),
  clearDrag: () => set({ draggingIssue: null, sourceColumnId: null }),
}))
