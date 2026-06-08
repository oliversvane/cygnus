import { Bug, Zap, BookOpen, CheckSquare, Layers, Circle } from 'lucide-react'
import { cn } from '@/lib/utils'

interface IssueTypeIconProps {
  name?: string
  icon?: string
  color?: string
  className?: string
}

const TYPE_ICONS: Record<string, React.ComponentType<{ className?: string; style?: React.CSSProperties }>> = {
  bug: Bug,
  story: BookOpen,
  task: CheckSquare,
  epic: Zap,
  subtask: Layers,
  feature: Circle,
}

export function IssueTypeIcon({ name, icon, color, className }: IssueTypeIconProps) {
  const key = (icon || name || '').toLowerCase()
  const Icon = TYPE_ICONS[key] ?? Circle

  return (
    <Icon
      className={cn('h-4 w-4 flex-shrink-0', className)}
      style={color ? { color } : undefined}
    />
  )
}
