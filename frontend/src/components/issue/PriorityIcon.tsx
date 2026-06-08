import { AlertCircle, ArrowUp, ArrowRight, ArrowDown, Minus } from 'lucide-react'
import { cn, PRIORITY_COLORS, PRIORITY_LABELS } from '@/lib/utils'

interface PriorityIconProps {
  priority: string
  showLabel?: boolean
  className?: string
}

const PRIORITY_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  urgent: AlertCircle,
  high: ArrowUp,
  medium: ArrowRight,
  low: ArrowDown,
  none: Minus,
}

export function PriorityIcon({ priority, showLabel = false, className }: PriorityIconProps) {
  const Icon = PRIORITY_ICONS[priority] ?? Minus
  const colorClass = PRIORITY_COLORS[priority] ?? 'text-gray-400'

  return (
    <span className={cn('inline-flex items-center gap-1', className)}>
      <Icon className={cn('h-4 w-4 flex-shrink-0', colorClass)} />
      {showLabel && (
        <span className={cn('text-xs', colorClass)}>
          {PRIORITY_LABELS[priority] ?? priority}
        </span>
      )}
    </span>
  )
}
