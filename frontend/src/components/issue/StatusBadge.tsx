import { cn } from '@/lib/utils'

interface StatusBadgeProps {
  name: string
  color: string
  category?: string
  className?: string
}

const CATEGORY_STYLES: Record<string, string> = {
  todo: 'bg-slate-100 text-slate-700 border-slate-200',
  in_progress: 'bg-blue-50 text-blue-700 border-blue-200',
  done: 'bg-green-50 text-green-700 border-green-200',
  cancelled: 'bg-gray-50 text-gray-500 border-gray-200',
}

export function StatusBadge({ name, color, category, className }: StatusBadgeProps) {
  const categoryStyle = category ? CATEGORY_STYLES[category] : ''

  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium',
        categoryStyle || 'bg-muted text-muted-foreground border-border',
        className,
      )}
    >
      <span
        className="h-1.5 w-1.5 rounded-full flex-shrink-0"
        style={{ backgroundColor: color }}
      />
      {name}
    </span>
  )
}
