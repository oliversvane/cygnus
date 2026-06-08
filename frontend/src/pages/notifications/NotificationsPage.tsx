import { useState } from 'react'
import { useNotifications, useMarkRead, useMarkAllRead } from '@/hooks/useNotifications'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { cn, formatRelativeTime } from '@/lib/utils'
import type { Notification } from '@/types/notification'
import { Bell, CheckCheck, MessageSquare, AlertCircle, GitMerge, UserPlus, Zap } from 'lucide-react'

const NOTIF_ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  comment_added: MessageSquare,
  issue_assigned: AlertCircle,
  issue_mentioned: AlertCircle,
  sprint_started: Zap,
  sprint_completed: Zap,
  member_joined: UserPlus,
  issue_status_changed: GitMerge,
}

function NotificationItem({
  notification,
  onMarkRead,
}: {
  notification: Notification
  onMarkRead: (id: string) => void
}) {
  const isRead = !!notification.read_at
  const Icon = NOTIF_ICONS[notification.notification_type] ?? Bell

  return (
    <div
      className={cn(
        'flex gap-3 p-4 rounded-xl border transition-colors cursor-pointer',
        isRead
          ? 'bg-card hover:bg-muted/30'
          : 'bg-primary/5 border-primary/20 hover:bg-primary/10',
      )}
      onClick={() => !isRead && onMarkRead(notification.id)}
    >
      <div className={cn(
        'flex-shrink-0 h-9 w-9 rounded-lg flex items-center justify-center',
        isRead ? 'bg-muted' : 'bg-primary/10',
      )}>
        <Icon className={cn('h-4 w-4', isRead ? 'text-muted-foreground' : 'text-primary')} />
      </div>

      <div className="flex-1 min-w-0 space-y-0.5">
        <div className="flex items-start justify-between gap-2">
          <p className={cn(
            'text-sm leading-snug',
            !isRead && 'font-medium',
          )}>
            {notification.title}
          </p>
          {!isRead && (
            <span className="flex-shrink-0 h-2 w-2 rounded-full bg-primary mt-1.5" />
          )}
        </div>

        {notification.body && (
          <p className="text-sm text-muted-foreground line-clamp-2">{notification.body}</p>
        )}

        <p className="text-xs text-muted-foreground">
          {formatRelativeTime(notification.created_at)}
        </p>
      </div>
    </div>
  )
}

function NotificationList({ notifications, onMarkRead }: {
  notifications: Notification[]
  onMarkRead: (id: string) => void
}) {
  if (notifications.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-20 text-center gap-3">
        <Bell className="h-10 w-10 text-muted-foreground/40" />
        <p className="text-muted-foreground text-sm">No notifications</p>
      </div>
    )
  }

  return (
    <div className="space-y-2">
      {notifications.map(notif => (
        <NotificationItem key={notif.id} notification={notif} onMarkRead={onMarkRead} />
      ))}
    </div>
  )
}

export function NotificationsPage() {
  const [tab, setTab] = useState<'all' | 'unread'>('all')

  const { data: allData, isLoading: allLoading } = useNotifications(false)
  const { data: unreadData, isLoading: unreadLoading } = useNotifications(true)
  const { mutate: markRead } = useMarkRead()
  const { mutate: markAllRead, isPending: markingAll } = useMarkAllRead()

  const allNotifications = allData?.items ?? []
  const unreadNotifications = unreadData?.items ?? []
  const unreadCount = unreadData?.total ?? 0

  return (
    <div className="p-6 max-w-2xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold flex items-center gap-2">
            <Bell className="h-6 w-6 text-primary" />
            Notifications
          </h1>
          {unreadCount > 0 && (
            <p className="text-sm text-muted-foreground mt-0.5">
              {unreadCount} unread notification{unreadCount !== 1 ? 's' : ''}
            </p>
          )}
        </div>

        {unreadCount > 0 && (
          <Button
            variant="outline"
            size="sm"
            className="gap-2"
            onClick={() => markAllRead()}
            disabled={markingAll}
          >
            <CheckCheck className="h-4 w-4" />
            Mark all read
          </Button>
        )}
      </div>

      {/* Tabs */}
      <Tabs value={tab} onValueChange={v => setTab(v as 'all' | 'unread')}>
        <TabsList>
          <TabsTrigger value="all">All</TabsTrigger>
          <TabsTrigger value="unread" className="relative">
            Unread
            {unreadCount > 0 && (
              <span className="ml-1.5 inline-flex items-center justify-center h-4 w-4 rounded-full bg-primary text-[10px] text-primary-foreground font-medium">
                {unreadCount > 9 ? '9+' : unreadCount}
              </span>
            )}
          </TabsTrigger>
        </TabsList>

        <TabsContent value="all" className="mt-4">
          {allLoading ? (
            <div className="space-y-2">
              {[1, 2, 3, 4, 5].map(i => (
                <Skeleton key={i} className="h-20 w-full rounded-xl" />
              ))}
            </div>
          ) : (
            <NotificationList
              notifications={allNotifications}
              onMarkRead={(id) => markRead(id)}
            />
          )}
        </TabsContent>

        <TabsContent value="unread" className="mt-4">
          {unreadLoading ? (
            <div className="space-y-2">
              {[1, 2, 3].map(i => (
                <Skeleton key={i} className="h-20 w-full rounded-xl" />
              ))}
            </div>
          ) : (
            <NotificationList
              notifications={unreadNotifications}
              onMarkRead={(id) => markRead(id)}
            />
          )}
        </TabsContent>
      </Tabs>
    </div>
  )
}
