import { useParams } from 'react-router-dom'
import { useNotificationPrefs, useUpdateNotificationPref } from '@/hooks/useNotifications'
import { Skeleton } from '@/components/ui/skeleton'
import { Separator } from '@/components/ui/separator'
import { Checkbox } from '@/components/ui/checkbox'
import { toast } from 'sonner'
import { cn } from '@/lib/utils'

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const EVENT_TYPES = [
  { key: 'issue_assigned',        label: 'Issue assigned to you' },
  { key: 'issue_commented',       label: 'Comment on an issue' },
  { key: 'issue_status_changed',  label: 'Issue status changed' },
  { key: 'issue_mentioned',       label: 'Mentioned in an issue' },
  { key: 'sprint_started',        label: 'Sprint started' },
  { key: 'sprint_completed',      label: 'Sprint completed' },
] as const

const CHANNELS = [
  { key: 'in_app', label: 'In-app' },
  { key: 'email',  label: 'Email' },
] as const

type EventKey   = typeof EVENT_TYPES[number]['key']
type ChannelKey = typeof CHANNELS[number]['key']

// ---------------------------------------------------------------------------
// NotificationPrefsPage
// ---------------------------------------------------------------------------

export function NotificationPrefsPage() {
  const { workspaceSlug } = useParams<{ workspaceSlug: string }>()
  const slug = workspaceSlug!

  const { data: prefs, isLoading } = useNotificationPrefs(slug)
  const { mutateAsync: updatePref } = useUpdateNotificationPref(slug)

  /**
   * Look up whether a given channel+event combination is enabled.
   * Falls back to true (opt-in by default) when no pref record exists yet.
   */
  function isEnabled(channel: ChannelKey, eventType: EventKey): boolean {
    if (!prefs) return true
    const match = prefs.find(p => p.channel === channel && p.event_type === eventType)
    return match ? match.enabled : true
  }

  const handleToggle = async (channel: ChannelKey, eventType: EventKey, currentValue: boolean) => {
    try {
      await updatePref({ channel, event_type: eventType, enabled: !currentValue })
    } catch {
      toast.error('Failed to update notification preference.')
    }
  }

  return (
    <div className="p-6 max-w-2xl mx-auto space-y-8">
      <div>
        <h1 className="text-2xl font-bold">Notification preferences</h1>
        <p className="text-sm text-muted-foreground mt-1">
          Choose how and when you want to be notified.
        </p>
      </div>

      <Separator />

      {isLoading ? (
        <div className="space-y-3">
          {Array.from({ length: 6 }).map((_, i) => (
            <Skeleton key={i} className="h-10 w-full" />
          ))}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b">
                <th className="pb-3 text-left font-medium text-muted-foreground w-full pr-8">
                  Event
                </th>
                {CHANNELS.map(channel => (
                  <th
                    key={channel.key}
                    className="pb-3 text-center font-medium text-muted-foreground whitespace-nowrap px-6"
                  >
                    {channel.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y">
              {EVENT_TYPES.map((event, idx) => (
                <tr
                  key={event.key}
                  className={cn('group', idx % 2 === 0 ? '' : 'bg-muted/30')}
                >
                  <td className="py-3 pr-8 font-medium">{event.label}</td>
                  {CHANNELS.map(channel => {
                    const enabled = isEnabled(channel.key, event.key)
                    return (
                      <td key={channel.key} className="py-3 px-6 text-center">
                        <Checkbox
                          checked={enabled}
                          onCheckedChange={() => handleToggle(channel.key, event.key, enabled)}
                          aria-label={`${channel.label} notifications for ${event.label}`}
                          className="mx-auto"
                        />
                      </td>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <p className="text-xs text-muted-foreground">
        Changes are saved automatically. Email notifications are sent instantly when the background worker is running.
      </p>
    </div>
  )
}
