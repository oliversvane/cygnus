import { useEffect, useState } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { api } from '@/lib/api'
import { useAuthStore } from '@/stores/authStore'
import { Button } from '@/components/ui/button'
import { Loader2, Building2, CheckCircle } from 'lucide-react'

interface InvitePreview {
  workspace_name: string
  workspace_slug: string
  role: string
  email: string
  expires_at: string
}

export function InviteAcceptPage() {
  const { token } = useParams<{ token: string }>()
  const navigate = useNavigate()
  const user = useAuthStore(s => s.user)
  const [invite, setInvite] = useState<InvitePreview | null>(null)
  const [loading, setLoading] = useState(true)
  const [accepting, setAccepting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [accepted, setAccepted] = useState(false)

  useEffect(() => {
    if (!token) return
    api.get<InvitePreview>(`/invites/${token}`)
      .then(setInvite)
      .catch(e => setError(e.message))
      .finally(() => setLoading(false))
  }, [token])

  const handleAccept = async () => {
    if (!token) return
    if (!user) {
      navigate(`/login?redirect=/invite/${token}`)
      return
    }

    setAccepting(true)
    try {
      await api.post(`/invites/${token}/accept`)
      setAccepted(true)
      setTimeout(() => {
        navigate(`/ws/${invite?.workspace_slug}`)
      }, 1500)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Failed to accept invite')
    } finally {
      setAccepting(false)
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900 p-4">
      <div className="w-full max-w-md">
        <div className="bg-white rounded-2xl shadow-2xl p-8 text-center space-y-6">
          {loading && (
            <div className="space-y-4">
              <Loader2 className="h-10 w-10 animate-spin text-primary mx-auto" />
              <p className="text-gray-500">Loading invite...</p>
            </div>
          )}

          {error && (
            <div className="space-y-4">
              <div className="h-14 w-14 rounded-full bg-destructive/10 flex items-center justify-center mx-auto">
                <span className="text-2xl">!</span>
              </div>
              <div>
                <h2 className="text-xl font-semibold text-gray-900">Invalid invite</h2>
                <p className="text-gray-500 text-sm mt-1">{error}</p>
              </div>
              <Button onClick={() => navigate('/login')}>Go to login</Button>
            </div>
          )}

          {accepted && (
            <div className="space-y-4">
              <CheckCircle className="h-14 w-14 text-green-500 mx-auto" />
              <div>
                <h2 className="text-xl font-semibold text-gray-900">Welcome aboard!</h2>
                <p className="text-gray-500 text-sm mt-1">Redirecting to workspace...</p>
              </div>
            </div>
          )}

          {!loading && !error && !accepted && invite && (
            <div className="space-y-6">
              <div className="h-16 w-16 rounded-2xl bg-primary/10 flex items-center justify-center mx-auto">
                <Building2 className="h-8 w-8 text-primary" />
              </div>

              <div>
                <h2 className="text-xl font-semibold text-gray-900">
                  You're invited to join
                </h2>
                <p className="text-2xl font-bold text-gray-900 mt-1">
                  {invite.workspace_name}
                </p>
              </div>

              <div className="bg-gray-50 rounded-xl p-4 text-left space-y-2">
                <div className="flex justify-between text-sm">
                  <span className="text-gray-500">Your email</span>
                  <span className="font-medium text-gray-900">{invite.email}</span>
                </div>
                <div className="flex justify-between text-sm">
                  <span className="text-gray-500">Role</span>
                  <span className="font-medium text-gray-900 capitalize">{invite.role}</span>
                </div>
              </div>

              {!user && (
                <p className="text-sm text-gray-500">
                  You need to sign in to accept this invite.
                </p>
              )}

              <Button
                className="w-full"
                size="lg"
                onClick={handleAccept}
                disabled={accepting}
              >
                {accepting && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
                {user ? 'Accept invite' : 'Sign in to accept'}
              </Button>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
