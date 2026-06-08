import { useEffect } from 'react'
import { useNavigate } from 'react-router-dom'
import { supabase } from '@/lib/supabase'
import { Loader2 } from 'lucide-react'

export function CallbackPage() {
  const navigate = useNavigate()

  useEffect(() => {
    // Supabase will handle the token exchange from the URL hash
    supabase.auth.getSession().then(({ data: { session } }) => {
      if (session) {
        navigate('/workspaces', { replace: true })
      } else {
        // Wait a moment for the auth state to settle
        const { data: { subscription } } = supabase.auth.onAuthStateChange((event, session) => {
          if (session) {
            subscription.unsubscribe()
            navigate('/workspaces', { replace: true })
          } else if (event === 'SIGNED_OUT') {
            subscription.unsubscribe()
            navigate('/login', { replace: true })
          }
        })

        // Timeout fallback
        const timeout = setTimeout(() => {
          subscription.unsubscribe()
          navigate('/login', { replace: true })
        }, 5000)

        return () => {
          clearTimeout(timeout)
          subscription.unsubscribe()
        }
      }
    })
  }, [navigate])

  return (
    <div className="min-h-screen flex flex-col items-center justify-center bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900">
      <div className="text-center space-y-4">
        <Loader2 className="h-10 w-10 animate-spin text-primary mx-auto" />
        <p className="text-slate-300 text-sm">Completing sign in...</p>
      </div>
    </div>
  )
}
