import { useNavigate } from '@tanstack/react-router'
import { LogOut } from 'lucide-react'

import { useAuth } from '@/lib/auth-context'
import { Button } from '@/components/ui'

export function SignOutButton({ className }) {
  const { logout } = useAuth()
  const navigate = useNavigate()
  return (
    <Button
      className={className}
      variant="secondary"
      icon={LogOut}
      onClick={async () => {
        await logout()
        navigate({ to: '/login', replace: true })
      }}
    >
      Keluar
    </Button>
  )
}
