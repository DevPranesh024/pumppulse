import { createContext, useContext, useEffect, useState } from 'react'
import { api, getToken, setToken } from './api.js'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(Boolean(getToken()))

  useEffect(() => {
    if (getToken()) {
      api.me().then(setUser).catch(() => setToken(null)).finally(() => setLoading(false))
    }
    const onLogout = () => setUser(null)
    window.addEventListener('pumppulse-logout', onLogout)
    return () => window.removeEventListener('pumppulse-logout', onLogout)
  }, [])

  const handleAuth = ({ access_token, user }) => {
    setToken(access_token)
    setUser(user)
  }

  const value = {
    user,
    loading,
    login: async (email, password) => handleAuth(await api.login(email, password)),
    register: async (name, email, password) => handleAuth(await api.register(name, email, password)),
    logout: () => {
      setToken(null)
      setUser(null)
    },
  }
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export const useAuth = () => useContext(AuthContext)
