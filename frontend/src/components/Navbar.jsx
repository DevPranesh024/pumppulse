import { NavLink, useNavigate } from 'react-router-dom'
import { useAuth } from '../AuthContext.jsx'

export default function Navbar() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()

  return (
    <header className="navbar">
      <NavLink to="/" className="brand">PumpPulse</NavLink>
      <nav>
        {user ? (
          <>
            <NavLink to="/dashboard">Dashboard</NavLink>
            <NavLink to="/pumps">Pumps</NavLink>
            <NavLink to="/upload">Analyse</NavLink>
            <NavLink to="/history">History</NavLink>
            <NavLink to="/alerts">Alerts</NavLink>
            <button className="btn btn-ghost" onClick={() => { logout(); navigate('/') }}>Log out</button>
          </>
        ) : (
          <>
            <NavLink to="/login">Log in</NavLink>
            <NavLink to="/register" className="btn btn-primary">Sign up</NavLink>
          </>
        )}
      </nav>
    </header>
  )
}
