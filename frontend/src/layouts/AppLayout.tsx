import { NavLink, Outlet, useNavigate } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  Brain,
  LayoutDashboard,
  LogOut,
  Radar,
  Server,
  Shield,
  Users,
} from "lucide-react";

const nav = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/employees", label: "Employees", icon: Users },
  { to: "/alerts", label: "Alerts", icon: AlertTriangle },
  { to: "/analytics", label: "Analytics", icon: Activity },
  { to: "/models", label: "ML Models", icon: Brain },
  { to: "/system", label: "System", icon: Server },
];

export default function AppLayout() {
  const navigate = useNavigate();
  const logout = () => {
    localStorage.removeItem("token");
    navigate("/login");
  };

  return (
    <div className="min-h-screen flex">
      <aside className="w-64 shrink-0 border-r border-soc-border bg-[#0a101c]/95 px-4 py-6 flex flex-col">
        <div className="mb-8 px-2">
          <div className="flex items-center gap-2 text-soc-accent">
            <Shield className="h-6 w-6" />
            <div>
              <div className="font-display text-lg font-semibold tracking-tight text-soc-text">
                InsiderSentinel
              </div>
              <div className="text-[11px] uppercase tracking-[0.18em] text-soc-muted">UEBA SOC</div>
            </div>
          </div>
        </div>
        <nav className="flex-1 space-y-1">
          {nav.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition ${
                  isActive
                    ? "bg-soc-accent/10 text-soc-accent"
                    : "text-soc-muted hover:bg-white/5 hover:text-soc-text"
                }`
              }
            >
              <item.icon className="h-4 w-4" />
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div className="mt-4 space-y-3 border-t border-soc-border pt-4">
          <div className="flex items-center gap-2 rounded-lg bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            <Radar className="h-3.5 w-3.5" />
            Synthetic demo mode
          </div>
          <button
            onClick={logout}
            className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-soc-muted hover:bg-white/5 hover:text-soc-text"
          >
            <LogOut className="h-4 w-4" />
            Sign out
          </button>
        </div>
      </aside>
      <main className="flex-1 overflow-auto">
        <div className="mx-auto max-w-7xl px-6 py-6">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
