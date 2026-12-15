import { FormEvent, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Shield } from "lucide-react";
import { login } from "../services/api";

export default function LoginPage() {
  const navigate = useNavigate();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      await login(username, password);
      navigate("/");
    } catch {
      setError("Invalid credentials");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center px-4">
      <div className="panel w-full max-w-md p-8">
        <div className="mb-6 flex items-center gap-3 text-soc-accent">
          <Shield className="h-8 w-8" />
          <div>
            <h1 className="font-display text-2xl font-semibold text-soc-text">InsiderSentinel-AI</h1>
            <p className="text-sm text-soc-muted">Security analyst sign-in</p>
          </div>
        </div>
        <form onSubmit={onSubmit} className="space-y-4">
          <label className="block text-sm">
            <span className="text-soc-muted">Username</span>
            <input
              className="mt-1 w-full rounded-lg border border-soc-border bg-soc-bg px-3 py-2 outline-none focus:border-soc-accent"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
            />
          </label>
          <label className="block text-sm">
            <span className="text-soc-muted">Password</span>
            <input
              type="password"
              className="mt-1 w-full rounded-lg border border-soc-border bg-soc-bg px-3 py-2 outline-none focus:border-soc-accent"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </label>
          {error ? <div className="text-sm text-rose-300">{error}</div> : null}
          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-soc-accent px-4 py-2.5 font-medium text-soc-bg hover:brightness-110 disabled:opacity-60"
          >
            {loading ? "Signing in…" : "Sign in"}
          </button>
        </form>
        <p className="mt-4 text-xs text-soc-muted">Use your local analyst credentials from `.env`.</p>
      </div>
    </div>
  );
}
