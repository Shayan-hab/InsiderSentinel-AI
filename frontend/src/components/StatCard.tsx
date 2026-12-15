import type { ReactNode } from "react";

export default function StatCard({
  label,
  value,
  hint,
  accent,
}: {
  label: string;
  value: ReactNode;
  hint?: string;
  accent?: string;
}) {
  return (
    <div className="panel p-4">
      <div className="text-xs uppercase tracking-wider text-soc-muted">{label}</div>
      <div className={`mt-2 font-display text-3xl font-semibold ${accent || "text-soc-text"}`}>{value}</div>
      {hint ? <div className="mt-1 text-xs text-soc-muted">{hint}</div> : null}
    </div>
  );
}
