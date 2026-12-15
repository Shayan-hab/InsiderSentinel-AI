const styles: Record<string, string> = {
  LOW: "bg-emerald-500/15 text-emerald-300",
  MEDIUM: "bg-amber-500/15 text-amber-200",
  HIGH: "bg-orange-500/15 text-orange-300",
  CRITICAL: "bg-rose-500/20 text-rose-300",
};

export default function RiskBadge({ level }: { level: string }) {
  return <span className={`chip ${styles[level] || "bg-slate-500/20 text-slate-300"}`}>{level}</span>;
}
