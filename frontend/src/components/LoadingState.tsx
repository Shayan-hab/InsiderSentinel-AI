export default function LoadingState({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="panel flex h-40 items-center justify-center text-soc-muted">
      <div className="flex items-center gap-3">
        <div className="h-4 w-4 animate-spin rounded-full border-2 border-soc-accent border-t-transparent" />
        {label}
      </div>
    </div>
  );
}
