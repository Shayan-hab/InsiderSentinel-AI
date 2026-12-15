export default function EmptyState({ title, detail }: { title: string; detail?: string }) {
  return (
    <div className="panel flex min-h-40 flex-col items-center justify-center px-6 py-10 text-center">
      <div className="font-display text-lg text-soc-text">{title}</div>
      {detail ? <p className="mt-2 max-w-md text-sm text-soc-muted">{detail}</p> : null}
    </div>
  );
}
