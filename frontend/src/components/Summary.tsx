interface Props {
  title: string;
  summary: string;
  cached: boolean;
}

export function Summary({ title, summary, cached }: Props) {
  return (
    <section className="rounded border border-slate-200 bg-white p-4">
      <div className="mb-2 flex items-center justify-between">
        <h2 className="text-lg font-semibold">{title}</h2>
        {cached && (
          <span
            className="rounded bg-slate-100 px-2 py-0.5 text-xs text-slate-600"
            title="Returned from cache — no re-embedding"
          >
            cached
          </span>
        )}
      </div>
      <p className="whitespace-pre-line text-sm leading-relaxed text-slate-700">
        {summary}
      </p>
    </section>
  );
}
