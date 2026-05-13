import { FormEvent, useState } from "react";

interface Props {
  loading: boolean;
  onSubmit: (url: string) => void;
}

const WIKI_RE = /^https?:\/\/[a-z-]+\.(?:m\.)?wikipedia\.org\/wiki\/.+/i;

export function UrlForm({ loading, onSubmit }: Props) {
  const [url, setUrl] = useState("");
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    if (!WIKI_RE.test(url.trim())) {
      setError("Please paste a Wikipedia article URL (e.g. https://en.wikipedia.org/wiki/...)");
      return;
    }
    onSubmit(url.trim());
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-2" aria-label="ingest-form">
      <label htmlFor="wiki-url" className="block text-sm font-medium">
        Wikipedia article URL
      </label>
      <div className="flex gap-2">
        <input
          id="wiki-url"
          type="url"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          placeholder="https://en.wikipedia.org/wiki/Llama_(language_model)"
          className="flex-1 rounded border border-slate-300 px-3 py-2 text-sm focus:border-slate-500 focus:outline-none"
          disabled={loading}
          aria-invalid={!!error}
        />
        <button
          type="submit"
          disabled={loading || url.trim().length === 0}
          className="rounded bg-slate-900 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
        >
          {loading ? "Ingesting…" : "Ingest"}
        </button>
      </div>
      {error && (
        <p role="alert" className="text-sm text-red-600">
          {error}
        </p>
      )}
    </form>
  );
}
