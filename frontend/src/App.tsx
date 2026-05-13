import { useState } from "react";
import { api, ApiError } from "./api/client";
import type { ChatResponse, IngestResponse } from "./api/client";
import { UrlForm } from "./components/UrlForm";
import { Summary } from "./components/Summary";
import { ChatBox } from "./components/ChatBox";

interface Turn {
  question: string;
  response: ChatResponse;
}

export default function App() {
  const [article, setArticle] = useState<IngestResponse | null>(null);
  const [history, setHistory] = useState<Turn[]>([]);
  const [ingestLoading, setIngestLoading] = useState(false);
  const [chatLoading, setChatLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleIngest = async (url: string) => {
    setError(null);
    setIngestLoading(true);
    try {
      const r = await api.ingest(url);
      setArticle(r);
      setHistory([]);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to ingest article");
    } finally {
      setIngestLoading(false);
    }
  };

  const handleAsk = async (question: string) => {
    if (!article) return;
    setError(null);
    setChatLoading(true);
    try {
      const r = await api.chat(
        article.article_id,
        question,
        history.map((t) => ([
          { role: "user" as const, content: t.question },
          { role: "assistant" as const, content: t.response.answer },
        ])).flat(),
      );
      setHistory((prev) => [...prev, { question, response: r }]);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed to get answer");
    } finally {
      setChatLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-4 p-6">
      <header>
        <h1 className="text-2xl font-bold">Venture RAG</h1>
        <p className="text-sm text-slate-600">
          Paste a Wikipedia URL, get a summary, then ask grounded questions about the article.
        </p>
      </header>

      <UrlForm loading={ingestLoading} onSubmit={handleIngest} />

      {error && (
        <div role="alert" className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-800">
          {error}
        </div>
      )}

      {article && (
        <>
          <Summary
            title={article.title}
            summary={article.summary}
            cached={article.cached}
          />
          <ChatBox
            loading={chatLoading}
            history={history}
            onAsk={handleAsk}
          />
        </>
      )}
    </div>
  );
}
