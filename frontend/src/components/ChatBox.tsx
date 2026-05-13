import { FormEvent, ReactNode, useState } from "react";
import type { ChatResponse } from "../api/client";

interface Turn {
  question: string;
  response: ChatResponse;
}

interface Props {
  loading: boolean;
  history: Turn[];
  onAsk: (question: string) => void;
}

export function ChatBox({ loading, history, onAsk }: Props) {
  const [question, setQuestion] = useState("");

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!question.trim() || loading) return;
    onAsk(question.trim());
    setQuestion("");
  };

  return (
    <section className="space-y-3 rounded border border-slate-200 bg-white p-4">
      <h2 className="text-lg font-semibold">Ask the article</h2>

      <ul className="space-y-6" aria-label="chat-history">
        {history.map((turn, i) => (
          <ChatTurn key={i} turn={turn} turnIndex={i} />
        ))}
        {history.length === 0 && (
          <li className="text-sm italic text-slate-500">
            No questions yet. Try: <em>What is this article about?</em>
          </li>
        )}
      </ul>

      <form onSubmit={handleSubmit} className="flex gap-2" aria-label="chat-form">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask a question…"
          className="flex-1 rounded border border-slate-300 px-3 py-2 text-sm focus:border-slate-500 focus:outline-none"
          disabled={loading}
          aria-label="question"
        />
        <button
          type="submit"
          disabled={loading || question.trim().length === 0}
          className="rounded bg-slate-900 px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
        >
          {loading ? "Thinking…" : "Send"}
        </button>
      </form>
    </section>
  );
}

/**
 * One Q&A turn: the question, the answer (with `[n]` buttons), and that
 * turn's own collapsible sources. Sources are scoped to the turn so when a
 * new question is asked the previous answer's evidence stays attached to it.
 */
function ChatTurn({ turn, turnIndex }: { turn: Turn; turnIndex: number }) {
  const [highlightedN, setHighlightedN] = useState<number | null>(null);
  const [open, setOpen] = useState(true);
  const { response } = turn;
  const citations = response.citations;
  const citedCount = citations.filter((c) => c.cited).length;

  const handleCitationClick = (n: number) => {
    setHighlightedN(n);
    setOpen(true);
    requestAnimationFrame(() => {
      const el = document.getElementById(`source-t${turnIndex}-${n}`);
      el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  };

  return (
    <li className="space-y-2 border-b border-slate-100 pb-4 last:border-b-0">
      <p className="text-sm font-medium text-slate-900">You: {turn.question}</p>
      <p className="text-sm text-slate-700">
        <span className="font-medium">Answer:</span>{" "}
        {renderAnswer(response, handleCitationClick)}
      </p>

      {citations.length > 0 && (
        <details
          open={open}
          onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}
          className="rounded border border-slate-200 bg-slate-50 p-2 text-xs"
          aria-label={`sources-turn-${turnIndex}`}
        >
          <summary className="cursor-pointer text-xs font-medium text-slate-700">
            Sources for this answer ({citedCount} cited / {citations.length} retrieved)
          </summary>
          <ul className="mt-2 space-y-2">
            {citations.map((c) => (
              <li
                key={c.n}
                id={`source-t${turnIndex}-${c.n}`}
                className={
                  "rounded border p-2 transition-colors " +
                  (highlightedN === c.n
                    ? "border-amber-400 bg-amber-50"
                    : c.cited
                      ? "border-slate-200 bg-white"
                      : "border-slate-200 bg-white opacity-60")
                }
              >
                <div className="flex items-start justify-between gap-2">
                  <span className="font-mono text-[11px] text-slate-600">
                    [{c.n}]
                    {!c.cited && (
                      <span
                        className="ml-2 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-normal text-slate-600"
                        aria-label="retrieved but not cited by the model"
                      >
                        unused
                      </span>
                    )}
                  </span>
                  <span className="text-[11px] text-slate-500">
                    score: {c.score.toFixed(2)}
                  </span>
                </div>
                <p className="text-[11px] font-medium text-slate-700">
                  {c.section || "(lead)"}
                </p>
                <p className="mt-1 text-xs text-slate-700">{c.snippet}</p>
              </li>
            ))}
          </ul>
        </details>
      )}
    </li>
  );
}

function renderAnswer(
  response: ChatResponse,
  onCitationClick: (n: number) => void,
): ReactNode {
  // If no chunks were retrieved, or none were actually cited by the model,
  // there are no `[n]` tokens to make interactive — just render the text.
  const citedSet = new Set(
    response.citations.filter((c) => c.cited).map((c) => c.n),
  );
  if (citedSet.size === 0) {
    return <span>{response.answer}</span>;
  }
  // Split the answer text on citation tokens and render the [n] as buttons.
  const parts = response.answer.split(/(\[\d+\])/g);
  return parts.map((part, i) => {
    const m = part.match(/^\[(\d+)\]$/);
    if (!m) return <span key={i}>{part}</span>;
    const n = parseInt(m[1], 10);
    if (!citedSet.has(n)) return <span key={i}>{part}</span>;
    return (
      <button
        key={i}
        type="button"
        onClick={() => onCitationClick(n)}
        className="mx-0.5 rounded bg-slate-200 px-1 text-xs font-medium text-slate-800 hover:bg-slate-300"
        aria-label={`Citation ${n}`}
      >
        [{n}]
      </button>
    );
  });
}
