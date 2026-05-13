// Tiny typed fetch wrapper. No runtime deps beyond the browser's fetch.

export interface Citation {
  n: number;
  section: string;
  snippet: string;
  score: number;
  cited: boolean;  // true if the answer actually references [n]; false = retrieved but unused
}

export interface IngestResponse {
  article_id: string;
  title: string;
  summary: string;
  chunk_count: number;
  cached: boolean;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    let detail = `HTTP ${r.status}`;
    try {
      const data = (await r.json()) as { detail?: string };
      if (data.detail) detail = data.detail;
    } catch {
      // body wasn't json — keep the default detail
    }
    throw new ApiError(r.status, detail);
  }
  return (await r.json()) as T;
}

export const api = {
  ingest(url: string): Promise<IngestResponse> {
    return request<IngestResponse>("/api/ingest", { url });
  },
  chat(
    article_id: string,
    question: string,
    history: ChatMessage[],
  ): Promise<ChatResponse> {
    return request<ChatResponse>("/api/chat", { article_id, question, history });
  },
};
