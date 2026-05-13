import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import App from "../App";

function mockFetchSequence(responses: Response[]) {
  const fn = vi.fn();
  for (const r of responses) fn.mockResolvedValueOnce(r);
  vi.stubGlobal("fetch", fn);
  return fn;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("App — full ingest → chat flow", () => {
  beforeEach(() => {
    // Default scrollIntoView shim for happy-dom.
    Element.prototype.scrollIntoView = vi.fn();
  });
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("ingests an article, then asks a question, then renders citations", async () => {
    mockFetchSequence([
      jsonResponse({
        article_id: "article_xyz",
        title: "Llama (language model)",
        summary: "Llama is a family of language models from Meta.",
        chunk_count: 4,
        cached: false,
      }),
      jsonResponse({
        answer: "Llama uses RMSNorm [1].",
        citations: [
          { n: 1, section: "Architecture", snippet: "RMSNorm details", score: 0.91, cited: true },
        ],
      }),
    ]);

    render(<App />);

    // 1. Ingest
    await userEvent.type(
      screen.getByLabelText(/wikipedia article url/i),
      "https://en.wikipedia.org/wiki/Llama_(language_model)",
    );
    await userEvent.click(screen.getByRole("button", { name: /ingest/i }));

    await waitFor(() =>
      expect(screen.getByText("Llama (language model)")).toBeInTheDocument(),
    );
    expect(screen.getByText(/family of language models/i)).toBeInTheDocument();

    // 2. Ask a question
    await userEvent.type(screen.getByLabelText(/^question$/i), "What normalisation?");
    await userEvent.click(screen.getByRole("button", { name: /send/i }));

    await waitFor(() =>
      expect(screen.getByRole("button", { name: /citation 1/i })).toBeInTheDocument(),
    );

    // 3. Click the citation chip → SourcePanel highlights it
    await userEvent.click(screen.getByRole("button", { name: /citation 1/i }));
    expect(Element.prototype.scrollIntoView).toHaveBeenCalled();
  });

  it("shows an error banner when ingest fails with 422", async () => {
    mockFetchSequence([
      jsonResponse({ detail: "URL must be a Wikipedia article" }, 422),
    ]);

    render(<App />);
    await userEvent.type(
      screen.getByLabelText(/wikipedia article url/i),
      "https://en.wikipedia.org/wiki/X",
    );
    await userEvent.click(screen.getByRole("button", { name: /ingest/i }));

    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent(/wikipedia article/i),
    );
  });

  it("renders refusal answer with no citation buttons", async () => {
    mockFetchSequence([
      jsonResponse({
        article_id: "article_xyz",
        title: "T",
        summary: "S",
        chunk_count: 4,
        cached: false,
      }),
      jsonResponse({
        answer: "I don't see that in the article.",
        citations: [],
      }),
    ]);

    render(<App />);
    await userEvent.type(
      screen.getByLabelText(/wikipedia article url/i),
      "https://en.wikipedia.org/wiki/T",
    );
    await userEvent.click(screen.getByRole("button", { name: /ingest/i }));
    await waitFor(() => screen.getByText("T"));

    await userEvent.type(screen.getByLabelText(/^question$/i), "capital of france?");
    await userEvent.click(screen.getByRole("button", { name: /send/i }));

    await waitFor(() =>
      expect(screen.getByText(/i don't see that in the article/i)).toBeInTheDocument(),
    );
    expect(screen.queryByRole("button", { name: /citation/i })).not.toBeInTheDocument();
    // Refusal has no retrieved chunks, so no per-turn sources block is shown.
    expect(screen.queryByLabelText(/sources-turn-/)).not.toBeInTheDocument();
  });
});
