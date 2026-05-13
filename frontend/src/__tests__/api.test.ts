import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { api, ApiError } from "../api/client";

describe("api client", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", vi.fn());
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("ingest sends a POST with the URL and parses the response", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          article_id: "article_abc",
          title: "T",
          summary: "S",
          chunk_count: 4,
          cached: false,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );

    const r = await api.ingest("https://en.wikipedia.org/wiki/Llama");
    expect(r.article_id).toBe("article_abc");
    expect(fetch).toHaveBeenCalledWith(
      "/api/ingest",
      expect.objectContaining({ method: "POST" }),
    );
    const body = JSON.parse(
      ((fetch as ReturnType<typeof vi.fn>).mock.calls[0][1] as RequestInit).body as string,
    );
    expect(body).toEqual({ url: "https://en.wikipedia.org/wiki/Llama" });
  });

  it("chat sends article_id, question, and history", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockResolvedValueOnce(
      new Response(JSON.stringify({ answer: "ok", citations: [] }), { status: 200 }),
    );

    const r = await api.chat("article_abc", "What?", [
      { role: "user", content: "earlier" },
    ]);
    expect(r.answer).toBe("ok");
    const body = JSON.parse(
      ((fetch as ReturnType<typeof vi.fn>).mock.calls[0][1] as RequestInit).body as string,
    );
    expect(body.article_id).toBe("article_abc");
    expect(body.question).toBe("What?");
    expect(body.history).toEqual([{ role: "user", content: "earlier" }]);
  });

  it("throws ApiError with detail from response body on non-2xx", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockResolvedValueOnce(
      new Response(
        JSON.stringify({ detail: "URL must be a Wikipedia article" }),
        { status: 422, headers: { "Content-Type": "application/json" } },
      ),
    );

    await expect(api.ingest("https://example.com")).rejects.toMatchObject({
      name: "ApiError",
      status: 422,
      message: "URL must be a Wikipedia article",
    });
  });

  it("throws ApiError with default detail when body is not JSON", async () => {
    (fetch as ReturnType<typeof vi.fn>).mockResolvedValueOnce(
      new Response("plain text", { status: 503 }),
    );

    try {
      await api.chat("a", "q", []);
      throw new Error("expected throw");
    } catch (e) {
      expect(e).toBeInstanceOf(ApiError);
      expect((e as ApiError).status).toBe(503);
      expect((e as ApiError).message).toContain("HTTP 503");
    }
  });
});
