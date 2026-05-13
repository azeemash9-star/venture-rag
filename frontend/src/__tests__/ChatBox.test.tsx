import { describe, it, expect, vi } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { ChatBox } from "../components/ChatBox";
import type { ChatResponse } from "../api/client";

const sampleResponse: ChatResponse = {
  answer: "Llama uses RMSNorm [1] and SwiGLU [2].",
  citations: [
    { n: 1, section: "Architecture", snippet: "RMSNorm details", score: 0.91, cited: true },
    { n: 2, section: "Architecture", snippet: "SwiGLU details", score: 0.88, cited: true },
  ],
};

describe("ChatBox", () => {
  it("renders empty-state hint when no history", () => {
    render(<ChatBox loading={false} history={[]} onAsk={vi.fn()} />);
    expect(screen.getByText(/no questions yet/i)).toBeInTheDocument();
  });

  it("renders question, answer, and inline sources for each turn", () => {
    render(
      <ChatBox
        loading={false}
        history={[{ question: "What normalisation?", response: sampleResponse }]}
        onAsk={vi.fn()}
      />,
    );
    expect(screen.getByText(/what normalisation/i)).toBeInTheDocument();
    // Citation buttons render as accessible buttons.
    expect(screen.getByRole("button", { name: /citation 1/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /citation 2/i })).toBeInTheDocument();
    // Sources block for this turn lists both chunks.
    const sources = screen.getByLabelText("sources-turn-0");
    expect(within(sources).getByText(/2 cited \/ 2 retrieved/i)).toBeInTheDocument();
  });

  it("each turn keeps its own sources block (no cross-turn leakage)", () => {
    const second: ChatResponse = {
      answer: "Wikipedia 20 langs [1].",
      citations: [
        { n: 1, section: "Training datasets", snippet: "Wikipedia 20", score: 0.81, cited: true },
        { n: 2, section: "Llama 4", snippet: "Different chunk", score: 0.55, cited: false },
      ],
    };
    render(
      <ChatBox
        loading={false}
        history={[
          { question: "Q1?", response: sampleResponse },
          { question: "Q2?", response: second },
        ]}
        onAsk={vi.fn()}
      />,
    );
    // Each turn has its own scoped sources region.
    const sources0 = screen.getByLabelText("sources-turn-0");
    const sources1 = screen.getByLabelText("sources-turn-1");
    // Turn 0 contains RMSNorm/SwiGLU; turn 1 does not.
    expect(within(sources0).getByText(/RMSNorm details/)).toBeInTheDocument();
    expect(within(sources1).queryByText(/RMSNorm details/)).not.toBeInTheDocument();
    // Turn 1 contains the new sources.
    expect(within(sources1).getByText(/Wikipedia 20/)).toBeInTheDocument();
    // Turn 1 marks chunk 2 as `unused`.
    expect(within(sources1).getByLabelText(/retrieved but not cited/i)).toBeInTheDocument();
  });

  it("submits a question and clears the input", async () => {
    const onAsk = vi.fn();
    render(<ChatBox loading={false} history={[]} onAsk={onAsk} />);

    const input = screen.getByLabelText(/^question$/i);
    await userEvent.type(input, "What datasets?");
    await userEvent.click(screen.getByRole("button", { name: /send/i }));

    expect(onAsk).toHaveBeenCalledWith("What datasets?");
    expect(input).toHaveValue("");
  });

  it("does not submit empty input", () => {
    const onAsk = vi.fn();
    render(<ChatBox loading={false} history={[]} onAsk={onAsk} />);
    expect(screen.getByRole("button", { name: /send/i })).toBeDisabled();
    expect(onAsk).not.toHaveBeenCalled();
  });

  it("renders a refusal answer with no citation buttons and no sources block", () => {
    const refusal: ChatResponse = {
      answer: "I don't see that in the article.",
      citations: [],
    };
    render(
      <ChatBox
        loading={false}
        history={[{ question: "capital of france?", response: refusal }]}
        onAsk={vi.fn()}
      />,
    );
    expect(screen.getByText(/i don't see that in the article/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /citation/i })).not.toBeInTheDocument();
    // Refusal has no retrieved chunks (or had none worth citing) — no sources block.
    expect(screen.queryByLabelText(/sources-turn-/)).not.toBeInTheDocument();
  });
});
