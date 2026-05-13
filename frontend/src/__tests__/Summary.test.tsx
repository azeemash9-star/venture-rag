import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import { Summary } from "../components/Summary";

describe("Summary", () => {
  it("renders title and summary text", () => {
    render(<Summary title="Llama" summary="A family of language models." cached={false} />);
    expect(screen.getByText("Llama")).toBeInTheDocument();
    expect(screen.getByText("A family of language models.")).toBeInTheDocument();
  });

  it("shows the cached badge when cached=true", () => {
    render(<Summary title="X" summary="..." cached={true} />);
    expect(screen.getByText(/cached/i)).toBeInTheDocument();
  });

  it("hides the cached badge when cached=false", () => {
    render(<Summary title="X" summary="..." cached={false} />);
    expect(screen.queryByText(/cached/i)).not.toBeInTheDocument();
  });
});
