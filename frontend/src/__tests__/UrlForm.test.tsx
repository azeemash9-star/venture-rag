import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { UrlForm } from "../components/UrlForm";

describe("UrlForm", () => {
  it("rejects non-Wikipedia URLs with an inline error", async () => {
    const onSubmit = vi.fn();
    render(<UrlForm loading={false} onSubmit={onSubmit} />);

    await userEvent.type(screen.getByLabelText(/wikipedia article url/i), "https://example.com/foo");
    await userEvent.click(screen.getByRole("button", { name: /ingest/i }));

    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent(/wikipedia article url/i);
  });

  it("accepts a valid Wikipedia URL", async () => {
    const onSubmit = vi.fn();
    render(<UrlForm loading={false} onSubmit={onSubmit} />);

    await userEvent.type(
      screen.getByLabelText(/wikipedia article url/i),
      "https://en.wikipedia.org/wiki/Llama_(language_model)",
    );
    await userEvent.click(screen.getByRole("button", { name: /ingest/i }));

    expect(onSubmit).toHaveBeenCalledWith(
      "https://en.wikipedia.org/wiki/Llama_(language_model)",
    );
  });

  it("accepts the mobile subdomain", async () => {
    const onSubmit = vi.fn();
    render(<UrlForm loading={false} onSubmit={onSubmit} />);
    await userEvent.type(
      screen.getByLabelText(/wikipedia article url/i),
      "https://en.m.wikipedia.org/wiki/Python",
    );
    await userEvent.click(screen.getByRole("button", { name: /ingest/i }));
    expect(onSubmit).toHaveBeenCalled();
  });

  it("disables submit while loading", () => {
    render(<UrlForm loading={true} onSubmit={vi.fn()} />);
    const button = screen.getByRole("button", { name: /ingesting/i });
    expect(button).toBeDisabled();
  });

  it("disables submit when input is empty", () => {
    render(<UrlForm loading={false} onSubmit={vi.fn()} />);
    expect(screen.getByRole("button", { name: /ingest/i })).toBeDisabled();
  });

  it("clears prior error on next submit attempt", async () => {
    const onSubmit = vi.fn();
    render(<UrlForm loading={false} onSubmit={onSubmit} />);
    const input = screen.getByLabelText(/wikipedia article url/i);

    await userEvent.type(input, "https://example.com/foo");
    await userEvent.click(screen.getByRole("button", { name: /ingest/i }));
    expect(screen.getByRole("alert")).toBeInTheDocument();

    await userEvent.clear(input);
    await userEvent.type(input, "https://en.wikipedia.org/wiki/Python");
    await userEvent.click(screen.getByRole("button", { name: /ingest/i }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});
