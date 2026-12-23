import * as React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SearchComposer } from "@/components/search/SearchComposer";
import {
  getAllowedTargetsForMode,
  validateSearchCombination,
} from "@/features/search/compatibility";
import { useWorkspaceStore } from "@/stores/workspaceStore";

describe("Search Composer & Mode Compatibility", () => {
  beforeEach(() => {
    useWorkspaceStore.getState().clearComposer();
  });

  it("enforces valid mode x target matrix and prevents invalid inputs", () => {
    expect(getAllowedTargetsForMode("lexical")).toEqual(["image", "video", "all"]);
    expect(getAllowedTargetsForMode("object")).toEqual(["image", "region"]);
    expect(getAllowedTargetsForMode("video")).toEqual(["video", "video_frame", "video_segment"]);

    const lexImg = validateSearchCombination({
      mode: "lexical",
      target: "image",
      query: "cat",
      reference: { kind: "media", id: "1", label: "ref.png" },
      positiveConcepts: [],
      negativeConcepts: [],
      spatialConstraints: [],
    });
    expect(lexImg.valid).toBe(false);
    expect(lexImg.reason).toContain("Lexical mode");

    const objFrame = validateSearchCombination({
      mode: "object",
      target: "region",
      query: "car",
      reference: { kind: "frame", id: "f1", label: "frame" },
      positiveConcepts: [],
      negativeConcepts: [],
      spatialConstraints: [],
    });
    expect(objFrame.valid).toBe(false);
  });

  it("does not fire search on typing and submits explicitly on Enter or click", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();

    render(
      <SearchComposer
        datasets={[]}
        isSearching={false}
        onSubmitSearch={onSubmit}
      />,
    );

    const input = screen.getByLabelText("Natural language search query");
    await user.type(input, "red car");
    expect(onSubmit).not.toHaveBeenCalled();

    await user.keyboard("{Enter}");
    expect(onSubmit).toHaveBeenCalledTimes(1);
  });

  it("switches to Object mode and constrains unsupported video targets automatically", async () => {
    const user = userEvent.setup();
    useWorkspaceStore.getState().updateComposer({ mode: "video", target: "video_segment" });

    render(
      <SearchComposer
        datasets={[]}
        isSearching={false}
        onSubmitSearch={vi.fn()}
      />,
    );

    await user.click(screen.getByRole("tab", { name: "Object" }));
    expect(useWorkspaceStore.getState().composer.mode).toBe("object");
    expect(["image", "region"]).toContain(useWorkspaceStore.getState().composer.target);
  });

  it("opens Ref Image picker and attaches a valid image loaded from URL", async () => {
    const user = userEvent.setup();
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(new Uint8Array([137, 80, 78, 71]), {
        status: 200,
        headers: { "content-type": "image/png" },
      }),
    );

    render(
      <SearchComposer
        datasets={[]}
        isSearching={false}
        onSubmitSearch={vi.fn()}
      />,
    );

    await user.click(screen.getByRole("button", { name: /Ref Image/i }));
    const urlInput = screen.getByLabelText(/Load from Image URL/i);
    await user.type(urlInput, "http://127.0.0.1:8000/v1/media/sample/content");
    await user.click(screen.getByRole("button", { name: "Load URL" }));

    expect(await screen.findByText(/Matched against|Temporary query upload only/i)).toBeInTheDocument();
    expect(useWorkspaceStore.getState().composer.reference?.kind).toBe("upload");
    vi.restoreAllMocks();
  });
});

