import * as React from "react";
import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SearchResultCard } from "@/components/search/SearchResultCard";
import {
  BoundingBoxOverlay,
  computeScaledBox,
} from "@/components/visualization/BoundingBoxOverlay";
import { VideoTimestampPlayer } from "@/components/video/VideoPlayerModal";
import { EmptyState, ErrorBanner } from "@/components/ui/states";
import { getJobPollIntervalMs, isJobActive } from "@/hooks/useAdaptivePolling";
import { ApiClientError } from "@/lib/errors/apiError";
import { formatFrameRate } from "@/lib/formatting/format";
import { createDatasetSchema } from "@/lib/validation/schemas";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { Search } from "lucide-react";

describe("Overlay Math, Video Seeking, Score Semantics & Polling", () => {
  it("clamps and transforms canonical XYXY bounding boxes accurately", () => {
    expect(computeScaledBox([-10, 20, 420, 900], 400, 300)).toEqual({
      x: 0,
      y: 20,
      width: 400,
      height: 280,
    });
  });

  it("renders interactive SVG bounding boxes aligned to source dimensions", async () => {
    const user = userEvent.setup();
    const onSelect = vi.fn();

    const { container } = render(
      <BoundingBoxOverlay
        imageUrl="http://127.0.0.1:8000/v1/media/1/content"
        alt="Office desk"
        sourceWidth={800}
        sourceHeight={600}
        regions={[
          { id: "r1", class_label: "laptop", confidence: 0.91, bbox_xyxy: [100, 120, 450, 380] },
        ]}
        onSelectRegion={onSelect}
      />,
    );

    const svg = container.querySelector("svg");
    expect(svg).toHaveAttribute("viewBox", "0 0 800 600");

    const regionBtn = screen.getByRole("button", { name: /laptop/i });
    await user.click(regionBtn);
    expect(onSelect).toHaveBeenCalledWith(expect.objectContaining({ id: "r1" }));
  });

  it("seeks HTML5 video cleanly only after loadedmetadata fires", () => {
    render(
      <VideoTimestampPlayer
        src="http://127.0.0.1:8000/v1/media/v1/content"
        targetSeekMs={4500}
        activeStartMs={4000}
        activeEndMs={6000}
      />,
    );

    const videoEl = screen.getByLabelText("Video player") as HTMLVideoElement;
    Object.defineProperty(videoEl, "duration", { value: 12, configurable: true });
    Object.defineProperty(videoEl, "readyState", { value: 2, configurable: true });

    let assignedTime = 0;
    Object.defineProperty(videoEl, "currentTime", {
      get: () => assignedTime,
      set: (val: number) => {
        assignedTime = val;
      },
      configurable: true,
    });

    fireEvent.loadedMetadata(videoEl);
    expect(assignedTime).toBeCloseTo(4.5, 2);
  });

  it("displays non-probabilistic score labels without fake accuracy percentages", () => {
    render(
      <SearchResultCard
        hit={{
          result_id: "img1",
          parent_media_id: "img1",
          result_type: "image",
          rank: 1,
          display_title: "team.webp",
          media_type: "image",
          thumbnail_url: "/v1/media/img1/thumbnail",
          content_url: "/v1/media/img1/content",
          playback_url: null,
          retrieval_strategy: "semantic_text_to_image",
          model_id: "m1",
          model_identifier: "openai/clip-vit-base-patch32",
          model_revision: "rev",
          index_id: "idx1",
          index_name: "global_clip",
          index_generation: "gen1",
          ranking_score: 0.3125,
          score_type: "cosine_similarity",
          component_scores: { cosine: 0.3125 },
          explanation: null,
          metadata: {},
        }}
        onSelect={vi.fn()}
        onSearchSimilar={vi.fn()}
      />,
    );

    expect(screen.getByText("0.3125")).toBeInTheDocument();
    expect(screen.getByText("Cosine sim")).toBeInTheDocument();
    expect(screen.queryByText(/%/)).not.toBeInTheDocument();
  });

  it("stops polling cleanly on terminal job statuses and updates theme state", () => {
    expect(isJobActive("running")).toBe(true);
    expect(isJobActive("completed")).toBe(false);
    expect(getJobPollIntervalMs(true)).toBe(1200);
    expect(getJobPollIntervalMs(false)).toBe(false);

    useWorkspaceStore.getState().setTheme("light");
    expect(useWorkspaceStore.getState().theme).toBe("light");
    useWorkspaceStore.getState().setTheme("dark");
    expect(useWorkspaceStore.getState().theme).toBe("dark");
  });

  it("renders accessible empty and error states", () => {
    render(
      <div>
        <EmptyState
          icon={Search}
          title="No matches"
          description="Try broadening terms."
        />
        <ErrorBanner
          error={
            new ApiClientError({
              message: "Cannot connect",
              status: 0,
              code: "network_offline",
              isNetworkError: true,
              requestId: "req-1",
            })
          }
        />
      </div>,
    );

    expect(screen.getByText("No matches")).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("network_offline");
  });

  it("parses rational FFprobe frame rate strings and validates OpenAPI dataset types", () => {
    expect(formatFrameRate("4/1")).toBe("4.00");
    expect(formatFrameRate("30000/1001")).toBe("29.97");
    expect(formatFrameRate(24)).toBe("24.00");
    expect(formatFrameRate(null)).toBe("—");

    expect(
      createDatasetSchema.safeParse({ name: "office_v1", dataset_type: "custom" }).success,
    ).toBe(true);
    expect(
      createDatasetSchema.safeParse({ name: "office_v1", dataset_type: "local_folder" }).success,
    ).toBe(true);
    expect(
      createDatasetSchema.safeParse({ name: "office_v1", dataset_type: "evaluation" }).success,
    ).toBe(false);
  });
});

