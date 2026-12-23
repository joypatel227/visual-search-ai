import { afterEach, describe, expect, it, vi } from "vitest";
import {
  apiFetch,
  getApiBaseUrl,
  isLocalApiBaseUrl,
  resolveMediaUrl,
} from "@/lib/api/client";
import { ApiClientError, formatApiErrorMessage } from "@/lib/errors/apiError";
import {
  formatBytes,
  formatDurationMs,
  formatTimestampRangeMs,
  provenanceLabel,
  scoreTypeLabel,
} from "@/lib/formatting/format";
import { validateLocalMediaFile } from "@/lib/validation/schemas";

describe("API Client, Security URL Guards & Formatters", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it("enforces local-only backend URLs and resolves relative media links", () => {
    expect(isLocalApiBaseUrl("http://127.0.0.1:8000")).toBe(true);
    expect(isLocalApiBaseUrl("http://localhost:8000")).toBe(true);
    expect(isLocalApiBaseUrl("https://evil.example.com")).toBe(false);
    expect(isLocalApiBaseUrl("not-a-url")).toBe(false);

    expect(getApiBaseUrl("http://127.0.0.1:8000/")).toBe("http://127.0.0.1:8000");
    expect(resolveMediaUrl("/v1/media/abc/thumbnail", "http://127.0.0.1:8000")).toBe(
      "http://127.0.0.1:8000/v1/media/abc/thumbnail",
    );
  });

  it("parses structured backend ErrorEnvelope cleanly with request_id and hint", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          success: false,
          request_id: "req-9988",
          timestamp: "2026-12-23T00:00:00Z",
          error: {
            code: "index_not_ready",
            message: "Vector index is unbuilt.",
          },
        }),
        { status: 409, headers: { "content-type": "application/json", "X-Request-ID": "req-9988" } },
      ),
    );

    let caught: unknown;
    try {
      await apiFetch("/v1/search", { method: "POST", body: { query: "test" } });
    } catch (e) {
      caught = e;
    }

    expect(caught).toBeInstanceOf(ApiClientError);
    const formatted = formatApiErrorMessage(caught);
    expect(formatted.code).toBe("index_not_ready");
    expect(formatted.requestId).toBe("req-9988");
    expect(formatted.recoveryHint).toContain("Indexes");
  });

  it("handles offline network failure gracefully", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new TypeError("Failed to fetch"));
    await expect(apiFetch("/health/ready")).rejects.toMatchObject({
      code: "network_offline",
      isNetworkError: true,
    });
  });

  it("validates upload MIME/extension & byte bounds without server roundtrip", () => {
    const goodImg = new File([new Uint8Array(64)], "photo.png", { type: "image/png" });
    expect(validateLocalMediaFile(goodImg)).toEqual({ ok: true, kind: "image", error: null });

    const goodVid = new File([new Uint8Array(128)], "clip.mp4", { type: "video/mp4" });
    expect(validateLocalMediaFile(goodVid)).toEqual({ ok: true, kind: "video", error: null });

    const emptyFile = new File([], "empty.png", { type: "image/png" });
    expect(validateLocalMediaFile(emptyFile).ok).toBe(false);

    const badExt = new File([new Uint8Array(32)], "notes.txt", { type: "text/plain" });
    expect(validateLocalMediaFile(badExt).ok).toBe(false);
  });

  it("formats technical sizes, timestamps, score labels, and provenance honestly", () => {
    expect(formatBytes(2048)).toBe("2.0 KB");
    expect(formatDurationMs(65_000)).toBe("1:05");
    expect(formatTimestampRangeMs(1000, 3000)).toBe("1.0s – 3.0s");
    expect(scoreTypeLabel("cosine_similarity")).toBe("Cosine sim");
    expect(provenanceLabel("synthetic_training_smoke_test")).toBe("Synthetic smoke test");
  });
});

