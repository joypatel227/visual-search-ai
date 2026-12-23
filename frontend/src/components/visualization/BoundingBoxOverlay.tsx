"use client";

import * as React from "react";

export interface OverlayRegionBox {
  id: string;
  class_label: string;
  confidence?: number | null;
  bbox_xyxy: [number, number, number, number];
}

export function computeScaledBox(
  bbox: [number, number, number, number],
  sourceWidth: number,
  sourceHeight: number,
): { x: number; y: number; width: number; height: number } {
  const safeW = Math.max(1, sourceWidth);
  const safeH = Math.max(1, sourceHeight);
  const x1 = Math.max(0, Math.min(safeW, bbox[0]));
  const y1 = Math.max(0, Math.min(safeH, bbox[1]));
  const x2 = Math.max(x1, Math.min(safeW, bbox[2]));
  const y2 = Math.max(y1, Math.min(safeH, bbox[3]));
  return {
    x: x1,
    y: y1,
    width: Math.max(1, x2 - x1),
    height: Math.max(1, y2 - y1),
  };
}

export function BoundingBoxOverlay({
  imageUrl,
  alt,
  sourceWidth,
  sourceHeight,
  regions,
  selectedRegionId,
  showBoxes = true,
  onSelectRegion,
  className = "",
}: {
  imageUrl: string;
  alt: string;
  sourceWidth: number;
  sourceHeight: number;
  regions: OverlayRegionBox[];
  selectedRegionId?: string | null;
  showBoxes?: boolean;
  onSelectRegion?: (region: OverlayRegionBox) => void;
  className?: string;
}) {
  const safeW = Math.max(1, sourceWidth);
  const safeH = Math.max(1, sourceHeight);

  return (
    <div
      className={`relative mx-auto flex max-h-[440px] w-full items-center justify-center overflow-hidden rounded-lg border border-[var(--border-subtle)] bg-[#0b0c0e] p-2 ${className}`}
    >
      <div
        className="relative max-h-[420px] max-w-full"
        style={{
          aspectRatio: `${safeW} / ${safeH}`,
        }}
      >
        <img
          src={imageUrl}
          alt={alt}
          className="block h-full w-full rounded object-contain select-none"
        />

        {showBoxes && regions.length > 0 ? (
          <svg
            viewBox={`0 0 ${safeW} ${safeH}`}
            preserveAspectRatio="xMidYMid meet"
            aria-label={`Detected object bounding boxes (${regions.length})`}
            className="absolute inset-0 h-full w-full"
          >
            {regions.map((region) => {
              const box = computeScaledBox(region.bbox_xyxy, safeW, safeH);
              const isSelected = selectedRegionId === region.id;
              const strokeColor = isSelected ? "#5BAF89" : "#A0BBFF";
              const strokeW = Math.max(safeW, safeH) * (isSelected ? 0.006 : 0.0038);
              const labelHeight = Math.max(18, Math.round(safeH * 0.055));
              const fontSize = Math.max(11, Math.round(safeH * 0.032));
              const labelY = box.y > labelHeight + 4 ? box.y - labelHeight - 2 : box.y + 2;
              const labelText =
                region.confidence != null
                  ? `${region.class_label} (${region.confidence.toFixed(2)})`
                  : region.class_label;

              return (
                <g
                  key={region.id}
                  onClick={onSelectRegion ? () => onSelectRegion(region) : undefined}
                  onKeyDown={
                    onSelectRegion
                      ? (ev) => {
                          if (ev.key === "Enter" || ev.key === " ") {
                            ev.preventDefault();
                            onSelectRegion(region);
                          }
                        }
                      : undefined
                  }
                  role={onSelectRegion ? "button" : undefined}
                  tabIndex={onSelectRegion ? 0 : undefined}
                  aria-label={`Select detected region ${labelText}`}
                  className={onSelectRegion ? "cursor-pointer focus:outline-none" : undefined}
                >
                  <rect
                    x={box.x}
                    y={box.y}
                    width={box.width}
                    height={box.height}
                    fill={isSelected ? "rgba(91, 175, 137, 0.16)" : "rgba(160, 187, 255, 0.06)"}
                    stroke={strokeColor}
                    strokeWidth={strokeW}
                    rx={Math.max(2, strokeW)}
                  />
                  <rect
                    x={box.x}
                    y={labelY}
                    width={Math.min(safeW - box.x, Math.max(76, labelText.length * fontSize * 0.62))}
                    height={labelHeight}
                    fill={isSelected ? "#5BAF89" : "#141519"}
                    fillOpacity={0.9}
                    rx={3}
                  />
                  <text
                    x={box.x + fontSize * 0.35}
                    y={labelY + labelHeight * 0.72}
                    fill={isSelected ? "#0B111E" : "#F4F5F7"}
                    fontSize={fontSize}
                    fontFamily="Inter, sans-serif"
                    fontWeight="600"
                  >
                    {labelText}
                  </text>
                </g>
              );
            })}
          </svg>
        ) : null}
      </div>
    </div>
  );
}

