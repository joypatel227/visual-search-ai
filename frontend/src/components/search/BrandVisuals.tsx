"use client";

import * as React from "react";
import { motion } from "motion/react";
import type { SearchModeLiteral } from "@/types/api";

export function HeroVisualOrb() {
  return (
    <motion.div
      aria-hidden="true"
      initial={{ opacity: 0, scale: 0.92 }}
      animate={{ opacity: 1, scale: 1, y: [0, -4, 0] }}
      transition={{
        opacity: { duration: 0.45, ease: [0.22, 1, 0.36, 1] },
        scale: { duration: 0.45, ease: [0.22, 1, 0.36, 1] },
        y: { duration: 6, repeat: Infinity, ease: "easeInOut" },
      }}
      className="relative mx-auto flex h-16 w-16 items-center justify-center"
    >
      <div
        className="absolute inset-0 rounded-full blur-xl opacity-55"
        style={{
          background:
            "radial-gradient(circle at 35% 30%, rgba(124, 156, 255, 0.55), rgba(192, 168, 255, 0.35) 55%, transparent 75%)",
        }}
      />
      <svg viewBox="0 0 80 80" className="relative h-16 w-16 drop-shadow-sm" fill="none">
        <defs>
          <radialGradient id="orbShell" cx="32%" cy="28%" r="72%">
            <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.96" />
            <stop offset="38%" stopColor="#DCE6FF" stopOpacity="0.9" />
            <stop offset="72%" stopColor="#B8C8FF" stopOpacity="0.88" />
            <stop offset="100%" stopColor="#8DA6F8" stopOpacity="0.95" />
          </radialGradient>
          <linearGradient id="orbRibbon" x1="16" y1="18" x2="64" y2="62" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#2E5BE0" stopOpacity="0.85" />
            <stop offset="52%" stopColor="#7C6BF2" stopOpacity="0.72" />
            <stop offset="100%" stopColor="#35A482" stopOpacity="0.8" />
          </linearGradient>
        </defs>
        <circle cx="40" cy="40" r="28" fill="url(#orbShell)" stroke="rgba(255,255,255,0.75)" strokeWidth="1.2" />
        <path
          d="M19 42C24 27 40 21 55 29C61 32 63 40 59 48C53 58 35 61 24 53C19 49 17 46 19 42Z"
          stroke="url(#orbRibbon)"
          strokeWidth="2.4"
          strokeLinecap="round"
        />
        <path
          d="M27 25C38 22 52 29 53 43C54 53 43 61 31 57"
          stroke="rgba(255,255,255,0.85)"
          strokeWidth="1.5"
          strokeLinecap="round"
        />
        <circle cx="40" cy="40" r="7.5" fill="rgba(20, 22, 27, 0.85)" />
        <circle cx="38" cy="38" r="2.2" fill="#FFFFFF" fillOpacity="0.9" />
      </svg>
    </motion.div>
  );
}

export function ModeGraphic({ mode, active }: { mode: SearchModeLiteral; active: boolean }) {
  const stroke = active ? "var(--accent)" : "var(--text-secondary)";
  const muted = active ? "var(--accent)" : "var(--text-muted)";

  switch (mode) {
    case "auto":
      return (
        <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none" aria-hidden="true">
          <rect x="3" y="3" width="22" height="22" rx="7" fill="var(--accent-muted)" />
          <path
            d="M14 6.5L15.9 12.1L21.5 14L15.9 15.9L14 21.5L12.1 15.9L6.5 14L12.1 12.1L14 6.5Z"
            stroke={stroke}
            strokeWidth="1.6"
            strokeLinejoin="round"
          />
        </svg>
      );
    case "semantic":
      return (
        <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none" aria-hidden="true">
          <circle cx="12" cy="14" r="6.5" stroke={stroke} strokeWidth="1.6" />
          <circle cx="16.5" cy="14" r="6.5" stroke={muted} strokeWidth="1.4" strokeDasharray="2.5 2" />
          <circle cx="14.2" cy="14" r="2" fill={stroke} />
        </svg>
      );
    case "lexical":
      return (
        <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none" aria-hidden="true">
          <rect x="4" y="6" width="20" height="16" rx="4" stroke={stroke} strokeWidth="1.5" />
          <path d="M9 17L11.8 10L14.6 17M9.8 15H13.8" stroke={stroke} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
          <path d="M18.5 10.5V17.5" stroke={muted} strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      );
    case "hybrid":
      return (
        <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none" aria-hidden="true">
          <rect x="4.5" y="5.5" width="11" height="11" rx="3" stroke={stroke} strokeWidth="1.5" />
          <rect x="12.5" y="11.5" width="11" height="11" rx="3" fill="var(--bg-surface)" stroke={muted} strokeWidth="1.5" />
          <circle cx="14" cy="14" r="2" fill={stroke} />
        </svg>
      );
    case "object":
      return (
        <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none" aria-hidden="true">
          <path d="M5 9V6.5C5 5.67 5.67 5 6.5 5H9" stroke={stroke} strokeWidth="1.6" strokeLinecap="round" />
          <path d="M19 5H21.5C22.33 5 23 5.67 23 6.5V9" stroke={stroke} strokeWidth="1.6" strokeLinecap="round" />
          <path d="M23 19V21.5C23 22.33 22.33 23 21.5 23H19" stroke={stroke} strokeWidth="1.6" strokeLinecap="round" />
          <path d="M9 23H6.5C5.67 23 5 22.33 5 21.5V19" stroke={stroke} strokeWidth="1.6" strokeLinecap="round" />
          <rect x="9.5" y="9.5" width="9" height="9" rx="2.5" fill="var(--accent-muted)" stroke={stroke} strokeWidth="1.4" />
        </svg>
      );
    case "compositional":
      return (
        <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none" aria-hidden="true">
          <rect x="4" y="6" width="13" height="13" rx="3" stroke={stroke} strokeWidth="1.5" />
          <circle cx="8.5" cy="10.5" r="1.5" fill={stroke} />
          <path d="M6 16.5L9.5 13L12.5 15.5L15 13.5" stroke={stroke} strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
          <circle cx="20.5" cy="18.5" r="4.5" fill="var(--bg-surface)" stroke={stroke} strokeWidth="1.5" />
          <path d="M20.5 16.5V20.5M18.5 18.5H22.5" stroke={stroke} strokeWidth="1.4" strokeLinecap="round" />
        </svg>
      );
    case "spatial":
      return (
        <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none" aria-hidden="true">
          <rect x="4" y="9" width="7.5" height="10" rx="2" stroke={stroke} strokeWidth="1.5" />
          <rect x="16.5" y="9" width="7.5" height="10" rx="2" fill="var(--accent-muted)" stroke={stroke} strokeWidth="1.5" />
          <path d="M12.5 14H15.5M14.3 12.5L15.8 14L14.3 15.5" stroke={stroke} strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "video":
      return (
        <svg viewBox="0 0 28 28" className="h-6 w-6" fill="none" aria-hidden="true">
          <rect x="4" y="6.5" width="20" height="15" rx="3.5" stroke={stroke} strokeWidth="1.5" />
          <path d="M12 11.2L17.2 14L12 16.8V11.2Z" fill={stroke} />
        </svg>
      );
  }
}

export function DomainGraphic({ domain }: { domain: string }) {
  switch (domain) {
    case "image":
      return (
        <svg viewBox="0 0 36 36" className="h-9 w-9" fill="none" aria-hidden="true">
          <rect x="4" y="4" width="28" height="28" rx="9" fill="rgba(46, 91, 224, 0.1)" />
          <rect x="10" y="11" width="16" height="14" rx="3" stroke="#2E5BE0" strokeWidth="1.6" />
          <circle cx="15" cy="16" r="1.6" fill="#2E5BE0" />
          <path d="M12 22.5L16.5 18L20 21L22.5 18.8L24.5 22.5" stroke="#2E5BE0" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "region":
      return (
        <svg viewBox="0 0 36 36" className="h-9 w-9" fill="none" aria-hidden="true">
          <rect x="4" y="4" width="28" height="28" rx="9" fill="rgba(27, 124, 84, 0.11)" />
          <path d="M10 14V11.5C10 10.67 10.67 10 11.5 10H14" stroke="#1B7C54" strokeWidth="1.7" strokeLinecap="round" />
          <path d="M22 10H24.5C25.33 10 26 10.67 26 11.5V14" stroke="#1B7C54" strokeWidth="1.7" strokeLinecap="round" />
          <path d="M26 22V24.5C26 25.33 25.33 26 24.5 26H22" stroke="#1B7C54" strokeWidth="1.7" strokeLinecap="round" />
          <path d="M14 26H11.5C10.67 26 10 25.33 10 24.5V22" stroke="#1B7C54" strokeWidth="1.7" strokeLinecap="round" />
          <rect x="14" y="14" width="8" height="8" rx="2" fill="rgba(27, 124, 84, 0.2)" stroke="#1B7C54" strokeWidth="1.4" />
        </svg>
      );
    case "video_frame":
      return (
        <svg viewBox="0 0 36 36" className="h-9 w-9" fill="none" aria-hidden="true">
          <rect x="4" y="4" width="28" height="28" rx="9" fill="rgba(124, 107, 242, 0.11)" />
          <rect x="9.5" y="11" width="17" height="14" rx="3" stroke="#6D5CE7" strokeWidth="1.6" />
          <path d="M16 15L21 18L16 21V15Z" fill="#6D5CE7" />
        </svg>
      );
    default:
      return (
        <svg viewBox="0 0 36 36" className="h-9 w-9" fill="none" aria-hidden="true">
          <rect x="4" y="4" width="28" height="28" rx="9" fill="rgba(161, 102, 14, 0.11)" />
          <rect x="9" y="13" width="6" height="10" rx="2" stroke="#A1660E" strokeWidth="1.5" />
          <rect x="17" y="11" width="10" height="14" rx="2.5" fill="rgba(161, 102, 14, 0.16)" stroke="#A1660E" strokeWidth="1.5" />
        </svg>
      );
  }
}

