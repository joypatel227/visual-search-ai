"use client";

import * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface StrategyMetricDatum {
  strategy: string;
  hit_rate: number;
  mrr: number;
  ndcg: number;
  map: number;
}

export interface TrainingEpochDatum {
  epoch: number;
  train_eval_loss: number;
  val_loss: number;
  val_mrr: number;
}

function useClientMounted(): boolean {
  return React.useSyncExternalStore(
    () => () => {},
    () => true,
    () => false,
  );
}

export function StrategyComparisonChart({ data }: { data: StrategyMetricDatum[] }) {
  const mounted = useClientMounted();

  if (!mounted || data.length === 0) return null;

  return (
    <div className="h-72 w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 10, right: 16, left: -12, bottom: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
          <XAxis
            dataKey="strategy"
            tick={{ fill: "var(--text-secondary)", fontSize: 11 }}
            interval={0}
            angle={-15}
            textAnchor="end"
          />
          <YAxis
            domain={[0, 1]}
            tick={{ fill: "var(--text-secondary)", fontSize: 11 }}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-strong)",
              borderRadius: "8px",
              fontSize: "12px",
              color: "var(--text-primary)",
            }}
          />
          <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: "11px" }} />
          <Bar dataKey="hit_rate" name="Hit@5" fill="#A0BBFF" radius={[3, 3, 0, 0]} />
          <Bar dataKey="mrr" name="MRR@5" fill="#5BAF89" radius={[3, 3, 0, 0]} />
          <Bar dataKey="ndcg" name="nDCG@5" fill="#D8AD68" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export function TrainingLossChart({ data }: { data: TrainingEpochDatum[] }) {
  const mounted = useClientMounted();

  if (!mounted || data.length === 0) return null;

  return (
    <div className="h-64 w-full min-w-0">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 16, left: -10, bottom: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
          <XAxis
            dataKey="epoch"
            tick={{ fill: "var(--text-secondary)", fontSize: 11 }}
          />
          <YAxis tick={{ fill: "var(--text-secondary)", fontSize: 11 }} />
          <Tooltip
            contentStyle={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-strong)",
              borderRadius: "8px",
              fontSize: "12px",
              color: "var(--text-primary)",
            }}
          />
          <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: "11px" }} />
          <Line
            type="monotone"
            dataKey="train_eval_loss"
            name="Train InfoNCE Loss"
            stroke="#A0BBFF"
            strokeWidth={2}
            dot={{ r: 3 }}
          />
          <Line
            type="monotone"
            dataKey="val_loss"
            name="Validation Loss"
            stroke="#D8AD68"
            strokeWidth={2}
            dot={{ r: 3 }}
          />
          <Line
            type="monotone"
            dataKey="val_mrr"
            name="Validation MRR@5"
            stroke="#5BAF89"
            strokeWidth={2}
            dot={{ r: 3 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

