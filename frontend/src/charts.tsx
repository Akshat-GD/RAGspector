import { useMemo, useRef, useState } from "react";
import { POLICIES, type Curve } from "./api";

/** Fault-discovery curves: one 2px line per policy, a 10-90% band, a legend,
 *  direct labels at the line ends, and a crosshair tooltip on hover. One axis. */
export function DiscoveryChart({ curves, budget }: { curves: Record<string, Curve>; budget: number }) {
  const W = 760, H = 340, left = 44, right = 150, top = 14, bottom = 38;
  const wrap = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<number | null>(null);
  const policies = POLICIES.filter((p) => curves[p]);

  const { x, y, yTicks, labelY } = useMemo(() => {
    const maxY = Math.max(1, ...policies.flatMap((p) => curves[p].high));
    const step = maxY <= 5 ? 1 : maxY <= 12 ? 2 : maxY <= 30 ? 5 : 10;
    const top_ = Math.ceil(maxY / step) * step;
    const x = (t: number) => left + ((t - 1) / Math.max(1, budget - 1)) * (W - left - right);
    const y = (v: number) => H - bottom - (v / top_) * (H - top - bottom);
    const yTicks = Array.from({ length: Math.floor(top_ / step) + 1 }, (_, i) => i * step);
    // Spread the end labels so they never overlap (minimum 15px apart).
    const ends = policies.map((p) => ({ p, py: y(curves[p].mean[curves[p].mean.length - 1]) })).sort((a, b) => a.py - b.py);
    const labelY: Record<string, number> = {};
    let previous = -Infinity;
    for (const end of ends) {
      const placed = Math.max(end.py, previous + 15);
      labelY[end.p] = placed;
      previous = placed;
    }
    return { x, y, yTicks, labelY };
  }, [curves, budget, policies]);

  const path = (values: number[]) => values.map((v, i) => `${i === 0 ? "M" : "L"}${x(i + 1).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const band = (c: Curve) =>
    `${c.high.map((v, i) => `${i === 0 ? "M" : "L"}${x(i + 1).toFixed(1)},${y(v).toFixed(1)}`).join(" ")} ` +
    `${c.low.map((_v, i) => `L${x(c.low.length - i).toFixed(1)},${y(c.low[c.low.length - 1 - i]).toFixed(1)}`).join(" ")} Z`;

  const onMove = (event: React.MouseEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * W;
    const t = Math.round(((px - left) / (W - left - right)) * (budget - 1)) + 1;
    setHover(t >= 1 && t <= budget ? t : null);
  };
  const xTicks = Array.from(new Set([1, ...Array.from({ length: 4 }, (_, i) => Math.round(((i + 1) * budget) / 4))]));

  return (
    <div className="chart" ref={wrap}>
      <div className="legend">
        {policies.map((p) => (
          <span key={p}><i style={{ background: `var(--series-${p})` }} />{p}</span>
        ))}
        <span>band: 10th–90th percentile over seeds</span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" onMouseMove={onMove} onMouseLeave={() => setHover(null)}
           aria-label={`Distinct certified failure signatures found by each policy over ${budget} valid tests`}>
        {yTicks.map((v) => (
          <g key={v}>
            <line className="grid" x1={left} x2={W - right} y1={y(v)} y2={y(v)} />
            <text className="axis" x={left - 8} y={y(v) + 4} textAnchor="end">{v}</text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} className="axis" x={x(t)} y={H - bottom + 16} textAnchor="middle">{t}</text>
        ))}
        <text className="axis" x={(left + W - right) / 2} y={H - 4} textAnchor="middle">Valid tests executed</text>
        {policies.map((p) => (
          <path key={`band-${p}`} d={band(curves[p])} fill={`var(--series-${p})`} opacity={0.1} />
        ))}
        {policies.map((p) => {
          const mean = curves[p].mean;
          const last = mean[mean.length - 1];
          return (
            <g key={p}>
              <path d={path(mean)} fill="none" stroke={`var(--series-${p})`} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
              <circle cx={x(mean.length)} cy={y(last)} r={4.5} fill={`var(--series-${p})`} stroke="var(--panel)" strokeWidth={2} />
              <text className="end-label" x={x(mean.length) + 10} y={labelY[p] + 4}>{p} {last.toFixed(1)}</text>
            </g>
          );
        })}
        {hover !== null && (
          <g>
            <line x1={x(hover)} x2={x(hover)} y1={top} y2={H - bottom} stroke="var(--muted)" strokeWidth={1} />
            {policies.map((p) => (
              <circle key={p} cx={x(hover)} cy={y(curves[p].mean[hover - 1] ?? 0)} r={4} fill={`var(--series-${p})`} stroke="var(--panel)" strokeWidth={2} />
            ))}
          </g>
        )}
      </svg>
      {hover !== null && (
        <div className="tooltip" style={{ left: `${Math.min(72, (x(hover) / W) * 100 + 2)}%`, top: 48 }}>
          <b>After {hover} valid tests</b>
          {policies.map((p) => (
            <div key={p}><i style={{ background: `var(--series-${p})` }} />{p}: {(curves[p].mean[hover - 1] ?? 0).toFixed(2)} signatures</div>
          ))}
        </div>
      )}
    </div>
  );
}

const STATUS: Record<string, [string, string]> = {
  High: ["good", "✓"],
  Medium: ["warning", "!"],
  Low: ["critical", "✕"],
  "Insufficient evidence": ["none", "?"],
};

export function LabelChip({ label }: { label: string }) {
  const [cls, icon] = STATUS[label] ?? ["none", "?"];
  return <span className={`chip ${cls}`}><em>{icon}</em>{label}</span>;
}

/** Posterior-mean robustness (bar) with its 95% credible interval (bracket). */
export function Meter({ mean, low, high, title }: { mean: number; low: number; high: number; title: string }) {
  return (
    <div className="meter" role="img" aria-label={title} title={title}>
      <i style={{ width: `${(mean * 100).toFixed(1)}%` }} />
      <u style={{ left: `${(low * 100).toFixed(1)}%`, width: `${Math.max(0.5, (high - low) * 100).toFixed(1)}%` }} />
    </div>
  );
}
