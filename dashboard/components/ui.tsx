import type { ReactNode } from "react";

export function Section({
  id,
  kicker,
  title,
  lede,
  children,
  className = "",
}: {
  id?: string;
  kicker?: string;
  title: string;
  lede?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section id={id} className={`section ${className}`.trim()}>
      <header className="section-head">
        {kicker ? <p className="kicker">{kicker}</p> : null}
        <h2>{title}</h2>
        {lede ? <div className="lede">{lede}</div> : null}
      </header>
      {children}
    </section>
  );
}

export function Stat({
  label,
  value,
  hint,
  tone = "default",
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: "default" | "hot" | "cool" | "gold";
}) {
  return (
    <div className={`stat stat-${tone}`}>
      <p className="stat-label">{label}</p>
      <p className="stat-value">{value}</p>
      {hint ? <p className="stat-hint">{hint}</p> : null}
    </div>
  );
}

export function Pill({
  children,
  tone = "neutral",
}: {
  children: ReactNode;
  tone?: "neutral" | "good" | "bad" | "warn";
}) {
  return <span className={`pill pill-${tone}`}>{children}</span>;
}

export function Bar({
  value,
  max,
  tone = "red",
  height = 8,
}: {
  value: number;
  max: number;
  tone?: "red" | "teal" | "gold" | "muted";
  height?: number;
}) {
  const width = max === 0 ? 0 : Math.max(0, Math.min(1, value / max)) * 100;
  return (
    <span className="bar" style={{ height }}>
      <span className={`bar-fill bar-${tone}`} style={{ width: `${width}%` }} />
    </span>
  );
}
