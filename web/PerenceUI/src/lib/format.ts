import type { LogEntry } from "./types";

export type SeverityTone = "ok" | "warn" | "bad" | "neutral";

const GIB = 1024 * 1024 * 1024;
const MIB = 1024 * 1024;

export function formatGiB(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0.0 GiB";
  return `${(bytes / GIB).toFixed(1)} GiB`;
}

export function formatMiB(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "0.0 MiB";
  return `${(bytes / MIB).toFixed(1)} MiB`;
}

export function formatTimeShort(tsMs: number): string {
  const d = new Date(tsMs);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  const ms = String(d.getMilliseconds()).padStart(3, "0");
  return `${hh}:${mm}:${ss}.${ms}`;
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "0s";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const secs = ms / 1000;
  if (secs < 60) return `${secs.toFixed(1)}s`;
  const mins = Math.floor(secs / 60);
  const rem = Math.round(secs % 60);
  return `${mins}m ${rem}s`;
}

export function classifyThrottle(reasons: string[]): { tone: SeverityTone; label: string } {
  const clean = reasons.filter((r) => r && r !== "None");
  if (clean.length === 0) {
    return { tone: "ok", label: "No throttle" };
  }
  const nonIdle = clean.filter((r) => r !== "GpuIdle" && r !== "ApplicationsClocksSetting");
  if (nonIdle.length === 0) {
    return { tone: "neutral", label: clean.join(", ") };
  }
  const hasCritical = nonIdle.some(
    (r) => r.includes("Thermal") || r.includes("HwSlowdown") || r.includes("PowerBrake"),
  );
  return {
    tone: hasCritical ? "bad" : "warn",
    label: nonIdle.join(", "),
  };
}

export function classifyTemp(tempC: number): SeverityTone {
  if (tempC >= 85) return "bad";
  if (tempC >= 75) return "warn";
  return "ok";
}

export function classifyPressure(pct: number): SeverityTone {
  if (pct >= 90) return "bad";
  if (pct >= 75) return "warn";
  return "ok";
}

const FIELD_OP_RE = /^([a-zA-Z0-9_.-]+)(>=|<=|!=|>|<|=)(.+)$/;

export function matchesLogQuery(entry: LogEntry, query: string): boolean {
  const trimmed = query.trim();
  if (!trimmed) return true;

  const tokens = trimmed.split(/\s+/);
  for (const tok of tokens) {
    // Regex token: /pattern/
    if (tok.length >= 2 && tok.startsWith("/") && tok.endsWith("/")) {
      const pattern = tok.slice(1, -1);
      try {
        const re = new RegExp(pattern, "i");
        if (!re.test(entry.raw) && !re.test(entry.component) && !re.test(entry.message)) {
          return false;
        }
      } catch {
        return false;
      }
      continue;
    }

    // Structured field predicate: key>500, key=val, etc.
    const match = FIELD_OP_RE.exec(tok);
    if (match) {
      const [, key, op, rawTarget] = match;
      const val = entry.fields[key];
      if (val === undefined || val === null) {
        return false;
      }
      const numTarget = Number(rawTarget);
      if (typeof val === "number" && !Number.isNaN(numTarget)) {
        if (op === ">" && !(val > numTarget)) return false;
        if (op === ">=" && !(val >= numTarget)) return false;
        if (op === "<" && !(val < numTarget)) return false;
        if (op === "<=" && !(val <= numTarget)) return false;
        if (op === "=" && !(val === numTarget)) return false;
        if (op === "!=" && !(val !== numTarget)) return false;
        continue;
      }
      const strVal = String(val).toLowerCase();
      const strTarget = rawTarget.toLowerCase();
      if (op === "=" && strVal !== strTarget) return false;
      if (op === "!=" && strVal === strTarget) return false;
      if (op !== "=" && op !== "!=") return false;
      continue;
    }

    // Plain substring search
    const needle = tok.toLowerCase();
    const haystack = `${entry.raw} ${entry.component} ${entry.source} ${entry.level}`.toLowerCase();
    if (!haystack.includes(needle)) {
      return false;
    }
  }
  return true;
}

export function isLowerBetterMetric(name: string): boolean {
  const n = name.toLowerCase();
  return (
    n.includes("_ms") ||
    n.includes("latency") ||
    n.includes("ttft") ||
    n.includes("tpot") ||
    n.includes("temp") ||
    n.includes("power") ||
    n.includes("throttle") ||
    n.includes("error") ||
    n.includes("fault")
  );
}
