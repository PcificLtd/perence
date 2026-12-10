import type { GpmMetrics, LogEntry, RunComparison, ShmEngineMetrics, TelemetryFrame } from "./types";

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

export type NvmlWorkloadPhase = "idle" | "decode" | "prefill" | "standard";

export function classifyBottleneck(
  smUtilPct: number,
  memCtrlUtilPct: number,
): { tone: SeverityTone; label: string } {
  if (smUtilPct < 15 && memCtrlUtilPct < 15) {
    return { tone: "neutral", label: "Idle" };
  }
  if (smUtilPct >= 85 && memCtrlUtilPct >= 60) {
    return { tone: "ok", label: "Balanced / saturated" };
  }
  if (memCtrlUtilPct >= smUtilPct + 10 || (memCtrlUtilPct >= 60 && smUtilPct < 85)) {
    return { tone: "ok", label: "Memory-BW bound" };
  }
  if (smUtilPct >= 85 && memCtrlUtilPct < 55) {
    return { tone: "warn", label: "Compute-bound" };
  }
  return { tone: "neutral", label: "Mixed / launch" };
}

export function inferNvmlPhase(smUtilPct: number, memCtrlUtilPct: number): NvmlWorkloadPhase {
  if (smUtilPct < 15 && memCtrlUtilPct < 15) {
    return "idle";
  }
  if (memCtrlUtilPct >= 45) {
    return "decode";
  }
  if (smUtilPct >= 70 && memCtrlUtilPct < 45) {
    return "prefill";
  }
  return "standard";
}

export interface PowerRegimeInput {
  powerW: number;
  powerLimitW: number | null;
  smUtilPct: number;
  memCtrlUtilPct: number;
  throttleMask: number;
  activeBatch: number;
  decodeTokPerS: number;
  recentPowerW: number[];
}

export interface PowerRegimeStatus {
  tone: SeverityTone;
  label: string;
  detail: string;
  powerPct: number;
  peakRecentPowerW: number;
  powerDropPct: number;
  tokPerW: number;
  isStarved: boolean;
}

export function classifyPowerRegime(input: PowerRegimeInput): PowerRegimeStatus {
  const limit = input.powerLimitW && input.powerLimitW > 0 ? input.powerLimitW : 0;
  const powerPct = limit > 0 ? Math.min(100, (input.powerW / limit) * 100) : 0;
  const peakRecentPowerW = input.recentPowerW.reduce((m, w) => (w > m ? w : m), input.powerW);
  const powerDropPct =
    peakRecentPowerW > 1 ? Math.max(0, ((peakRecentPowerW - input.powerW) / peakRecentPowerW) * 100) : 0;
  const tokPerW = input.powerW > 1 && input.decodeTokPerS > 0 ? input.decodeTokPerS / input.powerW : 0;

  if (input.throttleMask !== 0) {
    return {
      tone: "bad",
      label: "Thermal / Power Throttle",
      detail: `Hardware throttle active at ${input.powerW.toFixed(0)} W`,
      powerPct,
      peakRecentPowerW,
      powerDropPct,
      tokPerW,
      isStarved: false,
    };
  }

  const active = input.activeBatch > 0 || input.smUtilPct >= 15 || input.memCtrlUtilPct >= 15;
  if (!active) {
    return {
      tone: "neutral",
      label: "Idle",
      detail: limit > 0 ? `${input.powerW.toFixed(0)} / ${limit.toFixed(0)} W standby` : "Idle",
      powerPct,
      peakRecentPowerW,
      powerDropPct,
      tokPerW,
      isStarved: false,
    };
  }

  const recentTail = input.recentPowerW.slice(-4);
  const sustainedLowPowerHighBatch =
    limit > 0 &&
    input.activeBatch >= 16 &&
    recentTail.length >= 4 &&
    recentTail.every((w) => w < limit * 0.45) &&
    input.memCtrlUtilPct < 45;

  if (sustainedLowPowerHighBatch) {
    return {
      tone: "warn",
      label: "Under-utilized TDP",
      detail: `Sustained ${powerPct.toFixed(0)}% TDP at B=${input.activeBatch} · check batching / M16 BW`,
      powerPct,
      peakRecentPowerW,
      powerDropPct,
      tokPerW,
      isStarved: true,
    };
  }

  if (powerPct >= 70 && input.smUtilPct >= 85) {
    return {
      tone: "ok",
      label: "Compute-Saturated",
      detail: `${powerPct.toFixed(0)}% of ${limit.toFixed(0)} W cap · Tensor Cores fed`,
      powerPct,
      peakRecentPowerW,
      powerDropPct,
      tokPerW,
      isStarved: false,
    };
  }

  if (input.memCtrlUtilPct >= 55) {
    return {
      tone: "ok",
      label: "Memory-Bus Bound",
      detail: `${input.memCtrlUtilPct.toFixed(0)}% mem ctrl · ${powerPct.toFixed(0)}% TDP`,
      powerPct,
      peakRecentPowerW,
      powerDropPct,
      tokPerW,
      isStarved: false,
    };
  }

  return {
    tone: "neutral",
    label: "Nominal",
    detail: limit > 0 ? `${powerPct.toFixed(0)}% of ${limit.toFixed(0)} W cap` : `${input.powerW.toFixed(0)} W`,
    powerPct,
    peakRecentPowerW,
    powerDropPct,
    tokPerW,
    isStarved: false,
  };
}

export interface CudaGraphHealthInput {
  shm: ShmEngineMetrics | null;
  activeBatch: number;
  decodeStepMs: number;
}

export interface CudaGraphHealthStatus {
  tone: SeverityTone;
  label: string;
  detail: string;
  hitPct: number | null;
  breaks: number;
  recaptures: number;
  reason: string;
  hasHwCounters: boolean;
}

export function classifyCudaGraphHealth(input: CudaGraphHealthInput): CudaGraphHealthStatus {
  const shm = input.shm;
  if (shm && (shm.cuda_graph_hits !== undefined || shm.cuda_graph_breaks !== undefined)) {
    const hits = Math.max(0, shm.cuda_graph_hits ?? 0);
    const breaks = Math.max(0, shm.cuda_graph_breaks ?? 0);
    const recaptures = Math.max(0, shm.cuda_graph_recaptures ?? 0);
    const total = hits + breaks;
    const hitPct = total > 0 ? (hits / total) * 100 : 100;
    const reason = shm.cuda_graph_break_reason?.trim() || "none";
    const hasBreak = breaks > 0 && (hitPct < 98 || reason !== "none");
    const tone: SeverityTone =
      total === 0 ? "neutral" : hitPct < 95 ? "bad" : hasBreak ? "warn" : "ok";
    const label =
      total === 0
        ? "Graphs ready"
        : hitPct < 95
          ? `Graph Break · ${hitPct.toFixed(1)}% hit`
          : hasBreak
            ? `Minor Breaks · ${hitPct.toFixed(1)}%`
            : `Graphed · ${hitPct.toFixed(1)}%`;
    const detail =
      breaks > 0
        ? `${breaks} eager (${reason})${recaptures > 0 ? ` · ${recaptures} recaptures` : ""}`
        : `${hits.toLocaleString()} graphed · 0 breaks`;
    return {
      tone,
      label,
      detail,
      hitPct,
      breaks,
      recaptures,
      reason,
      hasHwCounters: true,
    };
  }

  return {
    tone: "neutral",
    label: "Awaiting SHM counters",
    detail:
      input.activeBatch > 0 || input.decodeStepMs > 0
        ? "Engine SHM v2 graph counters not wired yet"
        : "Idle",
    hitPct: null,
    breaks: 0,
    recaptures: 0,
    reason: "none",
    hasHwCounters: false,
  };
}

export function formatSmCellMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "--";
  if (ms < 10) return ms.toFixed(1);
  return String(Math.round(ms));
}

export interface SmTimelinePoint {
  tsMs: number;
  totalSms: number;
  decodeSms: number;
  prefillSms: number;
  standardSms: number;
  activeSms: number;
  wastedSms: number;
  memUtilPct: number;
  jobActive: boolean;
  jobLabel: string;
}

export interface SmWasteSummary {
  activeSamples: number;
  avgActiveSms: number;
  avgWastedSms: number;
  peakActiveSms: number;
  wastedPct: number;
}

export function computeSmTimelinePoint(frame: TelemetryFrame, totalSms: number): SmTimelinePoint {
  const cap = Math.max(1, totalSms);
  const shm = frame.shm;
  const procs = frame.gpu.processes;
  const activeBatch = shm?.active_batch ?? 0;
  const hasProc = procs.length > 0;
  const smUtil = frame.gpu.available ? frame.gpu.sm_util_pct : frame.cpu.total_util_pct;
  const memUtil = frame.gpu.mem_ctrl_util_pct;
  const hasGreenSplit = Boolean(shm && (shm.decode_sms ?? 0) > 0 && (shm.prefill_sms ?? 0) > 0);
  const jobActive = activeBatch > 0 || hasGreenSplit || (hasProc && smUtil >= 5) || smUtil >= 15;

  let decodeSms = 0;
  let prefillSms = 0;
  let standardSms = 0;

  if (hasGreenSplit && shm) {
    decodeSms = Math.min(cap, shm.decode_sms ?? 0);
    prefillSms = Math.min(cap - decodeSms, shm.prefill_sms ?? 0);
  } else {
    const active = Math.round((Math.max(0, Math.min(100, smUtil)) / 100) * cap);
    const phase = inferNvmlPhase(smUtil, memUtil);
    if (phase === "decode") {
      decodeSms = active;
    } else if (phase === "prefill") {
      prefillSms = active;
    } else if (phase === "standard") {
      standardSms = active;
    } else if (jobActive && active > 0) {
      standardSms = active;
    }
  }

  const activeSms = Math.min(cap, decodeSms + prefillSms + standardSms);
  const wastedSms = jobActive ? Math.max(0, cap - activeSms) : 0;
  const jobLabel = shm
    ? `${shm.engine}${activeBatch > 0 ? ` (B=${activeBatch})` : ""}`
    : hasProc
      ? procs[0].name
      : jobActive
        ? "GPU work"
        : "Idle";

  return {
    tsMs: frame.ts_ms,
    totalSms: cap,
    decodeSms,
    prefillSms,
    standardSms,
    activeSms,
    wastedSms,
    memUtilPct: memUtil,
    jobActive,
    jobLabel,
  };
}

export function summarizeSmWaste(points: SmTimelinePoint[], totalSms: number): SmWasteSummary {
  const cap = Math.max(1, totalSms);
  const active = points.filter((p) => p.jobActive);
  if (active.length === 0) {
    return {
      activeSamples: 0,
      avgActiveSms: 0,
      avgWastedSms: 0,
      peakActiveSms: 0,
      wastedPct: 0,
    };
  }
  let sumActive = 0;
  let sumWasted = 0;
  let peakActiveSms = 0;
  for (const p of active) {
    sumActive += p.activeSms;
    sumWasted += p.wastedSms;
    if (p.activeSms > peakActiveSms) peakActiveSms = p.activeSms;
  }
  const avgActiveSms = sumActive / active.length;
  const avgWastedSms = sumWasted / active.length;
  return {
    activeSamples: active.length,
    avgActiveSms,
    avgWastedSms,
    peakActiveSms,
    wastedPct: (avgWastedSms / cap) * 100,
  };
}

export interface VramSegments {
  weightsBytes: number;
  gdnSpecBytes: number;
  kvBytes: number;
  freeBytes: number;
  totalBytes: number;
}

const FP8_KV_PAGE_BYTES = 166_400; // 10 full-attn layers * 16 tok * 1040 B/layer-tok

export function computeVramSegments(
  vramUsedBytes: number,
  vramTotalBytes: number,
  shm: ShmEngineMetrics | null,
): VramSegments {
  const total = Math.max(1, vramTotalBytes);
  const used = Math.max(0, Math.min(total, vramUsedBytes));
  const freeBytes = Math.max(0, total - used);
  if (!shm) {
    return {
      weightsBytes: used,
      gdnSpecBytes: 0,
      kvBytes: 0,
      freeBytes,
      totalBytes: total,
    };
  }
  const kvBytes = Math.min(used, Math.max(0, shm.kv_used_pages) * FP8_KV_PAGE_BYTES);
  const gdnSpecRaw = Math.max(0, (shm.gdn_slab_mib + shm.spec_slab_mib) * MIB);
  const gdnSpecBytes = Math.min(Math.max(0, used - kvBytes), gdnSpecRaw);
  const weightsBytes = Math.max(0, used - kvBytes - gdnSpecBytes);
  return {
    weightsBytes,
    gdnSpecBytes,
    kvBytes,
    freeBytes,
    totalBytes: total,
  };
}

export interface DflashSummary {
  rounds: number;
  meanEmit: number;
  maxAccepted: number;
}

export function summarizeDflashHistogram(hist: number[]): DflashSummary {
  let rounds = 0;
  let totalEmitted = 0;
  let maxAccepted = 0;
  for (let i = 0; i < hist.length; i++) {
    const count = Math.max(0, hist[i] || 0);
    if (count > 0) {
      rounds += count;
      totalEmitted += count * i;
      maxAccepted = i;
    }
  }
  return {
    rounds,
    meanEmit: rounds > 0 ? totalEmitted / rounds : 0,
    maxAccepted,
  };
}

export interface SmXrayProfile {
  kernelLabel: string;
  provenance: "kernel" | "phase";
  subPartitions: number;
  cudaCores: number;
  tensorCores: number;
  registersTotal: number;
  l1TotalKib: number;
  smemKib: number;
  l1CacheKib: number;
  tensorActive: boolean;
  cudaActive: boolean;
  ldstActive: boolean;
  pipeSummary: string;
}

export function getBlackwellSmXrayProfile(
  activeKernel: string | undefined,
  role: "decode" | "prefill" | "standard" | "idle",
): SmXrayProfile {
  const k = (activeKernel ?? "").trim();
  const kl = k.toLowerCase();
  const base = {
    subPartitions: 4,
    cudaCores: 128,
    tensorCores: 4,
    registersTotal: 65_536,
    l1TotalKib: 128,
  };

  if (role === "idle") {
    return {
      ...base,
      kernelLabel: "Idle",
      provenance: k ? "kernel" : "phase",
      smemKib: 0,
      l1CacheKib: 128,
      tensorActive: false,
      cudaActive: false,
      ldstActive: false,
      pipeSummary: "Warp schedulers parked · 128 KiB L1 available",
    };
  }

  if (kl.includes("moe") && (kl.includes("w4a4") || kl.includes("tma"))) {
    return {
      ...base,
      kernelLabel: k,
      provenance: "kernel",
      smemKib: 16,
      l1CacheKib: 112,
      tensorActive: true,
      cudaActive: true,
      ldstActive: true,
      pipeSummary: "Gen-5 FP4 Tensor Core (m16n8k64) · 1D TMA / streaming loads · SwiGLU",
    };
  }
  if (kl.includes("flash") || kl.includes("attn") || kl.includes("qsa")) {
    return {
      ...base,
      kernelLabel: k,
      provenance: "kernel",
      smemKib: 29,
      l1CacheKib: 99,
      tensorActive: true,
      cudaActive: true,
      ldstActive: true,
      pipeSummary: "FP8 Tensor Core (m16n8k32) · Softmax SFU · Paged KV loads",
    };
  }
  if (kl.includes("gdn") || kl.includes("recur") || kl.includes("conv")) {
    return {
      ...base,
      kernelLabel: k,
      provenance: "kernel",
      smemKib: 32,
      l1CacheKib: 96,
      tensorActive: kl.includes("tc") || kl.includes("chunk"),
      cudaActive: true,
      ldstActive: true,
      pipeSummary: "FP32/BF16 CUDA FMA recurrence · L2-pinned SSM state",
    };
  }
  if (kl.includes("lmhead") || kl.includes("gemm") || kl.includes("dflash")) {
    return {
      ...base,
      kernelLabel: k,
      provenance: "kernel",
      smemKib: 24,
      l1CacheKib: 104,
      tensorActive: true,
      cudaActive: false,
      ldstActive: true,
      pipeSummary: "FP4/FP8 Tensor Core GEMM · streaming vocab / draft weights",
    };
  }
  if (k) {
    return {
      ...base,
      kernelLabel: k,
      provenance: "kernel",
      smemKib: 16,
      l1CacheKib: 112,
      tensorActive: role === "prefill",
      cudaActive: true,
      ldstActive: true,
      pipeSummary: "Active CUDA kernel · mixed CUDA/LDST execution",
    };
  }

  if (role === "prefill") {
    return {
      ...base,
      kernelLabel: "Prefill phase (NVML estimate)",
      provenance: "phase",
      smemKib: 28,
      l1CacheKib: 100,
      tensorActive: true,
      cudaActive: true,
      ldstActive: true,
      pipeSummary: "Compute-heavy Tensor Core GEMM / FlashAttention prefill",
    };
  }
  if (role === "decode") {
    return {
      ...base,
      kernelLabel: "Decode phase (NVML estimate)",
      provenance: "phase",
      smemKib: 16,
      l1CacheKib: 112,
      tensorActive: true,
      cudaActive: true,
      ldstActive: true,
      pipeSummary: "Memory-BW-driven weight streaming · LDST + Tensor Core verify",
    };
  }
  return {
    ...base,
    kernelLabel: "Mixed active phase (NVML estimate)",
    provenance: "phase",
    smemKib: 20,
    l1CacheKib: 108,
    tensorActive: true,
    cudaActive: true,
    ldstActive: true,
    pipeSummary: "Shared Tensor Core + CUDA Core execution",
  };
}

export interface HotCpuCore {
  core: number;
  utilPct: number;
  numaNode: number;
}

export function topHotCpuCores(perCoreUtilPct: number[], count = 6): HotCpuCore[] {
  const total = perCoreUtilPct.length;
  if (total === 0 || count <= 0) return [];
  const half = total >= 64 ? Math.ceil(total / 2) : total;
  return perCoreUtilPct
    .map((utilPct, core) => ({
      core,
      utilPct,
      numaNode: core < half ? 0 : 1,
    }))
    .sort((a, b) => b.utilPct - a.utilPct || a.core - b.core)
    .slice(0, count);
}

export function classifyPathContention(
  decodeStepMs: number,
  baselineDecodeMs: number,
  prefillActive: boolean,
  memCtrlUtilPct: number,
): { tone: SeverityTone; label: string; ratio: number } {
  if (!prefillActive) {
    return { tone: "neutral", label: "Single path", ratio: 1 };
  }
  if (decodeStepMs > 0 && baselineDecodeMs > 0) {
    const ratio = decodeStepMs / baselineDecodeMs;
    if (ratio > 1.25) {
      return { tone: "bad", label: `BW+BW collision (${ratio.toFixed(2)}x)`, ratio };
    }
    if (ratio > 1.1) {
      return { tone: "warn", label: `Mild bus sharing (${ratio.toFixed(2)}x)`, ratio };
    }
    return { tone: "ok", label: `Clean overlap (${ratio.toFixed(2)}x)`, ratio };
  }
  if (memCtrlUtilPct >= 85) {
    return { tone: "bad", label: "High bus pressure (collision risk)", ratio: 1.3 };
  }
  if (memCtrlUtilPct >= 65) {
    return { tone: "warn", label: "Shared GDDR7 bus", ratio: 1.12 };
  }
  return { tone: "ok", label: "Clean parallel headroom", ratio: 1.0 };
}

export interface CompletedGenerationEvent {
  logId: number;
  tsMs: number;
  requestId: string;
  promptTokens: number;
  cachedTokens: number;
  completionTokens: number;
  ttftMs: number;
  prefillMs: number;
  prefillTokPerS: number;
  decodeTokPerS: number;
  verifyMs: number;
  rounds: number;
  avgEmit: number;
  finishReason: string;
}

const ANSI_ESCAPE_RE = /\u001b\[[0-9;]*m/g;

export function stripAnsi(input: string): string {
  return input.replace(ANSI_ESCAPE_RE, "");
}

function extractNumericField(raw: string, key: string): number {
  const re = new RegExp(`(?:^|[\\s,=])${key}=(-?\\d+(?:\\.\\d+)?)`);
  const m = re.exec(raw);
  return m ? Number(m[1]) : 0;
}

function extractStringField(raw: string, key: string): string {
  const re = new RegExp(`(?:^|[\\s,=])${key}=(?:"([^"]+)"|([^\\s,]+))`);
  const m = re.exec(raw);
  return m ? (m[1] ?? m[2] ?? "") : "";
}

export function parseCompletedGenerationLog(entry: LogEntry): CompletedGenerationEvent | null {
  const raw = stripAnsi(entry.raw || entry.message);
  if (!raw.includes("completed generation")) return null;
  const promptTokens = extractNumericField(raw, "prompt_tokens");
  const completionTokens = extractNumericField(raw, "completion_tokens");
  if (promptTokens <= 0 && completionTokens <= 0) return null;

  const prefixReused = extractNumericField(raw, "prefix_reused_tokens");
  const sessionReused = extractNumericField(raw, "session_cache_reused_tokens");
  const cachedTokens = Math.min(promptTokens, prefixReused + sessionReused);
  const ttftMs = extractNumericField(raw, "ttft_ms");
  const pfMsRaw = extractNumericField(raw, "pf_ms");
  const prefillMs = pfMsRaw > 0 ? pfMsRaw : ttftMs;
  const uncachedPrompt = Math.max(1, promptTokens - cachedTokens);
  const prefillTokPerS = prefillMs > 0 ? (uncachedPrompt / prefillMs) * 1000 : 0;
  const decodeTokPerS = extractNumericField(raw, "decode_tps");
  const verifyMs = extractNumericField(raw, "verify_ms");
  const rounds = extractNumericField(raw, "rounds");
  const avgEmit = extractNumericField(raw, "avg_emit");
  const requestId = extractStringField(raw, "id") || `req-${entry.id}`;
  const finishReason = extractStringField(raw, "finish_reason") || "stop";

  return {
    logId: entry.id,
    tsMs: entry.ts_ms,
    requestId,
    promptTokens,
    cachedTokens,
    completionTokens,
    ttftMs,
    prefillMs,
    prefillTokPerS,
    decodeTokPerS,
    verifyMs,
    rounds,
    avgEmit,
    finishReason,
  };
}

export interface RecentSmSplit {
  decodeSms: number;
  prefillSms: number;
  ageMs: number;
  live: boolean;
}

export function findRecentSmSplit(
  history: TelemetryFrame[],
  nowMs: number,
  windowMs = 10_000,
): RecentSmSplit | null {
  for (let i = history.length - 1; i >= 0; i--) {
    const f = history[i];
    const dec = f.shm?.decode_sms ?? 0;
    const pf = f.shm?.prefill_sms ?? 0;
    if (dec > 0 && pf > 0) {
      const ageMs = Math.max(0, nowMs - f.ts_ms);
      if (ageMs <= windowMs) {
        return { decodeSms: dec, prefillSms: pf, ageMs, live: ageMs === 0 };
      }
      return null;
    }
  }
  return null;
}

export function formatBenchmarkMarkdown(cmp: RunComparison): string {
  const a = cmp.run_a;
  const b = cmp.run_b;
  const lines: string[] = [
    `### ${a.name} (${a.engine}) vs ${b.name} (${b.engine})`,
    "",
    `| Metric | ${a.name} | ${b.name} | Delta |`,
    `|---|---:|---:|---:|`,
  ];

  for (const m of cmp.metric_diffs) {
    const av = m.a !== null ? m.a.toFixed(2) : "--";
    const bv = m.b !== null ? m.b.toFixed(2) : "--";
    const dv =
      m.delta !== null
        ? `${m.delta > 0 ? "+" : ""}${m.delta.toFixed(2)}${m.pct_change !== null ? ` (${m.pct_change > 0 ? "+" : ""}${m.pct_change.toFixed(1)}%)` : ""}`
        : "--";
    lines.push(`| \`${m.name}\` | ${av} | ${bv} | ${dv} |`);
  }

  const pickTps = (metrics: Record<string, number>): number | null => {
    for (const key of ["c1_tps", "decode_tps", "soak_tps", "c4_tps", "c8_tps"]) {
      if (typeof metrics[key] === "number" && metrics[key] > 0) return metrics[key];
    }
    return null;
  };
  const tpsA = pickTps(a.metrics);
  const tpsB = pickTps(b.metrics);
  const tokWA = tpsA !== null && a.hardware.avg_power_w > 0 ? tpsA / a.hardware.avg_power_w : null;
  const tokWB = tpsB !== null && b.hardware.avg_power_w > 0 ? tpsB / b.hardware.avg_power_w : null;
  const wasteA = Math.max(0, 100 - a.hardware.avg_sm_util_pct);
  const wasteB = Math.max(0, 100 - b.hardware.avg_sm_util_pct);

  lines.push(
    `| Efficiency (tok/W) | ${tokWA !== null ? tokWA.toFixed(2) : "--"} | ${tokWB !== null ? tokWB.toFixed(2) : "--"} | ${tokWA !== null && tokWB !== null ? `${tokWB - tokWA > 0 ? "+" : ""}${(tokWB - tokWA).toFixed(2)}` : "--"} |`,
  );
  lines.push(
    `| Avg wasted SMs (%) | ${wasteA.toFixed(1)}% | ${wasteB.toFixed(1)}% | ${(wasteB - wasteA > 0 ? "+" : "") + (wasteB - wasteA).toFixed(1)}% |`,
  );
  lines.push(
    `| Avg power (W) | ${a.hardware.avg_power_w.toFixed(1)} | ${b.hardware.avg_power_w.toFixed(1)} | ${(b.hardware.avg_power_w - a.hardware.avg_power_w > 0 ? "+" : "") + (b.hardware.avg_power_w - a.hardware.avg_power_w).toFixed(1)} |`,
  );
  return lines.join("\n");
}

export interface MemoryControllerSummary {
  headline: string;
  barPct: number;
  hardwareRef: string;
  provenanceNote: string;
}

export function formatMemoryControllerSummary(input: {
  memCtrlUtilPct: number;
  memoryType: string;
  peakSpecGbps: number;
  measuredCeilingGbps: number;
  gpuAvailable: boolean;
  gpm?: GpmMetrics | null;
}): MemoryControllerSummary {
  const specRounded = Math.round(input.peakSpecGbps);
  const measRounded = Math.round(input.measuredCeilingGbps);
  const fmtInt = (n: number) => n.toLocaleString("en-US");
  const hardwareRef =
    measRounded > 0 && measRounded !== specRounded
      ? `${input.memoryType} · ${fmtInt(measRounded)} GB/s measured (${fmtInt(specRounded)} spec)`
      : `${input.memoryType} · ${fmtInt(specRounded)} GB/s ceiling`;

  if (input.gpuAvailable && input.gpm) {
    const barPct = Math.max(0, Math.min(100, input.gpm.dram_bw_util_pct));
    const gbpsStr = input.gpm.dram_bw_gbps.toLocaleString("en-US", {
      minimumFractionDigits: 1,
      maximumFractionDigits: 1,
    });
    return {
      headline: `${gbpsStr} GB/s (${barPct.toFixed(0)}%)`,
      barPct,
      hardwareRef,
      provenanceNote: "Live NVML GPM hardware DRAM counter",
    };
  }

  const barPct = input.gpuAvailable
    ? Math.max(0, Math.min(100, input.memCtrlUtilPct))
    : 0;

  return {
    headline: input.gpuAvailable ? `${barPct.toFixed(0)}% active` : "--",
    barPct,
    hardwareRef,
    provenanceNote: input.gpuAvailable ? "NVML active time (not GB/s)" : "Unified host bus",
  };
}

export interface SmGridSummary {
  hasRealSmActive: boolean;
  activeSms: number;
  summaryLabel: string;
  poolLabel: string;
}

export function formatSmGridSummary(input: {
  smCount: number;
  nvmlGpuBusyPct: number;
  decodeSms: number;
  prefillSms: number;
  gpuAvailable: boolean;
  gpm?: GpmMetrics | null;
  nvmlPhase?: "decode" | "prefill" | "standard" | "idle";
}): SmGridSummary {
  const smCount = Math.max(1, input.smCount);
  const hasSplit = input.decodeSms > 0 && input.prefillSms > 0;

  if (input.gpuAvailable && input.gpm) {
    const activeSms = Math.round((Math.max(0, Math.min(100, input.gpm.sm_active_pct)) / 100) * smCount);
    const occ = Math.round(Math.max(0, Math.min(100, input.gpm.sm_occupancy_pct)));
    const tc = Math.round(Math.max(0, Math.min(100, input.gpm.tensor_util_pct)));
    const summaryLabel = hasSplit
      ? `GPM · ${activeSms} / ${smCount} SMs · ${occ}% occ · ${tc}% TC (${input.decodeSms}/${input.prefillSms} split)`
      : `GPM · ${activeSms} / ${smCount} SMs · ${occ}% occ · ${tc}% TC`;
    const poolLabel = hasSplit
      ? `Green Context Split · ${input.decodeSms} Decode / ${input.prefillSms} Prefill SMs (${activeSms} active)`
      : activeSms > 0
        ? `Live GPM · ${activeSms} / ${smCount} SMs active (${occ}% warp occupancy)`
        : "Green Context Pool · Idle";
    return { hasRealSmActive: true, activeSms, summaryLabel, poolLabel };
  }

  const busyPct = Math.round(Math.max(0, Math.min(100, input.nvmlGpuBusyPct)));
  const activeSms = Math.round((busyPct / 100) * smCount);

  if (hasSplit) {
    return {
      hasRealSmActive: false,
      activeSms,
      summaryLabel: `Split alloc · ${input.decodeSms} dec / ${input.prefillSms} pf (awaiting GPM)`,
      poolLabel: `Green Context Partition · ${input.decodeSms} Decode / ${input.prefillSms} Prefill SMs`,
    };
  }

  const summaryLabel = input.gpuAvailable
    ? `NVML kernel busy ${busyPct}% (not per-SM fill)`
    : `Host CPU ${busyPct}%`;
  const poolLabel =
    busyPct <= 2
      ? "Green Context Pool · Idle"
      : input.nvmlPhase === "prefill"
        ? `Solo Prefill Pool · NVML busy ${busyPct}% (not per-SM fill)`
        : `Solo Decode Pool · NVML busy ${busyPct}% (not per-SM fill)`;

  return { hasRealSmActive: false, activeSms, summaryLabel, poolLabel };
}
