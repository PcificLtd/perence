import { describe, expect, it } from "vitest";
import {
  classifyBottleneck,
  classifyCudaGraphHealth,
  classifyPathContention,
  classifyPowerRegime,
  classifyThrottle,
  computeSmTimelinePoint,
  computeVramSegments,
  findRecentSmSplit,
  formatBenchmarkMarkdown,
  formatGiB,
  formatMemoryControllerSummary,
  formatMiB,
  formatSmCellMs,
  formatSmGridSummary,
  getBlackwellSmXrayProfile,
  inferNvmlPhase,
  isLowerBetterMetric,
  matchesLogQuery,
  parseCompletedGenerationLog,
  summarizeDflashHistogram,
  summarizeSmWaste,
  topHotCpuCores,
} from "./format";
import type { BenchmarkRun, LogEntry, RunComparison, TelemetryFrame } from "./types";

const sampleLog: LogEntry = {
  id: 1,
  node_id: "spark-node-1",
  ts_ms: 1700000000000,
  level: "WARN",
  source: "engine",
  component: "qwen4_server::decode",
  message: "request finished",
  fields: {
    ttft_ms: 612.4,
    decode_tps: 88.5,
    cached: true,
    finish_reason: "stop",
  },
  raw: "WARN qwen4_server::decode request finished ttft_ms=612.4 decode_tps=88.5 cached=true finish_reason=stop",
};

describe("format utilities", () => {
  it("formats GiB and MiB accurately", () => {
    expect(formatGiB(127598640 * 1024)).toBe("121.7 GiB");
    expect(formatMiB(24 * 1024 * 1024)).toBe("24.0 MiB");
  });

  it("classifies NVML throttle reasons with semantic tones", () => {
    expect(classifyThrottle(["None"])).toEqual({ tone: "ok", label: "No throttle" });
    expect(classifyThrottle(["GpuIdle"])).toEqual({ tone: "neutral", label: "GpuIdle" });
    expect(classifyThrottle(["SwPowerCap"])).toEqual({ tone: "warn", label: "SwPowerCap" });
    expect(classifyThrottle(["HwThermalSlowdown"])).toEqual({
      tone: "bad",
      label: "HwThermalSlowdown",
    });
  });

  it("filters logs by plain text, regex, and numeric/boolean field predicates", () => {
    expect(matchesLogQuery(sampleLog, "")).toBe(true);
    expect(matchesLogQuery(sampleLog, "ttft_ms>500")).toBe(true);
    expect(matchesLogQuery(sampleLog, "ttft_ms>700")).toBe(false);
    expect(matchesLogQuery(sampleLog, "decode_tps>=88.5 cached=true")).toBe(true);
    expect(matchesLogQuery(sampleLog, "decode_tps<50")).toBe(false);
    expect(matchesLogQuery(sampleLog, "/qwen4_.*decode/")).toBe(true);
    expect(matchesLogQuery(sampleLog, "finish_reason=stop")).toBe(true);
    expect(matchesLogQuery(sampleLog, "nonexistent")).toBe(false);
  });

  it("identifies lower-is-better latency/thermal metrics for A/B diff polarity", () => {
    expect(isLowerBetterMetric("ttft_ms")).toBe(true);
    expect(isLowerBetterMetric("max_temp_c")).toBe(true);
    expect(isLowerBetterMetric("decode_tps")).toBe(false);
  });

  it("classifies GPU bottleneck regimes and NVML workload phases", () => {
    expect(classifyBottleneck(8, 5)).toEqual({ tone: "neutral", label: "Idle" });
    expect(classifyBottleneck(98, 72)).toEqual({ tone: "ok", label: "Balanced / saturated" });
    expect(classifyBottleneck(97, 32)).toEqual({ tone: "warn", label: "Compute-bound" });
    expect(classifyBottleneck(55, 78)).toEqual({ tone: "ok", label: "Memory-BW bound" });

    expect(inferNvmlPhase(5, 3)).toBe("idle");
    expect(inferNvmlPhase(98, 25)).toBe("prefill");
    expect(inferNvmlPhase(65, 62)).toBe("decode");
    expect(inferNvmlPhase(99, 65)).toBe("decode");
    expect(inferNvmlPhase(45, 25)).toBe("standard");
  });

  it("formats compact per-SM step/active ms labels", () => {
    expect(formatSmCellMs(0)).toBe("--");
    expect(formatSmCellMs(1.85)).toBe("1.9");
    expect(formatSmCellMs(12.4)).toBe("12");
    expect(formatSmCellMs(198.2)).toBe("198");
  });

  it("computes per-frame SM decode/prefill/standard/wasted counts and waste summary", () => {
    const baseFrame = (
      smUtil: number,
      memUtil: number,
      hasProc: boolean,
      shm: TelemetryFrame["shm"] = null,
    ): TelemetryFrame => ({
      node_id: "rtx-5090",
      ts_ms: 1700000000000,
      seq: 1,
      gpu: {
        available: true,
        sm_util_pct: smUtil,
        mem_ctrl_util_pct: memUtil,
        clock_mhz: 2800,
        max_clock_mhz: 3090,
        power_w: 320,
        power_limit_w: 575,
        temp_c: 50,
        throttle_mask: 0,
        throttle_reasons: ["None"],
        vram_used_bytes: 26e9,
        vram_total_bytes: 32e9,
        processes: hasProc
          ? [
              {
                pid: 100,
                name: "perence-5090",
                gpu_mem_mib: 24000,
                voluntary_ctxt_switches: 10,
                nonvoluntary_ctxt_switches: 0,
                minor_faults: 0,
                major_faults: 0,
                delta_major_faults: 0,
              },
            ]
          : [],
      },
      memory: { total_bytes: 1e11, used_bytes: 2e10, cached_bytes: 1e10, available_bytes: 8e10, swap_used_bytes: 0 },
      cpu: { total_util_pct: 10, per_core_util_pct: [], core_is_p_core: [] },
      disk: { device: "vda", read_mb_s: 0, write_mb_s: 0 },
      interconnect: { ports: [], total_tx_gbps: 0, total_rx_gbps: 0 },
      shm,
    });

    // 1. Hardware Green Context split (40 dec + 128 pf -> 2 wasted out of 170)
    const gcPt = computeSmTimelinePoint(
      baseFrame(98, 65, true, {
        engine: "perence-5090",
        model: "Qwen4-35B",
        timestamp_ns: 1,
        l2_pinned_bytes: 48 * 1024 * 1024,
        l2_owner: "SSM",
        kv_used_pages: 100,
        kv_total_pages: 4096,
        prefix_hit_pct: 80,
        gdn_slab_mib: 960,
        spec_slab_mib: 128,
        active_batch: 8,
        layer_timings_ms: [],
        dflash_accept_hist: [],
        decode_sms: 40,
        prefill_sms: 128,
        host_kv_swap_mib: 0,
        decode_step_ms: 1.8,
        prefill_step_ms: 11.2,
      }),
      170,
    );
    expect(gcPt.decodeSms).toBe(40);
    expect(gcPt.prefillSms).toBe(128);
    expect(gcPt.wastedSms).toBe(2);
    expect(gcPt.jobActive).toBe(true);

    // 2. Underfilled NVML decode job (40% SM, 60% mem -> 68 decode SMs, 102 wasted SMs)
    const decPt = computeSmTimelinePoint(baseFrame(40, 60, true), 170);
    expect(decPt.decodeSms).toBe(68);
    expect(decPt.prefillSms).toBe(0);
    expect(decPt.wastedSms).toBe(102);
    expect(decPt.jobActive).toBe(true);

    // 3. Idle GPU with no job -> 0 wasted SMs
    const idlePt = computeSmTimelinePoint(baseFrame(0, 0, false), 170);
    expect(idlePt.jobActive).toBe(false);
    expect(idlePt.wastedSms).toBe(0);

    // Summary averages only active job samples
    const summary = summarizeSmWaste([gcPt, decPt, idlePt], 170);
    expect(summary.activeSamples).toBe(2);
    expect(summary.avgActiveSms).toBeCloseTo(118, 0);
    expect(summary.avgWastedSms).toBeCloseTo(52, 0);
    expect(summary.wastedPct).toBeCloseTo((52 / 170) * 100, 1);
  });

  it("splits discrete VRAM into weights, GDN/spec slabs, FP8 KV cache, and free", () => {
    const gib = 1024 * 1024 * 1024;
    const seg = computeVramSegments(26 * gib, 32 * gib, {
      engine: "perence-5090",
      model: "Qwen4-35B",
      timestamp_ns: 1,
      l2_pinned_bytes: 0,
      l2_owner: "none",
      kv_used_pages: 4096, // 4096 * 166,400 B = ~650 MiB
      kv_total_pages: 20000,
      prefix_hit_pct: 0,
      gdn_slab_mib: 960,
      spec_slab_mib: 128,
      active_batch: 8,
      layer_timings_ms: [],
      dflash_accept_hist: [],
    });
    expect(seg.kvBytes).toBe(4096 * 166_400);
    expect(seg.gdnSpecBytes).toBe((960 + 128) * 1024 * 1024);
    expect(seg.weightsBytes).toBeGreaterThan(20 * gib);
    expect(seg.freeBytes).toBe(6 * gib);
  });

  it("summarizes DFlash2 acceptance histogram and builds Blackwell SM X-Ray profiles", () => {
    // 10 rounds accept 1, 20 accept 3, 10 accept 5 -> mean (10 + 60 + 50)/40 = 3.0
    const df = summarizeDflashHistogram([0, 10, 0, 20, 0, 10]);
    expect(df.rounds).toBe(40);
    expect(df.meanEmit).toBeCloseTo(3.0, 2);

    const moe = getBlackwellSmXrayProfile("moe_w4a4_tma_gate_up_v34", "prefill");
    expect(moe.cudaCores).toBe(128);
    expect(moe.tensorCores).toBe(4);
    expect(moe.l1TotalKib).toBe(128);
    expect(moe.smemKib + moe.l1CacheKib).toBe(128);
    expect(moe.tensorActive).toBe(true);

    const gdn = getBlackwellSmXrayProfile("gdn_recur_2warp", "decode");
    expect(gdn.cudaActive).toBe(true);
    expect(gdn.smemKib + gdn.l1CacheKib).toBe(128);
  });

  it("extracts top hot CPU cores with NUMA node assignment and formats benchmark markdown", () => {
    const utils = new Array(120).fill(1);
    utils[5] = 88.4;
    utils[65] = 74.2;
    utils[12] = 42.0;
    const hot = topHotCpuCores(utils, 3);
    expect(hot.map((c) => c.core)).toEqual([5, 65, 12]);
    expect(hot[0].numaNode).toBe(0);
    expect(hot[1].numaNode).toBe(1);

    const mkRun = (id: string, engine: string, avgSm: number, avgPwr: number, tps: number): BenchmarkRun => ({
      id,
      name: id,
      engine,
      model: "Qwen4-35B-A3B-NVFP4",
      node_id: "rtx-5090",
      tags: [],
      status: "completed",
      started_ms: 0,
      finished_ms: 1000,
      phases: [],
      metrics: { c1_tps: tps },
      hardware: {
        samples: 10,
        avg_sm_util_pct: avgSm,
        max_sm_util_pct: 99,
        avg_power_w: avgPwr,
        max_power_w: 500,
        avg_temp_c: 55,
        max_temp_c: 62,
        avg_clock_mhz: 2850,
        throttle_frames: 0,
        total_alerts: 0,
      },
      notes: null,
    });
    const runA = mkRun("basalt-5090", "basalt", 70, 400, 400);
    const runB = mkRun("perence-5090", "perence-5090", 88, 350, 525);
    const cmp: RunComparison = {
      run_a: runA,
      run_b: runB,
      metric_diffs: [{ name: "c1_tps", a: 400, b: 525, delta: 125, pct_change: 31.25 }],
      hardware_diffs: [],
    };
    const md = formatBenchmarkMarkdown(cmp);
    expect(md).toContain("basalt-5090");
    expect(md).toContain("perence-5090");
    expect(md).toContain("tok/W");
    expect(md).toContain("Avg wasted SMs");
  });

  it("detects clean overlap vs BW+BW collision between prefill and decode paths", () => {
    expect(classifyPathContention(1.8, 1.8, false, 45)).toEqual({
      tone: "neutral",
      label: "Single path",
      ratio: 1,
    });
    expect(classifyPathContention(1.9, 1.8, true, 62)).toEqual({
      tone: "ok",
      label: "Clean overlap (1.06x)",
      ratio: 1.9 / 1.8,
    });
    expect(classifyPathContention(2.15, 1.8, true, 78)).toEqual({
      tone: "warn",
      label: "Mild bus sharing (1.19x)",
      ratio: 2.15 / 1.8,
    });
    expect(classifyPathContention(2.7, 1.8, true, 92)).toEqual({
      tone: "bad",
      label: "BW+BW collision (1.50x)",
      ratio: 2.7 / 1.8,
    });
  });

  it("parses completed generation server logs for live Prefill/Decode timing and iMessage feed", () => {
    const raw =
      '2026-12-08T20:46:24.253931Z  INFO qwen4_server::live_server::protocol: completed generation id=chatcmpl-118 prompt_tokens=2048 completion_tokens=128 reasoning_tokens=0 finish_reason="stop" queue_wait_us=15981 ttft_ms=60.6 decode_tps=412.5 state_restore_ms=0.00 prefix_reused_tokens=1024 session_cache_reused_tokens=0 decode_stats=rounds=65,emitted=128,avg_emit=1.97,verify_ms=310.5,pf_ms=52.0';
    const parsed = parseCompletedGenerationLog({
      id: 99,
      node_id: "rtx-5090",
      ts_ms: 1796762784253,
      level: "INFO",
      source: "engine",
      component: "protocol",
      message: raw,
      fields: {},
      raw,
    });
    expect(parsed).not.toBeNull();
    expect(parsed!.requestId).toBe("chatcmpl-118");
    expect(parsed!.promptTokens).toBe(2048);
    expect(parsed!.cachedTokens).toBe(1024);
    expect(parsed!.completionTokens).toBe(128);
    expect(parsed!.ttftMs).toBeCloseTo(60.6, 1);
    expect(parsed!.prefillMs).toBeCloseTo(52.0, 1);
    expect(parsed!.prefillTokPerS).toBeCloseTo((2048 - 1024) / 0.052, 0);
    expect(parsed!.decodeTokPerS).toBeCloseTo(412.5, 1);
    expect(parsed!.avgEmit).toBeCloseTo(1.97, 2);
    expect(parsed!.rounds).toBe(65);
    expect(parsed!.finishReason).toBe("stop");

    // Real Rust tracing_subscriber output wraps field names and '=' in ANSI escape codes
    const ansiRaw =
      "\u001b[2m2026-12-08T20:50:09.728420Z\u001b[0m \u001b[32m INFO\u001b[0m \u001b[2mqwen4_server::live_server::protocol\u001b[0m\u001b[2m:\u001b[0m completed generation \u001b[3mid\u001b[0m\u001b[2m=\u001b[0mchatcmpl-1242 \u001b[3mprompt_tokens\u001b[0m\u001b[2m=\u001b[0m10400 \u001b[3mcompletion_tokens\u001b[0m\u001b[2m=\u001b[0m29 \u001b[3mfinish_reason\u001b[0m\u001b[2m=\u001b[0m\"stop\" \u001b[3mttft_ms\u001b[0m\u001b[2m=\u001b[0m350.4 \u001b[3mdecode_tps\u001b[0m\u001b[2m=\u001b[0m419.6 \u001b[3mprefix_reused_tokens\u001b[0m\u001b[2m=\u001b[0m0 \u001b[3msession_cache_reused_tokens\u001b[0m\u001b[2m=\u001b[0m0 \u001b[3mdecode_stats\u001b[0m\u001b[2m=\u001b[0mrounds=17,emitted=29,avg_emit=1.71,verify_ms=375.8,pf_ms=349.6";
    const ansiParsed = parseCompletedGenerationLog({
      id: 100,
      node_id: "rtx-5090",
      ts_ms: 1796763009728,
      level: "INFO",
      source: "engine",
      component: "protocol",
      message: ansiRaw,
      fields: {},
      raw: ansiRaw,
    });
    expect(ansiParsed).not.toBeNull();
    expect(ansiParsed!.requestId).toBe("chatcmpl-1242");
    expect(ansiParsed!.promptTokens).toBe(10400);
    expect(ansiParsed!.completionTokens).toBe(29);
    expect(ansiParsed!.prefillMs).toBeCloseTo(349.6, 1);
    expect(ansiParsed!.decodeTokPerS).toBeCloseTo(419.6, 1);
    expect(ansiParsed!.rounds).toBe(17);
    expect(ansiParsed!.avgEmit).toBeCloseTo(1.71, 2);
  });

  it("finds the most recent hardware Green Context SM split within the hold window", () => {
    const mkFrame = (ts_ms: number, decode_sms: number, prefill_sms: number): TelemetryFrame => ({
      ts_ms,
      seq: 1,
      node_id: "rtx-5090",
      gpu: {
        available: true,
        sm_util_pct: 99,
        mem_ctrl_util_pct: 55,
        clock_mhz: 2860,
        max_clock_mhz: 3090,
        power_w: 400,
        power_limit_w: 575,
        temp_c: 55,
        throttle_mask: 0,
        throttle_reasons: ["None"],
        vram_used_bytes: null,
        vram_total_bytes: null,
        processes: [],
      },
      memory: { total_bytes: 1, used_bytes: 0, available_bytes: 1, cached_bytes: 0, swap_used_bytes: 0 },
      cpu: { total_util_pct: 10, per_core_util_pct: [], core_is_p_core: [] },
      disk: { device: "nvme0n1", read_mb_s: 0, write_mb_s: 0 },
      interconnect: { ports: [], total_tx_gbps: 0, total_rx_gbps: 0 },
      shm: {
        engine: "perence-5090",
        model: "Qwen4-35B-A3B-NVFP4",
        timestamp_ns: 0,
        l2_pinned_bytes: 60 * 1024 * 1024,
        l2_owner: "SSM State",
        kv_used_pages: 100,
        kv_total_pages: 9628,
        prefix_hit_pct: 0,
        gdn_slab_mib: 960,
        spec_slab_mib: 790,
        active_batch: 4,
        layer_timings_ms: [],
        dflash_accept_hist: [],
        decode_sms,
        prefill_sms,
      },
    });
    const hist = [
      mkFrame(1000, 170, 0),
      mkFrame(2000, 128, 42),
      mkFrame(5000, 170, 0),
    ];
    expect(findRecentSmSplit(hist, 5000, 10_000)).toEqual({
      decodeSms: 128,
      prefillSms: 42,
      ageMs: 3000,
      live: false,
    });
    expect(findRecentSmSplit(hist, 2000, 10_000)).toEqual({
      decodeSms: 128,
      prefillSms: 42,
      ageMs: 0,
      live: true,
    });
    expect(findRecentSmSplit(hist, 20_000, 10_000)).toBeNull();
  });

  it("avoids false power-drop alerts on prefill-to-decode transitions and flags only sustained high-batch starvation or throttling", () => {
    // Normal prefill (450 W) -> decode (290 W) transition at C=1 must NOT false-alarm.
    const normalTransition = classifyPowerRegime({
      powerW: 290,
      powerLimitW: 600,
      smUtilPct: 95,
      memCtrlUtilPct: 42,
      throttleMask: 0,
      activeBatch: 1,
      decodeTokPerS: 420,
      recentPowerW: [460, 450, 440, 310, 290],
    });
    expect(normalTransition.tone).not.toBe("bad");
    expect(normalTransition.isStarved).toBe(false);

    // Sustained high-batch (C=64) stuck under 45% TDP and <45% mem bus for >=4 frames DOES warn.
    const sustainedStarved = classifyPowerRegime({
      powerW: 255,
      powerLimitW: 600,
      smUtilPct: 99,
      memCtrlUtilPct: 40,
      throttleMask: 0,
      activeBatch: 64,
      decodeTokPerS: 2200,
      recentPowerW: [260, 258, 256, 255],
    });
    expect(sustainedStarved.tone).toBe("warn");
    expect(sustainedStarved.isStarved).toBe(true);
    expect(sustainedStarved.tokPerW).toBeCloseTo(2200 / 255, 2);

    const throttled = classifyPowerRegime({
      powerW: 590,
      powerLimitW: 600,
      smUtilPct: 100,
      memCtrlUtilPct: 70,
      throttleMask: 0x0004,
      activeBatch: 32,
      decodeTokPerS: 2400,
      recentPowerW: [590, 590],
    });
    expect(throttled.tone).toBe("bad");
    expect(throttled.label).toContain("Throttle");

    const saturated = classifyPowerRegime({
      powerW: 460,
      powerLimitW: 600,
      smUtilPct: 98,
      memCtrlUtilPct: 75,
      throttleMask: 0,
      activeBatch: 32,
      decodeTokPerS: 3400,
      recentPowerW: [440, 455, 460],
    });
    expect(saturated.tone).toBe("ok");
    expect(saturated.isStarved).toBe(false);
  });

  it("reports only ground-truth SHM CUDA graph counters without guessing eager breaks", () => {
    const hwBreak = classifyCudaGraphHealth({
      shm: {
        engine: "perence-pro6000",
        model: "Qwen4-35B-A3B-NVFP4",
        timestamp_ns: 0,
        l2_pinned_bytes: 80 * 1024 * 1024,
        l2_owner: "SSM State",
        kv_used_pages: 100,
        kv_total_pages: 69632,
        prefix_hit_pct: 0,
        gdn_slab_mib: 1920,
        spec_slab_mib: 640,
        active_batch: 1,
        layer_timings_ms: [],
        dflash_accept_hist: [],
        cuda_graph_hits: 90,
        cuda_graph_breaks: 10,
        cuda_graph_recaptures: 2,
        cuda_graph_break_reason: "qsa_sparse_eager",
      },
      activeBatch: 1,
      decodeStepMs: 21.2,
    });
    expect(hwBreak.tone).toBe("bad");
    expect(hwBreak.hitPct).toBeCloseTo(90.0, 1);
    expect(hwBreak.reason).toBe("qsa_sparse_eager");
    expect(hwBreak.hasHwCounters).toBe(true);

    // Without real SHM counters, never guess a break — report neutral awaiting counters.
    const noCounters = classifyCudaGraphHealth({
      shm: null,
      activeBatch: 8,
      decodeStepMs: 21.2,
    });
    expect(noCounters.tone).toBe("neutral");
    expect(noCounters.hasHwCounters).toBe(false);
  });

  it("reports NVML memory controller active time honestly instead of fabricating GB/s", () => {
    const pro6000 = formatMemoryControllerSummary({
      memCtrlUtilPct: 55,
      memoryType: "GDDR7 ECC",
      peakSpecGbps: 1597.6,
      measuredCeilingGbps: 1459,
      gpuAvailable: true,
    });
    expect(pro6000.headline).toBe("55% active");
    expect(pro6000.headline).not.toContain("GB/s");
    expect(pro6000.barPct).toBe(55);
    expect(pro6000.hardwareRef).toBe("GDDR7 ECC · 1,459 GB/s measured (1,598 spec)");
    expect(pro6000.provenanceNote).toBe("NVML active time (not GB/s)");

    const unified = formatMemoryControllerSummary({
      memCtrlUtilPct: 0,
      memoryType: "LPDDR5X",
      peakSpecGbps: 273,
      measuredCeilingGbps: 273,
      gpuAvailable: false,
    });
    expect(unified.headline).toBe("--");
    expect(unified.provenanceNote).toBe("Unified host bus");

    const withGpm = formatMemoryControllerSummary({
      memCtrlUtilPct: 55,
      memoryType: "GDDR7 ECC",
      peakSpecGbps: 1597.6,
      measuredCeilingGbps: 1459,
      gpuAvailable: true,
      gpm: {
        sm_active_pct: 42,
        sm_occupancy_pct: 28,
        tensor_util_pct: 31,
        dram_bw_util_pct: 78.4,
        dram_bw_gbps: 1143.9,
      },
    });
    expect(withGpm.headline).toBe("1,143.9 GB/s (78%)");
    expect(withGpm.barPct).toBeCloseTo(78.4, 1);
    expect(withGpm.provenanceNote).toBe("Live NVML GPM hardware DRAM counter");
  });

  it("distinguishes real GPM SM occupancy from legacy NVML busy-time and Green Context allocations", () => {
    // Legacy NVML util.gpu=100% must NEVER claim 188/188 SMs active.
    const legacy = formatSmGridSummary({
      smCount: 188,
      nvmlGpuBusyPct: 100,
      decodeSms: 0,
      prefillSms: 0,
      gpuAvailable: true,
      gpm: null,
    });
    expect(legacy.hasRealSmActive).toBe(false);
    expect(legacy.summaryLabel).toBe("NVML kernel busy 100% (not per-SM fill)");
    expect(legacy.summaryLabel).not.toContain("188 / 188 active");

    // Green Context split without GPM must label itself as partition allocation.
    const splitLegacy = formatSmGridSummary({
      smCount: 188,
      nvmlGpuBusyPct: 100,
      decodeSms: 60,
      prefillSms: 128,
      gpuAvailable: true,
      gpm: null,
    });
    expect(splitLegacy.summaryLabel).toBe("Split alloc · 60 dec / 128 pf (awaiting GPM)");

    // With real GPM hardware counters, surface exact active SMs, occupancy, and Tensor Core %.
    const withGpm = formatSmGridSummary({
      smCount: 188,
      nvmlGpuBusyPct: 100,
      decodeSms: 0,
      prefillSms: 0,
      gpuAvailable: true,
      gpm: {
        sm_active_pct: 26.1,
        sm_occupancy_pct: 18.0,
        tensor_util_pct: 22.4,
        dram_bw_util_pct: 52.0,
        dram_bw_gbps: 758.8,
      },
    });
    expect(withGpm.hasRealSmActive).toBe(true);
    expect(withGpm.activeSms).toBe(49);
    expect(withGpm.summaryLabel).toBe("GPM · 49 / 188 SMs · 18% occ · 22% TC");
  });
});
