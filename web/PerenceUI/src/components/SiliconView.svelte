<script lang="ts">
  import {
    classifyBottleneck,
    classifyCudaGraphHealth,
    classifyPathContention,
    classifyPowerRegime,
    classifyPressure,
    classifyTemp,
    classifyThrottle,
    computeVramSegments,
    findRecentSmSplit,
    formatGiB,
    formatMemoryControllerSummary,
    formatMiB,
    formatSmCellMs,
    formatSmGridSummary,
    formatTimeShort,
    getBlackwellSmXrayProfile,
    inferNvmlPhase,
    parseCompletedGenerationLog,
    summarizeDflashHistogram,
    topHotCpuCores,
    type CompletedGenerationEvent,
  } from "../lib/format";
  import { store } from "../lib/store.svelte";
  import styles from "./SiliconView.module.css";

  type SmViewMode = "standard" | "phase" | "time";
  let smViewMode = $state<SmViewMode>("phase");
  let selectedSmIdx = $state<number | null>(null);
  let pauseChatFeed = $state(false);
  let frozenChatEvents = $state<CompletedGenerationEvent[]>([]);

  const node = $derived(store.selectedNode);
  const topo = $derived(node?.topology ?? null);
  const frame = $derived(node?.latest ?? null);
  const recentHistory = $derived.by(() => {
    if (!node) return [];
    const list = store.history[node.id] ?? [];
    return list.slice(-60);
  });

  const throttle = $derived(
    frame ? classifyThrottle(frame.gpu.throttle_reasons) : { tone: "neutral" as const, label: "No data" },
  );

  const tempTone = $derived(frame && frame.gpu.available ? classifyTemp(frame.gpu.temp_c) : "neutral");

  const bottleneck = $derived(
    frame && frame.gpu.available
      ? classifyBottleneck(frame.gpu.sm_util_pct, frame.gpu.mem_ctrl_util_pct)
      : { tone: "neutral" as const, label: "Host mode" },
  );

  const isDiscreteVram = $derived(
    Boolean(topo && !topo.unified_memory && frame?.gpu.vram_total_bytes),
  );
  const vramTotal = $derived(frame?.gpu.vram_total_bytes || topo?.memory_total_bytes || 1);
  const vramUsed = $derived(frame?.gpu.vram_used_bytes ?? 0);
  const vramUsedPct = $derived(isDiscreteVram ? Math.min(100, (vramUsed / vramTotal) * 100) : 0);
  const vramPressure = $derived(classifyPressure(vramUsedPct));
  const vramSeg = $derived(computeVramSegments(vramUsed, vramTotal, frame?.shm ?? null));
  const vramWeightsPct = $derived(isDiscreteVram ? (vramSeg.weightsBytes / vramSeg.totalBytes) * 100 : 0);
  const vramGdnSpecPct = $derived(isDiscreteVram ? (vramSeg.gdnSpecBytes / vramSeg.totalBytes) * 100 : 0);
  const vramKvPct = $derived(isDiscreteVram ? (vramSeg.kvBytes / vramSeg.totalBytes) * 100 : 0);

  const memTotal = $derived(frame?.memory.total_bytes || topo?.memory_total_bytes || 1);
  const memUsedPct = $derived(frame ? Math.min(100, (frame.memory.used_bytes / memTotal) * 100) : 0);
  const memCacheOnlyBytes = $derived(
    frame ? Math.max(0, Math.min(frame.memory.cached_bytes, frame.memory.available_bytes)) : 0,
  );
  const memCachePct = $derived(
    frame ? Math.min(100 - memUsedPct, (memCacheOnlyBytes / memTotal) * 100) : 0,
  );
  const memPressure = $derived(classifyPressure(memUsedPct));

  const measuredBwCeilingGbps = $derived(
    topo && !topo.unified_memory && Math.round(topo.peak_bandwidth_gbps) === 1792
      ? 1692
      : topo && !topo.unified_memory && Math.round(topo.peak_bandwidth_gbps) === 1598
        ? 1459
        : topo?.peak_bandwidth_gbps ?? 0,
  );
  const memCtrlSummary = $derived(
    formatMemoryControllerSummary({
      memCtrlUtilPct: frame?.gpu.mem_ctrl_util_pct ?? 0,
      memoryType: topo?.memory_type ?? "GDDR",
      peakSpecGbps: topo?.peak_bandwidth_gbps ?? 0,
      measuredCeilingGbps: measuredBwCeilingGbps,
      gpuAvailable: frame?.gpu.available ?? false,
      gpm: frame?.gpu.gpm ?? null,
    }),
  );

  const smCount = $derived(Math.min(topo?.sm_count ?? 48, 192));
  const smCols = $derived(
    smCount <= 24 ? 6 : smCount <= 48 ? 8 : smCount <= 80 ? 10 : smCount <= 128 ? 12 : smCount === 170 ? 17 : 16,
  );
  const decodeSms = $derived(frame?.shm?.decode_sms ?? 0);
  const prefillSms = $derived(frame?.shm?.prefill_sms ?? 0);
  const hasSmSplit = $derived(decodeSms > 0 && prefillSms > 0);
  const recentSmSplit = $derived(
    frame ? findRecentSmSplit(recentHistory, frame.ts_ms, 10_000) : null,
  );
  const splitBarDecodePct = $derived.by(() => {
    if (smCount <= 0) return 0;
    if (hasSmSplit) return Math.min(100, (decodeSms / smCount) * 100);
    if (activeSmCount <= 0) return 0;
    return nvmlPhase === "prefill" ? 0 : Math.min(100, (activeSmCount / smCount) * 100);
  });
  const splitBarPrefillPct = $derived.by(() => {
    if (smCount <= 0) return 0;
    if (hasSmSplit) return Math.min(100 - splitBarDecodePct, (prefillSms / smCount) * 100);
    if (activeSmCount <= 0) return 0;
    return nvmlPhase === "prefill" ? Math.min(100, (activeSmCount / smCount) * 100) : 0;
  });
  const liveGenEvents = $derived.by(() => {
    const out: CompletedGenerationEvent[] = [];
    const targetNode = node?.id ?? null;
    for (let i = store.logs.length - 1; i >= 0 && out.length < 40; i--) {
      const entry = store.logs[i];
      if (targetNode && entry.node_id !== targetNode && entry.node_id !== "*") continue;
      const ev = parseCompletedGenerationLog(entry);
      if (ev) out.push(ev);
    }
    return out.reverse();
  });
  const latestGen = $derived(liveGenEvents.length > 0 ? liveGenEvents[liveGenEvents.length - 1] : null);
  const displayedChatEvents = $derived(
    (pauseChatFeed ? frozenChatEvents : liveGenEvents).slice(-6),
  );
  const totalFeedPromptTok = $derived(
    liveGenEvents.reduce((acc, e) => acc + e.promptTokens, 0),
  );
  const totalFeedOutTok = $derived(
    liveGenEvents.reduce((acc, e) => acc + e.completionTokens, 0),
  );

  const decodeStepMs = $derived.by(() => {
    const shmMs = frame?.shm?.decode_step_ms ?? 0;
    if (shmMs > 0) return shmMs;
    if (latestGen && latestGen.rounds > 0 && latestGen.verifyMs > 0) {
      return latestGen.verifyMs / latestGen.rounds;
    }
    return latestGen && latestGen.decodeTokPerS > 0 ? 1000 / latestGen.decodeTokPerS : 0;
  });
  const prefillStepMs = $derived.by(() => {
    const shmMs = frame?.shm?.prefill_step_ms ?? 0;
    if (shmMs > 0) return shmMs;
    return latestGen ? latestGen.prefillMs : 0;
  });
  const prefillTokPerS = $derived.by(() => {
    const shmTps = frame?.shm?.prefill_tok_per_s ?? 0;
    if (shmTps > 0) return shmTps;
    return latestGen ? latestGen.prefillTokPerS : 0;
  });
  const decodeTokPerS = $derived.by(() => {
    const shmTps = frame?.shm?.decode_tok_per_s ?? 0;
    if (shmTps > 0) return shmTps;
    if (!latestGen || latestGen.decodeTokPerS <= 0) return 0;
    const activeBatch = frame?.shm?.active_batch ?? 0;
    return activeBatch > 1 ? latestGen.decodeTokPerS * activeBatch : latestGen.decodeTokPerS;
  });
  const prefillInFlight = $derived.by(() => {
    const shmInf = frame?.shm?.prefill_tokens_in_flight ?? 0;
    if (shmInf > 0) return shmInf;
    return latestGen ? latestGen.promptTokens : 0;
  });
  const livePrefixHitPct = $derived.by(() => {
    const shmHit = frame?.shm?.prefix_hit_pct ?? 0;
    if (shmHit > 0) return shmHit;
    if (latestGen && latestGen.promptTokens > 0) {
      return (latestGen.cachedTokens / latestGen.promptTokens) * 100;
    }
    return 0;
  });
  const liveMeanEmit = $derived.by(() => {
    if (dflashSummary.rounds > 0) return dflashSummary.meanEmit;
    return latestGen ? latestGen.avgEmit : 0;
  });
  const liveBatchDisplay = $derived.by(() => {
    const shmB = frame?.shm?.active_batch ?? 0;
    if (shmB > 0) return shmB;
    return latestGen ? 1 : 0;
  });
  const hostKvSwapMib = $derived(frame?.shm?.host_kv_swap_mib ?? 0);
  const baselineDecodeMs = $derived.by(() => {
    const soloSteps = recentHistory
      .map((f) => f.shm)
      .filter((s): s is NonNullable<typeof s> =>
        Boolean(s && (s.decode_step_ms ?? 0) > 0 && (s.prefill_sms ?? 0) === 0 && (s.prefill_tokens_in_flight ?? 0) === 0),
      )
      .map((s) => s.decode_step_ms ?? 0);
    if (soloSteps.length === 0) return decodeStepMs;
    return soloSteps.reduce((a, b) => a + b, 0) / soloSteps.length;
  });
  const livePrefillActive = $derived(
    hasSmSplit || ((frame?.shm?.prefill_tokens_in_flight ?? 0) > 0 && (frame?.shm?.active_batch ?? 0) > 0),
  );
  const pathContention = $derived(
    classifyPathContention(
      decodeStepMs,
      baselineDecodeMs,
      livePrefillActive,
      frame?.gpu.mem_ctrl_util_pct ?? 0,
    ),
  );
  const dflashSummary = $derived(summarizeDflashHistogram(frame?.shm?.dflash_accept_hist ?? []));
  const maxDflashBin = $derived(
    frame?.shm?.dflash_accept_hist.length
      ? Math.max(...frame.shm.dflash_accept_hist, 1)
      : 1,
  );
  const hotCpuCores = $derived(topHotCpuCores(frame?.cpu.per_core_util_pct ?? [], 6));
  const primaryGpuProc = $derived(frame?.gpu.processes[0] ?? null);
  const selectedSmXray = $derived.by(() => {
    if (selectedSmIdx === null) return null;
    const role = smCellRole(selectedSmIdx);
    return {
      idx: selectedSmIdx,
      role,
      ms: smCellMs(role),
      profile: getBlackwellSmXrayProfile(frame?.shm?.active_kernel, role),
    };
  });
  const nvmlPhase = $derived(
    frame && frame.gpu.available
      ? inferNvmlPhase(frame.gpu.sm_util_pct, frame.gpu.mem_ctrl_util_pct)
      : "idle",
  );
  const smGridSummary = $derived(
    formatSmGridSummary({
      smCount,
      nvmlGpuBusyPct: frame ? (frame.gpu.available ? frame.gpu.sm_util_pct : frame.cpu.total_util_pct) : 0,
      decodeSms,
      prefillSms,
      gpuAvailable: frame?.gpu.available ?? false,
      gpm: frame?.gpu.gpm ?? null,
      nvmlPhase,
    }),
  );
  const activeSmCount = $derived(smGridSummary.activeSms);
  const frameWindowMs = $derived.by(() => {
    if (recentHistory.length >= 2) {
      const a = recentHistory[recentHistory.length - 2].ts_ms;
      const b = recentHistory[recentHistory.length - 1].ts_ms;
      const dt = b - a;
      if (dt >= 50 && dt <= 2000) return dt;
    }
    return 200;
  });

  const l2TotalBytes = $derived(topo?.l2_cache_bytes || 24 * 1024 * 1024);
  const l2PinnedBytes = $derived(frame?.shm?.l2_pinned_bytes ?? 0);
  const l2PinnedPct = $derived(Math.min(100, (l2PinnedBytes / l2TotalBytes) * 100));
  const l2HwCapBytes = $derived(
    topo && !topo.unified_memory && topo.l2_cache_bytes === 128 * 1024 * 1024
      ? 80 * 1024 * 1024
      : topo && !topo.unified_memory && topo.l2_cache_bytes === 96 * 1024 * 1024
        ? 60 * 1024 * 1024
        : topo?.unified_memory && topo.l2_cache_bytes === 24 * 1024 * 1024
          ? 18 * 1024 * 1024
          : 0,
  );
  const l2HwCapPct = $derived(l2HwCapBytes > 0 ? (l2HwCapBytes / l2TotalBytes) * 100 : 0);

  const maxLayerMs = $derived(
    frame?.shm?.layer_timings_ms.length
      ? Math.max(...frame.shm.layer_timings_ms, 0.01)
      : 1,
  );

  const cpuStats = $derived.by(() => {
    const cores = frame?.cpu.per_core_util_pct ?? [];
    if (cores.length === 0) {
      return { count: 0, activeCount: 0, peakIdx: 0, peakPct: 0 };
    }
    let activeCount = 0;
    let peakIdx = 0;
    let peakPct = -1;
    for (let i = 0; i < cores.length; i++) {
      if (cores[i] >= 5) activeCount++;
      if (cores[i] > peakPct) {
        peakPct = cores[i];
        peakIdx = i;
      }
    }
    return { count: cores.length, activeCount, peakIdx, peakPct: Math.max(0, peakPct) };
  });

  function sparklinePoints(values: number[]): string {
    if (values.length < 2) return "";
    const w = 240;
    const h = 30;
    return values
      .map((v, i) => {
        const x = (i / (values.length - 1)) * w;
        const clamped = Math.max(0, Math.min(100, v));
        const y = h - (clamped / 100) * (h - 4) - 2;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
  }

  const busSparkPoints = $derived(sparklinePoints(recentHistory.map((f) => f.gpu.mem_ctrl_util_pct)));
  const smSparkPoints = $derived(sparklinePoints(recentHistory.map((f) => f.gpu.sm_util_pct)));
  const powerSparkPoints = $derived.by(() => {
    const limit = frame?.gpu.power_limit_w || 0;
    if (limit <= 0) return "";
    return sparklinePoints(recentHistory.map((f) => (f.gpu.power_w / limit) * 100));
  });
  const powerRegime = $derived(
    classifyPowerRegime({
      powerW: frame?.gpu.power_w ?? 0,
      powerLimitW: frame?.gpu.power_limit_w ?? null,
      smUtilPct: frame?.gpu.sm_util_pct ?? 0,
      memCtrlUtilPct: frame?.gpu.mem_ctrl_util_pct ?? 0,
      throttleMask: frame?.gpu.throttle_mask ?? 0,
      activeBatch: liveBatchDisplay,
      decodeTokPerS,
      recentPowerW: recentHistory.map((f) => f.gpu.power_w),
    }),
  );
  const cudaGraphHealth = $derived(
    classifyCudaGraphHealth({
      shm: frame?.shm ?? null,
      activeBatch: liveBatchDisplay,
      decodeStepMs,
    }),
  );

  function smCellRole(idx: number): "decode" | "prefill" | "standard" | "idle" {
    if (hasSmSplit) {
      if (idx < decodeSms) return "decode";
      if (idx < decodeSms + prefillSms) return "prefill";
      return "idle";
    }
    if (idx >= activeSmCount) return "idle";
    if (smViewMode === "standard") return "standard";
    if (nvmlPhase === "decode") return "decode";
    if (nvmlPhase === "prefill") return "prefill";
    return "standard";
  }

  function smCellBg(role: "decode" | "prefill" | "standard" | "idle"): string {
    if (role === "idle") return "var(--surface)";
    if (smViewMode === "standard") {
      if (throttle.tone === "bad") return "var(--bad)";
      if (throttle.tone === "warn") return "var(--warn)";
      return "var(--ok)";
    }
    if (role === "decode") return "var(--sm-decode)";
    if (role === "prefill") return "var(--sm-prefill)";
    return "var(--ok)";
  }

  function smCellMs(role: "decode" | "prefill" | "standard" | "idle"): number {
    if (role === "idle") return 0;
    if (role === "decode" && decodeStepMs > 0) return decodeStepMs;
    if (role === "prefill" && prefillStepMs > 0) return prefillStepMs;
    if (frame?.shm?.layer_timings_ms.length) {
      return frame.shm.layer_timings_ms.reduce((a, b) => a + b, 0);
    }
    const util = frame?.gpu.available ? frame.gpu.sm_util_pct : (frame?.cpu.total_util_pct ?? 0);
    return (util / 100) * frameWindowMs;
  }

  function toneTextClass(tone: "ok" | "warn" | "bad" | "neutral"): string {
    if (tone === "ok") return styles.toneOkText;
    if (tone === "warn") return styles.toneWarnText;
    if (tone === "bad") return styles.toneBadText;
    return "";
  }
</script>

<div class={styles.root}>
  {#if !node || !topo}
    <section class={`card-surface ${styles.emptyCard}`}>
      <h2>Waiting for probe handshake</h2>
      <p>Connect a node in the Nodes tab or start perence-probe to stream live silicon telemetry.</p>
    </section>
  {:else}
    <!-- Top Identity & Live Vitals Strip -->
    <section class={`card-surface ${styles.headerCard}`}>
      <div class={styles.chipIdentity}>
        <h1 class={styles.chipTitle}>{topo.chip_name}</h1>
        <div class={styles.chipMeta}>
          {node.id} · {topo.gpu_arch} · {topo.sm_count} {topo.vendor === "NVIDIA" ? "SMs" : "Cores"} · {formatMiB(topo.l2_cache_bytes)} L2 · {topo.interconnect}{topo.driver_version ? ` · Driver ${topo.driver_version}` : ""}
        </div>
      </div>

      <div class={styles.vitalsRow}>
        <div class={`inner-tile ${styles.vitalTile}`}>
          <span class={styles.vitalLabel}>Compute util</span>
          <span class={`num ${styles.vitalValue}`}>
            {frame ? `${(frame.gpu.available ? frame.gpu.sm_util_pct : frame.cpu.total_util_pct).toFixed(0)}%` : "--"}
          </span>
          <span class={`mono ${styles.vitalSub}`}>
            {frame?.gpu.available ? `Mem ctrl ${frame.gpu.mem_ctrl_util_pct.toFixed(0)}%` : `Host CPU ${topo.cpu_cores}c`}
          </span>
        </div>

        <div class={`inner-tile ${styles.vitalTile}`}>
          <span class={styles.vitalLabel}>Graphics clock</span>
          <span class={`num ${styles.vitalValue}`}>
            {frame?.gpu.available ? `${frame.gpu.clock_mhz}` : "--"}
          </span>
          <span class={`mono ${styles.vitalSub}`}>
            {frame?.gpu.available && frame.gpu.max_clock_mhz > 0 ? `MHz / ${frame.gpu.max_clock_mhz} max` : "MHz"}
          </span>
        </div>

        <div class={`inner-tile ${styles.vitalTile}`}>
          <span class={styles.vitalLabel}>Package power</span>
          <span class={`num ${styles.vitalValue}`}>
            {frame?.gpu.available ? `${frame.gpu.power_w.toFixed(1)} W` : "--"}
          </span>
          <span class={`mono ${styles.vitalSub}`}>
            {frame?.gpu.power_limit_w ? `Cap ${frame.gpu.power_limit_w.toFixed(0)} W` : "Dynamic TDP"}
          </span>
        </div>

        <div class={`inner-tile ${styles.vitalTile}`}>
          <span class={styles.vitalLabel}>Silicon temp</span>
          <span class={`num ${styles.vitalValue} ${tempTone !== "ok" ? toneTextClass(tempTone) : ""}`}>
            {frame?.gpu.available ? `${frame.gpu.temp_c.toFixed(0)} C` : "--"}
          </span>
          <span class={`mono ${styles.vitalSub} ${toneTextClass(tempTone)}`}>
            {tempTone === "bad" ? "Thermal pressure" : tempTone === "warn" ? "Warm" : "Nominal"}
          </span>
        </div>

        <div class={`inner-tile ${styles.vitalTile}`}>
          <span class={styles.vitalLabel}>Clock status</span>
          <span
            class={`num ${styles.vitalValue} ${styles.vitalValueCompact} ${toneTextClass(throttle.tone)}`}
            title={throttle.label}
          >
            {throttle.label}
          </span>
          <span class={`mono ${styles.vitalSub}`}>
            {frame?.gpu.available ? `0x${frame.gpu.throttle_mask.toString(16).padStart(4, "0")}` : "Host mode"}
          </span>
        </div>
      </div>
    </section>

    <!-- Live Inference Throughput & Timing Strip (directly below GPU identity header) -->
    <section class={`card-surface ${styles.tokenFlowRow}`} aria-label="Live inference telemetry">
      <div class={`inner-tile ${styles.tokenFlowTile}`}>
        <span class={styles.vitalLabel} style="color: var(--sm-prefill);">Prefill In</span>
        <span class={`mono ${styles.tokenFlowVal}`}>
          {prefillTokPerS > 0 ? `${Math.round(prefillTokPerS).toLocaleString()} tok/s` : "-- tok/s"}
        </span>
        <span class={`mono ${styles.tokenFlowSub}`}>
          {prefillStepMs > 0
            ? `${prefillStepMs.toFixed(1)} ms${prefillInFlight > 0 ? ` · ${prefillInFlight.toLocaleString()} tok` : ""}`
            : prefillInFlight > 0
              ? `${prefillInFlight.toLocaleString()} tok in flight`
              : "Idle · 0.0 ms"}
        </span>
      </div>

      <div class={`inner-tile ${styles.tokenFlowTile}`}>
        <span class={styles.vitalLabel} style="color: var(--sm-decode);">Decode Out</span>
        <span class={`mono ${styles.tokenFlowVal}`}>
          {decodeTokPerS > 0 ? `${decodeTokPerS.toFixed(1)} tok/s` : "-- tok/s"}
        </span>
        <span class={`mono ${styles.tokenFlowSub}`}>
          {decodeStepMs > 0
            ? `Step ${decodeStepMs.toFixed(2)} ms${decodeTokPerS > 0 ? ` · ${(1000 / decodeTokPerS).toFixed(1)} ms/tok` : ""}`
            : "Idle · 0.00 ms"}
        </span>
      </div>

      <div class={`inner-tile ${styles.tokenFlowTile}`}>
        <span class={styles.vitalLabel}>Live Batch & SMs</span>
        <span class={`mono ${styles.tokenFlowVal}`}>
          {liveBatchDisplay > 0 ? `B=${liveBatchDisplay}` : primaryGpuProc ? primaryGpuProc.name : "Idle"}
        </span>
        <span class={`mono ${styles.tokenFlowSub}`}>
          {hasSmSplit
            ? `Split ${decodeSms} dec / ${prefillSms} pf`
            : `${activeSmCount} / ${smCount} SMs active`}
        </span>
      </div>

      <div class={`inner-tile ${styles.tokenFlowTile}`}>
        <span class={styles.vitalLabel}>KV & Prefix Cache</span>
        <span class={`mono ${styles.tokenFlowVal}`}>
          {frame?.shm
            ? `${frame.shm.kv_used_pages.toLocaleString()} / ${frame.shm.kv_total_pages.toLocaleString()} pg`
            : "-- pages"}
        </span>
        <span class={`mono ${styles.tokenFlowSub}`}>
          {frame?.shm || latestGen ? `Prefix hit ${livePrefixHitPct.toFixed(1)}%` : "SHM drop box idle"}
        </span>
      </div>

      <div class={`inner-tile ${styles.tokenFlowTile}`}>
        <span class={styles.vitalLabel}>L2 Persist Arena</span>
        <span class={`mono ${styles.tokenFlowVal}`}>
          {frame?.shm ? formatMiB(l2PinnedBytes) : "0.0 MiB"}
        </span>
        <span class={`mono ${styles.tokenFlowSub}`}>
          {frame?.shm
            ? `${frame.shm.l2_owner || "Unpinned"}`
            : l2HwCapBytes > 0
              ? `Cap ${formatMiB(l2HwCapBytes)} HW`
              : "Streaming only"}
        </span>
      </div>

      <div class={`inner-tile ${styles.tokenFlowTile}`}>
        <span class={styles.vitalLabel}>Speculation & Paths</span>
        <span class={`mono ${styles.tokenFlowVal}`}>
          {liveMeanEmit > 0 ? `${liveMeanEmit.toFixed(2)} tok/step` : "-- tok/step"}
        </span>
        <span class={`mono ${styles.tokenFlowSub} ${toneTextClass(pathContention.tone)}`}>
          {pathContention.label}
        </span>
      </div>
    </section>

    <!-- Interactive Data-Driven Silicon Block Diagram -->
    <section class={`card-surface ${styles.schematicCard}`}>
      <div class={styles.sectionHeader}>
        <h2 class={styles.sectionTitle}>Silicon architecture map</h2>
        <span class={`mono ${styles.sectionSubtitle}`}>
          <span class={`${styles.regimePill} ${toneTextClass(bottleneck.tone)}`}>
            {bottleneck.label}
          </span>
          <span>
            {topo.memory_type} · {formatGiB(topo.memory_total_bytes)} · {topo.peak_bandwidth_gbps.toFixed(0)} GB/s peak
          </span>
        </span>
      </div>

      <div class={styles.diagramGrid}>
        <!-- Left: Memory Slabs + Memory Bus + L2 Cache -->
        <div class={styles.leftStack}>
          <div class={`panel-surface ${styles.archBlock}`}>
            <div class={styles.blockHeader}>
              <span class={styles.blockTitle}>
                {topo.unified_memory
                  ? "Unified memory slab map"
                  : isDiscreteVram
                    ? `${topo.memory_type} VRAM map`
                    : "Memory allocation map"}
              </span>
              <span class={`mono ${styles.blockStat}`}>
                {isDiscreteVram
                  ? `${vramUsedPct.toFixed(1)}% VRAM`
                  : `${memUsedPct.toFixed(1)}% active`}
              </span>
            </div>

            {#if isDiscreteVram}
              <div class={styles.slabBar} aria-label="VRAM breakdown">
                <div
                  class={`${styles.slabUsed} ${
                    vramPressure === "bad"
                      ? styles.slabUsedBad
                      : vramPressure === "warn"
                        ? styles.slabUsedWarn
                        : ""
                  }`}
                  style={`width: ${vramWeightsPct.toFixed(1)}%`}
                  title={`Base weights & scratch: ${formatGiB(vramSeg.weightsBytes)}`}
                ></div>
                {#if vramGdnSpecPct > 0}
                  <div
                    class={styles.slabGdnSpec}
                    style={`width: ${vramGdnSpecPct.toFixed(1)}%`}
                    title={`GDN SSM & Spec slabs: ${formatGiB(vramSeg.gdnSpecBytes)}`}
                  ></div>
                {/if}
                {#if vramKvPct > 0}
                  <div
                    class={styles.slabKv}
                    style={`width: ${vramKvPct.toFixed(1)}%`}
                    title={`Paged FP8 KV cache: ${formatGiB(vramSeg.kvBytes)}`}
                  ></div>
                {/if}
              </div>

              <div class={styles.slabLegend}>
                <div class={styles.legendItem}>
                  <span class={styles.legendKey}>
                    <span class={`${styles.swatch} ${styles.swatchUsed}`}></span>{frame?.shm ? "Weights / base" : "VRAM used"}
                  </span>
                  <span class={`mono ${styles.legendVal}`}>
                    {frame?.shm ? formatGiB(vramSeg.weightsBytes) : `${formatGiB(vramUsed)} / ${formatGiB(vramTotal)}`}
                  </span>
                </div>
                <div class={styles.legendItem}>
                  <span class={styles.legendKey}>
                    <span class={styles.swatch} style="background: var(--sm-decode);"></span>{frame?.shm ? "FP8 KV / GDN" : "VRAM free"}
                  </span>
                  <span class={`mono ${styles.legendVal}`}>
                    {frame?.shm
                      ? `${formatMiB(vramSeg.kvBytes)} · ${formatMiB(vramSeg.gdnSpecBytes)}`
                      : formatGiB(Math.max(0, vramTotal - vramUsed))}
                  </span>
                </div>
                <div class={styles.legendItem}>
                  <span class={styles.legendKey}>
                    <span class={`${styles.swatch} ${styles.swatchCache}`}></span>{hostKvSwapMib > 0 ? "Host KV swap" : "Host DDR5 avail"}
                  </span>
                  <span class={`mono ${styles.legendVal}`}>
                    {hostKvSwapMib > 0
                      ? `${hostKvSwapMib.toFixed(0)} MiB`
                      : frame
                        ? formatGiB(frame.memory.available_bytes)
                        : "--"}
                  </span>
                </div>
              </div>
            {:else}
              <div class={styles.slabBar} aria-label="Memory breakdown">
                <div
                  class={`${styles.slabUsed} ${
                    memPressure === "bad"
                      ? styles.slabUsedBad
                      : memPressure === "warn"
                        ? styles.slabUsedWarn
                        : ""
                  }`}
                  style={`width: ${memUsedPct.toFixed(1)}%`}
                  title={`Active used: ${frame ? formatGiB(frame.memory.used_bytes) : "--"}`}
                ></div>
                <div
                  class={styles.slabCache}
                  style={`width: ${memCachePct.toFixed(1)}%`}
                  title={`Page cache: ${formatGiB(memCacheOnlyBytes)}`}
                ></div>
              </div>

              <div class={styles.slabLegend}>
                <div class={styles.legendItem}>
                  <span class={styles.legendKey}>
                    <span class={`${styles.swatch} ${styles.swatchUsed}`}></span>Active used
                  </span>
                  <span class={`mono ${styles.legendVal}`}>
                    {frame ? formatGiB(frame.memory.used_bytes) : "--"}
                  </span>
                </div>
                <div class={styles.legendItem}>
                  <span class={styles.legendKey}>
                    <span class={`${styles.swatch} ${styles.swatchCache}`}></span>Page cache
                  </span>
                  <span class={`mono ${styles.legendVal}`}>
                    {frame ? formatGiB(frame.memory.cached_bytes) : "--"}
                  </span>
                </div>
                <div class={styles.legendItem}>
                  <span class={styles.legendKey}>
                    <span class={`${styles.swatch} ${styles.swatchFree}`}></span>Available
                  </span>
                  <span class={`mono ${styles.legendVal}`}>
                    {frame ? formatGiB(frame.memory.available_bytes) : "--"}
                  </span>
                </div>
              </div>
            {/if}
          </div>

          <div class={`panel-surface ${styles.archBlock}`}>
            <div class={styles.blockHeader}>
              <span class={styles.blockTitle}>Memory controller activity</span>
              <span class={`mono ${styles.blockStat}`}>
                {memCtrlSummary.headline}
              </span>
            </div>

            <div class={styles.meterTrack}>
              <div
                class={`${styles.meterFill} ${
                  memCtrlSummary.barPct >= 85
                    ? styles.meterFillWarn
                    : styles.meterFillOk
                }`}
                style={`width: ${memCtrlSummary.barPct.toFixed(1)}%`}
              ></div>
            </div>

            <div class={styles.busRow}>
              <span>{memCtrlSummary.hardwareRef}</span>
              <span class="mono">{memCtrlSummary.provenanceNote}</span>
            </div>

            <div class={styles.busRow}>
              <span>Path contention (Decode vs Prefill)</span>
              <span class={`mono ${toneTextClass(pathContention.tone)}`}>
                {pathContention.label}
              </span>
            </div>

            {#if busSparkPoints}
              <div class={styles.sparklineWrap} title="Last 12s: Green = NVML memory controller active %, Muted = SM util %">
                <svg class={styles.sparklineSvg} viewBox="0 0 240 30" preserveAspectRatio="none">
                  <polyline
                    fill="none"
                    stroke="var(--line-strong)"
                    stroke-width="1.2"
                    points={smSparkPoints}
                  />
                  <polyline
                    fill="none"
                    stroke="var(--ok)"
                    stroke-width="1.6"
                    points={busSparkPoints}
                  />
                </svg>
              </div>
            {/if}
          </div>

          <div class={`panel-surface ${styles.archBlock}`}>
            <div class={styles.blockHeader}>
              <span class={styles.blockTitle}>L2 cache residency</span>
              <span class={`mono ${styles.blockStat}`}>
                {formatMiB(l2TotalBytes)} total{l2HwCapBytes > 0 ? ` · ${formatMiB(l2HwCapBytes)} persist cap` : ""}
              </span>
            </div>

            <div class={styles.meterTrack}>
              <div
                class={`${styles.meterFill} ${styles.meterFillOk}`}
                style={`width: ${l2PinnedPct.toFixed(1)}%`}
              ></div>
              {#if l2HwCapPct > 0}
                <div
                  class={styles.l2CapMarker}
                  style={`left: ${l2HwCapPct.toFixed(1)}%`}
                  title={`Hardware persisting L2 cap: ${formatMiB(l2HwCapBytes)}`}
                ></div>
              {/if}
            </div>

            <div class={styles.busRow}>
              {#if frame?.shm}
                <span>Pinned: {frame.shm.l2_owner}</span>
                <span class="mono">
                  {formatMiB(l2PinnedBytes)} pinned · {formatMiB(Math.max(0, l2TotalBytes - l2PinnedBytes))} streaming
                </span>
              {:else}
                <span>Streaming L2 pool (SHM drop box idle)</span>
                <span class="mono">{formatMiB(l2TotalBytes)} free</span>
              {/if}
            </div>
          </div>

          <div class={`panel-surface ${styles.archBlock}`}>
            <div class={styles.blockHeader}>
              <span class={styles.blockTitle}>Power draw & CUDA Graph health</span>
              <span class={`mono ${styles.blockStat} ${toneTextClass(powerRegime.tone)}`}>
                {powerRegime.label}
              </span>
            </div>

            <div class={styles.meterTrack}>
              <div
                class={`${styles.meterFill} ${
                  powerRegime.tone === "bad"
                    ? styles.meterFillBad
                    : powerRegime.tone === "warn"
                      ? styles.meterFillWarn
                      : styles.meterFillOk
                }`}
                style={`width: ${powerRegime.powerPct.toFixed(1)}%`}
              ></div>
            </div>

            <div class={styles.busRow}>
              <span>{powerRegime.detail}</span>
              <span class="mono">
                {frame?.gpu.available
                  ? `${frame.gpu.power_w.toFixed(0)} W${powerRegime.tokPerW > 0 ? ` · ${powerRegime.tokPerW.toFixed(2)} tok/W` : ""}`
                  : "-- W"}
              </span>
            </div>

            <div class={styles.busRow}>
              <span>CUDA Graphs & Spec</span>
              <span class={`mono ${toneTextClass(cudaGraphHealth.tone)}`} title={cudaGraphHealth.detail}>
                {cudaGraphHealth.label} · {cudaGraphHealth.detail}
              </span>
            </div>

            {#if powerSparkPoints}
              <div class={styles.sparklineWrap} title="Last 12s: Amber = power % of TDP, Muted = SM util %">
                <svg class={styles.sparklineSvg} viewBox="0 0 240 30" preserveAspectRatio="none">
                  <polyline
                    fill="none"
                    stroke="var(--line-strong)"
                    stroke-width="1.2"
                    points={smSparkPoints}
                  />
                  <polyline
                    fill="none"
                    stroke={powerRegime.tone === "bad" ? "var(--bad)" : "var(--sm-prefill)"}
                    stroke-width="1.6"
                    points={powerSparkPoints}
                  />
                </svg>
              </div>
            {/if}
          </div>
        </div>

        <!-- Right: Dynamic Compute SM / CU Grid -->
        <div class={`panel-surface ${styles.smPanel}`}>
          <div class={styles.smHeaderRow}>
            <span class={styles.blockTitle}>
              Compute grid ({topo.sm_count} {topo.vendor === "NVIDIA" ? "SMs" : "GPU cores"})
            </span>

            <div class={styles.modeGroup} role="group" aria-label="Compute grid mode">
              <button
                type="button"
                class={`${styles.modeBtn} ${smViewMode === "standard" ? styles.modeBtnActive : ""}`}
                onclick={() => (smViewMode = "standard")}
              >
                Standard
              </button>
              <button
                type="button"
                class={`${styles.modeBtn} ${smViewMode === "phase" ? styles.modeBtnActive : ""}`}
                onclick={() => (smViewMode = "phase")}
              >
                Prefill / Decode
              </button>
              <button
                type="button"
                class={`${styles.modeBtn} ${smViewMode === "time" ? styles.modeBtnActive : ""}`}
                onclick={() => (smViewMode = "time")}
              >
                SM Time (ms)
              </button>
              <button
                type="button"
                class={styles.modeBtn}
                onclick={() => store.openSmTimeline()}
                title="Open SM allocation & wasted-SM timeline"
              >
                Timeline ↗
              </button>
            </div>
          </div>

          <div class={styles.smLegendRow}>
            <div class={styles.smLegendItems}>
              {#if smViewMode === "standard"}
                <span class={styles.smLegendItem}>
                  <span class={styles.smDot} style="background: var(--ok);"></span>Active (all SMs)
                </span>
              {:else}
                <span class={styles.smLegendItem}>
                  <span class={styles.smDot} style="background: var(--sm-decode);"></span>Decode{hasSmSplit ? ` (${decodeSms})` : ""}
                </span>
                <span class={styles.smLegendItem}>
                  <span class={styles.smDot} style="background: var(--sm-prefill);"></span>Prefill{hasSmSplit ? ` (${prefillSms})` : ""}
                </span>
              {/if}
              <span class={styles.smLegendItem}>
                <span class={styles.smDot} style="background: var(--surface); border: 1px solid var(--line);"></span>Idle
              </span>
            </div>
            <span class="mono">
              {#if smViewMode === "time"}
                {frame?.shm ? "Engine step ms" : `Active ms / ${frameWindowMs}ms tick`}
              {:else if recentSmSplit && !hasSmSplit && !smGridSummary.hasRealSmActive}
                {smGridSummary.summaryLabel} · Last split {recentSmSplit.decodeSms}/{recentSmSplit.prefillSms} ({(recentSmSplit.ageMs / 1000).toFixed(1)}s ago)
              {:else}
                {smGridSummary.summaryLabel}
              {/if}
            </span>
          </div>

          {#if smViewMode !== "standard"}
            <div class={styles.smSplitBarWrap}>
              <div class={styles.smSplitMeta}>
                <span class={hasSmSplit ? styles.smSplitBadgeActive : ""}>
                  {smGridSummary.poolLabel}
                </span>
                <span class="mono">
                  {hasSmSplit
                    ? `${Math.round(splitBarDecodePct)}% blue · ${Math.round(splitBarPrefillPct)}% amber`
                    : recentSmSplit
                      ? `Recent split ${recentSmSplit.decodeSms} / ${recentSmSplit.prefillSms}`
                      : `${smCount}/0 solo`}
                </span>
              </div>
              <div class={styles.smSplitTrack}>
                {#if splitBarDecodePct > 0}
                  <div class={styles.smSplitSegDecode} style={`width: ${splitBarDecodePct.toFixed(1)}%`}></div>
                {/if}
                {#if splitBarPrefillPct > 0}
                  <div class={styles.smSplitSegPrefill} style={`width: ${splitBarPrefillPct.toFixed(1)}%`}></div>
                {/if}
              </div>
            </div>
          {/if}

          <div
            class={styles.smGrid}
            style={`grid-template-columns: repeat(${smCols}, minmax(0, 1fr))`}
          >
            {#each Array.from({ length: smCount }, (_, idx) => idx) as idx}
              {@const role = smCellRole(idx)}
              {@const isActive = role !== "idle"}
              {@const bg = smCellBg(role)}
              {@const cellMs = smCellMs(role)}
              {@const isSplitBoundary = hasSmSplit && idx === decodeSms - 1}
              <button
                type="button"
                class={`mono ${styles.smCell} ${isActive ? styles.smCellActive : ""} ${isSplitBoundary ? styles.smCellSplitEdge : ""} ${selectedSmIdx === idx ? styles.smCellSelected : ""}`}
                style={`background-color: ${bg}`}
                title={`Click to inspect SM ${idx} · ${role}${isActive ? ` · ${cellMs.toFixed(1)} ms` : ""}`}
                onclick={() => (selectedSmIdx = selectedSmIdx === idx ? null : idx)}
              >
                {smViewMode === "time" ? (isActive ? formatSmCellMs(cellMs) : "·") : idx}
              </button>
            {/each}
          </div>

          {#if selectedSmXray}
            {@const x = selectedSmXray}
            {@const p = x.profile}
            <div class={`panel-surface ${styles.xrayPanel}`}>
              <div class={styles.xrayHeader}>
                <span class={styles.xrayTitle}>
                  SM #{x.idx} X-Ray · {p.kernelLabel} ({x.role}{x.ms > 0 ? ` · ${x.ms.toFixed(1)} ms` : ""})
                </span>
                <button
                  type="button"
                  class={styles.xrayClose}
                  onclick={() => (selectedSmIdx = null)}
                >
                  Close
                </button>
              </div>

              <div class={styles.xraySubGrid}>
                {#each [0, 1, 2, 3] as sp}
                  <div class={`inner-tile ${styles.xraySubPart}`}>
                    <span class="mono" style="color: var(--muted);">Sub-Part {sp} · 16K Regs</span>
                    <div class={styles.xrayUnitRow}>
                      <span>32 CUDA</span>
                      <span class={`mono ${styles.xrayUnitTag} ${p.cudaActive ? (x.role === "decode" ? styles.xrayUnitDecode : styles.xrayUnitOn) : ""}`}>
                        {p.cudaActive ? "ACTIVE" : "IDLE"}
                      </span>
                    </div>
                    <div class={styles.xrayUnitRow}>
                      <span>1 Tensor G5</span>
                      <span class={`mono ${styles.xrayUnitTag} ${p.tensorActive ? styles.xrayUnitTensor : ""}`}>
                        {p.tensorActive ? "ACTIVE" : "IDLE"}
                      </span>
                    </div>
                  </div>
                {/each}
              </div>

              <div>
                <div class={styles.busRow} style="margin-bottom: 4px;">
                  <span>Unified L1 / Shared Memory ({p.l1TotalKib} KiB)</span>
                  <span class="mono">
                    {p.smemKib} KiB SMEM · {p.l1CacheKib} KiB L1 cache · 65K regs
                  </span>
                </div>
                <div class={styles.meterTrack}>
                  <div
                    class={styles.slabGdnSpec}
                    style={`width: ${((p.smemKib / p.l1TotalKib) * 100).toFixed(1)}%`}
                    title={`Shared Memory: ${p.smemKib} KiB`}
                  ></div>
                  <div
                    class={styles.slabKv}
                    style={`width: ${((p.l1CacheKib / p.l1TotalKib) * 100).toFixed(1)}%`}
                    title={`L1 Data Cache: ${p.l1CacheKib} KiB`}
                  ></div>
                </div>
              </div>

              <div class={styles.xrayPipeNote}>
                {p.pipeSummary} · {p.provenance === "kernel" ? "Live SHM kernel profile (0% GPU overhead)" : "Estimated from NVML phase (live cycle counters off to preserve full speed)"}
              </div>
            </div>
          {/if}

          <div class={styles.smFooter}>
            <div class={`inner-tile ${styles.miniMetric}`}>
              <span class={styles.miniLabel}>Clock ratio</span>
              <span class={`mono ${styles.miniVal}`}>
                {frame?.gpu.available && frame.gpu.max_clock_mhz > 0
                  ? `${((frame.gpu.clock_mhz / frame.gpu.max_clock_mhz) * 100).toFixed(0)}%`
                  : "--"}
              </span>
            </div>
            <div class={`inner-tile ${styles.miniMetric}`}>
              <span class={styles.miniLabel}>NVMe I/O ({frame?.disk.device ?? "disk"})</span>
              <span class={`mono ${styles.miniVal}`}>
                {frame ? `R ${frame.disk.read_mb_s.toFixed(1)} · W ${frame.disk.write_mb_s.toFixed(1)} MB/s` : "--"}
              </span>
            </div>
            <div class={`inner-tile ${styles.miniMetric}`}>
              <span class={styles.miniLabel}>Active GPU procs</span>
              <span class={`mono ${styles.miniVal}`}>
                {frame ? `${frame.gpu.processes.length}` : "0"}
              </span>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- Model-POV iMessage Live Traffic Feed (User incoming left, Model outgoing right in iMessage blue) -->
    <section class={`card-surface ${styles.chatCard}`} aria-label="Live request messages from model perspective">
      <div class={styles.sectionHeader}>
        <h2 class={styles.sectionTitle}>Live GPU Messages · Model POV</h2>
        <div class={styles.chatHeaderRight}>
          <span class={`mono ${styles.sectionSubtitle}`}>
            {liveGenEvents.length > 0
              ? `Last ${liveGenEvents.length} reqs · In ${totalFeedPromptTok.toLocaleString()} tok · Out ${totalFeedOutTok.toLocaleString()} tok`
              : "Waiting for incoming requests..."}
          </span>
          <button
            type="button"
            class={styles.xrayClose}
            onclick={() => {
              if (!pauseChatFeed) {
                frozenChatEvents = [...liveGenEvents];
              }
              pauseChatFeed = !pauseChatFeed;
            }}
          >
            {pauseChatFeed ? "Resume live" : "Pause feed"}
          </button>
        </div>
      </div>

      <div class={`panel-surface ${styles.chatThread}`}>
        {#if displayedChatEvents.length === 0}
          <div class={styles.chatRowLeft}>
            <span class={`mono ${styles.chatSenderMeta}`}>User (incoming prefill)</span>
            <div class={styles.bubbleIncoming}>
              <span>No completed generations logged yet on {node.id}.</span>
              <span class={`mono ${styles.bubbleSub}`}>Requests stream here automatically as the server completes turns.</span>
            </div>
          </div>
        {:else}
          {#each displayedChatEvents as ev (ev.logId)}
            {@const cachePct = ev.promptTokens > 0 ? (ev.cachedTokens / ev.promptTokens) * 100 : 0}
            <div class={styles.chatPair}>
              <div class={styles.chatRowLeft}>
                <span class={`mono ${styles.chatSenderMeta}`}>
                  User · {ev.requestId} · {formatTimeShort(ev.tsMs).slice(0, 8)}
                </span>
                <div class={styles.bubbleIncoming}>
                  <span>
                    Incoming prompt: <strong>{ev.promptTokens.toLocaleString()} tok</strong>{cachePct > 0 ? ` (${cachePct.toFixed(0)}% cached)` : ""}
                  </span>
                  <span class={`mono ${styles.bubbleSub}`}>
                    Prefill {ev.prefillMs.toFixed(1)} ms · {Math.round(ev.prefillTokPerS).toLocaleString()} tok/s · TTFT {ev.ttftMs.toFixed(1)} ms
                  </span>
                </div>
              </div>

              <div class={styles.chatRowRight}>
                <div class={styles.bubbleOutgoing}>
                  <span>
                    Sent <strong>{ev.completionTokens.toLocaleString()} tok</strong> @ <strong>{ev.decodeTokPerS.toFixed(1)} tok/s</strong>
                  </span>
                  <span class={`mono ${styles.bubbleSub}`}>
                    {ev.decodeTokPerS > 0 ? `${(1000 / ev.decodeTokPerS).toFixed(1)} ms/tok` : "--"}{ev.avgEmit > 0 ? ` · DFlash2 ${ev.avgEmit.toFixed(2)} tok/step` : ""}{ev.verifyMs > 0 ? ` · ${(ev.verifyMs / 1000).toFixed(2)}s decode` : ""}
                  </span>
                </div>
                <span class={`mono ${styles.chatReceipt}`}>
                  Delivered to user · {ev.finishReason}
                </span>
              </div>
            </div>
          {/each}
        {/if}

        {#if !pauseChatFeed && frame && frame.gpu.available && frame.gpu.sm_util_pct >= 20}
          <div class={styles.chatRowRight}>
            <div class={styles.typingBubble}>
              <span class={styles.typingDots} aria-hidden="true">
                <span class={styles.typingDot}></span>
                <span class={styles.typingDot}></span>
                <span class={styles.typingDot}></span>
              </span>
              <span class="mono">
                {frame.shm?.model ?? topo.chip_name} {nvmlPhase === "prefill" ? "reading prompt" : "streaming reply"}{liveBatchDisplay > 0 ? ` (B=${liveBatchDisplay})` : ""}
              </span>
            </div>
          </div>
        {/if}
      </div>
    </section>

    <!-- Engine Internals Card (shown automatically when SHM drop box is attached) -->
    {#if frame?.shm}
      {@const shm = frame.shm}
      <section class={`card-surface ${styles.cardBox}`}>
        <div class={styles.sectionHeader}>
          <h2 class={styles.sectionTitle}>Engine internals · {shm.engine}</h2>
          <span class={`mono ${styles.sectionSubtitle}`}>{shm.model}</span>
        </div>

        <div class={styles.shmGrid}>
          <div class={`inner-tile ${styles.miniMetric}`}>
            <span class={styles.miniLabel}>Active batch</span>
            <span class={`num ${styles.vitalValue}`}>B={shm.active_batch}</span>
          </div>
          <div class={`inner-tile ${styles.miniMetric}`}>
            <span class={styles.miniLabel}>KV cache pages</span>
            <span class={`mono ${styles.miniVal}`}>
              {shm.kv_used_pages} / {shm.kv_total_pages}
            </span>
          </div>
          <div class={`inner-tile ${styles.miniMetric}`}>
            <span class={styles.miniLabel}>Prefix cache hit</span>
            <span class={`mono ${styles.miniVal} ${styles.toneOkText}`}>
              {shm.prefix_hit_pct.toFixed(1)}%
            </span>
          </div>
          <div class={`inner-tile ${styles.miniMetric}`}>
            <span class={styles.miniLabel}>GDN / Spec slabs</span>
            <span class={`mono ${styles.miniVal}`}>
              {shm.gdn_slab_mib.toFixed(0)} / {shm.spec_slab_mib.toFixed(0)} MiB
            </span>
          </div>
          <div class={`inner-tile ${styles.miniMetric}`}>
            <span class={styles.miniLabel}>SM partition</span>
            <span class={`mono ${styles.miniVal}`}>
              {hasSmSplit ? `${decodeSms} dec / ${prefillSms} pf` : `Full (${topo.sm_count})`}
            </span>
          </div>
          <div class={`inner-tile ${styles.miniMetric}`}>
            <span class={styles.miniLabel}>Host KV swap</span>
            <span class={`mono ${styles.miniVal}`}>
              {hostKvSwapMib > 0 ? `${hostKvSwapMib.toFixed(0)} MiB` : "0 MiB"}
            </span>
          </div>
        </div>

        {#if shm.dflash_accept_hist.length > 0 && dflashSummary.rounds > 0}
          <div class={styles.dflashWrap}>
            <div class={styles.blockHeader}>
              <span class={styles.miniLabel}>
                DFlash2 speculative acceptance ({dflashSummary.rounds.toLocaleString()} rounds)
              </span>
              <span class={`mono ${styles.miniLabel} ${styles.toneOkText}`}>
                Mean {dflashSummary.meanEmit.toFixed(2)} tok/step
              </span>
            </div>
            <div class={`panel-surface ${styles.dflashBars}`}>
              {#each shm.dflash_accept_hist as count, bin}
                <div class={styles.dflashCol} title={`+${bin} accepted: ${count} rounds`}>
                  <div
                    class={styles.dflashBar}
                    style={`height: ${Math.max(4, (count / maxDflashBin) * 100).toFixed(0)}%`}
                  ></div>
                  <span class={`mono ${styles.coreIdx}`}>+{bin}</span>
                </div>
              {/each}
            </div>
          </div>
        {/if}

        {#if shm.layer_timings_ms.length > 0}
          <div>
            <div class={styles.blockHeader} style="margin-bottom: 6px;">
              <span class={styles.miniLabel}>
                Per-layer decode latency ({shm.layer_timings_ms.length} layers, peak {maxLayerMs.toFixed(2)} ms)
              </span>
            </div>
            <div class={`panel-surface ${styles.layerBars}`}>
              {#each shm.layer_timings_ms as ms, idx}
                <div
                  class={`${styles.layerBar} ${(idx + 1) % 4 === 0 ? styles.layerBarAttn : ""}`}
                  style={`height: ${Math.max(6, (ms / maxLayerMs) * 100).toFixed(0)}%`}
                  title={`Layer ${idx}: ${ms.toFixed(2)} ms`}
                ></div>
              {/each}
            </div>
          </div>
        {/if}
      </section>
    {/if}

    <!-- Lower Row: Interconnect + CPU & Active GPU Processes -->
    <div class={styles.lowerGrid}>
      <!-- Host CPU & Interconnect -->
      <section class={`card-surface ${styles.cardBox}`}>
        <div class={styles.sectionHeader}>
          <h2 class={styles.sectionTitle}>Host CPU & fabric</h2>
          <span class={`mono ${styles.sectionSubtitle}`}>
            {topo.cpu_model} · {topo.cpu_p_cores}P / {topo.cpu_e_cores}E
          </span>
        </div>

        {#if frame && frame.cpu.per_core_util_pct.length > 24}
          <div class={`panel-surface ${styles.cpuHeatmapWrap}`}>
            <div class={`mono ${styles.cpuHeatMeta}`}>
              <span>Avg {frame.cpu.total_util_pct.toFixed(1)}% · {cpuStats.activeCount} / {cpuStats.count} active cores</span>
              <span>Peak CPU {cpuStats.peakIdx} ({cpuStats.peakPct.toFixed(0)}%)</span>
            </div>
            <div class={styles.cpuHeatmap}>
              {#each frame.cpu.per_core_util_pct as util, idx}
                {@const isP = frame.cpu.core_is_p_core[idx] ?? true}
                {@const heatColor = util >= 80
                  ? "var(--warn)"
                  : util >= 25
                    ? "var(--ok)"
                    : util >= 5
                      ? "var(--line-strong)"
                      : "var(--surface)"}
                <div
                  class={styles.cpuHeatCell}
                  style={`background-color: ${heatColor}`}
                  title={`CPU ${idx} (${isP ? "P" : "E"}): ${util.toFixed(1)}%`}
                ></div>
              {/each}
            </div>
            {#if hotCpuCores.length > 0}
              <div class={styles.hotCoresRow}>
                {#each hotCpuCores as hc}
                  <span class={`mono ${styles.hotCorePill}`}>
                    CPU {hc.core}{cpuStats.count >= 64 ? ` [N${hc.numaNode}]` : ""}: {hc.utilPct.toFixed(0)}%
                  </span>
                {/each}
                {#if primaryGpuProc}
                  <span
                    class={`mono ${styles.hotCorePill} ${primaryGpuProc.delta_major_faults > 0 ? styles.toneBadText : ""}`}
                    title={`Worker ${primaryGpuProc.name} (PID ${primaryGpuProc.pid})`}
                  >
                    {primaryGpuProc.name}: {primaryGpuProc.nonvoluntary_ctxt_switches.toLocaleString()} preemp · {primaryGpuProc.major_faults} maj flt
                  </span>
                {/if}
              </div>
            {/if}
          </div>
        {:else if frame && frame.cpu.per_core_util_pct.length > 0}
          <div class={`panel-surface ${styles.cpuBars}`}>
            {#each frame.cpu.per_core_util_pct as util, idx}
              {@const isP = frame.cpu.core_is_p_core[idx] ?? true}
              <div class={styles.coreCol} title={`CPU ${idx} (${isP ? "P" : "E"}): ${util.toFixed(0)}%`}>
                <div class={styles.coreTrack}>
                  <div
                    class={isP ? styles.coreFillP : styles.coreFillE}
                    style={`height: ${Math.max(4, Math.min(100, util)).toFixed(0)}%`}
                  ></div>
                </div>
                <span class={`mono ${styles.coreIdx}`}>{idx}</span>
              </div>
            {/each}
          </div>
        {/if}

        <div class={styles.blockHeader}>
          <span class={styles.blockTitle}>RoCE v2 / InfiniBand ports</span>
          <span class={`mono ${styles.blockStat}`}>
            {frame
              ? `TX ${frame.interconnect.total_tx_gbps.toFixed(2)} · RX ${frame.interconnect.total_rx_gbps.toFixed(2)} Gbps`
              : "--"}
          </span>
        </div>

        {#if frame && frame.interconnect.ports.length > 0}
          <div class={styles.portList}>
            {#each frame.interconnect.ports as port}
              {@const active = port.state.includes("ACTIVE")}
              <div class={`inner-tile ${styles.portRow}`}>
                <span class={`mono ${styles.portName}`}>{port.name}</span>
                <span class={`mono ${active ? styles.portStateOk : styles.portStateMuted}`}>
                  {active ? "Active" : "Down"} · {port.rate.split(" ")[0]}G
                </span>
                <span class="mono">
                  TX {port.tx_gbps.toFixed(2)} / RX {port.rx_gbps.toFixed(2)}
                </span>
                <span
                  class={`mono ${styles.numCell} ${port.errors_total > 0 ? styles.toneBadText : ""}`}
                >
                  {port.errors_total} err
                </span>
              </div>
            {/each}
          </div>
        {:else}
          <div class={`inner-tile ${styles.diskStrip}`}>
            <span>Interconnect fabric</span>
            <span class="mono">{topo.interconnect}</span>
          </div>
        {/if}
      </section>

      <!-- Active GPU Compute Processes -->
      <section class={`card-surface ${styles.cardBox}`}>
        <div class={styles.sectionHeader}>
          <h2 class={styles.sectionTitle}>Active GPU compute processes</h2>
          <span class={`mono ${styles.sectionSubtitle}`}>
            NVML · 0 MiB probe footprint
          </span>
        </div>

        {#if frame && frame.gpu.processes.length > 0}
          <div class={`panel-surface ${styles.tableWrap}`}>
            <table class={styles.table}>
              <thead>
                <tr>
                  <th>PID</th>
                  <th>Process</th>
                  <th class={styles.numCell}>GPU memory</th>
                  <th class={styles.numCell}>Ctx switches</th>
                  <th class={styles.numCell}>Maj faults</th>
                </tr>
              </thead>
              <tbody>
                {#each frame.gpu.processes as proc}
                  <tr>
                    <td class="mono">{proc.pid}</td>
                    <td class="mono">{proc.name}</td>
                    <td class={`mono ${styles.numCell}`}>
                      {(proc.gpu_mem_mib / 1024).toFixed(2)} GiB
                    </td>
                    <td class={`mono ${styles.numCell}`}>
                      {proc.voluntary_ctxt_switches.toLocaleString()} / {proc.nonvoluntary_ctxt_switches.toLocaleString()}
                    </td>
                    <td
                      class={`mono ${styles.numCell} ${
                        proc.delta_major_faults > 0 ? styles.toneBadText : ""
                      }`}
                    >
                      {proc.major_faults}
                    </td>
                  </tr>
                {/each}
              </tbody>
            </table>
          </div>
        {:else}
          <div class={`panel-surface ${styles.emptyCard}`} style="padding: 28px;">
            No active CUDA compute processes detected on this node.
          </div>
        {/if}
      </section>
    </div>
  {/if}
</div>
