<script lang="ts">
  import {
    classifyPressure,
    classifyTemp,
    classifyThrottle,
    formatGiB,
    formatMiB,
  } from "../lib/format";
  import { store } from "../lib/store.svelte";
  import styles from "./SiliconView.module.css";

  const node = $derived(store.selectedNode);
  const topo = $derived(node?.topology ?? null);
  const frame = $derived(node?.latest ?? null);

  const throttle = $derived(
    frame ? classifyThrottle(frame.gpu.throttle_reasons) : { tone: "neutral" as const, label: "No data" },
  );

  const tempTone = $derived(frame && frame.gpu.available ? classifyTemp(frame.gpu.temp_c) : "neutral");

  const memTotal = $derived(frame?.memory.total_bytes || topo?.memory_total_bytes || 1);
  const memUsedPct = $derived(frame ? Math.min(100, (frame.memory.used_bytes / memTotal) * 100) : 0);
  const memCacheOnlyBytes = $derived(
    frame ? Math.max(0, Math.min(frame.memory.cached_bytes, frame.memory.available_bytes)) : 0,
  );
  const memCachePct = $derived(
    frame ? Math.min(100 - memUsedPct, (memCacheOnlyBytes / memTotal) * 100) : 0,
  );
  const memPressure = $derived(classifyPressure(memUsedPct));

  const effectiveBwGbps = $derived(
    frame && topo ? ((frame.gpu.mem_ctrl_util_pct / 100) * topo.peak_bandwidth_gbps) : 0,
  );

  const smCount = $derived(Math.min(topo?.sm_count ?? 48, 160));
  const smCols = $derived(smCount <= 24 ? 6 : smCount <= 48 ? 8 : smCount <= 80 ? 10 : 12);
  const activeSmCount = $derived(
    frame ? Math.round(((frame.gpu.available ? frame.gpu.sm_util_pct : frame.cpu.total_util_pct) / 100) * smCount) : 0,
  );

  const l2TotalBytes = $derived(topo?.l2_cache_bytes || 24 * 1024 * 1024);
  const l2PinnedBytes = $derived(frame?.shm?.l2_pinned_bytes ?? 0);
  const l2PinnedPct = $derived(Math.min(100, (l2PinnedBytes / l2TotalBytes) * 100));

  const maxLayerMs = $derived(
    frame?.shm?.layer_timings_ms.length
      ? Math.max(...frame.shm.layer_timings_ms, 0.01)
      : 1,
  );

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
            class={`num ${styles.vitalValue} ${toneTextClass(throttle.tone)}`}
            style="font-size: 16px; padding-top: 3px;"
          >
            {throttle.label}
          </span>
          <span class={`mono ${styles.vitalSub}`}>
            {frame?.gpu.available ? `0x${frame.gpu.throttle_mask.toString(16).padStart(4, "0")}` : "Host mode"}
          </span>
        </div>
      </div>
    </section>

    <!-- Interactive Data-Driven Silicon Block Diagram -->
    <section class={`card-surface ${styles.schematicCard}`}>
      <div class={styles.sectionHeader}>
        <h2 class={styles.sectionTitle}>Silicon architecture map</h2>
        <span class={`mono ${styles.sectionSubtitle}`}>
          {topo.memory_type} · {formatGiB(topo.memory_total_bytes)} · {topo.peak_bandwidth_gbps.toFixed(0)} GB/s peak
        </span>
      </div>

      <div class={styles.diagramGrid}>
        <!-- Left: Memory Slabs + Memory Bus + L2 Cache -->
        <div class={styles.leftStack}>
          <div class={`panel-surface ${styles.archBlock}`}>
            <div class={styles.blockHeader}>
              <span class={styles.blockTitle}>
                {topo.unified_memory ? "Unified memory slab map" : "Memory allocation map"}
              </span>
              <span class={`mono ${styles.blockStat}`}>
                {memUsedPct.toFixed(1)}% active
              </span>
            </div>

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
          </div>

          <div class={`panel-surface ${styles.archBlock}`}>
            <div class={styles.blockHeader}>
              <span class={styles.blockTitle}>Memory bus flow</span>
              <span class={`mono ${styles.blockStat}`}>
                {effectiveBwGbps.toFixed(1)} / {topo.peak_bandwidth_gbps.toFixed(0)} GB/s
              </span>
            </div>

            <div class={styles.meterTrack}>
              <div
                class={`${styles.meterFill} ${
                  (frame?.gpu.mem_ctrl_util_pct ?? 0) >= 85
                    ? styles.meterFillWarn
                    : styles.meterFillOk
                }`}
                style={`width: ${Math.min(100, frame?.gpu.mem_ctrl_util_pct ?? 0).toFixed(1)}%`}
              ></div>
            </div>

            <div class={styles.busRow}>
              <span>{topo.memory_type} controller</span>
              <span class="mono">
                {frame?.gpu.available ? `${frame.gpu.mem_ctrl_util_pct.toFixed(0)}% bus load` : "Unified host bus"}
              </span>
            </div>
          </div>

          <div class={`panel-surface ${styles.archBlock}`}>
            <div class={styles.blockHeader}>
              <span class={styles.blockTitle}>L2 cache residency</span>
              <span class={`mono ${styles.blockStat}`}>{formatMiB(l2TotalBytes)} total</span>
            </div>

            <div class={styles.meterTrack}>
              <div
                class={`${styles.meterFill} ${styles.meterFillOk}`}
                style={`width: ${l2PinnedPct.toFixed(1)}%`}
              ></div>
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
        </div>

        <!-- Right: Dynamic Compute SM / CU Grid -->
        <div class={`panel-surface ${styles.smPanel}`}>
          <div class={styles.blockHeader}>
            <span class={styles.blockTitle}>
              Compute grid ({topo.sm_count} {topo.vendor === "NVIDIA" ? "SMs" : "GPU cores"})
            </span>
            <span class={`mono ${styles.blockStat}`}>
              {activeSmCount} / {smCount} active blocks
            </span>
          </div>

          <div
            class={styles.smGrid}
            style={`grid-template-columns: repeat(${smCols}, minmax(0, 1fr))`}
          >
            {#each Array.from({ length: smCount }, (_, idx) => idx) as idx}
              {@const isActive = idx < activeSmCount}
              {@const bg = isActive
                ? throttle.tone === "bad"
                  ? "var(--bad)"
                  : throttle.tone === "warn"
                    ? "var(--warn)"
                    : "var(--ok)"
                : "var(--surface)"}
              <div
                class={`mono ${styles.smCell} ${isActive ? styles.smCellActive : ""}`}
                style={`background-color: ${bg}`}
                title={`SM ${idx}`}
              >
                {idx}
              </div>
            {/each}
          </div>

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
        </div>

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

        {#if frame && frame.cpu.per_core_util_pct.length > 0}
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
