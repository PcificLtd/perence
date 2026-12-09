<script lang="ts">
  import {
    classifyThrottle,
    formatBenchmarkMarkdown,
    formatDurationMs,
    formatGiB,
    formatTimeShort,
    isLowerBetterMetric,
  } from "../lib/format";
  import { store } from "../lib/store.svelte";
  import type { RunComparison, RunReplay } from "../lib/types";
  import styles from "./BenchmarksView.module.css";

  let selectedRunId = $state<string | null>(null);
  let replay = $state<RunReplay | null>(null);
  let replayError = $state<string | null>(null);
  let scrubIdx = $state(0);
  let playing = $state(false);
  let dvrCanvas: HTMLCanvasElement | null = $state(null);

  let compareA = $state<string>("");
  let compareB = $state<string>("");
  let comparison = $state<RunComparison | null>(null);
  let copiedMd = $state(false);

  async function copyComparisonMarkdown() {
    if (!comparison) return;
    const md = formatBenchmarkMarkdown(comparison);
    try {
      await navigator.clipboard.writeText(md);
      copiedMd = true;
      setTimeout(() => (copiedMd = false), 1800);
    } catch {
      copiedMd = false;
    }
  }

  const derivedEfficiencyRows = $derived.by(() => {
    if (!comparison) return [];
    const pickTps = (metrics: Record<string, number>): number | null => {
      for (const k of ["c1_tps", "decode_tps", "soak_tps", "c4_tps", "c8_tps"]) {
        if (typeof metrics[k] === "number" && metrics[k] > 0) return metrics[k];
      }
      return null;
    };
    const a = comparison.run_a;
    const b = comparison.run_b;
    const tpsA = pickTps(a.metrics);
    const tpsB = pickTps(b.metrics);
    const tokWA = tpsA !== null && a.hardware.avg_power_w > 0 ? tpsA / a.hardware.avg_power_w : null;
    const tokWB = tpsB !== null && b.hardware.avg_power_w > 0 ? tpsB / b.hardware.avg_power_w : null;
    const wasteA = Math.max(0, 100 - a.hardware.avg_sm_util_pct);
    const wasteB = Math.max(0, 100 - b.hardware.avg_sm_util_pct);
    return [
      {
        name: "efficiency_tok_per_w",
        a: tokWA,
        b: tokWB,
        delta: tokWA !== null && tokWB !== null ? tokWB - tokWA : null,
        pct_change: tokWA !== null && tokWB !== null && tokWA > 0 ? ((tokWB - tokWA) / tokWA) * 100 : null,
      },
      {
        name: "avg_wasted_sms_pct",
        a: wasteA,
        b: wasteB,
        delta: wasteB - wasteA,
        pct_change: wasteA > 0 ? ((wasteB - wasteA) / wasteA) * 100 : null,
      },
    ];
  });

  // Auto-select most recent run and default A/B pair when runs load
  $effect(() => {
    const runs = store.runs;
    if (runs.length > 0 && !selectedRunId) {
      selectRun(runs[0].id);
    }
    if (runs.length >= 2 && (!compareA || !compareB)) {
      compareA = runs[1].id;
      compareB = runs[0].id;
    } else if (runs.length === 1 && !compareA) {
      compareA = runs[0].id;
      compareB = runs[0].id;
    }
  });

  $effect(() => {
    if (compareA && compareB) {
      store
        .compareRuns(compareA, compareB)
        .then((res) => (comparison = res))
        .catch(() => (comparison = null));
    }
  });

  // Playback timer for DVR scrubber
  $effect(() => {
    if (!playing || !replay || replay.frames.length === 0) return;
    const len = replay.frames.length;
    const timer = setInterval(() => {
      if (scrubIdx + 1 >= len) {
        playing = false;
      } else {
        scrubIdx += 1;
      }
    }, 200);
    return () => clearInterval(timer);
  });

  const activeFrame = $derived(
    replay && replay.frames.length > 0
      ? replay.frames[Math.min(scrubIdx, replay.frames.length - 1)]
      : null,
  );

  const activePhaseName = $derived.by(() => {
    if (!replay || !activeFrame) return "None";
    let current = "Initial";
    for (const p of replay.run.phases) {
      if (p.ts_ms <= activeFrame.ts_ms) {
        current = p.name;
      }
    }
    return current;
  });

  $effect(() => {
    const _theme = store.resolvedTheme;
    const _idx = scrubIdx;
    void _theme;
    void _idx;
    drawDvrCanvas(dvrCanvas, replay, scrubIdx);
  });

  async function selectRun(id: string) {
    selectedRunId = id;
    playing = false;
    scrubIdx = 0;
    replayError = null;
    try {
      replay = await store.loadReplay(id);
    } catch (e) {
      replay = null;
      replayError = e instanceof Error ? e.message : "Failed to load replay";
    }
  }

  function drawDvrCanvas(canvas: HTMLCanvasElement | null, data: RunReplay | null, cursor: number) {
    if (!canvas || !data || data.frames.length < 2) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = rect.width;
    const h = rect.height;
    const cs = getComputedStyle(document.documentElement);
    const cInk = cs.getPropertyValue("--ink").trim() || "#141412";
    const cOk = cs.getPropertyValue("--ok").trim() || "#3f7a4e";
    const cWarn = cs.getPropertyValue("--warn").trim() || "#8a6a22";
    const cMuted = cs.getPropertyValue("--muted").trim() || "#5f5e59";
    const cGrid = cs.getPropertyValue("--chart-grid").trim() || "rgba(20,20,18,0.09)";

    ctx.clearRect(0, 0, w, h);

    const padX = 14;
    const padTop = 18;
    const padBottom = 18;
    const plotW = w - padX * 2;
    const plotH = h - padTop - padBottom;
    const frames = data.frames;
    const maxPower = Math.max(80, ...frames.map((f) => f.gpu.power_w));

    ctx.strokeStyle = cGrid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, padTop);
    ctx.lineTo(w - padX, padTop);
    ctx.moveTo(padX, padTop + plotH / 2);
    ctx.lineTo(w - padX, padTop + plotH / 2);
    ctx.moveTo(padX, padTop + plotH);
    ctx.lineTo(w - padX, padTop + plotH);
    ctx.stroke();

    // SM Util % curve
    ctx.strokeStyle = cOk;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    frames.forEach((f, i) => {
      const x = padX + (i / (frames.length - 1)) * plotW;
      const y = padTop + plotH - (Math.min(100, f.gpu.sm_util_pct) / 100) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Power W curve
    ctx.strokeStyle = cInk;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    frames.forEach((f, i) => {
      const x = padX + (i / (frames.length - 1)) * plotW;
      const y = padTop + plotH - (Math.min(maxPower, f.gpu.power_w) / maxPower) * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Phase markers
    const t0 = frames[0].ts_ms;
    const t1 = Math.max(t0 + 1, frames[frames.length - 1].ts_ms);
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.strokeStyle = cMuted;
    ctx.fillStyle = cMuted;
    ctx.font = '10.5px "Hanken Grotesk Variable", system-ui, sans-serif';
    for (const p of data.run.phases) {
      if (p.ts_ms < t0 || p.ts_ms > t1) continue;
      const x = padX + ((p.ts_ms - t0) / (t1 - t0)) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
      ctx.fillText(p.name, x + 3, padTop - 4);
    }
    ctx.restore();

    // Playhead cursor
    const cx = padX + (Math.min(cursor, frames.length - 1) / (frames.length - 1)) * plotW;
    ctx.strokeStyle = cWarn;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, padTop);
    ctx.lineTo(cx, padTop + plotH);
    ctx.stroke();
  }

  function diffToneClass(metricName: string, delta: number | null): string {
    if (delta === null || Math.abs(delta) < 1e-6) return styles.deltaNeutral;
    const lowerBetter = isLowerBetterMetric(metricName);
    const improved = lowerBetter ? delta < 0 : delta > 0;
    return improved ? styles.deltaOk : styles.deltaBad;
  }

  function formatSigned(val: number | null, suffix = ""): string {
    if (val === null) return "--";
    const sign = val > 0 ? "+" : "";
    return `${sign}${val.toFixed(2)}${suffix}`;
  }
</script>

<div class={styles.root}>
  {#if store.activeRuns.length > 0}
    {#each store.activeRuns as liveRun}
      <section class={`card-surface ${styles.activeBanner}`}>
        <div>
          <h2 class={styles.activeTitle}>Running: {liveRun.name}</h2>
          <div class={`mono ${styles.activeMeta}`}>
            {liveRun.engine} · {liveRun.model} · node {liveRun.node_id} · {liveRun.phases.length} phases · {liveRun.hardware.samples} frames captured
          </div>
        </div>
        <button
          type="button"
          class={styles.btnQuiet}
          onclick={() => (store.activeTab = "timeline")}
        >
          Watch live timeline
        </button>
      </section>
    {/each}
  {/if}

  <div class={styles.splitGrid}>
    <!-- Left: Saved Runs List -->
    <section class={`card-surface ${styles.cardBox}`}>
      <div class={styles.sectionHeader}>
        <h2 class={styles.sectionTitle}>Benchmark runs</h2>
        <span class={`mono ${styles.meta}`}>{store.runs.length} recorded</span>
      </div>

      {#if store.runs.length === 0}
        <div class={`panel-surface ${styles.emptyBox}`}>
          No runs recorded yet. Launch one with:
          <div class="mono" style="margin-top: 8px; color: var(--ink);">
            perence-hub run --name spark-check --node spark-node-1 -- &lt;cmd&gt;
          </div>
        </div>
      {:else}
        <div class={styles.runList}>
          {#each store.runs as run (run.id)}
            {@const duration = run.finished_ms ? run.finished_ms - run.started_ms : Date.now() - run.started_ms}
            <button
              type="button"
              class={`inner-tile ${styles.runItem} ${
                selectedRunId === run.id ? styles.runItemSelected : ""
              }`}
              onclick={() => selectRun(run.id)}
            >
              <div class={styles.runTop}>
                <span class={styles.runName}>{run.name}</span>
                <span
                  class={`mono ${styles.statusTag} ${
                    run.status === "completed"
                      ? styles.statusOk
                      : run.status === "failed"
                        ? styles.statusBad
                        : ""
                  }`}
                >
                  {run.status}
                </span>
              </div>
              <div class={`mono ${styles.runSub}`}>
                {run.node_id} · {run.engine} · {run.model} · {formatDurationMs(duration)} · {run.phases.length} phases
              </div>
              {#if Object.keys(run.metrics).length > 0}
                <div class={styles.metricChips}>
                  {#each Object.entries(run.metrics).slice(0, 4) as [k, v]}
                    <span class={`mono ${styles.metricChip}`}>
                      {k}: {v.toFixed(1)}
                    </span>
                  {/each}
                </div>
              {/if}
            </button>
          {/each}
        </div>
      {/if}
    </section>

    <!-- Right: DVR Time-Travel Scrubber + Side-by-Side A/B Diff -->
    <div style="display: flex; flex-direction: column; gap: 20px;">
      <!-- DVR Replay Scrubber -->
      <section class={`card-surface ${styles.cardBox}`}>
        <div class={styles.sectionHeader}>
          <h2 class={styles.sectionTitle}>
            DVR time-travel replay{replay ? ` · ${replay.run.name}` : ""}
          </h2>
          <span class={`mono ${styles.meta}`}>
            {replay ? `${replay.frames.length} frames · phase: ${activePhaseName}` : "Select a run"}
          </span>
        </div>

        {#if replayError}
          <div class={`panel-surface ${styles.emptyBox}`}>{replayError}</div>
        {:else if !replay || replay.frames.length === 0}
          <div class={`panel-surface ${styles.emptyBox}`}>
            Select a benchmark run with captured telemetry frames to scrub hardware curves second-by-second.
          </div>
        {:else}
          <div class={styles.dvrControls}>
            <button
              type="button"
              class={styles.btnPrimary}
              onclick={() => {
                if (scrubIdx >= replay!.frames.length - 1) scrubIdx = 0;
                playing = !playing;
              }}
            >
              {playing ? "Pause" : "Play"}
            </button>
            <input
              type="range"
              class={styles.scrubber}
              min="0"
              max={Math.max(0, replay.frames.length - 1)}
              bind:value={scrubIdx}
              aria-label="Replay frame scrubber"
            />
            <span class={`mono ${styles.meta}`}>
              {activeFrame ? formatTimeShort(activeFrame.ts_ms).slice(0, 8) : "--"} ({scrubIdx + 1}/{replay.frames.length})
            </span>
          </div>

          <div class={styles.dvrCanvasWrap}>
            <canvas bind:this={dvrCanvas} class={styles.dvrCanvas}></canvas>
          </div>

          {#if activeFrame}
            {@const th = classifyThrottle(activeFrame.gpu.throttle_reasons)}
            <div class={styles.dvrSnapshot}>
              <div class={`inner-tile ${styles.snapTile}`}>
                <span class={styles.snapLabel}>SM util</span>
                <span class={`num ${styles.snapVal}`}>
                  {activeFrame.gpu.sm_util_pct.toFixed(0)}%
                </span>
              </div>
              <div class={`inner-tile ${styles.snapTile}`}>
                <span class={styles.snapLabel}>Clock</span>
                <span class={`mono ${styles.snapVal}`}>
                  {activeFrame.gpu.clock_mhz} MHz
                </span>
              </div>
              <div class={`inner-tile ${styles.snapTile}`}>
                <span class={styles.snapLabel}>Power / Temp</span>
                <span class={`mono ${styles.snapVal}`}>
                  {activeFrame.gpu.power_w.toFixed(1)}W · {activeFrame.gpu.temp_c.toFixed(0)}C
                </span>
              </div>
              <div class={`inner-tile ${styles.snapTile}`}>
                <span class={styles.snapLabel}>Memory used</span>
                <span class={`mono ${styles.snapVal}`}>
                  {formatGiB(activeFrame.memory.used_bytes)}
                </span>
              </div>
              <div class={`inner-tile ${styles.snapTile}`}>
                <span class={styles.snapLabel}>Throttle</span>
                <span class={`mono ${styles.snapVal}`} style="font-size: 13px;">
                  {th.label}
                </span>
              </div>
            </div>
          {/if}
        {/if}
      </section>

      <!-- Side-by-Side A/B Diff -->
      <section class={`card-surface ${styles.cardBox}`}>
        <div class={styles.sectionHeader}>
          <h2 class={styles.sectionTitle}>Side-by-side A/B diff</h2>
          <div style="display: flex; align-items: center; gap: 10px;">
            <span class={`mono ${styles.meta}`}>Baseline vs Candidate</span>
            {#if comparison}
              <button
                type="button"
                class={styles.btnQuiet}
                onclick={copyComparisonMarkdown}
              >
                {copiedMd ? "Copied Markdown" : "Copy Markdown"}
              </button>
            {/if}
          </div>
        </div>

        {#if store.runs.length < 1}
          <div class={`panel-surface ${styles.emptyBox}`}>
            Record two benchmark runs to inspect metric and hardware deltas.
          </div>
        {:else}
          <div class={styles.compareSelectors}>
            <label class={styles.field}>
              <span>Run A (Baseline)</span>
              <select class={styles.select} bind:value={compareA}>
                {#each store.runs as r}
                  <option value={r.id}>{r.name} ({r.node_id})</option>
                {/each}
              </select>
            </label>
            <label class={styles.field}>
              <span>Run B (Candidate)</span>
              <select class={styles.select} bind:value={compareB}>
                {#each store.runs as r}
                  <option value={r.id}>{r.name} ({r.node_id})</option>
                {/each}
              </select>
            </label>
          </div>

          {#if comparison}
            <div class={`panel-surface ${styles.tableWrap}`}>
              <table class={styles.table}>
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th class={styles.numCell}>Run A</th>
                    <th class={styles.numCell}>Run B</th>
                    <th class={styles.numCell}>Delta</th>
                    <th class={styles.numCell}>Change</th>
                  </tr>
                </thead>
                <tbody>
                  {#each [...comparison.metric_diffs, ...derivedEfficiencyRows, ...comparison.hardware_diffs] as row}
                    <tr>
                      <td class="mono">{row.name}</td>
                      <td class={`mono ${styles.numCell}`}>
                        {row.a !== null ? row.a.toFixed(2) : "--"}
                      </td>
                      <td class={`mono ${styles.numCell}`}>
                        {row.b !== null ? row.b.toFixed(2) : "--"}
                      </td>
                      <td class={`mono ${styles.numCell} ${diffToneClass(row.name, row.delta)}`}>
                        {formatSigned(row.delta)}
                      </td>
                      <td class={`mono ${styles.numCell} ${diffToneClass(row.name, row.delta)}`}>
                        {row.pct_change !== null ? formatSigned(row.pct_change, "%") : "--"}
                      </td>
                    </tr>
                  {/each}
                </tbody>
              </table>
            </div>
          {/if}
        {/if}
      </section>
    </div>
  </div>
</div>
