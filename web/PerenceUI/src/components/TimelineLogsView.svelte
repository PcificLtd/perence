<script lang="ts">
  import { formatTimeShort, matchesLogQuery } from "../lib/format";
  import { store } from "../lib/store.svelte";
  import type { AlertEvent, RunPhase, TelemetryFrame } from "../lib/types";
  import styles from "./TimelineLogsView.module.css";

  let chartHeightPx = $state(300);
  let dragging = $state(false);
  let canvasEl: HTMLCanvasElement | null = $state(null);
  let logScrollEl: HTMLDivElement | null = $state(null);

  let searchQuery = $state("");
  let levelFilter = $state<"ALL" | "ERROR" | "WARN" | "INFO">("ALL");
  let sourceFilter = $state<"ALL" | "engine" | "benchmark" | "probe">("ALL");
  let followTail = $state(true);
  let hoverInfo = $state<string>("");

  // Virtualized scroll state
  let scrollTop = $state(0);
  let viewportHeight = $state(300);
  const ROW_HEIGHT = 33;

  const frames = $derived(store.selectedHistory);
  const nodeId = $derived(store.selectedNode?.id ?? null);

  const nodePhases = $derived.by(() => {
    const out: RunPhase[] = [];
    for (const run of store.runs) {
      if (!nodeId || run.node_id === nodeId || run.node_id === "*") {
        for (const p of run.phases) {
          out.push(p);
        }
      }
    }
    return out;
  });

  const nodeAlerts = $derived(
    store.alerts.filter((a) => !nodeId || a.node_id === nodeId).slice(-12),
  );

  const filteredLogs = $derived.by(() => {
    return store.logs.filter((entry) => {
      if (nodeId && entry.node_id !== nodeId && entry.node_id !== "*") {
        return false;
      }
      if (levelFilter !== "ALL" && entry.level !== levelFilter) {
        return false;
      }
      if (sourceFilter !== "ALL") {
        const s = entry.source.toLowerCase();
        if (sourceFilter === "benchmark" && s !== "benchmark") return false;
        if (sourceFilter === "probe" && s !== "probe") return false;
        if (sourceFilter === "engine" && (s === "benchmark" || s === "probe")) return false;
      }
      if (store.focusedTsMs !== null) {
        if (Math.abs(entry.ts_ms - store.focusedTsMs) > 15_000) {
          return false;
        }
      }
      return matchesLogQuery(entry, searchQuery);
    });
  });

  const visibleRange = $derived.by(() => {
    const total = filteredLogs.length;
    const start = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - 8);
    const count = Math.ceil(viewportHeight / ROW_HEIGHT) + 18;
    const end = Math.min(total, start + count);
    return {
      start,
      end,
      padTop: start * ROW_HEIGHT,
      padBottom: Math.max(0, (total - end) * ROW_HEIGHT),
      items: filteredLogs.slice(start, end),
    };
  });

  $effect(() => {
    const len = filteredLogs.length;
    if (followTail && logScrollEl && store.focusedTsMs === null && len > 0) {
      queueMicrotask(() => {
        if (logScrollEl) {
          logScrollEl.scrollTop = logScrollEl.scrollHeight;
        }
      });
    }
  });

  $effect(() => {
    // Redraw canvas whenever frames, theme, phases, alerts, or height changes
    const _theme = store.resolvedTheme;
    const _h = chartHeightPx;
    const _focus = store.focusedTsMs;
    void _theme;
    void _h;
    void _focus;
    drawCharts(canvasEl, frames, nodePhases, nodeAlerts, store.focusedTsMs);
  });

  function drawCharts(
    canvas: HTMLCanvasElement | null,
    data: TelemetryFrame[],
    phases: RunPhase[],
    alerts: AlertEvent[],
    focusedTs: number | null,
  ) {
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.floor(rect.width * dpr);
    const height = Math.floor(rect.height * dpr);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = rect.width;
    const h = rect.height;
    const cs = getComputedStyle(document.documentElement);
    const cInk = cs.getPropertyValue("--ink").trim() || "#141412";
    const cMuted = cs.getPropertyValue("--muted").trim() || "#5f5e59";
    const cGrid = cs.getPropertyValue("--chart-grid").trim() || "rgba(20,20,18,0.09)";
    const cOk = cs.getPropertyValue("--ok").trim() || "#3f7a4e";
    const cWarn = cs.getPropertyValue("--warn").trim() || "#8a6a22";
    const cBad = cs.getPropertyValue("--bad").trim() || "#a8463c";
    const cLine = cs.getPropertyValue("--line").trim() || "#d6d4ce";

    ctx.clearRect(0, 0, w, h);

    const padLeft = 56;
    const padRight = 16;
    const padTop = 18;
    const padBottom = 18;
    const plotW = Math.max(10, w - padLeft - padRight);
    const plotH = Math.max(40, h - padTop - padBottom);

    if (data.length < 2) {
      ctx.fillStyle = cMuted;
      ctx.font = '12px "Hanken Grotesk Variable", system-ui, sans-serif';
      ctx.fillText("Collecting live 5 Hz telemetry frames...", padLeft, h / 2);
      return;
    }

    const tMin = data[0].ts_ms;
    const tMax = Math.max(tMin + 1000, data[data.length - 1].ts_ms);
    const xOf = (ts: number) => padLeft + ((ts - tMin) / (tMax - tMin)) * plotW;

    const lanes = [
      {
        label: "Util %",
        maxVal: 100,
        series: [
          { color: cOk, fn: (f: TelemetryFrame) => (f.gpu.available ? f.gpu.sm_util_pct : f.cpu.total_util_pct) },
          { color: cMuted, fn: (f: TelemetryFrame) => f.gpu.mem_ctrl_util_pct },
        ],
      },
      {
        label: "Pwr / C",
        maxVal: Math.max(100, ...data.map((f) => Math.max(f.gpu.power_w, f.gpu.temp_c))),
        series: [
          { color: cInk, fn: (f: TelemetryFrame) => f.gpu.power_w },
          { color: cWarn, fn: (f: TelemetryFrame) => f.gpu.temp_c },
        ],
      },
      {
        label: "Clk MHz",
        maxVal: Math.max(1000, ...data.map((f) => Math.max(f.gpu.max_clock_mhz, f.gpu.clock_mhz))),
        series: [{ color: cInk, fn: (f: TelemetryFrame) => f.gpu.clock_mhz }],
      },
      {
        label: "RAM GiB",
        maxVal: Math.max(1, (data[data.length - 1].memory.total_bytes || 1) / (1024 * 1024 * 1024)),
        series: [
          { color: cInk, fn: (f: TelemetryFrame) => f.memory.used_bytes / (1024 * 1024 * 1024) },
          {
            color: cOk,
            fn: (f: TelemetryFrame) =>
              (f.interconnect.total_tx_gbps + f.interconnect.total_rx_gbps),
          },
        ],
      },
    ];

    const laneGap = 8;
    const laneH = (plotH - laneGap * (lanes.length - 1)) / lanes.length;

    lanes.forEach((lane, idx) => {
      const top = padTop + idx * (laneH + laneGap);
      const bottom = top + laneH;

      // Subtle grid baseline + midline
      ctx.strokeStyle = cGrid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padLeft, top);
      ctx.lineTo(padLeft + plotW, top);
      ctx.moveTo(padLeft, top + laneH * 0.5);
      ctx.lineTo(padLeft + plotW, top + laneH * 0.5);
      ctx.moveTo(padLeft, bottom);
      ctx.lineTo(padLeft + plotW, bottom);
      ctx.stroke();

      // Left axis label
      ctx.fillStyle = cMuted;
      ctx.font = '11px "Hanken Grotesk Variable", system-ui, sans-serif';
      ctx.fillText(lane.label, 6, top + 12);
      ctx.fillText(`${Math.round(lane.maxVal)}`, 6, top + laneH - 2);

      // Draw each series
      for (const s of lane.series) {
        ctx.strokeStyle = s.color;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        data.forEach((f, i) => {
          const x = xOf(f.ts_ms);
          const v = Math.max(0, Math.min(lane.maxVal, s.fn(f)));
          const y = bottom - (v / lane.maxVal) * laneH;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      }
    });

    // Vertical benchmark phase lines with collision-free labels
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = cLine;
    ctx.fillStyle = cInk;
    ctx.font = '11px "Hanken Grotesk Variable", system-ui, sans-serif';
    let lastLabelRight = -Infinity;
    for (const p of phases) {
      if (p.ts_ms < tMin || p.ts_ms > tMax) continue;
      const x = xOf(p.ts_ms);
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
      const label = p.name.length > 18 ? `${p.name.slice(0, 17)}…` : p.name;
      const labelW = ctx.measureText(label).width;
      if (x + 4 >= lastLabelRight + 10 && x + 4 + labelW <= w - padRight) {
        ctx.fillText(label, x + 4, padTop - 4);
        lastLabelRight = x + 4 + labelW;
      }
    }
    ctx.restore();

    // Alert vertical tick marks along top axis (no dots)
    for (const a of alerts) {
      if (a.ts_ms < tMin || a.ts_ms > tMax) continue;
      const x = xOf(a.ts_ms);
      ctx.strokeStyle = a.severity === "critical" ? cBad : cWarn;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, 3);
      ctx.lineTo(x, 13);
      ctx.stroke();
    }

    // Focused timestamp cursor
    if (focusedTs !== null && focusedTs >= tMin && focusedTs <= tMax) {
      const x = xOf(focusedTs);
      ctx.strokeStyle = cWarn;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
    }

    // Bottom time ticks
    ctx.fillStyle = cMuted;
    ctx.font = '10.5px "Hanken Grotesk Variable", system-ui, sans-serif';
    ctx.fillText(formatTimeShort(tMin).slice(0, 8), padLeft, h - 4);
    const midLabel = formatTimeShort((tMin + tMax) / 2).slice(0, 8);
    ctx.fillText(midLabel, padLeft + plotW / 2 - 24, h - 4);
    const endLabel = formatTimeShort(tMax).slice(0, 8);
    ctx.fillText(endLabel, padLeft + plotW - 52, h - 4);
  }

  function onCanvasClick(ev: MouseEvent) {
    if (!canvasEl || frames.length < 2) return;
    const rect = canvasEl.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const padLeft = 56;
    const padRight = 16;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    const ratio = Math.max(0, Math.min(1, (x - padLeft) / plotW));
    const tMin = frames[0].ts_ms;
    const tMax = frames[frames.length - 1].ts_ms;
    store.focusedTsMs = Math.round(tMin + ratio * (tMax - tMin));
    followTail = false;
  }

  function onCanvasMove(ev: MouseEvent) {
    if (!canvasEl || frames.length < 2) return;
    const rect = canvasEl.getBoundingClientRect();
    const x = ev.clientX - rect.left;
    const padLeft = 56;
    const padRight = 16;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    const ratio = Math.max(0, Math.min(1, (x - padLeft) / plotW));
    const idx = Math.min(frames.length - 1, Math.round(ratio * (frames.length - 1)));
    const f = frames[idx];
    hoverInfo = `${formatTimeShort(f.ts_ms).slice(0, 8)} · SM ${f.gpu.sm_util_pct.toFixed(0)}% · ${f.gpu.clock_mhz} MHz · ${f.gpu.power_w.toFixed(1)} W · ${f.gpu.temp_c.toFixed(0)} C`;
  }

  function startSplitDrag(ev: MouseEvent) {
    dragging = true;
    const startY = ev.clientY;
    const startH = chartHeightPx;
    const onMove = (m: MouseEvent) => {
      chartHeightPx = Math.max(190, Math.min(540, startH + (m.clientY - startY)));
    };
    const onUp = () => {
      dragging = false;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  function onLogScroll(ev: Event) {
    const el = ev.currentTarget as HTMLDivElement;
    scrollTop = el.scrollTop;
    viewportHeight = el.clientHeight;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
    followTail = atBottom;
  }

  function levelClass(lvl: string): string {
    if (lvl === "ERROR") return styles.lvlError;
    if (lvl === "WARN") return styles.lvlWarn;
    if (lvl === "INFO") return styles.lvlInfo;
    return styles.lvlMuted;
  }
</script>

<div class={styles.root}>
  <!-- Top: Synchronized Hardware Timeline Charts -->
  <section class={`card-surface ${styles.chartsCard}`} style={`height: ${chartHeightPx}px`}>
    <div class={styles.toolbar}>
      <div class={styles.titleRow}>
        <h2 class={styles.title}>Live hardware timeline</h2>
        <span class={`mono ${styles.meta}`}>
          {hoverInfo || `${frames.length} samples · click chart to jump logs`}
        </span>
      </div>

      <div class={styles.legend}>
        <span class={styles.legendItem}>
          <span class={styles.swatch} style="background: var(--ok)"></span>SM util & RoCE
        </span>
        <span class={styles.legendItem}>
          <span class={styles.swatch} style="background: var(--ink)"></span>Power / Clock / RAM
        </span>
        <span class={styles.legendItem}>
          <span class={styles.swatch} style="background: var(--warn)"></span>Temp C
        </span>
      </div>
    </div>

    {#if nodeAlerts.length > 0}
      <div class={styles.alertStrip}>
        {#each nodeAlerts as alert}
          {@const parts = alert.title.split(" ")}
          {@const head = parts[0] ?? alert.severity.toUpperCase()}
          {@const rest = parts.slice(1).join(" ")}
          <button
            type="button"
            class={`mono ${styles.alertChip}`}
            onclick={() => {
              store.focusedTsMs = alert.ts_ms;
              followTail = false;
            }}
            title={alert.detail}
          >
            <span class={styles.alertTs}>{formatTimeShort(alert.ts_ms).slice(0, 8)}</span>
            <span
              class={alert.severity === "critical" ? styles.alertSevCrit : styles.alertSevWarn}
            >
              {head}
            </span>
            {#if rest}
              <span>{rest}</span>
            {/if}
          </button>
        {/each}
      </div>
    {/if}

    <div class={styles.canvasWrap}>
      <canvas
        bind:this={canvasEl}
        class={styles.canvas}
        onclick={onCanvasClick}
        onmousemove={onCanvasMove}
        onmouseleave={() => (hoverInfo = "")}
      ></canvas>
    </div>
  </section>

  <!-- Resizable Split Pane Divider -->
  <button
    type="button"
    class={styles.splitter}
    aria-label="Resize timeline and logs"
    onmousedown={startSplitDrag}
    onkeydown={(e) => {
      if (e.key === "ArrowUp") chartHeightPx = Math.max(190, chartHeightPx - 20);
      if (e.key === "ArrowDown") chartHeightPx = Math.min(540, chartHeightPx + 20);
    }}
    style={dragging ? "cursor: row-resize;" : ""}
  >
    <span class={styles.splitterGrip}></span>
  </button>

  <!-- Bottom: Virtualized Structured Logs Panel -->
  <section class={`card-surface ${styles.logsCard}`}>
    <div class={styles.filterRow}>
      <input
        type="text"
        class={styles.searchInput}
        placeholder="Search text, /regex/, or fields like ttft_ms>500 decode_tps>=80"
        bind:value={searchQuery}
        aria-label="Filter logs"
      />

      <div class={styles.pillGroup} role="group" aria-label="Log level filter">
        {#each ["ALL", "ERROR", "WARN", "INFO"] as const as lvl}
          <button
            type="button"
            class={`${styles.pillBtn} ${levelFilter === lvl ? styles.pillBtnActive : ""}`}
            onclick={() => (levelFilter = lvl)}
          >
            {lvl === "ALL" ? "All levels" : lvl}
          </button>
        {/each}
      </div>

      <div class={styles.pillGroup} role="group" aria-label="Log source filter">
        {#each ["ALL", "engine", "benchmark", "probe"] as const as src}
          <button
            type="button"
            class={`${styles.pillBtn} ${sourceFilter === src ? styles.pillBtnActive : ""}`}
            onclick={() => (sourceFilter = src)}
          >
            {src === "ALL" ? "All sources" : src}
          </button>
        {/each}
      </div>

      {#if store.focusedTsMs !== null}
        <span class={`mono ${styles.focusBanner}`}>
          Window ±15s around {formatTimeShort(store.focusedTsMs).slice(0, 8)}
          <button
            type="button"
            class={styles.clearBtn}
            onclick={() => {
              store.focusedTsMs = null;
              followTail = true;
            }}
          >
            Clear
          </button>
        </span>
      {/if}

      <span class={`mono ${styles.meta}`}>
        {filteredLogs.length} lines
      </span>
    </div>

    <div
      bind:this={logScrollEl}
      class={styles.logScroll}
      onscroll={onLogScroll}
    >
      {#if filteredLogs.length === 0}
        <div class={styles.emptyLogs}>
          No matching log entries. Start a benchmark via perence-hub run or attach probe --log-file paths.
        </div>
      {:else}
        <div style={`padding-top: ${visibleRange.padTop}px; padding-bottom: ${visibleRange.padBottom}px;`}>
          {#each visibleRange.items as entry (entry.id)}
            <div class={`mono ${styles.logRow}`}>
              <span class={styles.logTs}>{formatTimeShort(entry.ts_ms)}</span>
              <span class={levelClass(entry.level)}>{entry.level}</span>
              <span class={styles.logSource}>{entry.source}</span>
              <span class={styles.logComp} title={entry.component}>{entry.component}</span>
              <span class={styles.logMsg}>
                <span>{entry.message}</span>
                {#each Object.entries(entry.fields) as [k, v]}
                  <span class={styles.fieldTag}>{k}={String(v)}</span>
                {/each}
              </span>
            </div>
          {/each}
        </div>
      {/if}
    </div>
  </section>
</div>
