import type {
  AlertEvent,
  BenchmarkRun,
  HubEvent,
  LogEntry,
  NodeSnapshot,
  NodeTransport,
  RunComparison,
  RunReplay,
  TelemetryFrame,
  ThemeMode,
  ViewTab,
} from "./types";

const MAX_HISTORY_CLIENT = 600;
const MAX_LOGS_CLIENT = 1500;
const MAX_ALERTS_CLIENT = 250;

class PerenceStore {
  wsStatus = $state<"connecting" | "connected" | "disconnected">("connecting");
  activeTab = $state<ViewTab>("silicon");
  timelineMode = $state<"hardware" | "sm_waste">("hardware");
  selectedNodeId = $state<string | null>(null);
  themeMode = $state<ThemeMode>("auto");
  resolvedTheme = $state<"light" | "dark">("light");

  nodes = $state<Record<string, NodeSnapshot>>({});
  history = $state<Record<string, TelemetryFrame[]>>({});
  logs = $state<LogEntry[]>([]);
  alerts = $state<AlertEvent[]>([]);
  runs = $state<BenchmarkRun[]>([]);

  // Focused timestamp window from clicking timeline chart or alert
  focusedTsMs = $state<number | null>(null);

  openSmTimeline() {
    this.timelineMode = "sm_waste";
    this.activeTab = "timeline";
  }

  private ws: WebSocket | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private mediaQuery: MediaQueryList | null = null;

  constructor() {
    if (typeof window !== "undefined") {
      const saved = (localStorage.getItem("perence-theme-mode") as ThemeMode) || "auto";
      this.themeMode = saved === "light" || saved === "dark" || saved === "auto" ? saved : "auto";
      this.mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
      this.applyTheme();
      this.mediaQuery.addEventListener("change", () => {
        if (this.themeMode === "auto") {
          this.applyTheme();
        }
      });
    }
  }

  get nodeList(): NodeSnapshot[] {
    return Object.values(this.nodes).sort((a, b) => {
      if (a.connected !== b.connected) return a.connected ? -1 : 1;
      // Prefer GPU nodes (e.g. spark-node-1) before local host
      const aGpu = a.topology?.vendor === "NVIDIA" ? 0 : 1;
      const bGpu = b.topology?.vendor === "NVIDIA" ? 0 : 1;
      if (aGpu !== bGpu) return aGpu - bGpu;
      return a.id.localeCompare(b.id);
    });
  }

  get selectedNode(): NodeSnapshot | null {
    if (this.selectedNodeId && this.nodes[this.selectedNodeId]) {
      return this.nodes[this.selectedNodeId];
    }
    return this.nodeList[0] ?? null;
  }

  get selectedHistory(): TelemetryFrame[] {
    const id = this.selectedNode?.id;
    return id ? (this.history[id] ?? []) : [];
  }

  get activeRuns(): BenchmarkRun[] {
    return this.runs.filter((r) => r.status === "running");
  }

  setThemeMode(mode: ThemeMode) {
    this.themeMode = mode;
    if (typeof window !== "undefined") {
      localStorage.setItem("perence-theme-mode", mode);
    }
    this.applyTheme();
  }

  private applyTheme() {
    if (typeof document === "undefined") return;
    const isDark =
      this.themeMode === "dark" ||
      (this.themeMode === "auto" && (this.mediaQuery?.matches ?? false));
    this.resolvedTheme = isDark ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", this.resolvedTheme);
  }

  connect() {
    if (typeof window === "undefined") return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws/live`;
    this.wsStatus = "connecting";

    const ws = new WebSocket(url);
    this.ws = ws;

    ws.onopen = () => {
      this.wsStatus = "connected";
    };

    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data) as HubEvent;
        this.handleEvent(msg);
      } catch {
        // Ignore malformed frame
      }
    };

    ws.onclose = () => {
      this.wsStatus = "disconnected";
      this.ws = null;
      this.scheduleReconnect();
    };

    ws.onerror = () => {
      ws.close();
    };
  }

  disconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.ws?.close();
    this.ws = null;
  }

  private scheduleReconnect() {
    if (this.reconnectTimer) return;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, 1500);
  }

  private handleEvent(ev: HubEvent) {
    switch (ev.type) {
      case "bootstrap": {
        const nextNodes: Record<string, NodeSnapshot> = {};
        for (const n of ev.nodes) {
          nextNodes[n.id] = n;
        }
        this.nodes = nextNodes;
        this.history = ev.history;
        this.logs = ev.logs.slice(-MAX_LOGS_CLIENT);
        this.alerts = ev.alerts.slice(-MAX_ALERTS_CLIENT);
        this.runs = ev.runs;
        if (!this.selectedNodeId || !nextNodes[this.selectedNodeId]) {
          this.selectedNodeId = this.nodeList[0]?.id ?? null;
        }
        break;
      }
      case "node_status": {
        this.nodes = { ...this.nodes, [ev.node.id]: ev.node };
        if (!this.selectedNodeId) {
          this.selectedNodeId = this.nodeList[0]?.id ?? ev.node.id;
        }
        break;
      }
      case "telemetry": {
        const f = ev.frame;
        const existing = this.nodes[f.node_id];
        if (existing) {
          this.nodes = {
            ...this.nodes,
            [f.node_id]: {
              ...existing,
              connected: true,
              error: null,
              last_seen_ms: f.ts_ms,
              latest: f,
            },
          };
        }
        const prev = this.history[f.node_id] ?? [];
        const next = prev.length >= MAX_HISTORY_CLIENT ? [...prev.slice(-MAX_HISTORY_CLIENT + 1), f] : [...prev, f];
        this.history = { ...this.history, [f.node_id]: next };
        break;
      }
      case "log": {
        const next =
          this.logs.length >= MAX_LOGS_CLIENT
            ? [...this.logs.slice(-MAX_LOGS_CLIENT + 1), ev.entry]
            : [...this.logs, ev.entry];
        this.logs = next;
        break;
      }
      case "alert": {
        const next =
          this.alerts.length >= MAX_ALERTS_CLIENT
            ? [...this.alerts.slice(-MAX_ALERTS_CLIENT + 1), ev.alert]
            : [...this.alerts, ev.alert];
        this.alerts = next;
        break;
      }
      case "run_update": {
        const idx = this.runs.findIndex((r) => r.id === ev.run.id);
        if (idx >= 0) {
          const copy = [...this.runs];
          copy[idx] = ev.run;
          this.runs = copy;
        } else {
          this.runs = [ev.run, ...this.runs];
        }
        break;
      }
    }
  }

  async addNode(payload: { id: string; label: string; transport: NodeTransport }): Promise<void> {
    const res = await fetch("/api/nodes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      throw new Error(`Failed to add node (${res.status})`);
    }
    const snap = (await res.json()) as NodeSnapshot;
    this.nodes = { ...this.nodes, [snap.id]: snap };
  }

  async removeNode(id: string): Promise<void> {
    const res = await fetch(`/api/nodes/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!res.ok) {
      throw new Error(`Failed to remove node (${res.status})`);
    }
    const copy = { ...this.nodes };
    delete copy[id];
    this.nodes = copy;
    if (this.selectedNodeId === id) {
      this.selectedNodeId = this.nodeList[0]?.id ?? null;
    }
  }

  async loadReplay(runId: string): Promise<RunReplay> {
    const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/replay`);
    if (!res.ok) {
      throw new Error(`Failed to load replay (${res.status})`);
    }
    return (await res.json()) as RunReplay;
  }

  async compareRuns(a: string, b: string): Promise<RunComparison> {
    const res = await fetch(
      `/api/runs/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`,
    );
    if (!res.ok) {
      throw new Error(`Failed to compare runs (${res.status})`);
    }
    return (await res.json()) as RunComparison;
  }
}

export const store = new PerenceStore();
