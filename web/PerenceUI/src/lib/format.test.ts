import { describe, expect, it } from "vitest";
import {
  classifyThrottle,
  formatGiB,
  formatMiB,
  isLowerBetterMetric,
  matchesLogQuery,
} from "./format";
import type { LogEntry } from "./types";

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
});
