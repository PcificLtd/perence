use crate::types::AlertEvent;
use perence_probe::protocol::{LogEntry, TelemetryFrame};

pub fn is_active_throttle_reason(reason: &str) -> bool {
    !matches!(reason, "None" | "GpuIdle" | "ApplicationsClocksSetting")
}

pub fn detect_frame_alerts(frame: &TelemetryFrame, next_id: &mut u64) -> Vec<AlertEvent> {
    let mut alerts = Vec::new();
    let mut push = |severity: &str, category: &str, title: String, detail: String| {
        let id = *next_id;
        *next_id += 1;
        alerts.push(AlertEvent {
            id,
            node_id: frame.node_id.clone(),
            ts_ms: frame.ts_ms,
            severity: severity.to_string(),
            category: category.to_string(),
            title,
            detail,
        });
    };

    let active_throttles: Vec<&String> = frame
        .gpu
        .throttle_reasons
        .iter()
        .filter(|r| is_active_throttle_reason(r))
        .collect();
    if !active_throttles.is_empty() {
        let joined = active_throttles
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let sev = if joined.contains("Thermal") || joined.contains("HwSlowdown") || joined.contains("PowerBrake") {
            "critical"
        } else {
            "warn"
        };
        push(
            sev,
            "throttle",
            format!("GPU clock throttle: {joined}"),
            format!(
                "clock={} MHz, power={:.1} W, temp={:.0} C",
                frame.gpu.clock_mhz, frame.gpu.power_w, frame.gpu.temp_c
            ),
        );
    }

    if frame.gpu.available && frame.gpu.temp_c >= 80.0 {
        let sev = if frame.gpu.temp_c >= 88.0 { "critical" } else { "warn" };
        push(
            sev,
            "thermal",
            format!("High GPU temperature: {:.0} C", frame.gpu.temp_c),
            format!("power={:.1} W, clock={} MHz", frame.gpu.power_w, frame.gpu.clock_mhz),
        );
    }

    for p in &frame.gpu.processes {
        if p.delta_major_faults > 0 {
            push(
                "warn",
                "page_fault",
                format!("Major page faults on {} (pid {})", p.name, p.pid),
                format!(
                    "+{} major faults (total={})",
                    p.delta_major_faults, p.major_faults
                ),
            );
        }
    }

    for port in &frame.interconnect.ports {
        if port.errors_delta > 0 {
            push(
                "critical",
                "interconnect",
                format!("RoCE errors on {}", port.name),
                format!("+{} errors (total={})", port.errors_delta, port.errors_total),
            );
        } else if port.xmit_wait_delta > 10_000 {
            push(
                "warn",
                "interconnect",
                format!("RoCE congestion on {}", port.name),
                format!("port_xmit_wait delta={}", port.xmit_wait_delta),
            );
        }
    }

    alerts
}

pub fn detect_log_alert(entry: &LogEntry, next_id: &mut u64) -> Option<AlertEvent> {
    let sev = match entry.level.as_str() {
        "ERROR" => "critical",
        "WARN" => "warn",
        _ => return None,
    };
    let id = *next_id;
    *next_id += 1;
    Some(AlertEvent {
        id,
        node_id: entry.node_id.clone(),
        ts_ms: entry.ts_ms,
        severity: sev.to_string(),
        category: "log".to_string(),
        title: format!("{} [{}]", entry.level, entry.component),
        detail: entry.message.clone(),
    })
}
