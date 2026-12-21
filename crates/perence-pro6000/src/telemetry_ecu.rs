#[derive(Debug, Clone, Copy)]
pub struct Pro6000TelemetryEcu {
    pub default_power_limit_w: f64,
}

impl Default for Pro6000TelemetryEcu {
    fn default() -> Self {
        Self::new(crate::RTX_PRO_6000_DEFAULT_POWER_LIMIT_W)
    }
}

impl Pro6000TelemetryEcu {
    pub fn new(power_limit_w: f64) -> Self {
        Self {
            default_power_limit_w: power_limit_w.clamp(
                crate::RTX_PRO_6000_MIN_POWER_LIMIT_W,
                crate::RTX_PRO_6000_DEFAULT_POWER_LIMIT_W,
            ),
        }
    }
}
