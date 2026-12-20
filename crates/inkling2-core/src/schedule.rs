use serde::{Deserialize, Serialize};

use crate::config::{ConfigError, DrafterKind, Inkling2Config};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VisitDescriptor {
    pub visit_idx: usize,
    pub physical_layer: usize,
    pub loop_pass: usize,
    pub is_global: bool,
    pub global_kv_idx: Option<usize>,
    pub swa_ring_idx: Option<usize>,
    pub is_attn_res_boundary: bool,
    pub uses_controllers: bool,
    pub restarts_core_pass: bool,
    pub captures_msg_bank_layer12: bool,
    pub captures_msg_bank_layer17: bool,
    pub dflash2_tap_slot: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisitSchedule {
    visits: Vec<VisitDescriptor>,
}

impl VisitSchedule {
    pub fn new(config: &Inkling2Config) -> Self {
        Self::with_dflash2_taps(config, &DrafterKind::TARGET_LAYER_IDS)
    }

    pub fn with_dflash2_taps(config: &Inkling2Config, tap_visit_ids: &[usize]) -> Self {
        let mut sequence: Vec<(usize, usize)> = Vec::new();
        for layer in 0..config.core_start {
            sequence.push((layer, 0));
        }
        for pass in 1..=config.num_passes {
            for layer in config.core_start..config.core_end {
                sequence.push((layer, pass));
            }
        }
        for layer in config.core_end..config.num_hidden_layers {
            sequence.push((layer, 0));
        }

        let total = sequence.len();
        let tap_slot = |visit_idx: usize| -> Option<usize> {
            tap_visit_ids
                .iter()
                .position(|&tap| tap == visit_idx || (tap >= total && visit_idx + 1 == total))
        };

        let mut global_kv_idx = 0usize;
        let mut swa_ring_idx = 0usize;
        let visits = sequence
            .iter()
            .enumerate()
            .map(|(visit_idx, &(physical_layer, loop_pass))| {
                let is_global = config.is_global_physical_layer(physical_layer);
                let in_core =
                    physical_layer >= config.core_start && physical_layer < config.core_end;
                let uses_controllers = in_core && loop_pass >= 2;
                let restarts_core_pass =
                    in_core && loop_pass >= 2 && physical_layer == config.core_start;
                VisitDescriptor {
                    visit_idx,
                    physical_layer,
                    loop_pass,
                    is_global,
                    global_kv_idx: if is_global {
                        let idx = global_kv_idx;
                        global_kv_idx += 1;
                        Some(idx)
                    } else {
                        None
                    },
                    swa_ring_idx: if is_global {
                        None
                    } else {
                        let idx = swa_ring_idx;
                        swa_ring_idx += 1;
                        Some(idx)
                    },
                    is_attn_res_boundary: config.n_layers_per_attn_res_block > 0
                        && physical_layer % config.n_layers_per_attn_res_block == 0,
                    uses_controllers,
                    restarts_core_pass,
                    captures_msg_bank_layer12: physical_layer == 12,
                    captures_msg_bank_layer17: physical_layer == 17,
                    dflash2_tap_slot: tap_slot(visit_idx),
                }
            })
            .collect();
        Self { visits }
    }

    pub fn inkling2_mini() -> Self {
        Self::new(&Inkling2Config::inkling2_mini())
    }

    pub fn visits(&self) -> &[VisitDescriptor] {
        &self.visits
    }

    pub fn len(&self) -> usize {
        self.visits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.visits.is_empty()
    }

    pub fn visit(&self, visit_idx: usize) -> Option<&VisitDescriptor> {
        self.visits.get(visit_idx)
    }

    pub fn global_visits(&self) -> impl Iterator<Item = &VisitDescriptor> {
        self.visits.iter().filter(|v| v.is_global)
    }

    pub fn local_visits(&self) -> impl Iterator<Item = &VisitDescriptor> {
        self.visits.iter().filter(|v| !v.is_global)
    }

    pub fn num_global_visits(&self) -> usize {
        self.visits.iter().filter(|v| v.is_global).count()
    }

    pub fn num_local_visits(&self) -> usize {
        self.visits.iter().filter(|v| !v.is_global).count()
    }

    pub fn visits_for_physical_layer(
        &self,
        physical_layer: usize,
    ) -> impl Iterator<Item = &VisitDescriptor> {
        self.visits
            .iter()
            .filter(move |v| v.physical_layer == physical_layer)
    }

    pub fn controller_visits(&self) -> impl Iterator<Item = &VisitDescriptor> {
        self.visits.iter().filter(|v| v.uses_controllers)
    }

    pub fn attn_res_boundary_visits(&self) -> impl Iterator<Item = &VisitDescriptor> {
        self.visits.iter().filter(|v| v.is_attn_res_boundary)
    }

    pub fn dflash2_tap_visits(&self) -> Vec<(usize, usize)> {
        self.visits
            .iter()
            .filter_map(|v| v.dflash2_tap_slot.map(|slot| (v.visit_idx, slot)))
            .collect()
    }

    pub fn validate(&self, config: &Inkling2Config) -> Result<(), ConfigError> {
        let fail = |msg: &str| Err(ConfigError::Validation(msg.to_string()));
        if self.len() != config.num_logical_visits() {
            return fail("schedule length disagrees with loop config");
        }
        let mut next_global = 0usize;
        let mut next_local = 0usize;
        for (expected_idx, visit) in self.visits.iter().enumerate() {
            if visit.visit_idx != expected_idx {
                return fail("visit indices are not contiguous");
            }
            if visit.is_global {
                if visit.global_kv_idx != Some(next_global) || visit.swa_ring_idx.is_some() {
                    return fail("global KV slot numbering is broken");
                }
                next_global += 1;
            } else {
                if visit.swa_ring_idx != Some(next_local) || visit.global_kv_idx.is_some() {
                    return fail("SWA ring numbering is broken");
                }
                next_local += 1;
            }
        }
        if next_global != config.num_global_visits() || next_local != config.num_local_visits() {
            return fail("global/local visit counts disagree with loop config");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schedule() -> VisitSchedule {
        VisitSchedule::inkling2_mini()
    }

    #[test]
    fn schedule_has_48_visits_in_specified_ranges() {
        let s = schedule();
        assert_eq!(s.len(), 48);
        assert!(!s.is_empty());
        let physical: Vec<usize> = s.visits().iter().map(|v| v.physical_layer).collect();
        assert_eq!(&physical[0..6], &[0, 1, 2, 3, 4, 5]);
        assert_eq!(
            &physical[6..18],
            &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        );
        assert_eq!(
            &physical[18..30],
            &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        );
        assert_eq!(
            &physical[30..42],
            &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        );
        assert_eq!(&physical[42..48], &[18, 19, 20, 21, 22, 23]);

        let passes: Vec<usize> = s.visits().iter().map(|v| v.loop_pass).collect();
        assert!(passes[0..6].iter().all(|&p| p == 0));
        assert!(passes[6..18].iter().all(|&p| p == 1));
        assert!(passes[18..30].iter().all(|&p| p == 2));
        assert!(passes[30..42].iter().all(|&p| p == 3));
        assert!(passes[42..48].iter().all(|&p| p == 0));
        assert!(s.validate(&Inkling2Config::inkling2_mini()).is_ok());
    }

    #[test]
    fn global_visits_are_exactly_the_specified_eight() {
        let s = schedule();
        let global_idx: Vec<usize> = s.global_visits().map(|v| v.visit_idx).collect();
        assert_eq!(global_idx, vec![5, 11, 17, 23, 29, 35, 41, 47]);
        assert_eq!(s.num_global_visits(), 8);
        assert_eq!(s.num_local_visits(), 40);
        let kv_slots: Vec<usize> = s
            .global_visits()
            .map(|v| v.global_kv_idx.expect("global visit has kv slot"))
            .collect();
        assert_eq!(kv_slots, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        for visit in s.local_visits() {
            assert!(visit.swa_ring_idx.is_some());
            assert!(visit.global_kv_idx.is_none());
        }
        let ring: Vec<usize> = s
            .local_visits()
            .map(|v| v.swa_ring_idx.expect("local visit has ring idx"))
            .collect();
        assert_eq!(ring, (0..40).collect::<Vec<_>>());
        assert_eq!(s.visit(4).unwrap().swa_ring_idx, Some(4));
        assert_eq!(s.visit(5).unwrap().global_kv_idx, Some(0));
        assert_eq!(s.visit(6).unwrap().swa_ring_idx, Some(5));
        assert_eq!(s.visit(46).unwrap().swa_ring_idx, Some(39));
        assert_eq!(s.visit(47).unwrap().global_kv_idx, Some(7));
        assert!(s.visit(48).is_none());
    }

    #[test]
    fn controllers_run_only_on_core_passes_2_and_3() {
        let s = schedule();
        let on: Vec<usize> = s.controller_visits().map(|v| v.visit_idx).collect();
        assert_eq!(on, (18..42).collect::<Vec<_>>());
        assert_eq!(on.len(), 24);
        let restarts: Vec<usize> = s
            .visits()
            .iter()
            .filter(|v| v.restarts_core_pass)
            .map(|v| v.visit_idx)
            .collect();
        assert_eq!(restarts, vec![18, 30]);
    }

    #[test]
    fn attn_res_boundaries_are_physical_multiples_of_six() {
        let s = schedule();
        let boundary: Vec<usize> = s.attn_res_boundary_visits().map(|v| v.visit_idx).collect();
        assert_eq!(boundary, vec![0, 6, 12, 18, 24, 30, 36, 42]);
        let physical: Vec<usize> = s
            .attn_res_boundary_visits()
            .map(|v| v.physical_layer)
            .collect();
        assert_eq!(physical, vec![0, 6, 12, 6, 12, 6, 12, 18]);
    }

    #[test]
    fn msg_bank_captures_track_physical_layers_12_and_17() {
        let s = schedule();
        let l12: Vec<usize> = s
            .visits()
            .iter()
            .filter(|v| v.captures_msg_bank_layer12)
            .map(|v| v.visit_idx)
            .collect();
        assert_eq!(l12, vec![12, 24, 36]);
        let l17: Vec<usize> = s
            .visits()
            .iter()
            .filter(|v| v.captures_msg_bank_layer17)
            .map(|v| v.visit_idx)
            .collect();
        assert_eq!(l17, vec![17, 29, 41]);
    }

    #[test]
    fn dflash2_taps_map_target_ids_to_four_slots() {
        let s = schedule();
        assert_eq!(
            s.dflash2_tap_visits(),
            vec![(5, 0), (23, 1), (41, 2), (47, 3)]
        );
        assert_eq!(s.visit(5).unwrap().dflash2_tap_slot, Some(0));
        assert_eq!(s.visit(11).unwrap().dflash2_tap_slot, None);
    }

    #[test]
    fn per_physical_layer_visit_counts_match_loop_config() {
        let s = schedule();
        for layer in [0usize, 5, 18, 23] {
            assert_eq!(
                s.visits_for_physical_layer(layer).count(),
                1,
                "layer {layer}"
            );
        }
        for layer in [6usize, 11, 17] {
            assert_eq!(
                s.visits_for_physical_layer(layer).count(),
                3,
                "layer {layer}"
            );
        }
        let total: usize = (0..24)
            .map(|l| s.visits_for_physical_layer(l).count())
            .sum();
        assert_eq!(total, 48);
    }

    #[test]
    fn custom_taps_and_pass_counts_generalize() {
        let cfg = Inkling2Config::inkling2_mini();
        let s = VisitSchedule::with_dflash2_taps(&cfg, &[0, 47]);
        assert_eq!(s.dflash2_tap_visits(), vec![(0, 0), (47, 1)]);

        let mut two_pass = cfg.clone();
        two_pass.num_passes = 2;
        let s2 = VisitSchedule::new(&two_pass);
        assert_eq!(s2.len(), 36);
        assert_eq!(s2.num_global_visits(), 6);
        assert_eq!(s2.controller_visits().count(), 12);
    }
}
