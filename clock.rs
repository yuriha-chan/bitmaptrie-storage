use crate::workload::{Rng, DOCS};

pub const LAYOUTS: [&str; 3] = ["ordinal", "poisson_daily", "poisson_pulse"];
const BASE_US: u64 = 1_704_067_200_000_000;
const SECOND: f64 = 1_000_000.0;

#[derive(Clone, Copy)]
struct Phase {
    duration_us: f64,
    rate_per_us: f64,
}

const fn phase(duration_seconds: f64, rate_per_second: f64) -> Phase {
    Phase {
        duration_us: duration_seconds * SECOND,
        rate_per_us: rate_per_second / SECOND,
    }
}

const DAILY: [Phase; 3] = [
    phase(8.0 * 3600.0, 0.12),
    phase(8.0 * 3600.0, 2.40),
    phase(8.0 * 3600.0, 0.48),
];
const PULSE: [Phase; 2] = [phase(0.001, 50_000.0), phase(49.999, 0.02)];

struct ArrivalClock<'a> {
    phases: &'a [Phase],
    index: usize,
    elapsed_us: f64,
    phase_end_us: f64,
}

impl<'a> ArrivalClock<'a> {
    fn new(phases: &'a [Phase]) -> Self {
        Self {
            phases,
            index: 0,
            elapsed_us: 0.0,
            phase_end_us: phases[0].duration_us,
        }
    }

    // Invert the integrated rate, which is linear within each phase.
    fn advance(&mut self, mut hazard: f64) -> f64 {
        loop {
            let rate = self.phases[self.index].rate_per_us;
            let capacity = (self.phase_end_us - self.elapsed_us) * rate;
            if hazard < capacity {
                self.elapsed_us += hazard / rate;
                return self.elapsed_us;
            }
            hazard -= capacity;
            self.elapsed_us = self.phase_end_us;
            self.index = (self.index + 1) % self.phases.len();
            self.phase_end_us += self.phases[self.index].duration_us;
        }
    }
}

pub struct Timeline {
    ids: Option<Vec<u64>>,
    adjusted: usize,
    max_adjustment: u64,
}

impl Timeline {
    pub fn new(layout: &str, seed: u64) -> Self {
        match layout {
            "ordinal" => Self {
                ids: None,
                adjusted: 0,
                max_adjustment: 0,
            },
            "poisson_daily" => Self::sample(&DAILY, seed, DOCS),
            "poisson_pulse" => Self::sample(&PULSE, seed, DOCS),
            _ => panic!("unknown layout: {layout}"),
        }
    }

    fn sample(phases: &[Phase], seed: u64, documents: usize) -> Self {
        let mut clock = ArrivalClock::new(phases);
        let mut rng = Rng::new(seed ^ 0x608cc829a1ade559);
        let mut ids = Vec::with_capacity(documents);
        let mut adjusted = 0;
        let mut max_adjustment = 0;
        for _ in 0..documents {
            let exponential = -(-rng.uniform()).ln_1p();
            let raw = BASE_US + clock.advance(exponential).floor() as u64;
            let id = ids.last().map_or(raw, |&last: &u64| raw.max(last + 1));
            adjusted += usize::from(id != raw);
            max_adjustment = max_adjustment.max(id - raw);
            ids.push(id);
        }
        Self {
            ids: Some(ids),
            adjusted,
            max_adjustment,
        }
    }

    #[inline]
    pub fn id(&self, doc: u32) -> u64 {
        self.ids
            .as_ref()
            .map_or(u64::from(doc), |ids| ids[doc as usize])
    }

    pub fn stats(&self, layout: &str, seed: u64) {
        let first = self.id(0);
        let last = self.id((DOCS - 1) as u32);
        let span = last - first + 1;
        let occupied = DOCS as f64 / span as f64;
        // Lower bound for 64 bitmaps if indexed relative to the first timestamp.
        let dense_bytes = u128::from(span).div_ceil(64) * 8 * 64;
        println!(
            "{layout},{seed},{first},{last},{span},{occupied:.12},{},{},{dense_bytes}",
            self.adjusted, self.max_adjustment
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_unit_of_integrated_rate_can_cross_phase_boundaries() {
        let phases = [phase(1.0, 1.0), phase(2.0, 4.0)];
        let mut clock = ArrivalClock::new(&phases);
        assert_eq!(clock.advance(0.75), 750_000.0);
        assert_eq!(clock.advance(1.25), 1_250_000.0);
        assert!((clock.advance(8.5) - 4_125_000.0).abs() < 0.001);
    }

    #[test]
    fn poisson_layouts_are_ordered_unique_and_reproducible() {
        for phases in [&DAILY[..], &PULSE[..]] {
            let a = Timeline::sample(phases, 101, 20_000);
            let b = Timeline::sample(phases, 101, 20_000);
            assert_eq!(a.ids, b.ids);
            let keys = a.ids.unwrap();
            assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(keys[19_999] - keys[0] > 10_000_000);
        }
    }
}
