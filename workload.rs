use std::io::{self, BufWriter, Write};

pub const DOCS: usize = 1 << 23;
pub const TERMS: usize = 64;
pub const GROUP: usize = 4;
pub const DENOMINATORS: [u32; 2] = [1000, 10000];
pub const SEEDS: [u64; 5] = [101, 202, 303, 404, 505];
pub const TRENDS: [&str; 3] = ["iid", "refresh32", "block32"];
pub const LEVELS: [&str; 5] = ["neg25", "zero", "pos005", "pos020", "pos050"];

const REFRESH: f64 = 1.0 / 32.0;
const U53: f64 = 1.0 / ((1u64 << 53) as f64);
pub type Event = (usize, u32);
pub type Document = (u32, u64);
pub type Pairs = [Vec<(usize, usize)>; 2];
pub type Answers = [Vec<Vec<u32>>; 2];

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 * U53
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, self.next() as usize % (i + 1));
        }
    }
}

struct Bernoulli {
    log_failure: f64,
}

impl Bernoulli {
    fn new(prob: f64) -> Self {
        assert!(prob > 0.0 && prob < 1.0);
        Self {
            log_failure: (-prob).ln_1p(),
        }
    }

    fn any(&self, trials: usize) -> f64 {
        -(trials as f64 * self.log_failure).exp_m1()
    }

    fn failures(&self, rng: &mut Rng) -> usize {
        ((-rng.uniform()).ln_1p() / self.log_failure) as usize
    }

    // First success conditional on at least one in the given interval.
    fn first(&self, rng: &mut Rng, trials: usize) -> usize {
        (((-rng.uniform() * self.any(trials)).ln_1p() / self.log_failure) as usize).min(trials - 1)
    }

    fn nonempty_bits(&self, trials: usize, rng: &mut Rng) -> u64 {
        let mut k = self.first(rng, trials);
        let mut bits = 1 << k;
        loop {
            k += 1 + self.failures(rng);
            if k >= trials {
                return bits;
            }
            bits |= 1 << k;
        }
    }
}

struct Innovation {
    independent: Bernoulli,
    groups: Bernoulli,
    special_given_active: f64,
    exclusive: bool,
}

impl Innovation {
    fn new(p: f64, level: &str) -> Self {
        let independent = Bernoulli::new(p);
        let (mixed, special_prob, exclusive) = match level {
            "neg25" => (0.25, GROUP as f64 * p, true),
            "zero" => (0.0, p, false),
            "pos005" => (0.005, p, false),
            "pos020" => (0.020, p, false),
            "pos050" => (0.050, p, false),
            _ => panic!("unknown covariance level: {level}"),
        };
        let group_active = mixed * special_prob + (1.0 - mixed) * independent.any(GROUP);
        Self {
            independent,
            groups: Bernoulli::new(group_active),
            special_given_active: mixed * special_prob / group_active,
            exclusive,
        }
    }

    fn probability_nonempty(&self) -> f64 {
        self.groups.any(TERMS / GROUP)
    }

    fn draw_nonempty(&self, rng: &mut Rng) -> u64 {
        let mut mask = 0;
        for group in positions(self.groups.nonempty_bits(TERMS / GROUP, rng)) {
            let bits = if rng.uniform() < self.special_given_active {
                if self.exclusive {
                    1 << (rng.next() as usize % GROUP)
                } else {
                    (1 << GROUP) - 1
                }
            } else {
                self.independent.nonempty_bits(GROUP, rng)
            };
            mask |= bits << (group * GROUP);
        }
        mask
    }
}

pub fn generate(trend: &str, denom: u32, level: &str, seed: u64) -> Vec<Document> {
    assert!(DENOMINATORS.contains(&denom));
    let p = 1.0 / f64::from(denom);
    let innovation = Innovation::new(p, level);
    let q = innovation.probability_nonempty();
    let mut transitions = Rng(seed ^ 0xD1B54A32D192ED03);
    let mut innovations = Rng(seed);
    let mut documents = Vec::new();
    let mut emit = |start: usize, end: usize| {
        let mask = innovation.draw_nonempty(&mut innovations);
        documents.extend((start..end.min(DOCS)).map(|doc| (doc as u32, mask)));
    };
    match trend {
        "iid" => {
            let success = Bernoulli::new(q);
            let mut start = success.failures(&mut transitions);
            while start < DOCS {
                emit(start, start + 1);
                start += 1 + success.failures(&mut transitions);
            }
        }
        "block32" => {
            let success = Bernoulli::new(q);
            let phase = transitions.next() as usize % 32;
            let end_first = 32 - phase;
            if transitions.uniform() < q {
                emit(0, end_first);
            }
            let mut start = end_first + 32 * success.failures(&mut transitions);
            while start < DOCS {
                emit(start, start + 32);
                start += 32 * (1 + success.failures(&mut transitions));
            }
        }
        "refresh32" => {
            let active_duration = Bernoulli::new(REFRESH);
            let activation = Bernoulli::new(REFRESH * q);
            let mut start = if transitions.uniform() < q {
                0
            } else {
                1 + activation.failures(&mut transitions)
            };
            while start < DOCS {
                let end = start + 1 + active_duration.failures(&mut transitions);
                emit(start, end);
                start = if transitions.uniform() < q {
                    end
                } else {
                    end + 1 + activation.failures(&mut transitions)
                };
            }
        }
        _ => panic!("unknown temporal model: {trend}"),
    }
    documents
}

pub fn positions(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let pos = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(pos)
    })
}

pub fn stream(docs: &[Document]) -> (Vec<Event>, [usize; TERMS]) {
    let mut events = Vec::new();
    let mut df = [0; TERMS];
    for &(id, present) in docs {
        for term in positions(present) {
            events.push((term, id));
            df[term] += 1;
        }
    }
    (events, df)
}

pub fn pairs() -> Pairs {
    let mut within = Vec::new();
    // Two pairs in each of the 16 groups, with disjoint terms.
    for base in (0..TERMS).step_by(GROUP) {
        within.push((base, base + 1));
        within.push((base + 2, base + 3));
    }
    let mut across = Vec::new();
    for a in 0..TERMS {
        for b in a + 1..TERMS {
            if a / GROUP != b / GROUP {
                across.push((a, b));
            }
        }
    }
    let mut rng = Rng(1618);
    rng.shuffle(&mut within);
    rng.shuffle(&mut across);
    across.truncate(within.len());
    [within, across]
}

pub fn reference(docs: &[Document], pairs: &Pairs) -> Answers {
    let mut queries = [[None; TERMS]; TERMS];
    let mut answers = pairs.each_ref().map(|g| vec![Vec::new(); g.len()]);
    for (g, group) in pairs.iter().enumerate() {
        for (i, &(a, b)) in group.iter().enumerate() {
            queries[a][b] = Some((g, i));
        }
    }
    for &(id, mask) in docs {
        let mut rest = mask;
        for a in positions(mask) {
            rest &= rest - 1;
            for b in positions(rest) {
                if let Some((g, i)) = queries[a][b] {
                    answers[g][i].push(id);
                }
            }
        }
    }
    answers
}

pub fn emit(denom: u32, trend: &str, level: &str, seed: u64) -> io::Result<()> {
    let stdout = io::stdout().lock();
    let mut output = BufWriter::new(stdout);
    writeln!(output, "doc_id\tterm_id")?;
    for (id, mask) in generate(trend, denom, level, seed) {
        for term in positions(mask) {
            writeln!(output, "{id}\t{term}")?;
        }
    }
    output.flush()
}

pub fn stats(case: &str, docs: &[Document], events: &[Event], df: &[usize; TERMS]) {
    let n = DOCS as f64;
    let means = df.map(|count| count as f64 / n);
    let mut joint = [[0u64; TERMS]; TERMS];
    let mut lists: Vec<Vec<u32>> = (0..TERMS).map(|t| Vec::with_capacity(df[t])).collect();
    for &(term, doc) in events {
        lists[term].push(doc);
    }
    for &(doc, present) in docs {
        debug_assert!((doc as usize) < DOCS);
        let mut rest = present;
        for a in positions(present) {
            for b in positions(rest) {
                joint[a][b] += 1;
            }
            rest &= rest - 1;
        }
    }
    for a in 0..TERMS {
        for b in 0..TERMS {
            let (lo, hi) = (a.min(b), a.max(b));
            let count = joint[lo][hi];
            let covariance = count as f64 / n - means[a] * means[b];
            println!("{case},covariance,{a},{b},{covariance:.13}");
        }
    }
    for lag in [1, 8, 16, 32, 64] {
        for (term, list) in lists.iter().enumerate() {
            let mut j = 0;
            let mut both = 0;
            for &a in list {
                let target = a + lag;
                while j < list.len() && list[j] < target {
                    j += 1;
                }
                both += usize::from(list.get(j) == Some(&target));
            }
            let until_end = list.partition_point(|&doc| doc < DOCS as u32 - lag);
            let after_start = list.len() - list.partition_point(|&doc| doc < lag);
            let pairs = n - f64::from(lag);
            let marginal = means[term];
            let mean_sum = (until_end + after_start) as f64 / pairs;
            let acf = (both as f64 / pairs - marginal * mean_sum + marginal * marginal)
                / (marginal * (1.0 - marginal));
            println!("{case},acf,{term},{lag},{acf:.13}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_document_stream_is_reproducible_and_ordered() {
        for trend in TRENDS {
            let a = generate(trend, 10000, "pos020", 101);
            assert_eq!(a, generate(trend, 10000, "pos020", 101));
            assert!(a.windows(2).all(|window| window[0].0 < window[1].0));
            assert!(a
                .iter()
                .all(|&(doc, mask)| (doc as usize) < DOCS && mask != 0));
            let (events, df) = stream(&a);
            assert_eq!(df.iter().sum::<usize>(), events.len());
            assert!((36_000..=74_000).contains(&events.len()));
        }
    }
}
