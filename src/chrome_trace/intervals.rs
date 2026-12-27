//! Half-open GPU intervals. A kind can have several live encoders at once.

use super::GpuSection;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[derive(Default)]
pub(crate) struct Times {
    pub(crate) union_ns: u64,
    pub(crate) exclusive_ns: u64,
    pub(crate) sum_ns: u128,
    pub(crate) calls: usize,
    launches: u64,
}

impl Times {
    pub(super) fn json(&self) -> Value {
        json!({
            "union_ms": self.union_ns as f64 / 1e6,
            "exclusive_ms": self.exclusive_ns as f64 / 1e6,
            "sum_ms": self.sum_ns as f64 / 1e6,
            "launches": self.launches,
        })
    }
}

#[derive(Default)]
pub(crate) struct Coverage {
    pub(crate) kinds: BTreeMap<&'static str, Times>,
    pub(crate) all: Times,
    /// Indices of the last encoder to finish and the next to start.
    pub(super) gaps: Vec<(usize, usize)>,
}

pub(crate) fn measure(sections: &[GpuSection]) -> Coverage {
    let mut result = Coverage::default();
    let mut edges = Vec::with_capacity(2 * sections.len());
    for (i, section) in sections.iter().enumerate() {
        edges.push((section.start, true, i));
        edges.push((section.end, false, i));
        let kind = result.kinds.entry(section.name).or_default();
        for row in [kind, &mut result.all] {
            row.sum_ns += u128::from(section.end - section.start);
            row.calls += 1;
            row.launches += section.launches;
        }
    }
    edges.sort_unstable();
    let mut active = BTreeMap::new();
    let mut previous = 0;
    let mut last = None;
    for (time, opening, i) in edges {
        let span = time - previous;
        if active.is_empty() {
            if let Some(left) = last.filter(|_| span > 0) {
                result.gaps.push((left, i));
            }
        } else {
            result.all.union_ns += span;
            if let Some((&name, _)) = active.first_key_value().filter(|_| active.len() == 1) {
                result.kinds.entry(name).or_default().exclusive_ns += span;
                result.all.exclusive_ns += span;
            }
        }
        let name = sections[i].name;
        // Count a run only on its final close, even for nested passes.
        let (depth, since) = active.entry(name).or_insert((0usize, time));
        if opening {
            *depth += 1;
        } else {
            *depth -= 1;
            if *depth == 0 {
                result.kinds.entry(name).or_default().union_ns += time - *since;
                active.remove(name);
            }
        }
        previous = time;
        last = Some(i);
    }
    result
}
