//! Prometheus text 0.0.4. Never visit an engine or read model files on a scrape.

use std::fmt::Write;

use super::*;

struct Row {
    label: String,
    model: admin_protocol::Model,
    prefill: Option<f64>,
    acceptance: Option<f64>,
    ttft: Option<(f64, f64)>,
}

fn quantiles(window: &VecDeque<Duration>) -> Option<(f64, f64)> {
    if window.is_empty() {
        return None;
    }
    let mut sorted: Vec<_> = window.iter().copied().collect();
    sorted.sort_unstable();
    let at = |percent: usize| sorted[(sorted.len() * percent).div_ceil(100) - 1].as_secs_f64();
    Some((at(50), at(95)))
}

impl Status {
    pub(in crate::serve) fn prometheus(&self, queued: usize) -> String {
        let models = self.models.lock().unwrap_or_else(|e| e.into_inner());
        let rows: Vec<_> = models
            .iter()
            .map(|model| {
                let counters = model
                    .metrics
                    .completions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let id = &model.config.id;
                Row {
                    label: id
                        .replace('\\', "\\\\")
                        .replace('"', "\\\"")
                        .replace('\n', "\\n"),
                    model: model.metrics.snapshot(id, &counters),
                    prefill: counters.prefill_rate,
                    acceptance: counters.speculative.as_ref().and_then(|stats| {
                        (stats.proposed > 0).then(|| stats.accepted as f64 / stats.proposed as f64)
                    }),
                    ttft: quantiles(&counters.first_tokens),
                }
            })
            .collect();
        drop(models);
        let mut out = String::new();
        let (requested, effective) = super::super::auto_yield::shares();
        for (name, value) in [
            ("active_requests", self.active.load(Ordering::Relaxed)),
            ("queued_requests", queued),
            ("gpu_share_requested_percent", requested as usize),
            ("gpu_share_effective_percent", effective as usize),
        ] {
            let _ = writeln!(
                out,
                "# TYPE saragossa_{name} gauge\nsaragossa_{name} {value}"
            );
        }
        // Group each family together. Missing observations have no sample.
        let mut gauge = |name: &str, sample: fn(&Row) -> Option<f64>| {
            let _ = writeln!(out, "# TYPE saragossa_{name} gauge");
            for row in &rows {
                if let Some(value) = sample(row) {
                    let _ = writeln!(out, "saragossa_{name}{{model=\"{}\"}} {value}", row.label);
                }
            }
        };
        gauge("model_loaded", |r| Some(u8::from(r.model.loaded) as f64));
        gauge("model_active_requests", |r| {
            Some(r.model.active_requests as f64)
        });
        gauge("model_memory_bytes", |r| Some(r.model.memory_bytes as f64));
        gauge("model_kv_bytes", |r| Some(r.model.kv_bytes as f64));
        gauge("prefill_tokens_per_second", |r| r.prefill);
        gauge("decode_tokens_per_second", |r| r.model.tok_s);
        gauge("speculation_acceptance_ratio", |r| r.acceptance);
        out.push_str("# TYPE saragossa_ttft_seconds summary\n");
        for row in rows {
            if let Some((p50, p95)) = row.ttft {
                for (q, value) in [("0.5", p50), ("0.95", p95)] {
                    let _ = writeln!(
                        out,
                        "saragossa_ttft_seconds{{model=\"{}\",quantile=\"{q}\"}} {value}",
                        row.label
                    );
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn reports_shared_weights_per_engine_kv_and_per_model_timings() {
        let cfg = |name: &str| ServeModelConfig {
            id: name.into(),
            path: PathBuf::from("/nonexistent/private"),
            hf_repo: None,
        };
        let configs = [cfg("a\"\\\nb"), cfg("idle")];
        let status = Status::default();
        status.configure(&configs, false, 2);
        let metrics = status.metrics(&configs[0]);
        let mut a = ModelLoad::new(metrics.clone());
        let mut b = ModelLoad::new(metrics.clone());
        a.publish(1024, 256);
        b.publish(1024, 512);
        let work = metrics.working_kv(16);
        let active = metrics.begin(2);
        let initial = status.admin_snapshot("fast");
        assert_eq!(initial.models.len(), 2);
        assert!(initial.models[0].loaded && !initial.models[1].loaded);
        assert_eq!(initial.models[0].active_requests, 2);
        assert_eq!(initial.models[0].kv_bytes, 784);
        assert_eq!(initial.models[0].memory_bytes, 1808);
        assert!(initial.models[0].badge.is_none());
        for millis in (1..=100).rev() {
            metrics.record(
                12,
                4,
                Some("dflash"),
                Some(&saragossa::SpeculativeStats {
                    proposed: 4,
                    accepted: 3,
                    ..Default::default()
                }),
                Observation {
                    timings: saragossa::GenerationTimings {
                        prefill: Duration::from_millis(500),
                        decode: Duration::from_millis(250),
                        decode_tokens: 3,
                    },
                    reused: 2,
                    first_token: Some(Duration::from_millis(millis)),
                },
            );
        }
        let text = status.prometheus(3);
        assert!(text.ends_with('\n') && !text.contains("private"));
        assert!(!text.contains("NaN") && !text.contains("Inf"));
        for line in [
            "# TYPE saragossa_ttft_seconds summary",
            r#"saragossa_model_loaded{model="idle"} 0"#,
            r#"saragossa_model_active_requests{model="a\"\\\nb"} 2"#,
            r#"saragossa_model_memory_bytes{model="a\"\\\nb"} 1808"#,
            r#"saragossa_model_kv_bytes{model="a\"\\\nb"} 784"#,
            r#"saragossa_prefill_tokens_per_second{model="a\"\\\nb"} 20"#,
            r#"saragossa_decode_tokens_per_second{model="a\"\\\nb"} 12"#,
            r#"saragossa_speculation_acceptance_ratio{model="a\"\\\nb"} 0.75"#,
            r#"saragossa_ttft_seconds{model="a\"\\\nb",quantile="0.5"} 0.05"#,
            r#"saragossa_ttft_seconds{model="a\"\\\nb",quantile="0.95"} 0.095"#,
        ] {
            assert!(text.lines().any(|s| s == line), "{line}\n{text}");
        }
        drop((work, active, a));
        let snapshot = status.admin_snapshot("fast");
        assert_eq!(snapshot.models[0].active_requests, 0);
        assert_eq!(snapshot.models[0].memory_bytes, 1536);
        assert_eq!(snapshot.models[0].badge.as_deref(), Some("DFlash"));
        drop(b);
        assert_eq!(status.admin_snapshot("fast").models[0].memory_bytes, 0);
        for _ in 0..128 {
            metrics.record(
                1,
                1,
                Some("ar"),
                None,
                Observation {
                    first_token: Some(Duration::from_secs(2)),
                    ..Default::default()
                },
            );
        }
        let window = &metrics
            .completions
            .lock()
            .expect("invariant: test lock")
            .first_tokens;
        assert_eq!(window.len(), 128);
        assert_eq!(quantiles(window), Some((2.0, 2.0)));
    }
}
