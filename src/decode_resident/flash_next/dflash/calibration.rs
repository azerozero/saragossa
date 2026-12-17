//! Per-cycle selector observations for offline fitting. A shortened verification
//! can censor acceptance, so record the actual width alongside all drafted gaps.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

use crate::{InferError, Result};

pub(super) struct Calibration {
    file: File,
    path: PathBuf,
}

#[derive(serde::Serialize)]
struct Sample<'a> {
    cycle: usize,
    gaps: &'a [f32],
    width: usize,
    accepted: usize,
}

impl Calibration {
    pub(super) fn open(path: PathBuf) -> Result<Self> {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|source| InferError::Io {
                path: path.clone(),
                source,
            })?;
        Ok(Self { file, path })
    }

    pub(super) fn record(
        &mut self,
        cycle: usize,
        gaps: &[f32],
        width: usize,
        accepted: usize,
    ) -> Result<()> {
        if gaps.iter().any(|gap| !gap.is_finite()) {
            return Err(InferError::Config(
                "nonfinite DFlash calibration gap".into(),
            ));
        }
        let mut line = serde_json::to_vec(&Sample {
            cycle,
            gaps,
            width,
            accepted,
        })
        .map_err(|source| InferError::Json {
            path: self.path.clone(),
            source,
        })?;
        line.push(b'\n');
        self.file.write_all(&line).map_err(|source| InferError::Io {
            path: self.path.clone(),
            source,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibration_appends_full_gaps_and_actual_width_including_anchor_only() -> Result<()> {
        let dir = tempfile::tempdir().expect("invariant: temporary directory");
        let path = dir.path().join("cycles.jsonl");
        Calibration::open(path.clone())?.record(1, &[0.5; 7], 4, 3)?;
        Calibration::open(path.clone())?.record(2, &[], 1, 0)?;
        let text = std::fs::read_to_string(path).expect("invariant: trace written");
        assert!(text.ends_with('\n'));
        let rows: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).expect("invariant: one JSON object per line"))
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0],
            serde_json::json!({"cycle":1, "gaps":vec![0.5; 7], "width":4, "accepted":3})
        );
        assert_eq!(
            rows[1],
            serde_json::json!({"cycle":2, "gaps":[], "width":1, "accepted":0})
        );
        assert!(matches!(
            Calibration::open(dir.path().to_owned()),
            Err(InferError::Io { .. })
        ));
        Ok(())
    }
}
