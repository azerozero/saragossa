//! One immutable teacher-forcing case per process. See docs/perf/olala-v4.md.

mod qualify;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use crate::olala_ref::OlalaReference;
use crate::qwen_loader::olala::OlalaCheckpoint;
use crate::runtime_flags::env_var;

pub(crate) type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

pub(crate) fn required(key: &str) -> TestResult<String> {
    env_var(key)
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| format!("missing {key}").into())
}

pub(crate) struct Case {
    ids: Vec<usize>,
    ids_sha256: String,
    rows: usize,
    vocab: usize,
}

impl Case {
    pub(crate) fn parse(text: &str, rows: usize, vocab: usize) -> TestResult<Self> {
        let ids = text
            .trim()
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        if !(1..=ids.len()).contains(&rows) || ids.iter().any(|&id| id >= vocab) {
            return Err("invalid replay rows or out-of-vocabulary ID".into());
        }
        let canonical = ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        if text.trim() != canonical {
            return Err("expected canonical comma-separated IDs".into());
        }
        Ok(Self {
            ids,
            ids_sha256: crate::hex(Sha256::digest(canonical)),
            rows,
            vocab,
        })
    }

    pub(crate) fn load() -> TestResult<(Self, OlalaReference, PathBuf)> {
        let ids = PathBuf::from(required("SARAGOSSA_OLALA_DIAG_IDS")?);
        let rows = required("SARAGOSSA_OLALA_DIAG_ROWS")?.parse()?;
        let out = PathBuf::from(required("SARAGOSSA_OLALA_DIAG_OUT")?);
        if crate::runtime_flags::olala_quant_bits().is_some() || ids.is_symlink() || !ids.is_file()
        {
            return Err("v4 requires unquantized weights and a regular IDs file".into());
        }
        let ckpt = OlalaCheckpoint::open(Path::new(&required("SARAGOSSA_OLALA_DIR")?))?;
        if ckpt.quant_bits().is_some() {
            return Err("v4 cannot use a packed checkpoint".into());
        }
        let case = Self::parse(&fs::read_to_string(ids)?, rows, ckpt.config.vocab)?;
        if case.ids.len() > ckpt.config.max_positions {
            return Err("replay exceeds the model context".into());
        }
        Ok((case, OlalaReference::new(ckpt), out))
    }

    pub(crate) fn prompt_len(&self) -> usize {
        self.ids.len() - self.rows + 1
    }

    /// The prompt itself produces scored row zero. Never feed an argmax.
    pub(crate) fn calls(&self) -> impl Iterator<Item = &[usize]> {
        let (prompt, forced) = self.ids.split_at(self.prompt_len());
        std::iter::once(prompt).chain(forced.chunks(1))
    }
}

/// Stream one complete vocabulary at a time. Publish metadata last, only
/// after all rows and checks have succeeded. Never overwrite another run.
pub(crate) struct Dump<'a> {
    case: &'a Case,
    path: PathBuf,
    sidecar: PathBuf,
    file: NamedTempFile,
    digest: Sha256,
    written: usize,
}

impl<'a> Dump<'a> {
    pub(crate) fn new(case: &'a Case, out: &Path, name: &str) -> TestResult<Self> {
        fs::create_dir_all(out)?;
        let path = out.join(name);
        let sidecar = out.join(format!("{name}.json"));
        if out.is_symlink() || path.try_exists()? || sidecar.try_exists()? {
            return Err(format!("refusing linked or occupied output {}", path.display()).into());
        }
        Ok(Self {
            case,
            path,
            sidecar,
            file: NamedTempFile::new_in(out)?,
            digest: Sha256::new(),
            written: 0,
        })
    }

    pub(crate) fn row(&mut self, values: &[f32]) -> TestResult {
        if self.written >= self.case.rows
            || values.len() != self.case.vocab
            || !values.iter().all(|v| v.is_finite())
        {
            return Err(format!("invalid full-logit row {}", self.written).into());
        }
        let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.file.write_all(&bytes)?;
        self.digest.update(&bytes);
        self.written += 1;
        Ok(())
    }

    pub(crate) fn finish(self, mut meta: Value) -> TestResult {
        if self.written != self.case.rows {
            return Err("incomplete replay".into());
        }
        let case = self.case;
        meta["ids_sha256"] = json!(case.ids_sha256);
        meta["ids_len"] = json!(case.ids.len());
        meta["rows"] = json!(case.rows);
        meta["vocab"] = json!(case.vocab);
        meta["values"] = json!(case.rows * case.vocab);
        meta["compute_dtype"] = json!("f32");
        meta["sha256"] = json!(crate::hex(self.digest.finalize()));
        let mut metadata = NamedTempFile::new_in(
            self.file
                .path()
                .parent()
                .ok_or("missing output directory")?,
        )?;
        serde_json::to_writer(&mut metadata, &meta)?;
        self.file.as_file().sync_all()?;
        metadata.as_file().sync_all()?;
        self.file.persist_noclobber(self.path)?;
        metadata.persist_noclobber(self.sidecar)?;
        Ok(())
    }
}

#[test]
fn forced_prefixes_and_dump_contract() -> TestResult {
    for (text, rows) in [
        ("", 1),
        ("0,1,", 2),
        ("0,1", 3),
        ("0", 0),
        ("2", 1),
        ("01", 1),
    ] {
        assert!(Case::parse(text, rows, 2).is_err());
    }
    let case = Case::parse("1,0,1,1\n", 3, 2)?;
    assert_eq!(case.calls().collect::<Vec<_>>(), [&[1, 0][..], &[1], &[1]]);
    let single = Case::parse("0", 1, 2)?;
    assert_eq!(single.calls().collect::<Vec<_>>(), [&[0]]);
    let tmp = tempfile::tempdir()?;
    let open = || Dump::new(&single, tmp.path(), "row.f32");
    let mut invalid = open()?;
    assert!(invalid.row(&[0.]).is_err());
    assert!(invalid.row(&[0., f32::NAN]).is_err());
    assert!(invalid.finish(json!({})).is_err());
    let mut dump = open()?;
    dump.row(&[1., -2.])?;
    assert!(dump.row(&[1., -2.]).is_err());
    dump.finish(json!({ "source": "test" }))?;
    let data = fs::read(tmp.path().join("row.f32"))?;
    assert_eq!(data, [0, 0, 128, 63, 0, 0, 0, 192]);
    let meta: Value = serde_json::from_slice(&fs::read(tmp.path().join("row.f32.json"))?)?;
    assert_eq!(meta["sha256"], crate::hex(Sha256::digest(data)));
    assert_eq!(meta["ids_sha256"], crate::hex(Sha256::digest(b"0")));
    assert!(open().is_err());
    Ok(())
}
