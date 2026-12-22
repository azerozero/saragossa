//! Pin the tokenizer before starting any shard work, including on resume.

use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{io_err, sha256_bytes, write_atomic, OutputFile};
use crate::{InferError, Result};

const JSON: &str = "tokenizer.json";
const RANKS: &str = "tiktoken.model";
const CONFIG: &str = "tokenizer_config.json";

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Tokenizer {
    pub file: String,
    pub sha256: String,
    pub config_sha256: Option<String>,
}

fn read(src: &Path, name: &str) -> Result<Vec<u8>> {
    let path = src.join(name);
    std::fs::read(&path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            InferError::MissingArtifact {
                path,
                what: "side file",
            }
        } else {
            io_err(&path, error)
        }
    })
}

impl Tokenizer {
    pub fn identify(src: &Path, qwen4: bool, require_config: bool) -> Result<Self> {
        // Qwen4 chat reads the ranks directly, even if a compatibility JSON exists.
        let name = if qwen4 || (!src.join(JSON).exists() && src.join(RANKS).is_file()) {
            RANKS
        } else {
            JSON
        };
        let sha256 = sha256_bytes(&read(src, name)?);
        let config_sha256 = (name == RANKS || require_config || src.join(CONFIG).exists())
            .then(|| read(src, CONFIG).map(|data| sha256_bytes(&data)))
            .transpose()?;
        Ok(Self {
            file: name.into(),
            sha256,
            config_sha256,
        })
    }

    pub fn copy(
        &self,
        src: &Path,
        dst: &Path,
        extras: &[(&str, bool)],
        files: &mut Vec<OutputFile>,
    ) -> Result<()> {
        let mut copy = |name: &str, expected: Option<&str>| -> Result<()> {
            let bytes = read(src, name)?;
            let sha256 = sha256_bytes(&bytes);
            if expected.is_some_and(|hash| hash != sha256) {
                return Err(InferError::Config(format!(
                    "{name} changed during conversion"
                )));
            }
            write_atomic(&dst.join(name), &bytes)?;
            files.push(OutputFile {
                name: name.into(),
                size: bytes.len() as u64,
                sha256,
            });
            Ok(())
        };
        copy(&self.file, Some(&self.sha256))?;
        if let Some(hash) = &self.config_sha256 {
            copy(CONFIG, Some(hash))?;
        }
        // No Python tokenizer, processing or vision assets for the text backend.
        if self.file == JSON {
            for &(name, required) in extras {
                if required || src.join(name).exists() {
                    copy(name, None)?;
                }
            }
        }
        Ok(())
    }
}
