use super::{Qwen4Error, Result, BASE_TOKENS, RESERVED_SPECIAL_TOKENS};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug)]
pub(super) struct Vocabulary {
    pub ranks: HashMap<Vec<u8>, u32>,
    pub tokens: Vec<Vec<u8>>,
    pub specials_by_first_byte: [Vec<(String, u32)>; 256],
    pub special_ids: HashMap<String, u32>,
    pub decode_special_ids: HashSet<u32>,
}

impl Vocabulary {
    pub fn load(directory: &Path) -> Result<Self> {
        let path = directory.join("tiktoken.model");
        let file = std::fs::File::open(&path).map_err(|source| Qwen4Error::Io {
            path: path.clone(),
            source,
        })?;
        let ranks = read_ranks(BufReader::new(file), &path)?;
        if ranks.len() != BASE_TOKENS {
            return Err(Qwen4Error::InvalidData(format!(
                "expected {BASE_TOKENS} mergeable ranks, found {}",
                ranks.len()
            )));
        }
        let path = directory.join("tokenizer_config.json");
        let data = std::fs::read(&path).map_err(|source| Qwen4Error::Io { path, source })?;
        let config: Value = serde_json::from_slice(&data)
            .map_err(|error| Qwen4Error::InvalidData(format!("tokenizer_config.json: {error}")))?;
        Self::new(ranks, &config)
    }

    pub fn new(ranks: HashMap<Vec<u8>, u32>, config: &Value) -> Result<Self> {
        if !config.is_object() {
            return Err(Qwen4Error::InvalidData(
                "tokenizer_config.json must be an object".into(),
            ));
        }
        let count = ranks.len();
        let total = count
            .checked_add(RESERVED_SPECIAL_TOKENS)
            .filter(|&size| u32::try_from(size).is_ok())
            .ok_or_else(|| Qwen4Error::InvalidData("vocabulary is too large".into()))?;
        let mut tokens = vec![Vec::new(); total];
        for (bytes, &rank) in &ranks {
            let slot = tokens
                .get_mut(rank as usize)
                .filter(|_| (rank as usize) < count)
                .ok_or_else(|| {
                    Qwen4Error::InvalidData("ranks must be contiguous from zero".into())
                })?;
            if bytes.is_empty() || !slot.is_empty() {
                return Err(Qwen4Error::InvalidData(
                    "empty token or duplicate rank".into(),
                ));
            }
            slot.clone_from(bytes);
        }
        if (0..=255_u8).any(|byte| !ranks.contains_key(&[byte][..])) {
            return Err(Qwen4Error::InvalidData(
                "vocabulary must contain all 256 bytes".into(),
            ));
        }
        let known = match config.get("added_tokens_decoder") {
            None => None,
            Some(Value::Object(map)) => Some(map),
            Some(_) => {
                return Err(Qwen4Error::InvalidData(
                    "added_tokens_decoder must be an object".into(),
                ))
            }
        };
        let mut configured = HashMap::new();
        let mut decode_special_ids = HashSet::new();
        for (key, value) in known.into_iter().flatten() {
            let id: usize = key
                .parse()
                .map_err(|_| Qwen4Error::InvalidData("invalid special token ID".into()))?;
            if !(count..total).contains(&id) {
                return Err(Qwen4Error::InvalidData(
                    "special token ID outside reserved slots".into(),
                ));
            }
            let content = value
                .as_str()
                .or_else(|| value.get("content").and_then(Value::as_str))
                .filter(|text| !text.is_empty())
                .ok_or_else(|| {
                    Qwen4Error::InvalidData("special token needs nonempty content".into())
                })?;
            if configured.insert(id, content).is_some() {
                return Err(Qwen4Error::InvalidData("duplicate special token ID".into()));
            }
            if value.get("special").and_then(Value::as_bool) == Some(true) {
                decode_special_ids.insert(id as u32);
            }
        }
        let mut specials_by_first_byte: [Vec<_>; 256] = std::array::from_fn(|_| Vec::new());
        let mut special_ids = HashMap::new();
        for (id, slot) in tokens.iter_mut().enumerate().skip(count) {
            let text = configured
                .get(&id)
                .map(|text| (*text).to_owned())
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            // The vocabulary size was checked against u32 above.
            let rank = id as u32;
            if special_ids.insert(text.clone(), rank).is_some() {
                return Err(Qwen4Error::InvalidData(
                    "duplicate special token spelling".into(),
                ));
            }
            *slot = text.as_bytes().to_vec();
            // Ascending IDs preserve the tie-break for overlapping spellings.
            specials_by_first_byte[text.as_bytes()[0] as usize].push((text, rank));
        }
        // HF also registers named specials, independently of AddedToken.special.
        let named = [
            "bos_token",
            "eos_token",
            "unk_token",
            "sep_token",
            "pad_token",
            "cls_token",
            "mask_token",
        ]
        .into_iter()
        .filter_map(|name| config.get(name));
        let additional = config
            .get("additional_special_tokens")
            .and_then(Value::as_array)
            .into_iter()
            .flatten();
        let extra = config
            .get("extra_special_tokens")
            .and_then(Value::as_object)
            .into_iter()
            .flat_map(|map| map.values());
        for value in named.chain(additional).chain(extra) {
            let content = value
                .as_str()
                .or_else(|| value.get("content").and_then(Value::as_str));
            if let Some(id) = content
                .and_then(|text| special_ids.get(text).or_else(|| ranks.get(text.as_bytes())))
            {
                decode_special_ids.insert(*id);
            }
        }
        Ok(Self {
            ranks,
            tokens,
            specials_by_first_byte,
            special_ids,
            decode_special_ids,
        })
    }
}

pub(super) fn read_ranks(reader: impl BufRead, path: &Path) -> Result<HashMap<Vec<u8>, u32>> {
    let mut ranks = HashMap::new();
    for (index, line) in reader.lines().enumerate() {
        let line = line.map_err(|source| Qwen4Error::Io {
            path: path.to_owned(),
            source,
        })?;
        if line.trim().is_empty() {
            continue;
        }
        let invalid =
            || Qwen4Error::InvalidData(format!("invalid base64/rank at line {}", index + 1));
        let mut fields = line.split_whitespace();
        let encoded = fields.next().ok_or_else(invalid)?;
        let rank: u32 = fields
            .next()
            .ok_or_else(invalid)?
            .parse()
            .map_err(|_| invalid())?;
        if fields.next().is_some() {
            return Err(invalid());
        }
        let bytes = STANDARD.decode(encoded).map_err(|_| invalid())?;
        if bytes.is_empty() || ranks.insert(bytes, rank).is_some() {
            return Err(invalid());
        }
    }
    Ok(ranks)
}
