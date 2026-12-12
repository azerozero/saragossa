//! Variante MLX de Qwen4-MoE. Les identifiants n-grammes adressent la
//! concaténation des fragments, rangés par indice numérique. Seuls les mots
//! packés, échelles et biais des lignes demandées quittent le fichier.

use super::{
    affine, cfg_err, usize_of, Expect, NgramStorage, NgramTable, Qwen4ExpCheckpoint,
    Qwen4ExpConfig, ShardTensorEntry, MAX_DIM, TRUNK,
};
use crate::Result;
use safetensors::Dtype;
use std::collections::HashMap;

struct Fragment {
    base: String,
    start: u64,
    end: u64,
}

pub(super) struct AffineNgrams {
    parts: Vec<Fragment>,
    padding: u64,
}

impl AffineNgrams {
    pub(super) fn table(
        config: &Qwen4ExpConfig,
        text: &serde_json::Value,
        index: &HashMap<String, (usize, ShardTensorEntry)>,
    ) -> Result<NgramTable> {
        let count = usize_of(text, "split_ngram_parts")?;
        let padding = usize_of(text, "make_ngram_vocab_size_divisible_by")? as u64;
        if count == 0 || count > index.len() / 3 || !(1..=MAX_DIM as u64).contains(&padding) {
            return Err(cfg_err("nombre de fragments ou alignement n-gram invalide"));
        }
        let prefix = format!(
            "{TRUNK}layers.{}.ple.ple_embedding.ngram_embedding.shards",
            config.ple_layer
        );
        let width = config.ple_dim / config.ngram_heads();
        let mut parts = Vec::with_capacity(count);
        let mut total = 0u64;
        for i in 0..count {
            let base = format!("{prefix}.{i}");
            let entry = index
                .get(&format!("{base}.weight"))
                .ok_or_else(|| cfg_err(format!("{base}: fragment n-gram absent")))?;
            let [rows, _] = entry.1.shape.as_slice() else {
                return Err(cfg_err(format!("{base}: matrice attendue")));
            };
            let end = total
                .checked_add(*rows as u64)
                .filter(|end| *end > total)
                .ok_or_else(|| cfg_err(format!("{base}: nombre de lignes invalide")))?;
            parts.push(Fragment {
                base,
                start: total,
                end,
            });
            total = end;
        }
        // even_shard_sizes de MLX place une ligne supplémentaire dans chacun
        // des premiers fragments jusqu'à épuisement du reste de la division.
        for (i, part) in parts.iter().enumerate() {
            if part.end - part.start
                != total / count as u64 + u64::from((i as u64) < total % count as u64)
            {
                return Err(cfg_err(format!(
                    "{}: découpage n-gram incohérent",
                    part.base
                )));
            }
        }
        Ok(NgramTable {
            storage: NgramStorage::Affine(Self { parts, padding }),
            rows: total,
            width,
            scale: 1.0,
        })
    }

    pub(super) fn validate_padding(&self, vocabulary: u64, rows: u64) -> Result<()> {
        if vocabulary.next_multiple_of(self.padding) != rows {
            return Err(cfg_err(
                "table n-gram MLX incompatible avec le vocabulaire aligné",
            ));
        }
        Ok(())
    }

    pub(super) fn extend_inventory(&self, expected: &mut Vec<(String, Expect)>, width: usize) {
        expected.extend(
            self.parts
                .iter()
                .map(|p| (p.base.clone(), affine((p.end - p.start) as usize, width))),
        );
    }

    /// Base names of the fragments, in table order.
    pub(super) fn bases(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().map(|p| p.base.as_str())
    }

    fn locate(&self, id: u64) -> Result<(&str, usize)> {
        let part = self
            .parts
            .get(self.parts.partition_point(|p| p.end <= id))
            .ok_or_else(|| cfg_err(format!("ligne n-gram {id} hors table")))?;
        Ok((&part.base, (id - part.start) as usize))
    }
}

/// Matrices que le modèle de référence et le chemin résident consomment en f32.
pub(super) fn expanded_projection(base: &str) -> bool {
    [
        "block_inject_weight",
        "mlp.gate",
        "mlp.shared_expert_gate",
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_b",
    ]
    .iter()
    .any(|suffix| base.ends_with(suffix))
}

/// Les convolutions depthwise MLX ont les axes [canal, noyau, 1]. Leur
/// stockage contigu est identique à [canal, 1, noyau]. Certaines petites
/// projections, denses dans notre conversion Flash-Next, sont affines ici.
pub(super) fn adapt_inventory(
    expected: &mut [(String, Expect)],
    index: &HashMap<String, (usize, ShardTensorEntry)>,
) -> Result<()> {
    for (name, role) in expected {
        let Expect::Float(shape) = role else { continue };
        if let [_, one, kernel] = shape.as_mut_slice() {
            if name.ends_with("conv1d.weight") {
                std::mem::swap(one, kernel);
            }
        }
        if index.get(name).is_some_and(|(_, e)| e.dtype == Dtype::U32) {
            let [rows, cols] = shape.as_slice() else {
                return Err(cfg_err(format!(
                    "{name}: seules les matrices peuvent être affines"
                )));
            };
            let base = name
                .strip_suffix(".weight")
                .ok_or_else(|| cfg_err(format!("{name}: suffixe affine absent")))?;
            if !expanded_projection(base) {
                return Err(cfg_err(format!("{name}: projection affine inattendue")));
            }
            *role = affine(*rows, *cols);
            name.truncate(base.len());
        }
    }
    Ok(())
}

impl Qwen4ExpCheckpoint {
    pub(crate) fn affine_ngram_rows(&self, ids: &[u64]) -> Result<Vec<f32>> {
        let NgramStorage::Affine(table) = &self.ngram.storage else {
            return Err(cfg_err("table n-gram affine attendue"));
        };
        let mut out = Vec::with_capacity(
            ids.len()
                .checked_mul(self.ngram.width)
                .ok_or_else(|| cfg_err("nombre de lignes n-gram trop grand"))?,
        );
        for &id in ids {
            let (base, row) = table.locate(id)?;
            let decoded = self.affine_rows(base, None, row..row + 1)?;
            // MLX déquantifie dans le dtype des scales (BF16), puis multiplie
            // par weight_scale dans ce même dtype.
            out.extend(decoded.data().iter().map(|&x| {
                crate::quantization::bf16_round(
                    crate::quantization::bf16_round(x) * self.ngram.scale,
                )
            }));
        }
        Ok(out)
    }

    pub(crate) fn has_affine_ngrams(&self) -> bool {
        matches!(self.ngram.storage, NgramStorage::Affine(_))
    }
}
