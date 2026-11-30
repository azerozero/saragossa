//! Blocs Olala complets sur Metal : mélangeur (V ou M), géodésiques et MoE
//! dans un même command buffer, sans relecture CPU entre mélangeur et MoE.
//!
//! [`OlalaBlocksMetal::encode_layers`] enchaîne toutes les couches d'un token dans
//! un command buffer ; [`super::OlalaSession`] y ajoute embeddings et lm_head.

use metal::{Buffer, CommandQueue};

use super::mamba::OlalaMambaMetal;
use super::moe::OlalaMoeMetal;
use super::{f32_buffer, OlalaAttnMetal, OlalaFast};
use crate::metal_backend::{commit_and_wait, read_f32_buffer, EncoderEndGuard};
use crate::olala_ref::OlalaReference;
use crate::{InferError, Result, Tensor};

/// Sortie d'un bloc par token : résiduel `[T, hidden]`, experts choisis et
/// marge du routeur par token.
#[cfg_attr(
    not(test),
    allow(dead_code, reason = "chemin couche par couche des tests")
)]
pub(crate) struct BlockOutput {
    pub(crate) hidden: Tensor,
    pub(crate) routes: Vec<Vec<usize>>,
    pub(crate) margins: Vec<f32>,
}

/// Couches V, M et fins de bloc d'Olala sur Metal.
pub(crate) struct OlalaBlocksMetal {
    pub(super) v: OlalaAttnMetal,
    pub(super) m: OlalaMambaMetal,
    pub(super) moe: OlalaMoeMetal,
    pub(super) queue: CommandQueue,
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    hidden: usize,
    layers: usize,
    /// Résiduels alternés entre couches, puis sortie du mélangeur.
    io: [Buffer; 2],
    y: Buffer,
    /// Mesure : experts choisis (ligne 0) et marge du routeur de chaque
    /// couche, ajoutés par [`Self::profile_layers`] si présent.
    #[cfg(test)]
    pub(super) trace_routes: Option<Vec<(Vec<usize>, f32)>>,
}

impl OlalaBlocksMetal {
    /// Charge toutes les couches de `reference` pour des passes d'au plus
    /// `rows` tokens (anneau KV de `W + rows` lignes) ; `fast` choisit les
    /// leviers des kernels rapides ([`OlalaFast::EXACT`] : oracle).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur de config, de lecture ou de compilation Metal.
    pub(crate) fn new(reference: &OlalaReference, rows: usize, fast: OlalaFast) -> Result<Self> {
        // Garde unique : `ln(min(pos + 1, W))` de chaque ligne part en
        // `set_bytes` (4 Kio, `MAX_ROWS` lignes) ; les couches s'y fient.
        if rows == 0 || rows > super::MAX_ROWS {
            return Err(InferError::Config(format!(
                "olala Metal : morceau de {rows} tokens hors [1, {}]",
                super::MAX_ROWS
            )));
        }
        let c = &reference.checkpoint().config;
        let v = OlalaAttnMetal::new(reference, rows, fast)?;
        let m = OlalaMambaMetal::new(reference, rows, fast)?;
        let moe = OlalaMoeMetal::new(reference, rows, fast)?;
        let queue = v.executor.device().new_command_queue();
        let zeros = vec![0.0; rows * c.hidden];
        let io = [0, 1].map(|_| f32_buffer(&v.executor, &zeros));
        let y = f32_buffer(&v.executor, &zeros);
        Ok(Self {
            v,
            m,
            moe,
            queue,
            hidden: c.hidden,
            layers: c.layer_kinds.len(),
            io,
            y,
            #[cfg(test)]
            trace_routes: None,
        })
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    fn rows<'a>(&self, x: &'a Tensor) -> Result<std::slice::ChunksExact<'a, f32>> {
        let (_, width) = x.as_matrix()?;
        if width != self.hidden {
            return Err(InferError::Shape(format!("olala Metal : largeur {width}")));
        }
        Ok(x.data().chunks_exact(width))
    }

    /// Exécute `encode` dans un command buffer puis lit `out` et la route.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    fn run(
        &mut self,
        out: &Buffer,
        encode: impl FnOnce(&mut Self, &metal::ComputeCommandEncoderRef) -> Result<()>,
    ) -> Result<(Vec<f32>, Vec<usize>, f32)> {
        let command_buffer = self.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        encode(self, encoder)?;
        guard.end();
        commit_and_wait(&command_buffer)?;
        let (route, margin) = self.moe.route()?;
        Ok((read_f32_buffer(out, self.hidden)?, route, margin))
    }

    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    fn collect(
        rows: usize,
        width: usize,
        parts: Vec<(Vec<f32>, Vec<usize>, f32)>,
    ) -> Result<BlockOutput> {
        let mut hidden = Vec::with_capacity(rows * width);
        let mut routes = Vec::with_capacity(rows);
        let mut margins = Vec::with_capacity(rows);
        for (h, r, m) in parts {
            hidden.extend(h);
            routes.push(r);
            margins.push(m);
        }
        Ok(BlockOutput {
            hidden: Tensor::from_vec(vec![rows, width], hidden)?,
            routes,
            margins,
        })
    }

    /// Bloc complet `layer` sur `x` `[T, hidden]`, un command buffer par token
    /// (prefill joué token par token).
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur forme, couche absente ou échec Metal.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    pub(crate) fn block(&mut self, layer: usize, x: &Tensor) -> Result<BlockOutput> {
        let rows: Vec<Vec<f32>> = self.rows(x)?.map(<[f32]>::to_vec).collect();
        let out = self.io[1].clone();
        let mut parts = Vec::with_capacity(rows.len());
        for row in &rows {
            let x_buf = f32_buffer(&self.v.executor, row);
            parts.push(self.run(&out, |s, encoder| {
                let y = s.y.clone();
                s.encode_mixer(encoder, layer, &x_buf, &y, 1)?;
                s.moe.encode(encoder, layer, &x_buf, &y, &out, 1)
            })?);
        }
        Self::collect(rows.len(), self.hidden, parts)
    }

    /// Fin de bloc seule (géodésiques et MoE) sur `x` et la sortie `y` du
    /// mélangeur, `[T, hidden]` chacune ; l'état des mélangeurs est intact.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur forme, couche absente ou échec Metal.
    #[cfg_attr(
        not(test),
        allow(dead_code, reason = "chemin couche par couche des tests")
    )]
    pub(crate) fn finish(&mut self, layer: usize, x: &Tensor, y: &Tensor) -> Result<BlockOutput> {
        if x.shape() != y.shape() {
            return Err(InferError::Shape("olala Metal : formes divergentes".into()));
        }
        let pairs: Vec<(Vec<f32>, Vec<f32>)> = self
            .rows(x)?
            .zip(self.rows(y)?)
            .map(|(a, b)| (a.to_vec(), b.to_vec()))
            .collect();
        let out = self.io[1].clone();
        let mut parts = Vec::with_capacity(pairs.len());
        for (xr, yr) in &pairs {
            let x_buf = f32_buffer(&self.v.executor, xr);
            let y_buf = f32_buffer(&self.v.executor, yr);
            parts.push(self.run(&out, |s, encoder| {
                s.moe.encode(encoder, layer, &x_buf, &y_buf, &out, 1)
            })?);
        }
        Self::collect(pairs.len(), self.hidden, parts)
    }

    /// Entrée, logits et σ du routeur du dernier token exécuté.
    #[cfg(test)]
    pub(crate) fn router_trace(&self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.moe.router_trace()
    }

    /// Toutes les couches sur les embeddings `x` `[T, hidden]`, un command
    /// buffer par token → résiduel final `[T, hidden]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur forme ou échec Metal.
    #[cfg(test)]
    pub(crate) fn forward(&mut self, x: &Tensor) -> Result<Tensor> {
        let rows: Vec<Vec<f32>> = self.rows(x)?.map(<[f32]>::to_vec).collect();
        let out = self.io[self.layers % 2].clone();
        let mut hidden = Vec::with_capacity(rows.len() * self.hidden);
        for row in &rows {
            let input = f32_buffer(&self.v.executor, row);
            let (h, _, _) = self.run(&out, |s, encoder| {
                s.encode_layers(encoder, &input, 1).map(drop)
            })?;
            hidden.extend(h);
        }
        Tensor::from_vec(vec![rows.len(), self.hidden], hidden)
    }

    /// Encode toutes les couches de `rows` tokens sur `input` `[rows, hidden]`
    /// et renvoie le buffer du résiduel final `[rows, hidden]`.
    ///
    /// # Errors
    ///
    /// Renvoie une erreur sur encodage ou si `rows` dépasse la capacité.
    pub(super) fn encode_layers(
        &mut self,
        encoder: &metal::ComputeCommandEncoderRef,
        input: &Buffer,
        rows: usize,
    ) -> Result<Buffer> {
        let y = self.y.clone();
        for layer in 0..self.layers {
            let src = if layer == 0 {
                input.clone()
            } else {
                self.io[layer % 2].clone()
            };
            let dst = self.io[(layer + 1) % 2].clone();
            self.encode_mixer(encoder, layer, &src, &y, rows)?;
            self.moe.encode(encoder, layer, &src, &y, &dst, rows)?;
        }
        Ok(self.io[self.layers % 2].clone())
    }

    /// [`Self::encode_layers`] en un command buffer par mélangeur et par fin
    /// de bloc, durées GPU (ns) ajoutées à `acc` par poste (`V`, `M`, `MoE`) ;
    /// `steps` mesure aussi chaque étape du MoE seule (`MoE.k`, hors total).
    #[cfg(test)]
    pub(super) fn profile_layers(
        &mut self,
        input: &Buffer,
        rows: usize,
        acc: &mut std::collections::BTreeMap<&'static str, u64>,
        steps: bool,
    ) -> Result<Buffer> {
        let y = self.y.clone();
        for layer in 0..self.layers {
            let src = if layer == 0 {
                input.clone()
            } else {
                self.io[layer % 2].clone()
            };
            let dst = self.io[(layer + 1) % 2].clone();
            let label = if self.v.is_attention(layer) { "V" } else { "M" };
            *acc.entry(label).or_default() +=
                self.timed(|s, e| s.encode_mixer(e, layer, &src, &y, rows))?;
            const STEPS: [&str; 8] = [
                "MoE.0 géodésique",
                "MoE.1 routeur",
                "MoE.2 down",
                "MoE.3 experts in",
                "MoE.4 experts out",
                "MoE.5 up",
                "MoE.6 partagé",
                "MoE.7 géodésique",
            ];
            if steps {
                for (k, name) in STEPS.iter().enumerate() {
                    self.moe.only.set(Some(k as u32));
                    *acc.entry(name).or_default() +=
                        self.timed(|s, e| s.moe.encode(e, layer, &src, &y, &dst, rows))?;
                }
                self.moe.only.set(None);
            }
            *acc.entry("MoE").or_default() +=
                self.timed(|s, e| s.moe.encode(e, layer, &src, &y, &dst, rows))?;
            if self.trace_routes.is_some() {
                let route = self.moe.route()?;
                self.trace_routes.get_or_insert_with(Vec::new).push(route);
            }
        }
        Ok(self.io[self.layers % 2].clone())
    }

    /// Durée GPU (ns) d'un command buffer encodé par `encode`.
    #[cfg(test)]
    pub(super) fn timed(
        &mut self,
        encode: impl FnOnce(&mut Self, &metal::ComputeCommandEncoderRef) -> Result<()>,
    ) -> Result<u64> {
        let command_buffer = self.queue.new_command_buffer().to_owned();
        let encoder = command_buffer.new_compute_command_encoder();
        let guard = EncoderEndGuard::new(encoder);
        encode(self, encoder)?;
        guard.end();
        commit_and_wait(&command_buffer)?;
        Ok(crate::metal_backend::command_buffer_gpu_ns(&command_buffer))
    }

    fn encode_mixer(
        &mut self,
        encoder: &metal::ComputeCommandEncoderRef,
        layer: usize,
        x: &Buffer,
        y: &Buffer,
        rows: usize,
    ) -> Result<()> {
        if self.v.is_attention(layer) {
            self.v.encode(encoder, layer, x, y, rows)
        } else {
            self.m.encode(encoder, layer, x, y, rows)
        }
    }
}
