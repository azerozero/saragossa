//! Couches V et M Metal contre la référence CPU f32 (`src/olala_ref`).
//!
//! Tolérances pré-enregistrées le 30 nov. 2026, avant toute comparaison :
//! le GPU refait les opérations de la référence dans le même ordre, sauf les
//! projections (matmul f32 à réduction GPU) et `exp`/`tanh`/`sqrt` Metal ; ces
//! écarts f32 de quelques ulp basculent des arrondis bf16 de `q`/`k`/`v` et de
//! la sortie d'attention, mécanisme mesuré au jalon 1 entre PyTorch et la
//! référence (couches V à 5,0e-4 au plus, seuil 2e-3 ; garde chaînée 2,28e-2,
//! seuil 5e-2 ; KL 1,15e-5, seuil 1e-4). Mêmes seuils ici :
//!
//! - entrée CPU de chaque couche V (teacher forcing) : erreur relative du
//!   résiduel de sortie de couche < 2e-3 ;
//! - passe chaînée hybride (V Metal, M et MoE CPU) contre la référence avec
//!   états exacts : KL < 1e-4 et argmax identique à chaque position, erreur
//!   relative des logits < 5e-2 ; réel : greedy 8 tokens identique.
//!
//! Le synthétique (`olala_mini`, fenêtre 8 < 20 tokens) franchit la fenêtre
//! glissante ; le réel prend le prompt `code` (24 tokens), prefill 16.
//!
//! Mesures du 30 nov. 2026, seuils tenus. Synthétique : résiduel ≤ 4,3e-8
//! (mélangeur ≤ 3,0e-7), logits 1,2e-7, KL 1,1e-15. Réel : résiduel de 7,5e-5
//! (couche 34) à 8,8e-4 (couche 29, mélangeur 1,27e-3), logits 3,1e-3, KL
//! max 3,8e-5, argmax identiques, greedy 8 identique.
//!
//! Couches M (Mamba-3 MIMO), tolérances pré-enregistrées le 30 nov. 2026 avant
//! toute comparaison, seuils du jalon 1 : le GPU refait la récurrence de la
//! référence dans le même ordre avec des états f32 exacts ; seuls les matmuls
//! f32 (`in_proj`, `mixer_proj`) et `exp`/`log`/`tanh`/`cos`/`sin` Metal
//! diffèrent de quelques ulp, sans arrondi bf16 à basculer. Seuil du jalon 1
//! pour les couches M (PyTorch contre référence, mesuré 1,7e-6) :
//!
//! - entrée CPU de chaque couche M : erreur relative du résiduel < 5e-6 ;
//! - passe chaînée hybride (V et M Metal, MoE CPU) : mêmes seuils que les
//!   couches V (KL < 1e-4, argmax identique, logits < 5e-2) ; réel : greedy 8
//!   identique.
//!
//! Mesures du 30 nov. 2026, seuils tenus. Synthétique : résiduel M ≤ 1,6e-7
//! (mélangeur ≤ 4,5e-7), chaîné V+M logits 2,0e-7, KL 1,5e-15. Réel : résiduel
//! M de 9,9e-8 (couche 7) à 2,76e-6 (couche 35, mélangeur 3,1e-6 ; mélangeur
//! au plus 5,6e-6 couche 23), chaîné V+M logits 3,9e-3, KL max 5,2e-5, argmax
//! identiques, greedy 8 identique.
//!
//! Blocs complets (géodésiques et MoE relu² latent sur Metal), tolérances
//! pré-enregistrées le 30 nov. 2026 avant toute comparaison. La fin de bloc
//! refait la référence dans le même ordre f32 ; le logit du routeur est un
//! produit séquentiel identique à `linear`, donc la sélection top-k doit être
//! celle du CPU sur une entrée identique. Restent les matmuls `down_proj`,
//! `up_proj` et de l'expert partagé (réduction GPU) et `exp`/`sqrt`/`sin`/
//! `cos` Metal, sans arrondi bf16 : seuil des couches M.
//!
//! - fin de bloc seule, entrées CPU `x` et `y` : erreur relative du résiduel
//!   < 5e-6 et experts choisis identiques à chaque token (une bascule est
//!   diagnostiquée par sa marge, jamais absorbée) ;
//! - bloc complet (mélangeur et fin de bloc Metal), entrée CPU : seuils des
//!   mélangeurs, V < 2e-3, M < 5e-6 ; bascules de routage imprimées ;
//! - passe chaînée tout GPU (embeddings et lm_head CPU) contre la référence à
//!   états exacts : KL < 1e-4, argmax identique, logits < 5e-2 ; réel :
//!   greedy 8 identique.

use super::block::BlockOutput;
use super::{OlalaAttnMetal, OlalaBlocksMetal, OlalaMambaMetal};
use crate::olala_ref::tests::{argmax, env_dir, kl, mini, Golden};
use crate::olala_ref::{OlalaCache, OlalaReference};
use crate::qwen4_exp::math::relative_error;
use crate::qwen_loader::olala::{OlalaCheckpoint, OlalaLayerKind};
use crate::{Result, Tensor};

/// Résiduel de sortie d'une couche V, entrée CPU.
const LAYER_TOL: f64 = 2.0e-3;
/// Résiduel de sortie d'une couche M, entrée CPU.
const MAMBA_LAYER_TOL: f64 = 5.0e-6;
/// Résiduel de la fin de bloc seule (géodésiques et MoE), entrées CPU.
const FINISH_TOL: f64 = 5.0e-6;
/// KL(référence‖hybride) des logits à chaque position.
const KL_TOL: f64 = 1.0e-4;
/// Erreur relative des logits de la passe chaînée.
const LOGITS_TOL: f64 = 5.0e-2;

/// Mélangeurs Metal : couches V, et couches M si chargées.
struct Gpu {
    v: OlalaAttnMetal,
    m: Option<OlalaMambaMetal>,
}

impl Gpu {
    fn new(reference: &OlalaReference, capacity: usize, mamba: bool) -> Self {
        Self {
            v: OlalaAttnMetal::new(reference, capacity).expect("invariant: couches V Metal"),
            m: mamba.then(|| OlalaMambaMetal::new(reference).expect("invariant: couches M Metal")),
        }
    }

    fn handles(&self, layer: usize) -> bool {
        self.v.is_attention(layer) || self.m.as_ref().is_some_and(|m| m.is_mamba(layer))
    }

    /// Sortie Metal du mélangeur de `layer`, CPU si la couche n'est pas chargée.
    fn mixer(
        &mut self,
        layer: usize,
        x: &Tensor,
        cpu: &mut dyn FnMut() -> Result<Tensor>,
    ) -> Result<Tensor> {
        match &mut self.m {
            Some(m) if m.is_mamba(layer) => m.mixer(layer, x),
            _ if self.v.is_attention(layer) => self.v.mixer(layer, x),
            _ => cpu(),
        }
    }
}

/// Appelle `forward_cached_with` par morceaux : `split` puis un token par
/// appel ; renvoie le résiduel final `[T, hidden]` à plat.
fn run(
    reference: &OlalaReference,
    ids: &[usize],
    split: usize,
    hook: &mut crate::olala_ref::MixerHook<'_>,
) -> Vec<f32> {
    let mut cache = OlalaCache::exact(&reference.checkpoint().config);
    let mut out = Vec::new();
    let mut start = 0;
    while start < ids.len() {
        let len = if start == 0 { split } else { 1 }.min(ids.len() - start);
        let hidden = reference
            .forward_cached_with(&mut cache, &ids[start..start + len], hook)
            .expect("invariant: forward avec cache");
        out.extend_from_slice(hidden.data());
        start += len;
    }
    out
}

fn logits(reference: &OlalaReference, hidden: &[f32]) -> Vec<f32> {
    let width = reference.checkpoint().config.hidden;
    let rows = Tensor::from_vec(vec![hidden.len() / width, width], hidden.to_vec())
        .expect("invariant: forme");
    reference
        .logits(&rows)
        .expect("invariant: logits")
        .into_data()
}

/// Pire erreur relative du mélangeur et du résiduel de chaque couche Metal,
/// entrée CPU.
fn teacher_forced(
    reference: &OlalaReference,
    ids: &[usize],
    split: usize,
    mamba: bool,
) -> Vec<(usize, f64, f64)> {
    let c = reference.checkpoint().config.clone();
    let mut gpu = Gpu::new(reference, ids.len(), mamba);
    let mut worst: Vec<(usize, f64, f64)> = Vec::new();
    run(reference, ids, split, &mut |layer, x, cpu| {
        let y = cpu()?;
        if gpu.handles(layer) {
            let y_gpu = gpu.mixer(layer, x, &mut || {
                Err(crate::InferError::Config("couche chargée".into()))
            })?;
            let (rel_y, _) = relative_error(y_gpu.data(), y.data());
            let want = reference.finish_layer(layer, x, &y)?.hidden;
            let got = reference.finish_layer(layer, x, &y_gpu)?.hidden;
            let (rel_h, _) = relative_error(got.data(), want.data());
            match worst.iter_mut().find(|w| w.0 == layer) {
                Some(w) => {
                    w.1 = w.1.max(rel_y);
                    w.2 = w.2.max(rel_h);
                }
                None => worst.push((layer, rel_y, rel_h)),
            }
        }
        Ok(y)
    });
    let expected = c
        .layer_kinds
        .iter()
        .filter(|k| mamba || **k == OlalaLayerKind::Attention)
        .count();
    assert_eq!(worst.len(), expected, "toutes les couches Metal comparées");
    worst
}

/// Résiduel final hybride : couches chargées sur Metal, le reste sur CPU.
fn hybrid(reference: &OlalaReference, gpu: &mut Gpu, ids: &[usize], split: usize) -> Vec<f32> {
    run(reference, ids, split, &mut |layer, x, cpu| {
        gpu.mixer(layer, x, cpu)
    })
}

/// Compare les deux passes et renvoie les échecs (toutes les mesures imprimées).
fn check(reference: &OlalaReference, ids: &[usize], split: usize, mamba: bool) -> Vec<String> {
    let c = &reference.checkpoint().config;
    let vocab = c.vocab;
    let mut failures = Vec::new();
    for (layer, rel_y, rel_h) in teacher_forced(reference, ids, split, mamba) {
        let (name, tol) = match c.layer_kinds[layer] {
            OlalaLayerKind::Attention => ("V", LAYER_TOL),
            OlalaLayerKind::Mamba => ("M", MAMBA_LAYER_TOL),
        };
        eprintln!("couche {name} {layer} : mélangeur rel={rel_y:.3e}, résiduel rel={rel_h:.3e}");
        if rel_h >= tol {
            failures.push(format!("couche {layer} : {rel_h:.3e}"));
        }
    }
    let want = logits(
        reference,
        &run(reference, ids, split, &mut |_, _, cpu| cpu()),
    );
    let mut gpu = Gpu::new(reference, ids.len(), mamba);
    let got = logits(reference, &hybrid(reference, &mut gpu, ids, split));
    let (rel, _) = relative_error(&got, &want);
    let mut worst_kl = 0.0_f64;
    let mut flips = Vec::new();
    for (pos, (a, b)) in want
        .chunks_exact(vocab)
        .zip(got.chunks_exact(vocab))
        .enumerate()
    {
        worst_kl = worst_kl.max(kl(a, b));
        if argmax(a) != argmax(b) {
            flips.push(pos);
        }
    }
    eprintln!("chaîné : logits rel={rel:.3e}, KL max={worst_kl:.3e}, argmax ≠ {flips:?}");
    if rel >= LOGITS_TOL || worst_kl >= KL_TOL || !flips.is_empty() {
        failures.push(format!(
            "chaîné : rel {rel:.3e}, KL {worst_kl:.3e}, {flips:?}"
        ));
    }
    failures
}

/// Greedy 8 tokens, états exacts des deux côtés ; faux si divergent.
fn greedy_matches(reference: &OlalaReference, ids: &[usize], mamba: bool) -> bool {
    let steps = 8;
    let mut gpu = Gpu::new(reference, ids.len() + steps, mamba);
    let c = reference.checkpoint().config.clone();
    let (mut cpu_cache, mut gpu_cache) = (OlalaCache::exact(&c), OlalaCache::exact(&c));
    let (mut cpu_in, mut gpu_in) = (ids.to_vec(), ids.to_vec());
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let last = |h: Tensor| logits(reference, h.last_row().expect("invariant: ligne"));
    for _ in 0..steps {
        let h = reference
            .forward_cached_with(&mut cpu_cache, &cpu_in, &mut |_, _, cpu| cpu())
            .expect("invariant: CPU");
        want.push(argmax(&last(h)));
        let h = reference
            .forward_cached_with(&mut gpu_cache, &gpu_in, &mut |layer, x, cpu| {
                gpu.mixer(layer, x, cpu)
            })
            .expect("invariant: hybride");
        got.push(argmax(&last(h)));
        cpu_in = vec![want[want.len() - 1]];
        gpu_in = vec![got[got.len() - 1]];
    }
    eprintln!("greedy CPU {want:?}, hybride {got:?}");
    got == want
}

fn real() -> (OlalaReference, Vec<usize>) {
    let reference = OlalaReference::new(
        OlalaCheckpoint::open(&env_dir("SARAGOSSA_OLALA_DIR")).expect("invariant: poids"),
    );
    let ids = Golden::open(&env_dir("SARAGOSSA_OLALA_GOLDEN").join("code.safetensors")).ids("ids");
    (reference, ids)
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
fn olala_v_layers_metal_match_cpu_reference_synthetic() {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    assert!(
        reference.checkpoint().config.window < ids.len(),
        "fenêtre non franchie"
    );
    let failures = check(&reference, &ids, 5, false);
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GOLDEN"]
fn olala_v_layers_metal_match_cpu_reference_real() {
    let (reference, ids) = real();
    let mut failures = check(&reference, &ids, 16, false);
    if !greedy_matches(&reference, &ids, false) {
        failures.push("greedy".into());
    }
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
fn olala_m_layers_metal_match_cpu_reference_synthetic() {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let failures = check(&reference, &ids, 5, true);
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GOLDEN"]
fn olala_m_layers_metal_match_cpu_reference_real() {
    let (reference, ids) = real();
    let mut failures = check(&reference, &ids, 16, true);
    if !greedy_matches(&reference, &ids, true) {
        failures.push("greedy".into());
    }
    assert!(failures.is_empty(), "{failures:?}");
}

fn row(x: &Tensor, t: usize) -> Tensor {
    let width = x.as_matrix().expect("invariant: matrice").1;
    Tensor::from_vec(
        vec![1, width],
        x.data()[t * width..(t + 1) * width].to_vec(),
    )
    .expect("invariant: ligne")
}

/// Pires écarts d'une couche en entrée CPU.
#[derive(Default)]
struct BlockStats {
    finish_rel: f64,
    block_rel: f64,
    /// `(position, marge CPU, marge GPU)` des tokens aux experts différents.
    finish_flips: Vec<(usize, f32, f32)>,
    block_flips: Vec<(usize, f32, f32)>,
    min_margin: f32,
    seen: usize,
}

fn route_flips(
    reference: &OlalaReference,
    layer: usize,
    (x, y): (&Tensor, &Tensor),
    want: &[Vec<usize>],
    got: &BlockOutput,
    base: usize,
) -> Result<Vec<(usize, f32, f32)>> {
    let mut out = Vec::new();
    for (t, (w, g)) in want.iter().zip(&got.routes).enumerate() {
        if w != g {
            let cpu = reference.finish_layer(layer, &row(x, t), &row(y, t))?;
            eprintln!("couche {layer} pos {} : CPU {w:?}, GPU {g:?}", base + t);
            out.push((base + t, cpu.route_margin, got.margins[t]));
        }
    }
    Ok(out)
}

/// Fin de bloc seule et bloc complet Metal, entrée CPU de chaque couche.
fn block_teacher_forced(
    reference: &OlalaReference,
    ids: &[usize],
    split: usize,
) -> Vec<BlockStats> {
    let layers = reference.checkpoint().config.layer_kinds.len();
    let mut gpu = OlalaBlocksMetal::new(reference, ids.len()).expect("invariant: blocs Metal");
    let mut stats: Vec<BlockStats> = (0..layers)
        .map(|_| BlockStats {
            min_margin: f32::INFINITY,
            ..BlockStats::default()
        })
        .collect();
    run(reference, ids, split, &mut |layer, x, cpu| {
        let y = cpu()?;
        let want = reference.finish_layer(layer, x, &y)?;
        let fin = gpu.finish(layer, x, &y)?;
        let blk = gpu.block(layer, x)?;
        let st = &mut stats[layer];
        st.finish_rel = st
            .finish_rel
            .max(relative_error(fin.hidden.data(), want.hidden.data()).0);
        st.block_rel = st
            .block_rel
            .max(relative_error(blk.hidden.data(), want.hidden.data()).0);
        st.min_margin = st.min_margin.min(want.route_margin);
        let base = st.seen;
        st.finish_flips.extend(route_flips(
            reference,
            layer,
            (x, &y),
            &want.routes,
            &fin,
            base,
        )?);
        st.block_flips.extend(route_flips(
            reference,
            layer,
            (x, &y),
            &want.routes,
            &blk,
            base,
        )?);
        st.seen += x.as_matrix()?.0;
        Ok(y)
    });
    stats
}

/// Logits de toutes les positions, tout GPU.
fn gpu_logits(reference: &OlalaReference, ids: &[usize]) -> Vec<f32> {
    let mut gpu = OlalaBlocksMetal::new(reference, ids.len()).expect("invariant: blocs Metal");
    let hidden = gpu
        .forward(&reference.embed(ids).expect("invariant: embed"))
        .expect("invariant: forward Metal");
    logits(reference, hidden.data())
}

/// Compare blocs et passe chaînée tout GPU ; renvoie les échecs.
fn check_blocks(reference: &OlalaReference, ids: &[usize], split: usize) -> Vec<String> {
    let c = &reference.checkpoint().config;
    let mut failures = Vec::new();
    for (layer, st) in block_teacher_forced(reference, ids, split)
        .iter()
        .enumerate()
    {
        let (name, tol) = match c.layer_kinds[layer] {
            OlalaLayerKind::Attention => ("V", LAYER_TOL),
            OlalaLayerKind::Mamba => ("M", MAMBA_LAYER_TOL),
        };
        eprintln!(
            "bloc {name} {layer} : fin rel={:.3e}, bloc rel={:.3e}, marge min={:.3e}, \
             bascules fin {:?}, bloc {:?}",
            st.finish_rel, st.block_rel, st.min_margin, st.finish_flips, st.block_flips
        );
        if st.finish_rel >= FINISH_TOL || !st.finish_flips.is_empty() {
            failures.push(format!("fin de bloc {layer} : {:.3e}", st.finish_rel));
        }
        if st.block_rel >= tol {
            failures.push(format!("bloc {layer} : {:.3e}", st.block_rel));
        }
    }
    let want = logits(
        reference,
        &run(reference, ids, split, &mut |_, _, cpu| cpu()),
    );
    let got = gpu_logits(reference, ids);
    let (rel, _) = relative_error(&got, &want);
    let mut worst_kl = 0.0_f64;
    let mut flips = Vec::new();
    for (pos, (a, b)) in want
        .chunks_exact(c.vocab)
        .zip(got.chunks_exact(c.vocab))
        .enumerate()
    {
        worst_kl = worst_kl.max(kl(a, b));
        if argmax(a) != argmax(b) {
            flips.push(pos);
        }
    }
    eprintln!("tout GPU : logits rel={rel:.3e}, KL max={worst_kl:.3e}, argmax ≠ {flips:?}");
    if rel >= LOGITS_TOL || worst_kl >= KL_TOL || !flips.is_empty() {
        failures.push(format!(
            "tout GPU : rel {rel:.3e}, KL {worst_kl:.3e}, {flips:?}"
        ));
    }
    failures
}

/// Greedy 8 tokens tout GPU contre la référence à états exacts.
fn greedy_gpu_matches(reference: &OlalaReference, ids: &[usize]) -> bool {
    let steps = 8;
    let mut gpu =
        OlalaBlocksMetal::new(reference, ids.len() + steps).expect("invariant: blocs Metal");
    let mut cache = OlalaCache::exact(&reference.checkpoint().config);
    let (mut cpu_in, mut gpu_in) = (ids.to_vec(), ids.to_vec());
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let last = |h: Tensor| logits(reference, h.last_row().expect("invariant: ligne"));
    for _ in 0..steps {
        let h = reference
            .forward_cached(&mut cache, &cpu_in)
            .expect("invariant: CPU");
        want.push(argmax(&last(h)));
        let h = gpu
            .forward(&reference.embed(&gpu_in).expect("invariant: embed"))
            .expect("invariant: Metal");
        got.push(argmax(&last(h)));
        cpu_in = vec![want[want.len() - 1]];
        gpu_in = vec![got[got.len() - 1]];
    }
    eprintln!("greedy CPU {want:?}, tout GPU {got:?}");
    got == want
}

#[test]
#[ignore = "GPU Metal, poids synthétiques"]
fn olala_blocks_metal_match_cpu_reference_synthetic() {
    let (reference, golden) = mini();
    let failures = check_blocks(&reference, &golden.ids("ids"), 5);
    assert!(failures.is_empty(), "{failures:?}");
}

#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GOLDEN"]
fn olala_blocks_metal_match_cpu_reference_real() {
    let (reference, ids) = real();
    let mut failures = check_blocks(&reference, &ids, 16);
    if !greedy_gpu_matches(&reference, &ids) {
        failures.push("greedy".into());
    }
    assert!(failures.is_empty(), "{failures:?}");
}
