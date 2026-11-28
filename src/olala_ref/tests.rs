//! Tests de la référence CPU `olala`.
//!
//! N1 : modèle synthétique (`tests/fixtures/olala_mini`, 5 couches `MMVMV`,
//! fenêtre 8 < 20 tokens) et sorties de `modeling_olala.py` en f32.
//! Régénération : `tools/olala/make_mini_fixture.py` (voir `RECIPE.json`).
//!
//! N2 (ignoré) : vrais poids BF16 contre les goldens f32 exportés hors dépôt
//! (`SARAGOSSA_OLALA_GOLDEN`, `manifest.json` + un safetensors par cas).
//!
//! Les erreurs par couche sont mesurées sur l'entrée oracle de la couche
//! (teacher forcing) ; la passe chaînée n'est qu'un garde-fou.

use std::path::{Path, PathBuf};

use safetensors::SafeTensors;
use sha2::{Digest, Sha256};

use super::OlalaReference;
use crate::qwen4_exp::math::relative_error;
use crate::qwen_loader::olala::{OlalaCheckpoint, OlalaConfig, OlalaLayerKind};
use crate::Tensor;

/// Empreintes figées de la fixture N1.
const FIXTURE_SHA256: &[(&str, &str)] = &[
    (
        "config.json",
        "cba3271597ed07663144f7a5d53180a020175343db987830b07bf4f0c1f3f989",
    ),
    (
        "golden.safetensors",
        "fa1feaae424b5d066d39baccf0712e7cbb238729d93b03ce72fdca843a311418",
    ),
    (
        "model.safetensors",
        "7d43f27cf3c10bcbdebb5cb0b17b9d45188671a4b2b6788998b0caa92ebff746",
    ),
];

/// N1 : erreur relative par couche (entrée oracle). Mesuré 1,19e-7 (couche 0).
const MINI_LAYER_TOL: f64 = 1.0e-6;
/// N1 : erreur relative des logits après passe chaînée. Mesuré 2,61e-7.
const MINI_LOGITS_TOL: f64 = 2.0e-6;

// Mesures N2 du 28 nov. 2026 (6 cas, 1 à 24 tokens), seuils fixés une fois
// après la première mesure, avant tout correctif.
/// N2 : couches `M` (Mamba + MoE), entrée oracle. Mesuré au plus 1,7e-6.
const REAL_MAMBA_LAYER_TOL: f64 = 5.0e-6;
/// N2 : couches `V`, entrée oracle. Mesuré au plus 5,0e-4 : q/k/v et la
/// sortie de l'attention sont arrondis en bf16 des deux côtés, un écart f32
/// amont de quelques ulp bascule des arrondis (1 ulp bf16 ≈ 4e-3 relatif).
const REAL_ATTN_LAYER_TOL: f64 = 2.0e-3;
/// N2 : garde-fou de la passe chaînée. Mesuré au plus 2,28e-2 (dérive des
/// bascules bf16 cumulée sur 36 couches, sans effet sur l'argmax).
const REAL_CHAINED_GUARD: f64 = 5.0e-2;
/// N2 : KL(oracle‖rust) des logits du dernier token. Mesuré au plus 1,15e-5.
const REAL_KL_TOL: f64 = 1.0e-4;
/// Révision HF des goldens N2.
const REVISION: &str = "94836be2ae9bfd5c7c7e7f68f481c9f14f2ee6ea";

fn sha256_file(path: &Path) -> String {
    let bytes = std::fs::read(path).expect("invariant: fichier de fixture lisible");
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

struct Golden {
    bytes: Vec<u8>,
}

impl Golden {
    fn open(path: &Path) -> Self {
        Self {
            bytes: std::fs::read(path).expect("invariant: golden lisible"),
        }
    }

    fn raw(&self, name: &str) -> (Vec<usize>, Vec<u8>) {
        let st = SafeTensors::deserialize(&self.bytes).expect("invariant: golden safetensors");
        let view = st.tensor(name).expect("invariant: tenseur du golden");
        (view.shape().to_vec(), view.data().to_vec())
    }

    fn f32(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let (shape, bytes) = self.raw(name);
        let data = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        (shape, data)
    }

    fn ids(&self, name: &str) -> Vec<usize> {
        let (_, bytes) = self.raw(name);
        bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().expect("invariant: 8 octets")) as usize)
            .collect()
    }

    /// États cachés `[L+1]` de forme `[T, hidden]`.
    fn hidden(&self) -> Vec<Tensor> {
        let (shape, data) = self.f32("hidden");
        let (count, tokens, width) = (shape[0], shape[1], shape[2]);
        (0..count)
            .map(|i| {
                let slice = data[i * tokens * width..(i + 1) * tokens * width].to_vec();
                Tensor::from_vec(vec![tokens, width], slice).expect("invariant: forme")
            })
            .collect()
    }
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = x.iter().map(|v| f64::from(v - max).exp()).sum::<f64>().ln();
    x.iter().map(|v| f64::from(v - max) - lse).collect()
}

/// `KL(p‖q)` sur des logits.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let (lp, lq) = (log_softmax(p), log_softmax(q));
    lp.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum()
}

fn argmax(x: &[f32]) -> usize {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|(i, _)| i)
        .expect("invariant: logits non vides")
}

/// Erreur relative de chaque couche sur l'entrée oracle (imprimée avec la
/// marge de routage minimale, une marge nulle signalant une égalité exacte).
fn teacher_forced(reference: &OlalaReference, hidden: &[Tensor]) -> Vec<f64> {
    (0..hidden.len() - 1)
        .map(|layer| {
            let out = reference
                .layer(layer, &hidden[layer])
                .expect("invariant: couche de référence");
            let (rel, _) = relative_error(out.hidden.data(), hidden[layer + 1].data());
            eprintln!(
                "couche {layer:2} rel={rel:.3e} marge_routage={:.3e}",
                out.route_margin
            );
            rel
        })
        .collect()
}

fn mini() -> (OlalaReference, Golden) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/olala_mini");
    for (file, sha) in FIXTURE_SHA256 {
        assert_eq!(sha256_file(&dir.join(file)), *sha, "{file} modifié");
    }
    let ckpt = OlalaCheckpoint::open(&dir).expect("invariant: fixture olala_mini");
    (
        OlalaReference::new(ckpt),
        Golden::open(&dir.join("golden.safetensors")),
    )
}

#[test]
fn mini_layers_logits_and_greedy_match_modeling() {
    let (reference, golden) = mini();
    let ids = golden.ids("ids");
    let hidden = golden.hidden();
    let embed = reference.embed(&ids).expect("invariant: embed");
    let (rel, _) = relative_error(embed.data(), hidden[0].data());
    assert!(rel < 1e-6, "embeddings normalisés : {rel:.3e}");
    for (layer, rel) in teacher_forced(&reference, &hidden).iter().enumerate() {
        assert!(*rel < MINI_LAYER_TOL, "couche {layer} : {rel:.3e}");
    }
    let states = reference.hidden_states(&ids).expect("invariant: forward");
    let logits = reference
        .logits(states.last().expect("invariant: états"))
        .expect("invariant: logits");
    let (_, expected) = golden.f32("logits");
    let (rel, _) = relative_error(logits.data(), &expected);
    eprintln!("logits rel={rel:.3e}");
    assert!(rel < MINI_LOGITS_TOL, "logits : {rel:.3e}");
    let greedy = reference.greedy(&ids, 8).expect("invariant: greedy");
    assert_eq!(greedy, golden.ids("greedy_ids"));
}

fn mini_config() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/olala_mini/config.json");
    serde_json::from_slice(&std::fs::read(path).expect("invariant: config"))
        .expect("invariant: json")
}

#[test]
fn config_refuses_dead_or_missing_branches() {
    assert!(OlalaConfig::from_json(&mini_config()).is_ok());
    let cases: &[(&str, serde_json::Value)] = &[
        ("cosnet", true.into()),
        ("final_norm", true.into()),
        ("use_value_embedding", true.into()),
        ("moe_shared_expert_gate", true.into()),
        ("geodesic_update", false.into()),
        ("token_shift_attn", false.into()),
        ("rope_type", "rope".into()),
        ("rope_theta", 10000.0.into()),
        ("gate_type", "headwise".into()),
        ("layers_config", "MMGMV".into()),
        ("layers_mlp_config", "mmdmm".into()),
        ("skip_moe_layers", serde_json::json!([1])),
        ("mamba_ngroups", 2.into()),
        ("model_type", "qwen3".into()),
    ];
    for (key, value) in cases {
        let mut config = mini_config();
        config[*key] = value.clone();
        assert!(
            OlalaConfig::from_json(&config).is_err(),
            "{key}={value} devrait être refusé"
        );
    }
}

#[test]
fn checkpoint_refuses_inventory_mismatch() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/olala_mini");
    let tmp = std::env::temp_dir().join(format!("olala_inventory_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("invariant: dossier temporaire");
    std::fs::copy(dir.join("model.safetensors"), tmp.join("model.safetensors"))
        .expect("invariant: copie");
    let mut config = mini_config();
    config["moe_num_routed_experts"] = 16.into();
    std::fs::write(tmp.join("config.json"), config.to_string()).expect("invariant: écriture");
    let err = OlalaCheckpoint::open(&tmp).err().map(|e| e.to_string());
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        err.as_deref().is_some_and(|e| e.contains("forme")),
        "{err:?}"
    );
}

fn env_dir(key: &str) -> PathBuf {
    PathBuf::from(std::env::var(key).unwrap_or_else(|_| panic!("{key} requis")))
}

#[test]
#[ignore = "poids réels : SARAGOSSA_OLALA_DIR et SARAGOSSA_OLALA_GOLDEN"]
fn real_weights_match_hf_goldens_layer_by_layer() {
    let dir = env_dir("SARAGOSSA_OLALA_DIR");
    let golden_dir = env_dir("SARAGOSSA_OLALA_GOLDEN");
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(golden_dir.join("manifest.json")).expect("invariant: manifest"),
    )
    .expect("invariant: manifest json");
    assert_eq!(manifest["revision"], REVISION);
    assert_eq!(manifest["dtype"], "f32");
    let reference = OlalaReference::new(OlalaCheckpoint::open(&dir).expect("invariant: poids"));
    let cases = manifest["cases"].as_object().expect("invariant: cas");
    let only = std::env::var("SARAGOSSA_OLALA_CASES").ok();
    // Toutes les mesures sont imprimées avant l'échec éventuel.
    let mut failures = Vec::new();
    for (name, entry) in cases {
        if only
            .as_deref()
            .is_some_and(|o| !o.split(',').any(|c| c == name))
        {
            continue;
        }
        let path = golden_dir.join(format!("{name}.safetensors"));
        assert_eq!(
            Some(sha256_file(&path).as_str()),
            entry["file_sha256"].as_str(),
            "{name}: golden modifié"
        );
        let golden = Golden::open(&path);
        let ids = golden.ids("ids");
        let hidden = golden.hidden();
        eprintln!("== {name} ({} tokens)", ids.len());
        let kinds = &reference.checkpoint().config.layer_kinds;
        for (layer, rel) in teacher_forced(&reference, &hidden).iter().enumerate() {
            let tol = match kinds[layer] {
                OlalaLayerKind::Mamba => REAL_MAMBA_LAYER_TOL,
                OlalaLayerKind::Attention => REAL_ATTN_LAYER_TOL,
            };
            if *rel >= tol {
                failures.push(format!("{name}: couche {layer} {rel:.3e} ≥ {tol:.0e}"));
            }
        }
        let states = reference.hidden_states(&ids).expect("invariant: forward");
        let chained = states
            .iter()
            .zip(&hidden)
            .map(|(a, b)| relative_error(a.data(), b.data()).0)
            .fold(0.0_f64, f64::max);
        let last = states.last().expect("invariant: états");
        let row = last.last_row().expect("invariant: ligne").to_vec();
        let logits = reference
            .logits(&Tensor::from_vec(vec![1, row.len()], row).expect("invariant: forme"))
            .expect("invariant: logits");
        let (_, expected) = golden.f32("logits_last");
        let divergence = kl(&expected, logits.data());
        eprintln!(
            "{name}: chaîné max={chained:.3e} KL={divergence:.3e} argmax {} / {}",
            argmax(logits.data()),
            argmax(&expected)
        );
        if chained >= REAL_CHAINED_GUARD {
            failures.push(format!("{name}: chaîné {chained:.3e}"));
        }
        if divergence >= REAL_KL_TOL {
            failures.push(format!("{name}: KL {divergence:.3e}"));
        }
        if argmax(logits.data()) != argmax(&expected) {
            failures.push(format!("{name}: argmax"));
        }
        if entry.get("greedy_ids").is_some() {
            let want = golden.ids("greedy_ids");
            let got = reference
                .greedy(&ids, want.len())
                .expect("invariant: greedy");
            eprintln!("{name}: greedy rust {got:?}");
            if got != want {
                failures.push(format!("{name}: greedy {got:?} ≠ {want:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
