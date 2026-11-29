use super::*;
use crate::vision::preprocess::{preprocess, ImageProfile, RgbImage};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

type TestResult<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Seuils figés avant la première comparaison aux vrais poids (docs/vision-spec.md,
/// « Encodeur CPU f32 ») ; ne jamais les élargir pour faire passer un écart.
const MAX_REL_RMS: f64 = 1e-4;
const MAX_ABS_OVER_PEAK: f64 = 1e-3;

const IMAGES: [(&str, usize, usize); 3] = [
    ("square", 16, 16),
    ("landscape", 14, 20),
    ("portrait", 20, 14),
];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vision")
}

fn read_le<const N: usize, T>(path: &Path, decode: fn([u8; N]) -> T) -> TestResult<Vec<T>> {
    let bytes = std::fs::read(path)?;
    assert_eq!(bytes.len() % N, 0);
    Ok(bytes
        .chunks_exact(N)
        .map(|b| decode(b.try_into().expect("invariant: chunk de N octets")))
        .collect())
}

#[test]
fn interpolation_tables_match_transformers_bit_for_bit() -> TestResult {
    for (name, gh, gw) in IMAGES {
        let tables = fixtures().join("tables");
        let indices = read_le(
            &tables.join(format!("{name}-indices.bin")),
            i64::from_le_bytes,
        )?;
        let weights = read_le(
            &tables.join(format!("{name}-weights.bin")),
            f32::from_le_bytes,
        )?;
        let (ours_i, ours_w) = interpolation_tables(gh, gw);
        let n = gh * gw;
        assert_eq!(indices.len(), 4 * n);
        for k in 0..4 {
            for p in 0..n {
                assert_eq!(
                    ours_i[k][p] as i64,
                    indices[k * n + p],
                    "{name} indice {k}/{p}"
                );
                assert_eq!(
                    ours_w[k][p].to_bits(),
                    weights[k * n + p].to_bits(),
                    "{name} poids {k}/{p}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn linspace_matches_torch_2_12_for_every_grid_side_up_to_1024() {
    // Empreinte de `torch.linspace(0, 47, n)` f32 concaténé, n = 2..=1024,
    // capturée avec PyTorch 2.12.0 CPU arm64 (le FMA de la moitié haute compte).
    let mut bytes = Vec::new();
    for n in 2..=1024 {
        bytes.extend(torch_linspace(n).iter().flat_map(|v| v.to_le_bytes()));
    }
    assert_eq!(
        crate::hex(Sha256::digest(&bytes)),
        "b2d89d1f830c587ec5923dc36ce24804d19d088300bbdb4f97a102d1194122af"
    );
}

fn tiny_config() -> ModelConfig {
    let mut config = crate::qwen_loader::test_fixtures::test_config();
    config.vision_config = Some(serde_json::json!({
        "depth": 2, "hidden_size": 8, "intermediate_size": 16,
        "out_hidden_size": 4, "num_heads": 2,
    }));
    config
}

fn tiny_weights() -> HashMap<String, Vec<f32>> {
    let mut state = 0x9e37_79b9_u32;
    let mut values = |len: usize| -> Vec<f32> {
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    };
    let (h, mid, out) = (8, 16, 4);
    let mut weights = HashMap::new();
    let mut put = |name: String, len: usize| {
        weights.insert(name, values(len));
    };
    for (stem, o, i) in [
        ("patch_embed.proj", h, PATCH_VALUES),
        ("merger.linear_fc1", 4 * h, 4 * h),
        ("merger.linear_fc2", out, 4 * h),
    ] {
        put(format!("{stem}.weight"), o * i);
        put(format!("{stem}.bias"), o);
    }
    put("merger.norm.weight".into(), h);
    put("merger.norm.bias".into(), h);
    put("pos_embed.weight".into(), GRID * GRID * h);
    for layer in 0..2 {
        for (stem, o, i) in [
            ("attn.qkv", 3 * h, h),
            ("attn.proj", h, h),
            ("mlp.linear_fc1", mid, h),
            ("mlp.linear_fc2", h, mid),
            ("norm1", h, 1),
            ("norm2", h, 1),
        ] {
            put(format!("blocks.{layer}.{stem}.weight"), o * i);
            put(format!("blocks.{layer}.{stem}.bias"), o);
        }
    }
    weights
}

#[test]
fn synthetic_encoder_is_shaped_and_thread_invariant() -> TestResult {
    let encoder = VisionEncoder::from_weights(&tiny_config(), tiny_weights())?;
    let (gh, gw) = (4, 6);
    let image = PreprocessedImage {
        pixel_values: (0..gh * gw * PATCH_VALUES)
            .map(|i| ((i * 37) % 255) as f32 / 127.5 - 1.0)
            .collect(),
        grid_thw: [1, gh, gw],
    };
    let reference = encoder.encode(&image)?;
    assert_eq!(reference.shape(), [gh * gw / 4, 4]);
    assert!(reference.data().iter().all(|v| v.is_finite()));
    for threads in [1, 3] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let other = pool.install(|| encoder.encode(&image))?;
        assert_eq!(other.data(), reference.data(), "{threads} threads");
    }
    let odd = PreprocessedImage {
        pixel_values: vec![0.0; 3 * 4 * PATCH_VALUES],
        grid_thw: [1, 3, 4],
    };
    assert!(encoder.encode(&odd).is_err());
    let mut extra = tiny_weights();
    extra.insert("blocks.9.norm1.weight".into(), vec![0.0; 8]);
    assert!(VisionEncoder::from_weights(&tiny_config(), extra).is_err());
    let mut missing = tiny_weights();
    missing.remove("merger.norm.bias");
    assert!(VisionEncoder::from_weights(&tiny_config(), missing).is_err());
    // Position (0,0) : RoPE identité.
    let (cos, sin) = rope_tables(2, 2, 8);
    assert!(cos[..8].iter().all(|&c| c == 1.0) && sin[..8].iter().all(|&s| s == 0.0));
    Ok(())
}

/// Identifie le checkpoint des fixtures par le SHA256 de chaque payload BF16,
/// reconstruit exactement depuis les f32 promus.
fn identify(weights: &HashMap<String, Vec<f32>>) -> TestResult<(String, bool)> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("manifest.json"))?)?;
    let mut digests = HashMap::new();
    for (name, values) in weights {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        digests.insert(name.as_str(), crate::hex(Sha256::digest(&bytes)));
    }
    for checkpoint in manifest["checkpoints"].as_array().ok_or("checkpoints")? {
        let tensors = checkpoint["tensors"].as_array().ok_or("tensors")?;
        // NOTE: la convolution MLX est transposée au chargement ; son SHA
        // d'origine n'est pas recalculé (Qwen3.6 absent des poids locaux).
        let mlx = checkpoint["conv_layout"] == "OTHWI";
        let mut same = 0;
        for tensor in tensors {
            let name = tensor["canonical_name"].as_str().ok_or("canonical_name")?;
            if mlx && name == "patch_embed.proj.weight" {
                same += 1;
                continue;
            }
            if digests.get(name).map(String::as_str) == tensor["sha256"].as_str() {
                same += 1;
            }
        }
        let name = checkpoint["checkpoint"].as_str().ok_or("checkpoint")?;
        if same == tensors.len() && tensors.len() == weights.len() {
            return Ok((name.to_string(), true));
        }
        if same > 0 {
            eprintln!("{name} : {same}/{} payloads identiques", tensors.len());
            return Ok((name.to_string(), false));
        }
    }
    Err("aucun checkpoint des fixtures ne partage ces poids vision".into())
}

#[test]
#[ignore = "poids locaux requis (SARAGOSSA_VISION_VIT_DIR), ≈ 2 Go de RAM"]
fn vit_matches_transformers_embeddings() -> TestResult {
    let Some(dir) = crate::test_support::local_dir("SARAGOSSA_VISION_VIT_DIR") else {
        return Ok(());
    };
    let assets = ModelAssets::load_local(&dir)?;
    let start = std::time::Instant::now();
    let weights = crate::qwen_loader::vision::load_f32_weights(&assets.config, &assets.shards)?;
    let (checkpoint, identical) = identify(&weights)?;
    assert!(
        identical,
        "{}: poids ViT différents des fixtures {checkpoint}, comparaison refusée",
        dir.display()
    );
    let encoder = VisionEncoder::from_weights(&assets.config, weights)?;
    eprintln!(
        "{checkpoint}: chargement {:.1} s",
        start.elapsed().as_secs_f64()
    );
    let profile = match checkpoint.as_str() {
        "Qwen3.6-35B-A3B-4bit" => ImageProfile::Qwen36,
        "THX-02" => ImageProfile::Thx02,
        "d3-flash" => ImageProfile::D3Flash,
        _ => ImageProfile::Qwen38,
    };
    let images = fixtures().join("images");
    for (name, gh, gw) in IMAGES {
        let rgb = std::fs::read(images.join(format!("{name}-rgb.bin")))?;
        let image = preprocess(
            &RgbImage::from_rgb8(gh as u32 * 16, gw as u32 * 16, rgb)?,
            profile,
        )?;
        assert_eq!(image.grid_thw, [1, gh, gw]);
        let start = std::time::Instant::now();
        let actual = encoder.encode(&image)?;
        let seconds = start.elapsed().as_secs_f64();
        let path = fixtures()
            .join(&checkpoint)
            .join(format!("{name}-embeddings.bin"));
        let reference = read_le(&path, f32::from_le_bytes)?;
        assert_eq!(actual.data().len(), reference.len());
        let (mut err2, mut ref2, mut max_err, mut peak) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &r) in actual.data().iter().zip(&reference) {
            let (a, r) = (f64::from(a), f64::from(r));
            err2 += (a - r).powi(2);
            ref2 += r * r;
            max_err = max_err.max((a - r).abs());
            peak = peak.max(r.abs());
        }
        let rel_rms = (err2 / ref2).sqrt();
        let max_rel = max_err / peak;
        eprintln!(
            "{checkpoint}/{name}: rel_rms={rel_rms:.3e} max_abs={max_err:.3e} \
             peak={peak:.3e} max/peak={max_rel:.3e} encode={seconds:.2} s"
        );
        assert!(
            rel_rms <= MAX_REL_RMS,
            "{name}: rel_rms {rel_rms} > {MAX_REL_RMS}"
        );
        assert!(
            max_rel <= MAX_ABS_OVER_PEAK,
            "{name}: max/peak {max_rel} > {MAX_ABS_OVER_PEAK}"
        );
    }
    Ok(())
}
