//! Clef / Clef-Flash (Cloudflare, Apache-2.0): causal Qwen3.5 backbone and
//! `JointSchemaHead`, answers in the SystemOne format (`/v1/systemone`).
//!
//! Port of `joint_schema_model.py` (text only): `STATE:` /
//! `SCHEMA FIELDS:` prompt tokenized piece by piece like `encode_record`, hidden
//! states normalized at all positions, then the joint head in f32 on the CPU.

use super::{canonical, invalid, load_headless, neutralize, read_json, special_tokens};
use crate::qwen_loader::{read_shard_header, ShardTensorEntry};
use crate::{layer_norm, CausalDecoder, Result, RustTokenizer, Tensor};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::Path;

const SYSTEM: &str = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";
/// `encode_record(max_length=16384)`: the state is truncated to fit.
const MAX_LENGTH: usize = 16_384;
const LN_EPS: f32 = 1e-5;

/// Encoded field: positions of the instruction and of each option.
#[derive(Debug, Clone)]
pub struct ClefQuestion {
    pub id: String,
    /// 0 `noul`, 1 `choice`, 2 `score` (`QUESTION_TYPES`).
    pub kind: usize,
    pub span: (usize, usize),
    pub options: Vec<(usize, usize)>,
    pub option_ids: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct ClefEncoded {
    pub tokens: Vec<usize>,
    pub questions: Vec<ClefQuestion>,
}

struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.matmul_rhs_t(&self.weight)?;
        self.bias
            .as_ref()
            .map_or(Ok(y.clone()), |b| y.add_row_bias(b))
    }
}

struct Norm {
    weight: Tensor,
    bias: Tensor,
}

impl Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        layer_norm(x, &self.weight, &self.bias, LN_EPS)
    }
}

/// `torch.nn.MultiheadAttention` (batch_first, no mask).
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    heads: usize,
}

impl Attention {
    fn forward(&self, query: &Tensor, memory: &Tensor) -> Result<Tensor> {
        let q = self.q.forward(query)?;
        let k = self.k.forward(memory)?;
        let v = self.v.forward(memory)?;
        let (lq, width) = q.as_matrix()?;
        let (lk, _) = k.as_matrix()?;
        let dim = width / self.heads;
        let scale = 1.0 / (dim as f32).sqrt();
        let (q, k, v) = (q.data(), k.data(), v.data());
        let mut out = vec![0.0_f32; lq * width];
        let mut scores = vec![0.0_f32; lk];
        for h in 0..self.heads {
            let col = h * dim;
            for i in 0..lq {
                let qi = &q[i * width + col..i * width + col + dim];
                for (j, s) in scores.iter_mut().enumerate() {
                    let kj = &k[j * width + col..j * width + col + dim];
                    *s = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                softmax(&mut scores);
                let row = &mut out[i * width + col..i * width + col + dim];
                for (j, p) in scores.iter().enumerate() {
                    let vj = &v[j * width + col..j * width + col + dim];
                    row.iter_mut().zip(vj).for_each(|(o, x)| *o += p * x);
                }
            }
        }
        self.out.forward(&Tensor::from_vec(vec![lq, width], out)?)
    }
}

struct FeedForward {
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.down.forward(&crate::gelu(&self.up.forward(x)?))
    }
}

struct Evidence {
    query_norm: Norm,
    memory_norm: Norm,
    attention: Attention,
    ff_norm: Norm,
    ff: FeedForward,
}

/// `TransformerDecoderLayer(norm_first=True, activation="gelu")`.
struct DecoderLayer {
    norm1: Norm,
    self_attn: Attention,
    norm2: Norm,
    cross_attn: Attention,
    norm3: Norm,
    ff: FeedForward,
}

struct JointHead {
    hidden_norm: Norm,
    memory: Linear,
    question: Linear,
    option_question: Linear,
    global: Linear,
    option_context: Linear,
    option_lexical: Linear,
    type_embedding: Tensor,
    evidence: Vec<Evidence>,
    summary_norm: Norm,
    layers: Vec<DecoderLayer>,
    field_norm: Norm,
    option_norm: Norm,
    scorer_up: Linear,
    scorer_down: Linear,
    prior_scale: f32,
    joint_scale: f32,
    gate: f32,
}

/// Rows of the output head (`get_output_embeddings`), read on demand.
struct Lexicon {
    file: std::fs::File,
    start: u64,
    entry: ShardTensorEntry,
    width: usize,
}

impl Lexicon {
    fn row(&self, id: usize) -> Result<Vec<f32>> {
        let bytes = self.entry.dtype.bitsize() / 8;
        let len = self.width * bytes;
        if id >= self.entry.shape[0] {
            return Err(invalid("token outside the output head"));
        }
        let offset = self.start + (self.entry.data_offsets[0] + id * len) as u64;
        crate::safetensor::read_dense_f32_at(&self.file, offset, len, self.entry.dtype, "lm_head")
    }
}

pub struct ClefModel {
    decoder: CausalDecoder,
    tokenizer: RustTokenizer,
    escapes: Vec<String>,
    head: JointHead,
    lexicon: Lexicon,
}

fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    values.iter_mut().for_each(|x| *x = (*x - max).exp());
    let sum: f32 = values.iter().sum();
    values.iter_mut().for_each(|x| *x /= sum);
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2(a: &[f32]) -> f32 {
    dot(a, a).sqrt()
}

fn mean_rows(x: &Tensor, (start, end): (usize, usize)) -> Result<Vec<f32>> {
    let (_, width) = x.as_matrix()?;
    if end <= start {
        return Err(invalid("intervalle de champ vide"));
    }
    let mut out = vec![0.0_f32; width];
    for row in start..end {
        out.iter_mut()
            .zip(x.row_slice(row)?)
            .for_each(|(o, v)| *o += v);
    }
    out.iter_mut().for_each(|o| *o /= (end - start) as f32);
    Ok(out)
}

fn rows(width: usize, data: Vec<Vec<f32>>) -> Result<Tensor> {
    let n = data.len();
    Tensor::from_vec(vec![n, width], data.concat())
}

impl JointHead {
    fn load(path: &Path, hidden: usize) -> Result<Self> {
        let config = read_json(&path.join("joint_head_config.json"))?;
        let get = |k: &str| config[k].as_u64().map(|v| v as usize);
        let (width, heads) = (get("width"), get("heads"));
        let (Some(width), Some(heads)) = (width, heads) else {
            return Err(invalid("joint_head_config incomplet"));
        };
        if get("hidden_size") != Some(hidden) || heads == 0 || width % heads != 0 {
            return Err(invalid("joint_head_config incompatible with the backbone"));
        }
        let mut t = crate::safetensor::load_float_tensors(path.join("joint_head.safetensors"))?;
        Self::build(&mut t, width, heads, get("routing_layers"), get("layers"))
    }

    fn build(
        t: &mut HashMap<String, Tensor>,
        width: usize,
        heads: usize,
        routing: Option<usize>,
        layers: Option<usize>,
    ) -> Result<Self> {
        let linear = |t: &mut HashMap<String, Tensor>, k: &str, bias: bool| -> Result<Linear> {
            let weight = t
                .remove(&format!("{k}.weight"))
                .ok_or_else(|| invalid(format!("{k}.weight missing")))?;
            let bias = if bias {
                Some(
                    t.remove(&format!("{k}.bias"))
                        .ok_or_else(|| invalid(format!("{k}.bias missing")))?,
                )
            } else {
                None
            };
            Ok(Linear { weight, bias })
        };
        let norm = |t: &mut HashMap<String, Tensor>, k: &str| -> Result<Norm> {
            let l = linear(t, k, true)?;
            Ok(Norm {
                weight: l.weight,
                bias: l.bias.ok_or_else(|| invalid("norm bias missing"))?,
            })
        };
        let attention = |t: &mut HashMap<String, Tensor>, k: &str| -> Result<Attention> {
            let w = t
                .remove(&format!("{k}.in_proj_weight"))
                .ok_or_else(|| invalid(format!("{k}.in_proj_weight missing")))?;
            let b = t
                .remove(&format!("{k}.in_proj_bias"))
                .ok_or_else(|| invalid(format!("{k}.in_proj_bias missing")))?;
            if w.shape() != [3 * width, width] || b.shape() != [3 * width] {
                return Err(invalid(format!("{k}: unexpected input projection")));
            }
            let part = |i: usize| -> Result<Linear> {
                Ok(Linear {
                    weight: Tensor::from_vec(
                        vec![width, width],
                        w.data()[i * width * width..(i + 1) * width * width].to_vec(),
                    )?,
                    bias: Some(Tensor::from_vec(
                        vec![width],
                        b.data()[i * width..(i + 1) * width].to_vec(),
                    )?),
                })
            };
            Ok(Attention {
                q: part(0)?,
                k: part(1)?,
                v: part(2)?,
                out: linear(t, &format!("{k}.out_proj"), true)?,
                heads,
            })
        };
        let scalar = |t: &mut HashMap<String, Tensor>, k: &str| -> Result<f32> {
            t.remove(k)
                .and_then(|v| v.data().first().copied())
                .ok_or_else(|| invalid(format!("{k} missing")))
        };
        let (Some(routing), Some(layers)) = (routing, layers) else {
            return Err(invalid("joint_head_config incomplet"));
        };
        let evidence = (0..routing)
            .map(|i| {
                let p = format!("evidence_layers.{i}");
                Ok(Evidence {
                    query_norm: norm(t, &format!("{p}.query_norm"))?,
                    memory_norm: norm(t, &format!("{p}.memory_norm"))?,
                    attention: attention(t, &format!("{p}.attention"))?,
                    ff_norm: norm(t, &format!("{p}.feedforward_norm"))?,
                    ff: FeedForward {
                        up: linear(t, &format!("{p}.feedforward.0"), true)?,
                        down: linear(t, &format!("{p}.feedforward.3"), true)?,
                    },
                })
            })
            .collect::<Result<_>>()?;
        let decoder_layers = (0..layers)
            .map(|i| {
                let p = format!("layers.{i}");
                Ok(DecoderLayer {
                    norm1: norm(t, &format!("{p}.norm1"))?,
                    self_attn: attention(t, &format!("{p}.self_attn"))?,
                    norm2: norm(t, &format!("{p}.norm2"))?,
                    cross_attn: attention(t, &format!("{p}.multihead_attn"))?,
                    norm3: norm(t, &format!("{p}.norm3"))?,
                    ff: FeedForward {
                        up: linear(t, &format!("{p}.linear1"), true)?,
                        down: linear(t, &format!("{p}.linear2"), true)?,
                    },
                })
            })
            .collect::<Result<_>>()?;
        let max = 100.0_f32.ln();
        let head = Self {
            hidden_norm: norm(t, "hidden_norm")?,
            memory: linear(t, "memory_projection", false)?,
            question: linear(t, "question_projection", false)?,
            option_question: linear(t, "option_question_projection", false)?,
            global: linear(t, "global_projection", false)?,
            option_context: linear(t, "option_context_projection", false)?,
            option_lexical: linear(t, "option_lexical_projection", false)?,
            type_embedding: t
                .remove("type_embedding.weight")
                .ok_or_else(|| invalid("type_embedding missing"))?,
            evidence,
            summary_norm: norm(t, "option_summary_norm")?,
            layers: decoder_layers,
            field_norm: norm(t, "field_norm")?,
            option_norm: norm(t, "option_norm")?,
            scorer_up: linear(t, "residual_scorer.0", true)?,
            scorer_down: linear(t, "residual_scorer.3", true)?,
            prior_scale: scalar(t, "prior_logit_scale")?.min(max).exp(),
            joint_scale: scalar(t, "joint_logit_scale")?.min(max).exp(),
            gate: 1.0 / (1.0 + (-scalar(t, "residual_gate")?).exp()),
        };
        if !t.is_empty() || head.type_embedding.shape() != [3, width] {
            return Err(invalid("joint head: unexpected tensors"));
        }
        Ok(head)
    }

    /// `JointSchemaHead.forward` for one record.
    fn forward(
        &self,
        hidden: &Tensor,
        encoded: &ClefEncoded,
        lexicon: &Lexicon,
    ) -> Result<Vec<Vec<f32>>> {
        let h = self.hidden_norm.forward(hidden)?;
        let (n, wide) = h.as_matrix()?;
        let memory = self.memory.forward(&h)?;
        let global = h.row_slice(n - 1)?.to_vec();
        let questions: Vec<Vec<f32>> = encoded
            .questions
            .iter()
            .map(|q| mean_rows(&h, q.span))
            .collect::<Result<_>>()?;
        let questions = rows(wide, questions)?;
        let mut lexical = Vec::new();
        let mut queries = Vec::new();
        let mut counts = Vec::new();
        for (i, q) in encoded.questions.iter().enumerate() {
            let context = rows(
                wide,
                q.options
                    .iter()
                    .map(|&s| mean_rows(&h, s))
                    .collect::<Result<_>>()?,
            )?;
            let mut lex = Vec::new();
            for &(start, end) in &q.options {
                let mut sum = vec![0.0_f32; wide];
                for &id in &encoded.tokens[start..end] {
                    sum.iter_mut()
                        .zip(lexicon.row(id)?)
                        .for_each(|(s, v)| *s += v);
                }
                sum.iter_mut().for_each(|s| *s /= (end - start) as f32);
                lex.push(sum);
            }
            let lex = rows(wide, lex)?;
            let question = self
                .option_question
                .forward(&Tensor::row(questions.row_slice(i)?.to_vec())?)?;
            let query = self
                .option_context
                .forward(&context)?
                .add(&self.option_lexical.forward(&lex)?)?
                .add_row_bias(&question)?;
            queries.push(query.into_data());
            counts.push(q.options.len());
            lexical.push(lex);
        }
        let width = self.type_embedding.shape()[1];
        let mut routed = Tensor::from_vec(vec![counts.iter().sum(), width], queries.concat())?;
        for layer in &self.evidence {
            let memory = layer.memory_norm.forward(&memory)?;
            routed = routed.add(
                &layer
                    .attention
                    .forward(&layer.query_norm.forward(&routed)?, &memory)?,
            )?;
            routed = routed.add(&layer.ff.forward(&layer.ff_norm.forward(&routed)?)?)?;
        }
        let base = self.question.forward(&questions)?;
        let mut first = 0;
        let mut split = Vec::new();
        let mut summaries = Vec::new();
        for (i, &count) in counts.iter().enumerate() {
            let options = &routed.data()[first * width..(first + count) * width];
            first += count;
            let field = base.row_slice(i)?;
            let mut weights: Vec<f32> = options
                .chunks(width)
                .map(|o| dot(o, field) / (width as f32).sqrt())
                .collect();
            softmax(&mut weights);
            let mut summary = vec![0.0_f32; width];
            for (o, w) in options.chunks(width).zip(&weights) {
                summary.iter_mut().zip(o).for_each(|(s, v)| *s += w * v);
            }
            summaries.push(summary);
            split.push(Tensor::from_vec(vec![count, width], options.to_vec())?);
        }
        let types: Vec<Vec<f32>> = encoded
            .questions
            .iter()
            .map(|q| Ok(self.type_embedding.row_slice(q.kind)?.to_vec()))
            .collect::<Result<_>>()?;
        let mut fields = base
            .add(&self.summary_norm.forward(&rows(width, summaries)?)?)?
            .add_row_bias(&self.global.forward(&Tensor::row(global.clone())?)?)?
            .add(&rows(width, types)?)?;
        for layer in &self.layers {
            let x = layer.norm1.forward(&fields)?;
            fields = fields.add(&layer.self_attn.forward(&x, &x)?)?;
            fields = fields.add(
                &layer
                    .cross_attn
                    .forward(&layer.norm2.forward(&fields)?, &memory)?,
            )?;
            fields = fields.add(&layer.ff.forward(&layer.norm3.forward(&fields)?)?)?;
        }
        let fields = self.field_norm.forward(&fields)?;
        let mut logits = Vec::new();
        for (i, (lex, routed)) in lexical.iter().zip(&split).enumerate() {
            let mut anchor: Vec<f32> = questions
                .row_slice(i)?
                .iter()
                .zip(&global)
                .map(|(q, g)| q + g)
                .collect();
            let norm = l2(&anchor).max(1e-12);
            anchor.iter_mut().for_each(|a| *a /= norm);
            let field = fields.row_slice(i)?;
            let options = self.option_norm.forward(routed)?;
            let (count, _) = options.as_matrix()?;
            let mut features = Vec::with_capacity(count * 4 * width);
            let mut cosines = Vec::with_capacity(count);
            for j in 0..count {
                let o = options.row_slice(j)?;
                let denom = (dot(field, field) * dot(o, o)).max(1e-16).sqrt();
                cosines.push(dot(field, o) / denom);
                features.extend_from_slice(field);
                features.extend_from_slice(o);
                features.extend(field.iter().zip(o).map(|(f, o)| f * o));
                features.extend(field.iter().zip(o).map(|(f, o)| (f - o).abs()));
            }
            let features = Tensor::from_vec(vec![count, 4 * width], features)?;
            let residual = self
                .scorer_down
                .forward(&crate::gelu(&self.scorer_up.forward(&features)?))?;
            let mut out = Vec::with_capacity(count);
            for (j, cosine) in cosines.into_iter().enumerate() {
                let l = lex.row_slice(j)?;
                let prior = self.prior_scale * dot(l, &anchor) / l2(l).max(1e-12);
                let joint = self.joint_scale * cosine + residual.data()[j];
                out.push(prior + self.gate * joint);
            }
            logits.push(out);
        }
        Ok(logits)
    }
}

impl ClefModel {
    /// Loads a local Clef directory (`joint_head.safetensors` present).
    /// No checkpoint code is executed.
    pub fn load(path: impl AsRef<Path>, metal: bool) -> Result<Self> {
        let path = path.as_ref();
        if read_json(&path.join("tokenizer_config.json"))?["tokenizer_class"] != "Qwen2Tokenizer" {
            return Err(invalid("Clef Qwen2Tokenizer tokenizer required"));
        }
        let tokenizer = super::runtime_tokenizer(path)?;
        let escapes = special_tokens(path, &[])?;
        let (decoder, hidden) = load_headless(path, &tokenizer, metal)?;
        let head = JointHead::load(path, hidden)?;
        let lexicon = Self::lexicon(path, hidden)?;
        Ok(Self {
            decoder,
            tokenizer,
            escapes,
            head,
            lexicon,
        })
    }

    fn lexicon(path: &Path, width: usize) -> Result<Lexicon> {
        let index = read_json(&path.join("model.safetensors.index.json"))?;
        let map = &index["weight_map"];
        let (name, shard) = ["lm_head.weight", "model.language_model.embed_tokens.weight"]
            .into_iter()
            .find_map(|k| map[k].as_str().map(|s| (k, s)))
            .ok_or_else(|| invalid("output head missing from the index"))?;
        if shard.contains('/') || shard.contains("..") {
            return Err(invalid("invalid shard name"));
        }
        let header = read_shard_header(&path.join(shard))?;
        let entry = header
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| invalid("output head missing from the shard"))?;
        if entry.shape.len() != 2 || entry.shape[1] != width {
            return Err(invalid("output head has an unexpected shape"));
        }
        entry.payload_len(name)?;
        let file = std::fs::File::open(&header.path).map_err(|source| crate::InferError::Io {
            path: header.path.clone(),
            source,
        })?;
        Ok(Lexicon {
            file,
            start: header.data_start,
            entry,
            width,
        })
    }

    fn tokens(&self, text: &str) -> Result<Vec<usize>> {
        Ok(self
            .tokenizer
            .encode(text)?
            .into_iter()
            .map(|x| x as usize)
            .collect())
    }

    /// `render`, then neutralization of the special tokens in the content.
    fn render(&self, value: &Value) -> Result<Vec<usize>> {
        self.tokens(&neutralize(&canonical(value), &self.escapes))
    }

    /// `encode_record` (text only, `max_length` 16 384, truncated state).
    pub fn encode(&self, request: &Value) -> Result<ClefEncoded> {
        let questions = validate(request)?;
        let mut schema = self.tokens("\n\nSCHEMA FIELDS:\n")?;
        let mut encoded = Vec::new();
        for (index, (id, question)) in questions.iter().enumerate() {
            let kind = question["type"].as_str().unwrap_or_default();
            schema.extend(self.tokens(&format!(
                "\nFIELD {}\nID: {id}\nTYPE: {kind}\nINSTRUCTION: ",
                index + 1
            ))?);
            let start = schema.len();
            let instructions = match question.get("instructions") {
                None | Some(Value::Null) => Value::String(id.clone()),
                Some(Value::String(s)) if s.is_empty() => Value::String(id.clone()),
                Some(v) => v.clone(),
            };
            schema.extend(self.render(&instructions)?);
            let span = (start, schema.len());
            schema.extend(self.tokens("\nALLOWED OPTIONS:\n")?);
            let mut spans = Vec::new();
            let mut ids = Vec::new();
            for (i, (option, description)) in options(question)?.into_iter().enumerate() {
                schema.extend(self.tokens(&format!("OPTION {}: ", i + 1))?);
                let start = schema.len();
                let mut semantics = Map::new();
                semantics.insert("option_id".into(), Value::String(option.clone()));
                if !description.is_null() {
                    semantics.insert("description".into(), description);
                }
                schema.extend(self.render(&Value::Object(semantics))?);
                spans.push((start, schema.len()));
                ids.push(option);
                schema.extend(self.tokens("\n")?);
            }
            schema.extend(self.tokens("END FIELD\n")?);
            encoded.push(ClefQuestion {
                id: id.clone(),
                kind: match kind {
                    "noul" => 0,
                    "choice" => 1,
                    _ => 2,
                },
                span,
                options: spans,
                option_ids: ids,
            });
        }
        let prefix = self.tokens(&format!(
            "<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nSTATE:\n"
        ))?;
        let suffix = self.tokens(
            "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:",
        )?;
        let mut state = self.render(&request["state"])?;
        let fixed = prefix.len() + schema.len() + suffix.len();
        if fixed > MAX_LENGTH {
            return Err(invalid(format!(
                "the schema needs {fixed} tokens before the state, maximum {MAX_LENGTH}"
            )));
        }
        state.truncate(MAX_LENGTH - fixed);
        let offset = prefix.len() + state.len();
        for q in &mut encoded {
            q.span = (q.span.0 + offset, q.span.1 + offset);
            for s in &mut q.options {
                *s = (s.0 + offset, s.1 + offset);
            }
        }
        let tokens = [prefix, state, schema, suffix].concat();
        Ok(ClefEncoded {
            tokens,
            questions: encoded,
        })
    }

    /// Logits of the joint head for an encoded request.
    pub fn logits(&self, encoded: &ClefEncoded) -> Result<Vec<Vec<f32>>> {
        let hidden = self.decoder.decision_hidden_causal(&encoded.tokens)?;
        // ponytail: joint head in f32 on the CPU (~1.3 s at 300 tokens, 4 threads);
        // projections on the GPU if latency matters.
        self.head.forward(&hidden, encoded, &self.lexicon)
    }

    /// `systemone`: `/v1/systemone` request body -> response body.
    pub fn systemone(&self, request: &Value) -> Result<Value> {
        let model = request["model"]
            .as_str()
            .ok_or_else(|| invalid("model and state required"))?;
        let encoded = self.encode(request)?;
        let logits = self.logits(&encoded)?;
        let mut answers = Map::new();
        for (q, mut p) in encoded.questions.iter().zip(logits) {
            softmax(&mut p);
            let p: HashMap<&str, f64> = q
                .option_ids
                .iter()
                .map(String::as_str)
                .zip(p.into_iter().map(f64::from))
                .collect();
            answers.insert(q.id.clone(), answer(&request["questions"][&q.id], &p)?);
        }
        Ok(json!({"model":model,"answers":answers,
            "usage":{"input_tokens":encoded.tokens.len(),"output_tokens":0}}))
    }
}

/// Validations of `systemone` (plus the JSON type of the criteria).
fn validate(request: &Value) -> Result<&Map<String, Value>> {
    if request.get("state").is_none() {
        return Err(invalid("model and state required"));
    }
    for key in ["images", "videos", "media_kwargs"] {
        if request.get(key).is_some() {
            return Err(invalid(
                "Clef: text only, images and videos are not supported",
            ));
        }
    }
    let questions = request["questions"]
        .as_object()
        .filter(|q| !q.is_empty())
        .ok_or_else(|| invalid("at least one question required"))?;
    for (id, question) in questions {
        let kind = question["type"].as_str().unwrap_or_default();
        if !["noul", "choice", "score"].contains(&kind) {
            return Err(invalid(format!(
                "{id}: type noul, choice or score required"
            )));
        }
        if kind != "noul" && !super::truthy(&question["criteria"]) {
            return Err(invalid(format!("{id}: criteria must not be empty")));
        }
        options(question)?;
    }
    Ok(questions)
}

/// `question_options`: `noul` true then false, `choice` sorted by key,
/// `score` indexed from 0.
fn options(question: &Value) -> Result<Vec<(String, Value)>> {
    match question["type"].as_str() {
        Some("noul") => {
            let mut c = Map::new();
            c.insert(
                "true".into(),
                json!("The proposition is true or the answer is yes."),
            );
            c.insert(
                "false".into(),
                json!("The proposition is false or the answer is no."),
            );
            match &question["criteria"] {
                Value::Null => {}
                Value::Object(o) => c.extend(o.clone()),
                v if !super::truthy(v) => {}
                _ => return Err(invalid("noul: criteria object expected")),
            }
            Ok(["true", "false"]
                .into_iter()
                .map(|k| (k.to_owned(), c[k].clone()))
                .collect())
        }
        Some("choice") => {
            let mut o: Vec<(String, Value)> = question["criteria"]
                .as_object()
                .ok_or_else(|| invalid("choice: criteria object expected"))?
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            o.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(o)
        }
        _ => Ok(question["criteria"]
            .as_array()
            .ok_or_else(|| invalid("score: criteria list expected"))?
            .iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v.clone()))
            .collect()),
    }
}

/// Python's `round(x, 4)`: exact decimal rounding.
fn round4(x: f64) -> Value {
    format!("{x:.4}")
        .parse::<f64>()
        .map_or(Value::Null, |v| json!(v))
}

/// `systemone_answer`.
fn answer(question: &Value, p: &HashMap<&str, f64>) -> Result<Value> {
    let get = |k: &str| {
        p.get(k)
            .copied()
            .ok_or_else(|| invalid("option probability missing"))
    };
    match question["type"].as_str() {
        Some("noul") => Ok(json!({"type":"noul","noul":round4(get("true")?)})),
        Some("choice") => {
            let keys: Vec<&String> = question["criteria"]
                .as_object()
                .ok_or_else(|| invalid("choice without criteria"))?
                .keys()
                .collect();
            let mut best = keys[0];
            for k in &keys {
                if get(k)? > get(best)? {
                    best = k;
                }
            }
            let probabilities: Map<String, Value> = keys
                .iter()
                .map(|k| Ok(((*k).clone(), round4(get(k)?))))
                .collect::<Result<_>>()?;
            Ok(
                json!({"type":"choice","choice":best,"confidence":round4(get(best)?),
                "probabilities":probabilities}),
            )
        }
        _ => {
            let levels = question["criteria"]
                .as_array()
                .ok_or_else(|| invalid("score without criteria"))?;
            let mut score = 0.0;
            let mut top = f64::NEG_INFINITY;
            let mut legend = Map::new();
            let mut probabilities = Map::new();
            for (i, level) in levels.iter().enumerate() {
                let v = get(&i.to_string())?;
                score += i as f64 * v;
                top = top.max(v);
                legend.insert(i.to_string(), level.clone());
                probabilities.insert(i.to_string(), round4(v));
            }
            Ok(
                json!({"type":"score","score":round4(score),"confidence":round4(top),
                "legend":legend,"probabilities":probabilities}),
            )
        }
    }
}

#[cfg(test)]
#[path = "clef_tests.rs"]
mod tests;
