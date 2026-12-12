//! Dense MLP, MoE and expert routing of the model.

#[cfg(gpu_metal)]
use crate::runtime_flags::trace_moe_enabled;
use crate::{
    gelu_tanh, rms_norm, silu, softmax, ForwardRuntime, InferError, Linear, Result, Tensor,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// Selects the gate activation of a gated MLP.
pub enum Activation {
    /// SwiGLU : porte `silu` (Qwen, Llama, Mistral).
    #[default]
    Silu,
    /// GeGLU : porte `gelu_pytorch_tanh` (Gemma).
    GeluTanh,
}

impl Activation {
    fn apply(self, x: &Tensor) -> Tensor {
        match self {
            Self::Silu => silu(x),
            Self::GeluTanh => gelu_tanh(x),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// Selects the MoE router score function.
pub enum RouterScore {
    /// Softmax over the top-k logits (Qwen, Mixtral, Gemma 4).
    #[default]
    Softmax,
    /// Per-expert sigmoid, top-k on the scores then renormalization (flint).
    Sigmoid,
}

#[derive(Clone, Debug)]
/// Selects the feed-forward block type of a layer.
pub enum FeedForward {
    /// Utilise un MLP dense classique.
    Dense(Box<GatedMlp>),
    /// Uses an MLP with routed experts.
    Moe(Box<MoeMlp>),
}

impl FeedForward {
    /// Runs the block with the CPU runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if a sub-block fails.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_runtime(x, ForwardRuntime::cpu())
    }

    /// Runs the block with the requested runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if a sub-block or the runtime fails.
    pub fn forward_with_runtime(&self, x: &Tensor, runtime: ForwardRuntime<'_>) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward_with_runtime(x, runtime),
            Self::Moe(mlp) => mlp.forward_with_runtime(x, runtime),
        }
    }

    pub(crate) fn forward_with_router_source(
        &self,
        x: &Tensor,
        router_source: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward_with_runtime(x, runtime),
            Self::Moe(mlp) => mlp.forward_with_router_source(x, router_source, runtime),
        }
    }

    #[cfg(gpu_metal)]
    pub(crate) fn release_affine_cpu_data(&mut self, released: &mut Vec<(u64, usize)>) {
        match self {
            Self::Dense(mlp) => mlp.release_affine_cpu_data(released),
            Self::Moe(mlp) => mlp.release_affine_cpu_data(released),
        }
    }

    #[cfg(gpu_metal)]
    pub(crate) fn move_packed_to_metal_shared(
        &mut self,
        metal: &crate::MetalExecutor,
    ) -> Result<()> {
        match self {
            Self::Dense(mlp) => mlp.move_packed_to_metal_shared(metal),
            Self::Moe(mlp) => mlp.move_packed_to_metal_shared(metal),
        }
    }
}

#[derive(Clone, Debug)]
/// Represents a dense gated MLP (SwiGLU or GeGLU).
pub struct GatedMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    activation: Activation,
}

impl GatedMlp {
    /// Creates a SwiGLU MLP from its three projections.
    pub fn new(gate_proj: Linear, up_proj: Linear, down_proj: Linear) -> Self {
        Self {
            gate_proj,
            up_proj,
            down_proj,
            activation: Activation::Silu,
        }
    }

    /// Sets the gate activation (GeGLU for Gemma).
    #[must_use]
    pub fn with_activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    /// Returns the expert's gate activation.
    #[cfg_attr(
        not(gpu_metal),
        expect(
            dead_code,
            reason = "consumed by the batched Metal MoE paths, absent from the pure CPU build"
        )
    )]
    pub(crate) fn activation(&self) -> Activation {
        self.activation
    }

    /// Runs the MLP with the CPU runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection fails.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_runtime(x, ForwardRuntime::cpu())
    }

    /// Runs the MLP with the requested runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if a projection or the runtime fails.
    pub fn forward_with_runtime(&self, x: &Tensor, runtime: ForwardRuntime<'_>) -> Result<Tensor> {
        let gate = self
            .activation
            .apply(&self.gate_proj.forward_with_runtime(x, runtime)?);
        let up = self.up_proj.forward_with_runtime(x, runtime)?;
        let hidden = gate.mul_elementwise(&up)?;
        self.down_proj.forward_with_runtime(&hidden, runtime)
    }

    #[cfg_attr(
        not(gpu_metal),
        expect(
            dead_code,
            reason = "used by the Metal MoE buffers, absent from the pure CPU build"
        )
    )]
    pub(crate) fn projections(&self) -> (&Linear, &Linear, &Linear) {
        (&self.gate_proj, &self.up_proj, &self.down_proj)
    }

    #[cfg(gpu_metal)]
    pub(crate) fn release_affine_cpu_data(&mut self, released: &mut Vec<(u64, usize)>) {
        self.gate_proj.release_affine_cpu_data(released);
        self.up_proj.release_affine_cpu_data(released);
        self.down_proj.release_affine_cpu_data(released);
    }

    #[cfg(gpu_metal)]
    pub(crate) fn move_packed_to_metal_shared(
        &mut self,
        metal: &crate::MetalExecutor,
    ) -> Result<()> {
        self.gate_proj.move_packed_to_metal_shared(metal)?;
        self.up_proj.move_packed_to_metal_shared(metal)?;
        self.down_proj.move_packed_to_metal_shared(metal)
    }

    #[cfg(gpu_metal)]
    fn projection(&self, index: usize) -> &Linear {
        match index {
            0 => &self.gate_proj,
            1 => &self.up_proj,
            _ => &self.down_proj,
        }
    }

    #[cfg(gpu_metal)]
    fn projection_mut(&mut self, index: usize) -> &mut Linear {
        match index {
            0 => &mut self.gate_proj,
            1 => &mut self.up_proj,
            _ => &mut self.down_proj,
        }
    }
}

#[derive(Clone, Debug)]
/// Represents a MoE MLP with routed experts.
pub struct MoeMlp {
    router: Linear,
    experts: Vec<GatedMlp>,
    shared_expert: Option<GatedMlp>,
    shared_expert_gate: Option<Linear>,
    top_k: usize,
    router_norm: Option<(Tensor, f32)>,
    per_expert_scale: Option<Tensor>,
    router_score: RouterScore,
    // NOTE: Explicit "added as is" variant (flint), distinct from the
    // `shared_expert` + `shared_expert_gate` pair weighted by a sigmoid.
    ungated_shared_expert: Option<GatedMlp>,
}

/// Captures the routed expert projections of a MoE row.
#[cfg(all(test, feature = "devtools"))]
pub(crate) struct MoePrecisionCapture {
    pub expert_indices: Vec<usize>,
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}

/// Exposes the Gemma 4 router weights to the resident Metal path.
#[cfg(gpu_metal)]
pub(crate) struct GemmaMoeMetalParts<'a> {
    pub(crate) router: &'a Linear,
    pub(crate) experts: &'a [GatedMlp],
    pub(crate) top_k: usize,
    pub(crate) router_norm: Option<(&'a Tensor, f32)>,
    pub(crate) per_expert_scale: Option<&'a Tensor>,
}

impl MoeMlp {
    /// Creates a validated MoE MLP.
    ///
    /// # Errors
    ///
    /// Returns an error if the MoE configuration is inconsistent.
    pub fn new(
        router: Linear,
        experts: Vec<GatedMlp>,
        shared_expert: Option<GatedMlp>,
        shared_expert_gate: Option<Linear>,
        top_k: usize,
    ) -> Result<Self> {
        if experts.is_empty() {
            return Err(InferError::Config("MoE without experts".to_string()));
        }
        if top_k == 0 {
            return Err(InferError::Config("MoE top_k is zero".to_string()));
        }
        if shared_expert.is_some() != shared_expert_gate.is_some() {
            return Err(InferError::Config(
                "MoE shared expert partially initialized".to_string(),
            ));
        }
        Ok(Self {
            router,
            experts,
            shared_expert,
            shared_expert_gate,
            top_k,
            router_norm: None,
            per_expert_scale: None,
            router_score: RouterScore::Softmax,
            ungated_shared_expert: None,
        })
    }

    /// Selects the router score function.
    #[must_use]
    pub fn with_router_score(mut self, score: RouterScore) -> Self {
        self.router_score = score;
        self
    }

    /// Adds a shared expert summed without a gate to the routed output (flint).
    ///
    /// # Errors
    ///
    /// Returns an error if a gated shared expert is already present.
    pub fn with_ungated_shared_expert(mut self, shared_expert: GatedMlp) -> Result<Self> {
        if self.shared_expert.is_some() {
            return Err(InferError::Config(
                "MoE with both gated and ungated shared expert".to_string(),
            ));
        }
        self.ungated_shared_expert = Some(shared_expert);
        Ok(self)
    }

    /// Tells whether the Metal paths know this MoE contract.
    ///
    /// The Metal kernels apply a top-k softmax and a sigmoid gate to
    /// the shared expert: a sigmoid router or a shared expert without a gate
    /// would give a wrong result without an error, so they stay on CPU.
    pub(crate) fn metal_compatible(&self) -> bool {
        self.router_score == RouterScore::Softmax && self.ungated_shared_expert.is_none()
    }

    /// Adds a normalization before the router.
    #[must_use]
    pub fn with_router_norm(mut self, weight: Tensor, eps: f32) -> Self {
        self.router_norm = Some((weight, eps));
        self
    }

    /// Adds a per-expert multiplicative scale after the top-k softmax.
    #[must_use]
    pub fn with_per_expert_scale(mut self, scale: Tensor) -> Self {
        self.per_expert_scale = Some(scale);
        self
    }

    /// Runs the MoE with the CPU runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if the routing or an expert fails.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_with_runtime(x, ForwardRuntime::cpu())
    }

    /// Captures gate/up/down of the selected experts, sorted by index.
    #[cfg(all(test, feature = "devtools"))]
    pub(crate) fn precision_capture(&self, x: &Tensor) -> Result<MoePrecisionCapture> {
        let input = Tensor::row(x.as_row()?.to_vec())?;
        let router_input = match &self.router_norm {
            Some((weight, eps)) => rms_norm(&input, weight, *eps)?,
            None => input.clone(),
        };
        let logits = self.router.forward(&router_input)?;
        let mut selected = self
            .top_weights(logits.as_row()?)?
            .into_iter()
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        selected.sort_unstable();

        let mut gate_rows = Vec::new();
        let mut up_rows = Vec::new();
        let mut down_rows = Vec::new();
        let mut intermediate = None;
        let mut output = None;
        for index in &selected {
            let expert = &self.experts[*index];
            let gate = expert.gate_proj.forward(&input)?;
            let up = expert.up_proj.forward(&input)?;
            let hidden = expert.activation.apply(&gate).mul_elementwise(&up)?;
            let down = expert.down_proj.forward(&hidden)?;
            intermediate.get_or_insert(gate.len());
            output.get_or_insert(down.len());
            gate_rows.extend_from_slice(gate.as_row()?);
            up_rows.extend_from_slice(up.as_row()?);
            down_rows.extend_from_slice(down.as_row()?);
        }
        let rows = selected.len();
        Ok(MoePrecisionCapture {
            expert_indices: selected,
            gate: Tensor::from_vec(vec![rows, intermediate.unwrap_or(0)], gate_rows)?,
            up: Tensor::from_vec(vec![rows, intermediate.unwrap_or(0)], up_rows)?,
            down: Tensor::from_vec(vec![rows, output.unwrap_or(0)], down_rows)?,
        })
    }

    /// Returns the routed branch and its weights for the real Metal oracles.
    #[cfg(test)]
    pub(crate) fn routed_parts_for_test(&self) -> (&Linear, &[GatedMlp], usize) {
        (&self.router, &self.experts, self.top_k)
    }

    /// Computes the routed contribution alone on CPU.
    #[cfg(all(test, feature = "devtools"))]
    pub(crate) fn routed_only_for_test(&self, x: &Tensor) -> Result<Tensor> {
        let (rows, hidden) = x.as_matrix()?;
        let router_logits = self.router.forward(x)?;
        let mut output = Vec::new();
        let mut out_dim = None;
        for row in 0..rows {
            let input = Tensor::row(x.row_slice(row)?.to_vec())?;
            let mut acc = None;
            for (expert, weight) in self.top_weights(router_logits.row_slice(row)?)? {
                let expert_out = self.experts[expert].forward(&input)?;
                add_scaled_row(&mut acc, expert_out.as_row()?, weight)?;
            }
            let row =
                acc.ok_or_else(|| InferError::Config("routed MoE without output".to_string()))?;
            out_dim.get_or_insert(row.len());
            output.extend(row);
        }
        Tensor::from_vec(vec![rows, out_dim.unwrap_or(hidden)], output)
    }

    /// Runs the MoE with the requested runtime.
    ///
    /// # Errors
    ///
    /// Returns an error if the routing, an expert or the runtime fails.
    pub fn forward_with_runtime(&self, x: &Tensor, runtime: ForwardRuntime<'_>) -> Result<Tensor> {
        self.forward_with_router_source(x, x, runtime)
    }

    /// Runs the MoE with separate inputs for the experts and the
    /// router. Gemma 4 normalizes these two branches from the same residual,
    /// with different norm weights.
    pub(crate) fn forward_with_router_source(
        &self,
        x: &Tensor,
        router_source: &Tensor,
        runtime: ForwardRuntime<'_>,
    ) -> Result<Tensor> {
        #[cfg(gpu_metal)]
        if runtime.metal_executor().is_some() && !self.metal_compatible() {
            return Err(InferError::Config(
                "MoE with a sigmoid router or a shared expert without a gate rejected by the Metal runtime"
                    .to_string(),
            ));
        }
        let (batch, hidden) = x.as_matrix()?;
        let (router_batch, router_hidden) = router_source.as_matrix()?;
        if (router_batch, router_hidden) != (batch, hidden) {
            return Err(InferError::Dimension(format!(
                "MoE expert=[{batch},{hidden}] routeur=[{router_batch},{router_hidden}]"
            )));
        }
        #[cfg(gpu_metal)]
        if self.router_norm.is_none() && std::ptr::eq(x, router_source) {
            if let Some(metal) = runtime.metal_executor() {
                if batch == 1 {
                    if let Some((router, experts, top_k, shared_expert, shared_gate)) =
                        self.shared_metal_parts()
                    {
                        match metal.moe_gated_router_topk_shared(
                            x,
                            router,
                            experts,
                            top_k,
                            shared_expert,
                            shared_gate,
                        ) {
                            Ok(output) => return Ok(output),
                            Err(error) => {
                                if trace_moe_enabled() {
                                    eprintln!("moe shared router gpu fallback: {error}");
                                }
                            }
                        }
                    } else {
                        match metal.moe_gated_router_topk(
                            x,
                            &self.router,
                            &self.experts,
                            self.top_k,
                        ) {
                            Ok(output) => return Ok(output),
                            Err(error) => {
                                if trace_moe_enabled() {
                                    eprintln!("moe router gpu fallback: {error}");
                                }
                            }
                        }
                    }
                }
                if batch == 2 {
                    if let Some((router, experts, top_k, shared_expert, shared_gate)) =
                        self.shared_metal_parts()
                    {
                        match metal.moe_gated_router_topk_shared_batch2(
                            x,
                            router,
                            experts,
                            top_k,
                            shared_expert,
                            shared_gate,
                        ) {
                            Ok(output) => return Ok(output),
                            Err(error) => {
                                if trace_moe_enabled() {
                                    eprintln!("moe shared batch2 gpu fallback: {error}");
                                }
                            }
                        }
                    }
                }
                if batch > 1 && crate::runtime_flags::prefill_moe_rows_enabled() {
                    if let Some((router, experts, top_k, shared_expert, shared_gate)) =
                        self.shared_metal_parts()
                    {
                        match metal.moe_gated_router_topk_shared_rows(
                            x,
                            router,
                            experts,
                            top_k,
                            shared_expert,
                            shared_gate,
                        ) {
                            Ok(output) => return Ok(output),
                            Err(error) => {
                                if trace_moe_enabled() {
                                    eprintln!("moe shared rows gpu fallback: {error}");
                                }
                            }
                        }
                    }
                }
            }
        }
        let router_input = match &self.router_norm {
            Some((weight, eps)) => rms_norm(router_source, weight, *eps)?,
            None => router_source.clone(),
        };
        let router_logits = self.router.forward_with_runtime(&router_input, runtime)?;
        #[cfg(feature = "devtools")]
        {
            crate::devtools::layer_dump::record("router_input", &router_input)?;
            crate::devtools::layer_dump::record("router_logits", &router_logits)?;
            if crate::devtools::layer_dump::active() {
                let selections = (0..batch)
                    .map(|row| self.top_weights(router_logits.row_slice(row)?))
                    .collect::<Result<Vec<_>>>()?;
                crate::devtools::layer_dump::record_routing(selections)?;
            }
        }
        let (_, expert_count) = router_logits.as_matrix()?;
        if expert_count != self.experts.len() {
            return Err(InferError::Dimension(format!(
                "routeur MoE experts={expert_count}, poids experts={}",
                self.experts.len()
            )));
        }
        #[cfg(gpu_metal)]
        if let Some(metal) = runtime.metal_executor() {
            if batch > 1 && self.shared_expert.is_none() {
                let mut weighted_rows = Vec::with_capacity(batch);
                for row in 0..batch {
                    weighted_rows.push(self.top_weights(router_logits.row_slice(row)?)?);
                }
                match metal.moe_gated_topk_batch(x, &self.experts, &weighted_rows) {
                    Ok(output) => return Ok(output),
                    Err(error) => {
                        if trace_moe_enabled() {
                            eprintln!("moe batch gpu fallback: {error}");
                        }
                    }
                }
            }
        }

        let mut rows = Vec::new();
        let mut out_dim = None;
        for row in 0..batch {
            let input = Tensor::row(x.row_slice(row)?.to_vec())?;
            let top_weights = self.top_weights(router_logits.row_slice(row)?)?;
            #[cfg(gpu_metal)]
            if let Some(metal) = runtime.metal_executor() {
                if self.shared_expert.is_none() {
                    let expert_out = metal.moe_gated_topk(&input, &self.experts, &top_weights)?;
                    match out_dim {
                        Some(dim) if dim != expert_out.as_row()?.len() => {
                            return Err(InferError::Dimension(format!(
                                "MoE out_dim inconsistent: {dim} then {}",
                                expert_out.as_row()?.len()
                            )));
                        }
                        Some(_) => {}
                        None => out_dim = Some(expert_out.as_row()?.len()),
                    }
                    rows.extend_from_slice(expert_out.as_row()?);
                    continue;
                }
            }
            let mut acc = None;

            for (expert_idx, weight) in top_weights {
                let expert_out = self.experts[expert_idx].forward_with_runtime(&input, runtime)?;
                add_scaled_row(&mut acc, expert_out.as_row()?, weight)?;
            }

            if let (Some(shared), Some(shared_gate)) =
                (&self.shared_expert, &self.shared_expert_gate)
            {
                let gate = sigmoid(
                    shared_gate
                        .forward_with_runtime(&input, runtime)?
                        .as_row()?[0],
                );
                let shared_out = shared.forward_with_runtime(&input, runtime)?;
                add_scaled_row(&mut acc, shared_out.as_row()?, gate)?;
            }
            if let Some(shared) = &self.ungated_shared_expert {
                let shared_out = shared.forward_with_runtime(&input, runtime)?;
                add_scaled_row(&mut acc, shared_out.as_row()?, 1.0)?;
            }

            let row_out =
                acc.ok_or_else(|| InferError::Config("MoE without output".to_string()))?;
            match out_dim {
                Some(dim) if dim != row_out.len() => {
                    return Err(InferError::Dimension(format!(
                        "MoE out_dim inconsistent: {dim} then {}",
                        row_out.len()
                    )));
                }
                Some(_) => {}
                None => out_dim = Some(row_out.len()),
            }
            rows.extend(row_out);
        }

        Tensor::from_vec(vec![batch, out_dim.unwrap_or(hidden)], rows)
    }

    #[cfg_attr(
        not(gpu_metal),
        expect(
            dead_code,
            reason = "used by the Metal MoE paths, absent from the pure CPU build"
        )
    )]
    pub(crate) fn metal_parts(&self) -> Option<(&Linear, &[GatedMlp], usize)> {
        if !self.metal_compatible() || self.router_norm.is_some() || self.per_expert_scale.is_some()
        {
            return None;
        }
        if self.shared_expert.is_some() {
            return None;
        }
        Some((&self.router, &self.experts, self.top_k))
    }

    /// Returns the routed weights and the modulations specific to Gemma 4.
    #[cfg(gpu_metal)]
    pub(crate) fn gemma4_metal_parts(&self) -> Option<GemmaMoeMetalParts<'_>> {
        if !self.metal_compatible()
            || self.shared_expert.is_some()
            || self.shared_expert_gate.is_some()
        {
            return None;
        }
        Some(GemmaMoeMetalParts {
            router: &self.router,
            experts: &self.experts,
            top_k: self.top_k,
            router_norm: self
                .router_norm
                .as_ref()
                .map(|(weight, eps)| (weight, *eps)),
            per_expert_scale: self.per_expert_scale.as_ref(),
        })
    }

    #[cfg_attr(
        not(gpu_metal),
        expect(
            dead_code,
            reason = "used by the Metal shared MoE paths, absent from the pure CPU build"
        )
    )]
    pub(crate) fn shared_metal_parts(
        &self,
    ) -> Option<(&Linear, &[GatedMlp], usize, &GatedMlp, &Linear)> {
        self.shared_expert
            .as_ref()
            .zip(self.shared_expert_gate.as_ref())
            .filter(|_| {
                self.metal_compatible()
                    && self.router_norm.is_none()
                    && self.per_expert_scale.is_none()
            })
            .map(|(shared_expert, shared_gate)| {
                (
                    &self.router,
                    self.experts.as_slice(),
                    self.top_k,
                    shared_expert,
                    shared_gate,
                )
            })
    }

    /// Returns the flint MoE weights for resident decode: sigmoid
    /// router, routed experts and a shared expert without a gate. `None` for any
    /// other contract (softmax, shared gate, Gemma norms or scales), or
    /// if a weight carries a bias: the resident buffers pass none,
    /// so ignoring it would give a wrong result.
    #[cfg(gpu_metal)]
    pub(crate) fn sigmoid_metal_parts(&self) -> Option<(&Linear, &[GatedMlp], usize, &GatedMlp)> {
        let shared = self.ungated_shared_expert.as_ref()?;
        let plain_swiglu = |mlp: &GatedMlp| {
            mlp.activation == Activation::Silu
                && [&mlp.gate_proj, &mlp.up_proj, &mlp.down_proj]
                    .iter()
                    .all(|projection| projection.bias().is_none())
        };
        (self.router_score == RouterScore::Sigmoid
            && self.shared_expert.is_none()
            && self.router_norm.is_none()
            && self.per_expert_scale.is_none()
            && self.router.bias().is_none()
            && plain_swiglu(shared)
            && self.experts.iter().all(plain_swiglu))
        .then_some((&self.router, self.experts.as_slice(), self.top_k, shared))
    }

    fn top_weights(&self, logits: &[f32]) -> Result<Vec<(usize, f32)>> {
        let (top, weights) = match self.router_score {
            RouterScore::Softmax => {
                let top = top_k_indices(logits, self.top_k);
                let top_logits = top.iter().map(|idx| logits[*idx]).collect::<Vec<_>>();
                let weights = softmax(&top_logits, 1.0);
                (top, weights)
            }
            RouterScore::Sigmoid => sigmoid_top_weights(logits, self.top_k),
        };
        let mut out = Vec::with_capacity(top.len());
        for (rank, expert_idx) in top.into_iter().enumerate() {
            let scale = match &self.per_expert_scale {
                Some(tensor) => tensor.data().get(expert_idx).copied().ok_or_else(|| {
                    InferError::Dimension(format!(
                        "per_expert_scale missing for expert {expert_idx}"
                    ))
                })?,
                None => 1.0,
            };
            out.push((expert_idx, weights[rank] * scale));
        }
        Ok(out)
    }

    #[cfg(gpu_metal)]
    fn release_affine_cpu_data(&mut self, released: &mut Vec<(u64, usize)>) {
        self.router.release_affine_cpu_data(released);
        // The only caller is the decoder drop, which keeps the MoE models
        // behind SARAGOSSA_RUST_FREE_CPU_WEIGHTS_MOE=1. The stacks were
        // materialized just before; the opt-in must also free their source,
        // otherwise most of the CPU MoE copy would stay resident.
        for expert in &mut self.experts {
            expert.release_affine_cpu_data(released);
        }
        if let Some(shared_expert) = &mut self.shared_expert {
            shared_expert.release_affine_cpu_data(released);
        }
        if let Some(shared_expert_gate) = &mut self.shared_expert_gate {
            shared_expert_gate.release_affine_cpu_data(released);
        }
        if let Some(shared_expert) = &mut self.ungated_shared_expert {
            shared_expert.release_affine_cpu_data(released);
        }
    }

    #[cfg(gpu_metal)]
    fn move_packed_to_metal_shared(&mut self, metal: &crate::MetalExecutor) -> Result<()> {
        self.router.move_packed_to_metal_shared(metal)?;
        for projection in 0..3 {
            move_expert_projection_to_metal_shared(&mut self.experts, projection, metal)?;
        }
        if let Some(shared_expert) = &mut self.shared_expert {
            shared_expert.move_packed_to_metal_shared(metal)?;
        }
        if let Some(shared_expert_gate) = &mut self.shared_expert_gate {
            shared_expert_gate.move_packed_to_metal_shared(metal)?;
        }
        if let Some(shared_expert) = &mut self.ungated_shared_expert {
            shared_expert.move_packed_to_metal_shared(metal)?;
        }
        Ok(())
    }
}

#[cfg(gpu_metal)]
fn move_expert_projection_to_metal_shared(
    experts: &mut [GatedMlp],
    projection: usize,
    metal: &crate::MetalExecutor,
) -> Result<()> {
    let already_shared = experts.iter().all(|expert| {
        expert
            .projection(projection)
            .affine_quantized()
            .is_some_and(|weight| {
                weight.packed_metal_view().is_some()
                    && weight.scales_metal_view().is_some()
                    && weight.biases_metal_view().is_some()
            })
    });
    if already_shared {
        return Ok(());
    }

    let mut packed = Vec::new();
    let mut scales = Vec::new();
    let mut biases = Vec::new();
    let mut strides = Vec::with_capacity(experts.len());
    for expert in experts.iter() {
        let weight = expert
            .projection(projection)
            .affine_quantized()
            .ok_or_else(|| {
                InferError::Config("non-affine MoE expert for single-copy storage".to_string())
            })?;
        strides.push((weight.packed_data().len(), weight.scales_len()));
        packed.extend_from_slice(weight.packed_data());
        scales.extend_from_slice(weight.scales_f32().as_ref());
        biases.extend_from_slice(weight.biases_f32().as_ref());
    }
    let packed_buffer = metal.weight_buffer_from_u32(&packed)?;
    let scales_buffer = metal.weight_buffer_from_f32_as_bf16(&scales)?;
    let biases_buffer = metal.weight_buffer_from_f32_as_bf16(&biases)?;
    let mut offset_u32 = 0_usize;
    let mut offset_bf16 = 0_usize;
    for (expert, (len_u32, len_bf16)) in experts.iter_mut().zip(strides) {
        let weight = expert
            .projection_mut(projection)
            .affine_quantized_mut()
            .ok_or_else(|| {
                InferError::Config("non-affine MoE expert for single-copy storage".to_string())
            })?;
        weight.set_packed_metal_view(packed_buffer.clone(), offset_u32)?;
        weight.set_affine_metal_views(
            scales_buffer.clone(),
            offset_bf16,
            biases_buffer.clone(),
            offset_bf16,
        )?;
        offset_u32 = offset_u32
            .checked_add(len_u32)
            .ok_or_else(|| InferError::Shape("packed MoE stack too large".to_string()))?;
        offset_bf16 = offset_bf16
            .checked_add(len_bf16)
            .ok_or_else(|| InferError::Shape("affine MoE stack too large".to_string()))?;
    }
    Ok(())
}

fn top_k_indices(values: &[f32], k: usize) -> Vec<usize> {
    let mut indices = (0..values.len()).collect::<Vec<_>>();
    indices.sort_by(|left, right| values[*right].total_cmp(&values[*left]));
    indices.truncate(k.min(indices.len()));
    indices
}

fn add_scaled_row(acc: &mut Option<Vec<f32>>, row: &[f32], scale: f32) -> Result<()> {
    if let Some(acc) = acc {
        if acc.len() != row.len() {
            return Err(InferError::Dimension(format!(
                "MoE somme rows incompatibles: {} vs {}",
                acc.len(),
                row.len()
            )));
        }
        for (dst, value) in acc.iter_mut().zip(row.iter()) {
            *dst += value * scale;
        }
    } else {
        *acc = Some(row.iter().map(|value| value * scale).collect());
    }
    Ok(())
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

/// Flint sigmoid routing: top-k on the `sigmoid(logit)` scores (not on the
/// logits, to break ties like the reference for scores saturated at 1.0 in
/// f32), then weight = score / sum of the kept scores.
pub(crate) fn sigmoid_top_weights(logits: &[f32], top_k: usize) -> (Vec<usize>, Vec<f32>) {
    let scores = logits.iter().copied().map(sigmoid).collect::<Vec<_>>();
    let top = top_k_indices(&scores, top_k);
    let selected = top.iter().map(|idx| scores[*idx]).collect::<Vec<_>>();
    // NOTE: The `1e-20` of the SGLang reference avoids a division by zero if
    // all the kept scores underflow.
    let sum = selected.iter().sum::<f32>() + 1e-20;
    (top, selected.into_iter().map(|score| score / sum).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gated_mlp_applies_silu_gate() {
        let gate = Linear::new(
            Tensor::from_vec(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])
                .expect("invariant: valid weights"),
            None,
        )
        .expect("invariant: valid linear");
        let up = Linear::new(
            Tensor::from_vec(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0])
                .expect("invariant: valid weights"),
            None,
        )
        .expect("invariant: valid linear");
        let down = Linear::new(
            Tensor::from_vec(vec![1, 2], vec![1.0, 1.0]).expect("invariant: valid weights"),
            None,
        )
        .expect("invariant: valid linear");
        let mlp = GatedMlp::new(gate, up, down);
        let x = Tensor::from_vec(vec![1, 2], vec![1.0, 2.0]).expect("invariant: valid input");
        let out = mlp.forward(&x).expect("invariant: valid forward");
        let expected = 1.0 * 0.731_058_6 + 2.0 * 1.761_594_2;
        assert!((out.data()[0] - expected).abs() < 1.0e-5);
    }

    #[test]
    fn moe_routes_to_top_expert() {
        let router = Linear::new(
            Tensor::from_vec(vec![2, 2], vec![4.0, 0.0, 0.0, 4.0])
                .expect("invariant: valid router"),
            None,
        )
        .expect("invariant: valid router linear");
        let expert_a = constant_expert(1.0);
        let expert_b = constant_expert(2.0);
        let moe = MoeMlp::new(router, vec![expert_a, expert_b], None, None, 1)
            .expect("invariant: valid MoE");
        let input =
            Tensor::from_vec(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).expect("invariant: input");

        let out = moe.forward(&input).expect("invariant: valid MoE forward");

        assert_eq!(out.shape(), &[2, 1]);
        assert!((out.data()[0] - silu_scalar(1.0)).abs() < 1.0e-5);
        assert!((out.data()[1] - 2.0 * silu_scalar(2.0)).abs() < 1.0e-5);
    }

    #[test]
    fn moe_routes_from_distinct_source() {
        let router = Linear::new(
            Tensor::from_vec(vec![2, 2], vec![4.0, 0.0, 0.0, 4.0])
                .expect("invariant: valid router"),
            None,
        )
        .expect("invariant: valid router linear");
        let moe = MoeMlp::new(
            router,
            vec![constant_expert(1.0), constant_expert(2.0)],
            None,
            None,
            1,
        )
        .expect("invariant: valid MoE");
        let expert_input = Tensor::row(vec![1.0, 0.0]).expect("invariant: expert input");
        let router_source = Tensor::row(vec![0.0, 1.0]).expect("invariant: router input");

        let out = moe
            .forward_with_router_source(&expert_input, &router_source, ForwardRuntime::cpu())
            .expect("invariant: valid forward distinct");

        assert_eq!(out.shape(), &[1, 1]);
        assert!((out.data()[0] - 2.0 * silu_scalar(2.0)).abs() < 1.0e-5);
    }

    #[cfg(gpu_metal)]
    /// CONTRACT (since the opt-in MoE drop): `release_affine_cpu_data` frees
    /// the WHOLE MoE, routed experts included. This is what makes the
    /// `SARAGOSSA_RUST_FREE_CPU_WEIGHTS_MOE=1` drop effective (before: kept
    /// experts left the MoE gate nearly without effect). Protection of the
    /// default MoE models lives ONE LEVEL ABOVE: the gate of
    /// `warmup_and_release_cpu_weights` (decoder.rs) triggers the MoE
    /// release only under the opt-in flag.
    #[test]
    fn cpu_release_releases_routed_expert_payloads_too() {
        let router = quantized_linear();
        let routed_expert = quantized_expert();
        let shared_expert = quantized_expert();
        let shared_gate = quantized_linear();
        let mut moe = MoeMlp::new(
            router,
            vec![routed_expert],
            Some(shared_expert),
            Some(shared_gate),
            1,
        )
        .expect("invariant: valid quantized MoE");
        let mut released = Vec::new();

        moe.release_affine_cpu_data(&mut released);

        assert!(
            moe.experts
                .iter()
                .flat_map(|expert| [&expert.gate_proj, &expert.up_proj, &expert.down_proj,])
                .all(|linear| !quantized_cpu_data_available(linear)),
            "the routed experts must be freed (the opt-in MoE drop covers them)"
        );
        assert!(!quantized_cpu_data_available(&moe.router));
        assert!(moe
            .shared_expert
            .as_ref()
            .into_iter()
            .flat_map(|expert| [&expert.gate_proj, &expert.up_proj, &expert.down_proj,])
            .all(|linear| !quantized_cpu_data_available(linear)));
        assert!(!quantized_cpu_data_available(
            moe.shared_expert_gate
                .as_ref()
                .expect("invariant: shared gate present")
        ));
        assert_eq!(released.len(), 8, "5 units + the 3 routed projections");
    }

    #[test]
    fn sigmoid_routing_selects_on_scores_and_renormalizes() {
        let ln3 = 3.0_f32.ln();
        let (top, weights) = sigmoid_top_weights(&[0.0, ln3, -ln3, 2.0], 2);
        assert_eq!(top, vec![3, 1]);
        let s3 = 1.0 / (1.0 + (-2.0_f32).exp());
        let sum = s3 + 0.75;
        assert!((weights[0] - s3 / sum).abs() < 1.0e-6);
        assert!((weights[1] - 0.75 / sum).abs() < 1.0e-6);
        assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1.0e-6);
    }

    #[test]
    fn sigmoid_moe_adds_ungated_shared_expert_as_is() {
        // Router logits for the input [1, 0]: [0, ln3, -ln3].
        let ln3 = 3.0_f32.ln();
        let router = Linear::new(
            Tensor::from_vec(vec![3, 2], vec![0.0, 0.0, ln3, 0.0, -ln3, 0.0])
                .expect("invariant: valid router"),
            None,
        )
        .expect("invariant: valid router linear");
        let experts = vec![
            constant_expert(1.0),
            constant_expert(2.0),
            constant_expert(0.5),
        ];
        let moe = MoeMlp::new(router, experts, None, None, 2)
            .expect("invariant: valid MoE")
            .with_router_score(RouterScore::Sigmoid)
            .with_ungated_shared_expert(constant_expert(3.0))
            .expect("invariant: valid ungated shared expert");
        assert!(!moe.metal_compatible());
        let input = Tensor::from_vec(vec![1, 2], vec![1.0, 0.0]).expect("invariant: input");

        let out = moe.forward(&input).expect("invariant: valid MoE forward");

        // Experts 1 (score 0.75) and 0 (score 0.5), renormalized; shared
        // expert added with an exact weight of 1 (a zero gate would give 0.5).
        let expert = |scale: f32| silu_scalar(scale) * scale;
        let expected = (0.75 * expert(2.0) + 0.5 * expert(1.0)) / 1.25 + expert(3.0);
        assert!((out.data()[0] - expected).abs() < 1.0e-5);
    }

    fn constant_expert(scale: f32) -> GatedMlp {
        let gate = Linear::new(
            Tensor::from_vec(vec![1, 2], vec![scale, scale]).expect("invariant: gate"),
            None,
        )
        .expect("invariant: gate linear");
        let up = Linear::new(
            Tensor::from_vec(vec![1, 2], vec![scale, scale]).expect("invariant: up"),
            None,
        )
        .expect("invariant: up linear");
        let down = Linear::new(
            Tensor::from_vec(vec![1, 1], vec![1.0]).expect("invariant: down"),
            None,
        )
        .expect("invariant: down linear");
        GatedMlp::new(gate, up, down)
    }

    #[cfg(gpu_metal)]
    fn quantized_expert() -> GatedMlp {
        GatedMlp::new(quantized_linear(), quantized_linear(), quantized_linear())
    }

    #[cfg(gpu_metal)]
    fn quantized_linear() -> Linear {
        let scales =
            Tensor::from_vec(vec![1, 1], vec![0.5]).expect("invariant: valid quantized scales");
        let biases =
            Tensor::from_vec(vec![1, 1], vec![0.0]).expect("invariant: valid quantized biases");
        let weight =
            crate::AffineQuantizedTensor::new(&[1, 1], vec![0x7654_3210], scales, biases, 8, 4)
                .expect("invariant: valid quantized weight");
        Linear::new_quantized(weight, None).expect("invariant: valid quantized projection")
    }

    #[cfg(gpu_metal)]
    fn quantized_cpu_data_available(linear: &Linear) -> bool {
        match linear.weight() {
            crate::LinearWeight::AffineQuantized(weight) => weight.cpu_data_available(),
            crate::LinearWeight::MicroScaled(_)
            | crate::LinearWeight::Dense(_)
            | crate::LinearWeight::DenseBf16(_)
            | crate::LinearWeight::DenseShared(_) => false,
        }
    }

    fn silu_scalar(value: f32) -> f32 {
        value / (1.0 + (-value).exp())
    }

    use proptest::prelude::*;

    /// Builds a minimal MoE where only the routing (`top_weights`) is exercised.
    fn routing_moe(top_k: usize) -> MoeMlp {
        let router = Linear::new(
            Tensor::from_vec(vec![1, 2], vec![1.0, 1.0]).expect("invariant: router"),
            None,
        )
        .expect("invariant: router linear");
        MoeMlp::new(router, vec![constant_expert(1.0)], None, None, top_k)
            .expect("invariant: valid MoE routing")
    }

    /// CPU routing order: descending logits (`total_cmp`), ties by
    /// indice croissant (tri stable de `top_k_indices`).
    fn beats(logits: &[f32], winner: usize, loser: usize) -> bool {
        match logits[winner].total_cmp(&logits[loser]) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal => winner < loser,
            std::cmp::Ordering::Less => false,
        }
    }

    /// Checks that all the logits are distinct under `total_cmp`.
    fn all_distinct(logits: &[f32]) -> bool {
        let mut sorted = logits.to_vec();
        sorted.sort_by(f32::total_cmp);
        sorted
            .windows(2)
            .all(|pair| pair[0].total_cmp(&pair[1]).is_ne())
    }

    /// Realistic MoE router sizes (Qwen3-MoE: up to 128 experts / top-8).
    fn routing_cases() -> impl Strategy<Value = (Vec<f32>, usize)> {
        (
            prop_oneof![Just(8_usize), Just(64), Just(128)],
            prop_oneof![Just(1_usize), Just(4), Just(8)],
        )
            .prop_flat_map(|(expert_count, top_k)| {
                (
                    proptest::collection::vec(-1.0e4_f32..1.0e4, expert_count),
                    Just(top_k),
                )
            })
    }

    /// Mix of saturated (±1e4) and intermediate logits for stability.
    fn extreme_routing_cases() -> impl Strategy<Value = (Vec<f32>, usize)> {
        (
            prop_oneof![Just(8_usize), Just(64), Just(128)],
            prop_oneof![Just(1_usize), Just(4), Just(8)],
        )
            .prop_flat_map(|(expert_count, top_k)| {
                (
                    proptest::collection::vec(
                        prop_oneof![
                            2 => Just(-1.0e4_f32),
                            2 => Just(1.0e4_f32),
                            3 => -1.0e4_f32..1.0e4,
                        ],
                        expert_count,
                    ),
                    Just(top_k),
                )
            })
    }

    /// Routing cases augmented with a random permutation of the experts.
    fn routing_cases_with_permutation() -> impl Strategy<Value = (Vec<f32>, usize, Vec<usize>)> {
        (
            prop_oneof![Just(8_usize), Just(64), Just(128)],
            prop_oneof![Just(1_usize), Just(4), Just(8)],
        )
            .prop_flat_map(|(expert_count, top_k)| {
                (
                    proptest::collection::vec(-1.0e4_f32..1.0e4, expert_count),
                    Just(top_k),
                    Just((0..expert_count).collect::<Vec<_>>()).prop_shuffle(),
                )
            })
    }

    proptest! {
        // (a) "norm_topk_prob": the weights renormalized over the top-k sum to 1.
        #[test]
        fn topk_weights_sum_to_one((logits, top_k) in routing_cases()) {
            let weights = routing_moe(top_k)
                .top_weights(&logits)
                .expect("invariant: valid routing");
            prop_assert_eq!(weights.len(), top_k);
            let sum: f32 = weights.iter().map(|(_, weight)| weight).sum();
            prop_assert!((sum - 1.0).abs() <= 1.0e-4, "somme = {}", sum);
        }

        // (b) The k selected dominate every unselected one, and come out sorted,
        // in the exact order of the code: descending total_cmp, ties by index
        // croissant (tri stable).
        #[test]
        fn topk_selects_the_k_max_logits((logits, top_k) in routing_cases()) {
            let selected = routing_moe(top_k)
                .top_weights(&logits)
                .expect("invariant: valid routing")
                .into_iter()
                .map(|(expert_idx, _)| expert_idx)
                .collect::<Vec<_>>();
            let selected_set = selected
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>();
            prop_assert_eq!(selected_set.len(), top_k, "duplicate indices");
            for pair in selected.windows(2) {
                prop_assert!(
                    beats(&logits, pair[0], pair[1]),
                    "internal order violated: {:?}",
                    pair
                );
            }
            for outsider in (0..logits.len()).filter(|idx| !selected_set.contains(idx)) {
                for &winner in &selected {
                    prop_assert!(
                        beats(&logits, winner, outsider),
                        "l'expert {} devrait battre {}",
                        outsider,
                        winner
                    );
                }
            }
        }

        // (c) Permuting the logits permutes the selection, weights unchanged rank by
        // rank. Restricted to DISTINCT logits: ties are broken by
        // index, which is not permutation-invariant.
        #[test]
        fn permuting_logits_permutes_selection(
            (logits, top_k, perm) in routing_cases_with_permutation(),
        ) {
            prop_assume!(all_distinct(&logits));
            let moe = routing_moe(top_k);
            let base = moe.top_weights(&logits).expect("invariant: valid routing");
            let permuted_logits: Vec<f32> = perm.iter().map(|&src| logits[src]).collect();
            let permuted = moe
                .top_weights(&permuted_logits)
                .expect("invariant: valid routing");
            prop_assert_eq!(base.len(), permuted.len());
            for ((base_idx, base_weight), (perm_idx, perm_weight)) in
                base.iter().zip(permuted.iter())
            {
                prop_assert_eq!(perm[*perm_idx], *base_idx, "selection not permuted");
                // Same top-k logits in the same order, so the softmax is bit-identical.
                prop_assert_eq!(perm_weight, base_weight, "weight changed by the permutation");
            }
        }

        // (d) Extreme logits (±1e4): finite weights in [0, 1], sum 1, zero NaN.
        #[test]
        fn extreme_logits_yield_finite_weights(
            (logits, top_k) in extreme_routing_cases(),
        ) {
            let weights = routing_moe(top_k)
                .top_weights(&logits)
                .expect("invariant: valid routing");
            let mut sum = 0.0_f32;
            for (_, weight) in &weights {
                prop_assert!(weight.is_finite(), "non-finite weight: {}", weight);
                prop_assert!((0.0..=1.0).contains(weight), "weight outside [0,1]: {}", weight);
                sum += weight;
            }
            prop_assert!((sum - 1.0).abs() <= 1.0e-4, "somme = {}", sum);
        }

        // per_expert_scale multiplies the softmax weight of the selected expert,
        // without changing the selection.
        #[test]
        fn per_expert_scale_multiplies_weights((logits, top_k) in routing_cases()) {
            let base = routing_moe(top_k)
                .top_weights(&logits)
                .expect("invariant: valid routing");
            let scales: Vec<f32> = (0..logits.len())
                .map(|expert_idx| 0.5 + (expert_idx % 4) as f32)
                .collect();
            let scaled_moe = routing_moe(top_k).with_per_expert_scale(
                Tensor::from_vec(vec![1, logits.len()], scales.clone())
                    .expect("invariant: valid scales"),
            );
            let scaled = scaled_moe
                .top_weights(&logits)
                .expect("invariant: valid scaled routing");
            prop_assert_eq!(base.len(), scaled.len());
            for ((base_idx, base_weight), (scaled_idx, scaled_weight)) in
                base.iter().zip(scaled.iter())
            {
                prop_assert_eq!(base_idx, scaled_idx, "selection changed by the scale");
                prop_assert_eq!(
                    *scaled_weight,
                    base_weight * scales[*base_idx],
                    "scale not applied"
                );
            }
        }
    }
}
