//! Update of the attention K/V cache.

use super::attention_ops::AttentionLayout;
use super::*;

impl LayerKvCache {
    pub(super) fn append(
        &mut self,
        key: &Tensor,
        value: &Tensor,
        layout: &AttentionLayout,
    ) -> Result<()> {
        let (key_rows, key_dim) = key.as_matrix()?;
        let (value_rows, value_dim) = value.as_matrix()?;
        let expected_dim = layout.num_key_value_heads * layout.head_dim;
        if key_rows != 1 || value_rows != 1 || key_dim != expected_dim || value_dim != expected_dim
        {
            return Err(InferError::Dimension(format!(
                "KV cache expects key/value [1,{expected_dim}], got key={:?}, value={:?}",
                key.shape(),
                value.shape()
            )));
        }
        match self.kv_dim {
            Some(dim) if dim != expected_dim => {
                return Err(InferError::Dimension(format!(
                    "KV cache dim={dim} incompatible with {expected_dim}"
                )))
            }
            Some(_) => {}
            None => self.kv_dim = Some(expected_dim),
        }
        self.keys.extend_from_slice(key.data());
        self.values.extend_from_slice(value.data());
        Ok(())
    }

    pub(super) fn append_batch(
        &mut self,
        key: &Tensor,
        value: &Tensor,
        layout: &AttentionLayout,
    ) -> Result<()> {
        self.check_batch(key, value, layout)?;
        self.keys.extend_from_slice(key.data());
        self.values.extend_from_slice(value.data());
        Ok(())
    }

    /// Like [`Self::append_batch`], but takes the data without copying: the
    /// KV read back from prefill becomes a cache segment.
    pub(super) fn append_batch_owned(
        &mut self,
        key: Tensor,
        value: Tensor,
        layout: &AttentionLayout,
    ) -> Result<()> {
        self.check_batch(&key, &value, layout)?;
        self.keys.push_owned(key.into_data());
        self.values.push_owned(value.into_data());
        Ok(())
    }

    /// Appends the K/V `[rows, kv_dim]` of a resident prefill, shared GPU
    /// views included, without copying. `base` > 0 (sliding layer bounded to
    /// its window): `base` absent rows precede `key`/`value`, on an empty
    /// cache only.
    #[cfg(gpu_metal)]
    pub(super) fn append_prefill(
        &mut self,
        key: crate::metal_backend::PrefillKvRows,
        value: crate::metal_backend::PrefillKvRows,
        kv_dim: usize,
        base: usize,
        layout: &AttentionLayout,
    ) -> Result<()> {
        let expected_dim = layout.num_key_value_heads * layout.head_dim;
        let (key_len, value_len) = (key.len(), value.len());
        let base_len = base.checked_mul(expected_dim);
        if expected_dim == 0
            || kv_dim != expected_dim
            || key_len == 0
            || key_len != value_len
            || key_len % expected_dim != 0
            || self.kv_dim.is_some_and(|dim| dim != expected_dim)
            || base_len.is_none()
            || (base > 0 && self.keys.len() + self.values.len() > 0)
        {
            return Err(InferError::Dimension(format!(
                "KV cache prefill expects [seq,{expected_dim}] (base {base} on empty cache), got key={key_len} value={value_len} (current dim {:?}, {} rows)",
                self.kv_dim,
                self.len()
            )));
        }
        self.kv_dim = Some(expected_dim);
        if let Some(base_len) = base_len.filter(|len| *len > 0) {
            let accepted = self.keys.set_base(base_len) && self.values.set_base(base_len);
            accepted
                .then_some(())
                .expect("invariant: base set on an empty cache, checked above");
        }
        self.keys.push_prefill(key);
        self.values.push_prefill(value);
        Ok(())
    }

    /// Replaces the whole K/V with that of a resident extension (`rows`
    /// rows, prefix included, the first `base` of them absent), copied into a
    /// new buffer or extended in place in its own, validated before any
    /// mutation.
    #[cfg(gpu_metal)]
    pub(super) fn replace_prefill(
        &mut self,
        key: crate::metal_backend::PrefillKvRows,
        value: crate::metal_backend::PrefillKvRows,
        kv_dim: usize,
        (rows, base): (usize, usize),
        layout: &AttentionLayout,
    ) -> Result<()> {
        let expected = rows
            .checked_sub(base)
            .and_then(|stored| stored.checked_mul(kv_dim));
        if expected != Some(key.len())
            || expected != Some(value.len())
            || kv_dim != layout.num_key_value_heads * layout.head_dim
            || self.kv_dim.is_some_and(|dim| dim != kv_dim)
        {
            return Err(InferError::Dimension(format!(
                "extended K/V copy: {}/{} instead of ({rows} - {base})×{kv_dim}",
                key.len(),
                value.len()
            )));
        }
        // Everything `append_prefill` checks was checked above, so clearing is safe.
        self.keys = Default::default();
        self.values = Default::default();
        self.append_prefill(key, value, kv_dim, base, layout)
    }

    /// Absent rows in front of the stored K/V (sliding layer bounded to its
    /// window): no read or truncation goes below it.
    pub(super) fn base_rows(&self) -> usize {
        match self.kv_dim {
            Some(dim) if dim > 0 => self.keys.base() / dim,
            _ => 0,
        }
    }

    fn check_batch(
        &mut self,
        key: &Tensor,
        value: &Tensor,
        layout: &AttentionLayout,
    ) -> Result<()> {
        let (key_rows, key_dim) = key.as_matrix()?;
        let (value_rows, value_dim) = value.as_matrix()?;
        let expected_dim = layout.num_key_value_heads * layout.head_dim;
        if key_rows == 0
            || key_rows != value_rows
            || key_dim != expected_dim
            || value_dim != expected_dim
        {
            return Err(InferError::Dimension(format!(
                "cache KV batch attend key/value [seq,{expected_dim}], got key={:?}, value={:?}",
                key.shape(),
                value.shape()
            )));
        }
        match self.kv_dim {
            Some(dim) if dim != expected_dim => {
                return Err(InferError::Dimension(format!(
                    "KV cache dim={dim} incompatible with {expected_dim}"
                )))
            }
            Some(_) => {}
            None => self.kv_dim = Some(expected_dim),
        }
        Ok(())
    }

    pub(super) fn len(&self) -> usize {
        match self.kv_dim {
            Some(dim) if dim > 0 => self.keys.len() / dim,
            _ => 0,
        }
    }

    pub(super) fn truncate(&mut self, len: usize) -> Result<()> {
        let Some(dim) = self.kv_dim else {
            if len == 0 {
                return Ok(());
            }
            return Err(InferError::Dimension(format!(
                "truncate KV CPU {len} without an initialized dimension"
            )));
        };
        let new_len = len
            .checked_mul(dim)
            .ok_or_else(|| InferError::Dimension("truncate KV CPU overflows".to_string()))?;
        if new_len > self.keys.len() || new_len > self.values.len() {
            return Err(InferError::Dimension(format!(
                "truncate KV CPU {len} > len {}",
                self.len()
            )));
        }
        // Rows that left the window cannot come back.
        if new_len < self.keys.base() || new_len < self.values.base() {
            return Err(InferError::Dimension(format!(
                "truncate KV CPU {len} below base {} (bounded window)",
                self.base_rows()
            )));
        }
        self.keys.truncate(new_len);
        self.values.truncate(new_len);
        Ok(())
    }
}
