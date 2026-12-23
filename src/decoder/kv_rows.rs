//! K or V rows of a full-attn layer, stored as shared segments.
//!
//! A snapshot (prefix cache, serve blocks, speculative rollback) clones the
//! segment list, not the data. Later appends only touch the
//! last segment if it is not shared, otherwise they open a new one:
//! extending a cached prefix never copies the prefix again.
//!
//! A segment is f32, or bf16 (`u16` bits) when prefill stores its K/V
//! rounded: the f32 readers (CPU fallback attention) widen it on
//! the fly and see the rounded values, not the original f32.

use super::state_snapshot::BlobDtype;
use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

/// Minimum size (in f32) of a new segment: single-row appends in
/// CPU decode fill this segment instead of opening one per token.
// NOTE: after a snapshot, the first append reserves 1 MiB per K/V and per
// full-attn layer (~32 MiB on the 27B), counted by `capacity_bytes_unseen`.
const MIN_SEGMENT_FLOATS: usize = 1 << 18;

#[derive(Clone, Debug, Default)]
pub(super) struct KvRows {
    segments: Vec<Arc<Segment>>,
    /// Logical f32 count, `base` included: the segments cover `[base, len)`.
    len: usize,
    /// f32 absent in front of the first segment: rows of a sliding layer
    /// that left its window, never read again (see `LayerKvCache::base_rows`).
    base: usize,
}

/// Block of rows: owned, or a frozen view of a prefill's GPU buffer (read in
/// place, without copy or page fault on fresh memory), in f32 or bf16.
#[derive(Clone, Debug)]
enum Segment {
    Owned(Vec<f32>),
    OwnedBf16(Vec<u16>),
    #[cfg(gpu_metal)]
    Shared(crate::metal_backend::SharedF32Rows),
    #[cfg(gpu_metal)]
    SharedBf16(crate::metal_backend::SharedBf16Rows),
}

/// Widens bf16 bits to f32 (exact).
pub(super) fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

impl Segment {
    /// Rows as f32: borrowed, or widened from bf16 (copy).
    fn as_f32(&self) -> Cow<'_, [f32]> {
        let bf16 = match self {
            Self::Owned(data) => return Cow::Borrowed(data),
            #[cfg(gpu_metal)]
            Self::Shared(rows) => return Cow::Borrowed(rows.as_slice()),
            Self::OwnedBf16(data) => data.as_slice(),
            #[cfg(gpu_metal)]
            Self::SharedBf16(rows) => rows.as_slice(),
        };
        Cow::Owned(bf16.iter().copied().map(bf16_bits_to_f32).collect())
    }

    /// Number of elements, without reading the data.
    fn len(&self) -> usize {
        match self {
            Self::Owned(data) => data.len(),
            Self::OwnedBf16(data) => data.len(),
            #[cfg(gpu_metal)]
            Self::Shared(rows) => rows.len(),
            #[cfg(gpu_metal)]
            Self::SharedBf16(rows) => rows.len(),
        }
    }

    /// Held allocation (identity, reserved bytes): a shared view, even
    /// truncated or cloned, keeps its whole buffer alive.
    fn allocation(&self) -> (usize, usize) {
        match self {
            Self::Owned(data) => (
                data.as_ptr().addr(),
                data.capacity() * std::mem::size_of::<f32>(),
            ),
            Self::OwnedBf16(data) => (
                data.as_ptr().addr(),
                data.capacity() * std::mem::size_of::<u16>(),
            ),
            #[cfg(gpu_metal)]
            Self::Shared(rows) => (rows.allocation_id(), rows.allocation_bytes()),
            #[cfg(gpu_metal)]
            Self::SharedBf16(rows) => (rows.allocation_id(), rows.allocation_bytes()),
        }
    }

    fn truncate(&mut self, len: usize) {
        match self {
            Self::Owned(data) => data.truncate(len),
            Self::OwnedBf16(data) => data.truncate(len),
            #[cfg(gpu_metal)]
            Self::Shared(rows) => rows.truncate(len),
            #[cfg(gpu_metal)]
            Self::SharedBf16(rows) => rows.truncate(len),
        }
    }
}

/// Rows of `dim` f32 from `segments` (see [`KvRows::f32_segments`]) starting
/// at row `first`, without copying; the segments entirely before `first`
/// are skipped without being traversed.
pub(super) fn rows_from<'a>(
    segments: &'a [Cow<'_, [f32]>],
    dim: usize,
    first: usize,
) -> impl Iterator<Item = &'a [f32]> {
    let mut skip = first.saturating_mul(dim);
    segments
        .iter()
        .filter_map(move |segment| {
            let start = skip.min(segment.len());
            skip -= start;
            (start < segment.len()).then(|| &segment[start..])
        })
        .flat_map(move |segment| segment.chunks_exact(dim))
}

impl KvRows {
    /// Copies only the live rows, without retaining the decode reserve or
    /// the rest of a shared buffer. bf16 stays bf16, with no re-rounding.
    #[cfg(any(feature = "tts", test))]
    pub(super) fn compact_snapshot(&self) -> Self {
        let segments = self
            .segments
            .iter()
            .map(|segment| {
                Arc::new(match segment.as_ref() {
                    Segment::Owned(data) => Segment::Owned(data.to_vec()),
                    Segment::OwnedBf16(data) => Segment::OwnedBf16(data.to_vec()),
                    #[cfg(gpu_metal)]
                    Segment::Shared(rows) => Segment::Owned(rows.as_slice().to_vec()),
                    #[cfg(gpu_metal)]
                    Segment::SharedBf16(rows) => Segment::OwnedBf16(rows.as_slice().to_vec()),
                })
            })
            .collect();
        Self {
            segments,
            len: self.len,
            base: self.base,
        }
    }

    /// Serialized size without forming a CPU view on the Metal buffers:
    /// the estimate may precede the barrier of in-flight GPU computations.
    pub(super) fn snapshot_bytes(&self) -> u64 {
        self.segments.iter().fold(0u64, |total, segment| {
            let width = match segment.as_ref() {
                Segment::OwnedBf16(_) => 2,
                #[cfg(gpu_metal)]
                Segment::SharedBf16(_) => 2,
                _ => 4,
            };
            total.saturating_add((segment.len() as u64).saturating_mul(width))
        })
    }

    /// Views of the live bytes only; preserving the dtype avoids a second rounding.
    pub(super) fn snapshot_segments(&self) -> Vec<(BlobDtype, &[u8])> {
        self.segments
            .iter()
            .map(|segment| match segment.as_ref() {
                Segment::Owned(data) => (BlobDtype::F32, bytemuck::cast_slice(data)),
                Segment::OwnedBf16(data) => (BlobDtype::Bf16, bytemuck::cast_slice(data)),
                #[cfg(gpu_metal)]
                Segment::Shared(rows) => (BlobDtype::F32, bytemuck::cast_slice(rows.as_slice())),
                #[cfg(gpu_metal)]
                Segment::SharedBf16(rows) => {
                    (BlobDtype::Bf16, bytemuck::cast_slice(rows.as_slice()))
                }
            })
            .collect()
    }

    /// Storage dtype, without reading or widening the values.
    pub(super) fn has_bf16(&self) -> bool {
        self.segments.iter().any(|segment| match segment.as_ref() {
            Segment::OwnedBf16(_) => true,
            #[cfg(gpu_metal)]
            Segment::SharedBf16(_) => true,
            _ => false,
        })
    }

    /// Logical f32 count, `base` included.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// f32 absent in front of the segments.
    pub(super) fn base(&self) -> usize {
        self.base
    }

    /// Declares `base` absent f32 in front of rows still to be appended; refused
    /// (`false`) on non-empty rows.
    pub(super) fn set_base(&mut self, base: usize) -> bool {
        if self.len != self.base {
            return false;
        }
        self.base = base;
        self.len = base;
        true
    }

    /// f32 segments in order, each made of whole rows; a
    /// bf16 segment is widened (copy, CPU fallback only).
    pub(super) fn f32_segments(&self) -> Vec<Cow<'_, [f32]>> {
        self.segments
            .iter()
            .map(|segment| segment.as_f32())
            .collect()
    }

    /// Reserved bytes, capacity included, of the allocations absent from `seen`;
    /// the counted allocations are added to it (a segment shared between
    /// snapshots, or several views of one buffer, counts only once).
    pub(super) fn capacity_bytes_unseen(&self, seen: &mut HashSet<usize>) -> usize {
        self.segments
            .iter()
            .map(|segment| segment.allocation())
            .filter(|(id, _)| seen.insert(*id))
            .map(|(_, floats)| floats)
            .sum::<usize>()
    }

    pub(super) fn extend_from_slice(&mut self, data: &[f32]) {
        if data.is_empty() {
            return;
        }
        // After a bf16 or shared segment, a new f32 segment: appends
        // are never rounded.
        if let Some(Segment::Owned(last)) = self.segments.last_mut().and_then(Arc::get_mut) {
            if last.capacity() - last.len() >= data.len() {
                last.extend_from_slice(data);
                self.len += data.len();
                return;
            }
        }
        let mut segment = Vec::with_capacity(data.len().max(MIN_SEGMENT_FLOATS));
        segment.extend_from_slice(data);
        self.segments.push(Arc::new(Segment::Owned(segment)));
        self.len += data.len();
    }

    /// Appends an already owned block without copying it (prefill readback).
    pub(super) fn push_owned(&mut self, data: Vec<f32>) {
        if data.is_empty() {
            return;
        }
        self.len += data.len();
        self.segments.push(Arc::new(Segment::Owned(data)));
    }

    /// Appends an already owned bf16 block (new rows of an extension
    /// stored as bf16).
    pub(super) fn push_owned_bf16(&mut self, data: Vec<u16>) {
        if data.is_empty() {
            return;
        }
        self.len += data.len();
        self.segments.push(Arc::new(Segment::OwnedBf16(data)));
    }

    /// GPU buffer whose single view carries all the rows from its start
    /// (K or V of a cold prefill): an extension can write after them,
    /// see `PrefillResidentPrefixLayer::Full::in_place`.
    #[cfg(gpu_metal)]
    pub(super) fn sole_shared_buffer(&self) -> Option<metal::Buffer> {
        match self.segments.as_slice() {
            [segment] => match segment.as_ref() {
                Segment::Shared(rows) if rows.byte_offset() == 0 => Some(rows.buffer().to_owned()),
                Segment::SharedBf16(rows) if rows.byte_offset() == 0 => {
                    Some(rows.buffer().to_owned())
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// First segment, whole bf16 view (from the start, which no live view
    /// exceeds): a decode arena can adopt its buffer and
    /// write after it. Mere hint: adoption revalidates it under claim
    /// (`DecodeResidentState::full_attention_adopting`).
    #[cfg(gpu_metal)]
    pub(super) fn adoptable_bf16_prefix(&self) -> Option<&crate::metal_backend::SharedBf16Rows> {
        match self.segments.first().map(AsRef::as_ref) {
            Some(Segment::SharedBf16(rows)) if rows.is_whole() => Some(rows),
            _ => None,
        }
    }

    /// Appends the K or V of a resident prefill, GPU view included, without copy.
    #[cfg(gpu_metal)]
    pub(super) fn push_prefill(&mut self, rows: crate::metal_backend::PrefillKvRows) {
        use crate::metal_backend::PrefillKvRows;
        let segment = match rows {
            PrefillKvRows::Owned(data) => return self.push_owned(data),
            PrefillKvRows::OwnedBf16(data) => return self.push_owned_bf16(data),
            PrefillKvRows::Shared(rows) => Segment::Shared(rows),
            PrefillKvRows::SharedBf16(rows) => Segment::SharedBf16(rows),
        };
        if segment.len() == 0 {
            return;
        }
        self.len += segment.len();
        self.segments.push(Arc::new(segment));
    }

    /// Segments in order, typed with their provenance (arena seed,
    /// prefix of a resident extension).
    #[cfg(gpu_metal)]
    pub(super) fn segments(&self) -> Vec<crate::decode_resident::KvSegment<'_>> {
        use crate::decode_resident::KvSegment;
        self.segments
            .iter()
            .map(|segment| match segment.as_ref() {
                Segment::Owned(data) => KvSegment::Cpu(data),
                Segment::OwnedBf16(data) => KvSegment::CpuBf16(data),
                Segment::Shared(rows) => KvSegment::Shared(rows),
                Segment::SharedBf16(rows) => KvSegment::SharedBf16(rows),
            })
            .collect()
    }

    /// Shrinks to `len` f32; only the segment cut in two is copied if
    /// it is shared. `len` beyond the current length is ignored, `len`
    /// below `base` stops at `base` (refused earlier, see
    /// `LayerKvCache::truncate`).
    pub(super) fn truncate(&mut self, len: usize) {
        while self.len > len.max(self.base) {
            let Some(last) = self.segments.last_mut() else {
                break;
            };
            let start = self.len - last.len();
            if start >= len {
                self.segments.pop();
                self.len = start;
            } else {
                Arc::make_mut(last).truncate(len - start);
                self.len = len;
            }
        }
    }

    #[cfg(any(feature = "tts", test))]
    pub(super) fn to_vec(&self) -> Vec<f32> {
        self.f32_segments()
            .iter()
            .flat_map(|segment| segment.iter().copied())
            .collect()
    }

    #[cfg(test)]
    pub(super) fn shares_segments_with(&self, other: &Self) -> bool {
        self.segments
            .iter()
            .zip(&other.segments)
            .all(|(a, b)| Arc::ptr_eq(a, b))
    }
}

#[cfg(test)]
mod tests {
    use super::{rows_from, KvRows};

    #[test]
    fn compact_snapshot_preserves_mixed_rows_and_base_without_reserve() {
        let mut rows = KvRows::default();
        assert!(rows.set_base(4));
        let mut bf16 = Vec::with_capacity(64);
        bf16.extend_from_slice(&[0x3f80, 0x8000]);
        rows.push_owned_bf16(bf16);
        rows.extend_from_slice(&[1.000_001, -0.0, 3.0]);
        rows.truncate(8);
        let snapshot = rows.compact_snapshot();
        assert_eq!(snapshot.base(), 4);
        assert_eq!(snapshot.len(), 8);
        let bits = |rows: &KvRows| {
            rows.to_vec()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&snapshot), bits(&rows));
        assert_eq!(
            snapshot.capacity_bytes_unseen(&mut std::collections::HashSet::new()),
            2 * size_of::<u16>() + 2 * size_of::<f32>()
        );
        let mut replay = snapshot.clone();
        replay.extend_from_slice(&[9.0]);
        rows.extend_from_slice(&[10.0]);
        assert_eq!(snapshot.to_vec(), vec![1.0, -0.0, 1.000_001, -0.0]);
        assert!(replay.shares_segments_with(&snapshot));
    }

    #[test]
    fn snapshot_shares_prefix_and_truncate_copies_only_split_segment() {
        let mut rows = KvRows::default();
        rows.push_owned(vec![1.0, 2.0, 3.0, 4.0]);
        let snapshot = rows.clone();
        rows.extend_from_slice(&[5.0, 6.0]);
        assert!(rows.shares_segments_with(&snapshot));
        assert_eq!(snapshot.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(rows.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // Append into the last unshared segment: no new segment.
        rows.extend_from_slice(&[7.0, 8.0]);
        assert_eq!(rows.segments.len(), 2);
        rows.truncate(3);
        assert_eq!(rows.to_vec(), vec![1.0, 2.0, 3.0]);
        assert_eq!(snapshot.to_vec(), vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            rows_from(&rows.f32_segments(), 1, 0)
                .map(|row| row[0])
                .collect::<Vec<_>>(),
            vec![1.0, 2.0, 3.0]
        );
        let mut split = KvRows::default();
        split.push_owned(vec![1.0, 2.0]);
        split.push_owned(vec![3.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            rows_from(&split.f32_segments(), 2, 2)
                .map(|row| row[0])
                .collect::<Vec<_>>(),
            vec![5.0]
        );
        assert_eq!(rows_from(&split.f32_segments(), 2, 3).count(), 0);
        rows.truncate(10);
        assert_eq!(rows.len(), 3);
    }

    #[test]
    fn bf16_segments_widen_count_two_bytes_and_stay_unrounded_on_append() {
        let mut rows = KvRows::default();
        // 1.0, -2.0, 0.5 and 3.0 as bf16 bits.
        rows.push_owned_bf16(vec![0x3f80, 0xc000, 0x3f00, 0x4040]);
        let snapshot = rows.clone();
        // An f32 append opens its own segment: never rounded.
        rows.extend_from_slice(&[1.000_001, 2.0]);
        assert_eq!(rows.segments.len(), 2);
        assert_eq!(rows.len(), 6);
        assert_eq!(rows.to_vec(), vec![1.0, -2.0, 0.5, 3.0, 1.000_001, 2.0]);
        assert_eq!(
            rows_from(&rows.f32_segments(), 2, 1)
                .map(|row| row[0])
                .collect::<Vec<_>>(),
            vec![0.5, 1.000_001]
        );
        let mut seen = std::collections::HashSet::new();
        assert_eq!(snapshot.capacity_bytes_unseen(&mut seen), 4 * 2);
        rows.truncate(3);
        assert_eq!(rows.to_vec(), vec![1.0, -2.0, 0.5]);
        assert_eq!(snapshot.to_vec(), vec![1.0, -2.0, 0.5, 3.0]);
    }

    /// Only the whole view of a bf16 prefill is adoptable: a truncated
    /// clone would let the arena write into rows still seen by another
    /// state (longer snapshot).
    #[cfg(gpu_metal)]
    #[test]
    fn only_whole_bf16_prefill_view_is_adoptable() -> crate::Result<()> {
        let Some(device) = crate::test_support::require_metal_device() else {
            return Ok(());
        };
        let buffer = device.new_buffer(64, metal::MTLResourceOptions::StorageModeShared);
        // SAFETY: fresh buffer private to the test, never written.
        #[expect(unsafe_code, reason = "shared view on a test buffer")]
        let view = unsafe { crate::metal_backend::SharedBf16Rows::new(buffer, 0, 16)? };
        let mut rows = KvRows::default();
        rows.push_prefill(crate::metal_backend::PrefillKvRows::SharedBf16(view));
        assert_eq!(
            rows.adoptable_bf16_prefix().map(|prefix| prefix.len()),
            Some(16)
        );
        let mut truncated = rows.clone();
        truncated.truncate(8);
        assert!(truncated.adoptable_bf16_prefix().is_none());
        assert!(rows.adoptable_bf16_prefix().is_some());
        // An owned tail after the view does not prevent adopting the prefix.
        rows.push_owned_bf16(vec![0; 8]);
        assert_eq!(
            rows.adoptable_bf16_prefix().map(|prefix| prefix.len()),
            Some(16)
        );
        // Rollback (`CausalDecoderCache::truncate`): the truncated state becomes
        // extendable in place again as soon as no longer view is alive.
        drop(rows);
        assert_eq!(
            truncated.adoptable_bf16_prefix().map(|prefix| prefix.len()),
            Some(8)
        );
        Ok(())
    }
}
