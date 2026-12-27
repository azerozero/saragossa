//! Stable representation of the padded grouped MoE scheduler, after readback.
//! The numerical tensors already use original slot order (store_c_scattered).

use crate::metal_backend::row_trace::Layer;

pub(super) fn canonicalize(layer: &mut Layer) {
    let Some(mut perm) = layer.remove("perm") else {
        assert!(!layer.contains_key("tiles"));
        return;
    };
    let ids = &layer["ids"];
    let tiles = &layer["tiles"];
    assert_eq!(layer["scores"].len(), ids.len());
    assert!(!tiles.is_empty() && !perm.is_empty() && perm.len().is_multiple_of(tiles.len()));
    let height = perm.len() / tiles.len();
    let mut seen = vec![false; ids.len()];
    let mut start = 0;
    while start < tiles.len() {
        let expert = tiles[start];
        if start > 0 {
            assert!(expert > tiles[start - 1], "unordered expert tiles");
        }
        let mut end = start + 1;
        while end < tiles.len() && tiles[end] == expert {
            end += 1;
        }
        let block = &mut perm[start * height..end * height];
        let live = block.iter().take_while(|&&s| s != u32::MAX).count();
        assert!(
            block[live..].iter().all(|&s| s == u32::MAX),
            "hole in expert slots"
        );
        if expert == u32::MAX {
            assert_eq!(live, 0);
            assert_eq!(end, tiles.len());
        } else {
            assert_eq!(live.div_ceil(height), end - start, "empty expert tile");
            for &slot in &block[..live] {
                let slot = slot as usize;
                assert_eq!(ids[slot], expert, "wrong expert for slot {slot}");
                assert!(
                    !std::mem::replace(&mut seen[slot], true),
                    "duplicate slot {slot}"
                );
            }
            // moe_g_perm allocates these positions by atomic fetch-add. Their
            // order within one expert is unspecified. Keep all padding intact.
            block[..live].sort_unstable();
        }
        start = end;
    }
    assert!(seen.into_iter().all(|v| v), "missing routed slot");
    layer.insert("perm".into(), perm);
}

#[test]
fn witness_preserves_slots_scores_and_padding() {
    let mut layer = Layer::from([
        ("ids".into(), vec![4, 3, 4, 4]),
        ("scores".into(), vec![1, 2, 3, 4]),
        ("tiles".into(), vec![3, 4, 4, u32::MAX]),
        (
            "perm".into(),
            vec![1, u32::MAX, 3, 2, 0, u32::MAX, u32::MAX, u32::MAX],
        ),
    ]);
    let mut expected = layer.clone();
    expected.get_mut("perm").expect("invariant: fixture")[2..5].sort_unstable();
    canonicalize(&mut layer);
    assert_eq!(layer, expected);
    for bad in [
        vec![0, u32::MAX, 1, 2, 3],
        vec![1, u32::MAX, 0, 0, 3],
        vec![1, u32::MAX, 0, u32::MAX, 3],
        vec![1, u32::MAX, 0, 2, u32::MAX],
    ] {
        let mut invalid = expected.clone();
        invalid.get_mut("perm").expect("invariant: fixture")[..5].copy_from_slice(&bad);
        assert!(std::panic::catch_unwind(move || canonicalize(&mut invalid)).is_err());
    }
}
