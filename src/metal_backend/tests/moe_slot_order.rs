// Routed u4 gather with the slots sorted by expert (`moe_slot_order.rs`):
// every output must keep the bits of the plain slot order.

/// Gate/up + SwiGLU then down over a row batch, plain (`None`) or in expert
/// order with `per_tile` slots per threadgroup.
fn moe_slot_order_run(
    executor: &MetalExecutor,
    ordered: Option<usize>,
    rows: usize,
    topk: usize,
    experts: usize,
    skewed: bool,
) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
    let (hidden, inter) = (1024_usize, 512_usize);
    let slots = rows * topk;
    let gate = test_stacked_affine_varied_u4_group(executor, experts, inter, hidden, 3)?;
    let up = test_stacked_affine_varied_u4_group(executor, experts, inter, hidden, 11)?;
    let down = test_stacked_affine_varied_u4_group(executor, experts, hidden, inter, 23)?;
    let input: Vec<f32> = (0..rows).flat_map(|r| varied_row(hidden, r)).collect();
    // Distinct experts per row, scattered over the batch.
    // Skewed: half of the slots on expert 0, the rest on the odd experts,
    // so the even experts other than 0 get none.
    let indices: Vec<u32> = (0..slots)
        .map(|s| {
            let (row, k) = (s / topk, s % topk);
            if skewed {
                if k == 0 { 0 } else { (2 * ((row + k) % (experts / 2)) + 1) as u32 }
            } else {
                ((row * 7 + k * 5) % experts) as u32
            }
        })
        .collect();
    let input_buffer = executor.upload_f32_buffer(&input, "slot_order_input")?;
    let indices_buffer = executor.upload_u32_buffer(&indices, "slot_order_indices")?;
    let hidden_buffer = executor.uncached_f32_buffer(slots * inter, "slot_order_hidden")?;
    let down_buffer = executor.uncached_f32_buffer(slots * hidden, "slot_order_down")?;
    let command = executor.queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    let mut owned = Vec::new();
    if let Some(per_tile) = ordered {
        let Some(order) =
            executor.encode_moe_slot_order(encoder, &indices_buffer, slots, experts, per_tile)?
        else {
            encoder.end_encoding();
            return Ok(None);
        };
        let gate_up = executor.encode_gather_gate_up_swiglu_ordered(
            encoder,
            &input_buffer,
            rows,
            &gate,
            &up,
            &indices_buffer,
            &order,
            slots,
            &hidden_buffer,
        )?;
        let down_done = executor.encode_gather_matmul_ordered(
            encoder,
            &hidden_buffer,
            slots,
            &down,
            &indices_buffer,
            &order,
            slots,
            &down_buffer,
        )?;
        assert!(gate_up && down_done, "the ordered u4 gather must take these shapes");
    } else {
        let fused = executor.encode_gather_gate_up_swiglu(
            encoder,
            &mut owned,
            &input_buffer,
            rows,
            &gate,
            &up,
            &indices_buffer,
            slots,
            &hidden_buffer,
        )?;
        assert!(fused, "the plain fused u4 gate/up must take these shapes");
        executor.encode_gather_matmul(
            encoder,
            &mut owned,
            &hidden_buffer,
            slots,
            &down,
            &indices_buffer,
            slots,
            &down_buffer,
        )?;
    }
    encoder.end_encoding();
    commit_and_wait(command)?;
    Ok(Some((
        read_f32_buffer(&hidden_buffer, slots * inter)?,
        read_f32_buffer(&down_buffer, slots * hidden)?,
    )))
}

#[test]
fn moe_slot_order_gather_keeps_the_plain_bits() -> Result<()> {
    let Some(executor) = test_executor()? else {
        return Ok(());
    };
    // Balanced routing, then a skewed one with empty experts and an odd
    // slot count.
    // Every tile width: experts with fewer slots than a tile, padding, and
    // empty experts.
    for (rows, topk, experts, skewed) in [(32, 4, 16, false), (33, 3, 16, true)] {
        let (hidden, down) = moe_slot_order_run(&executor, None, rows, topk, experts, skewed)?
            .ok_or_else(|| InferError::Config("plain gather returned nothing".into()))?;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for per_tile in [1, 2] {
            let Some((hidden_ord, down_ord)) =
                moe_slot_order_run(&executor, Some(per_tile), rows, topk, experts, skewed)?
            else {
                eprintln!("grouping kernels unavailable (no NA library): test skipped");
                return Ok(());
            };
            assert_eq!(
                bits(&hidden_ord),
                bits(&hidden),
                "gate/up+SwiGLU bits, skewed={skewed}, per_tile={per_tile}"
            );
            assert_eq!(
                bits(&down_ord),
                bits(&down),
                "down bits, skewed={skewed}, per_tile={per_tile}"
            );
        }
    }
    Ok(())
}
