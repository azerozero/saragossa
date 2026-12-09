use super::*;

fn l2_distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

#[test]
fn row_i32_returns_codebook_row_by_index() -> Result<()> {
    // Synthetic 2-row x 3-column codebook, deterministic.
    let codebook = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    assert_eq!(row_i32(&codebook, 0)?, &[1.0, 2.0, 3.0]);
    assert_eq!(row_i32(&codebook, 1)?, &[4.0, 5.0, 6.0]);
    Ok(())
}

#[test]
fn row_i32_rejects_negative_index() -> Result<()> {
    let codebook = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    assert!(row_i32(&codebook, -1).is_err());
    Ok(())
}

#[test]
fn row_i32_rejects_out_of_bounds_index() -> Result<()> {
    let codebook = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    assert!(row_i32(&codebook, 2).is_err());
    Ok(())
}

#[test]
fn add_row_in_place_accumulates_two_rvq_stages() -> Result<()> {
    // Mirror of the `rvq_decode_one` loop: each RVQ stage adds its
    // dequantized code (dequant) to the current frame.
    let mut acc = Nlc::zeros(1, 3);
    acc.add_row_in_place(0, &[1.0, 2.0, 3.0])?;
    acc.add_row_in_place(0, &[0.5, -1.0, 2.0])?;
    assert_eq!(acc.row(0), &[1.5, 1.0, 5.0]);
    Ok(())
}

#[test]
fn add_row_in_place_rejects_row_length_mismatch() {
    let mut acc = Nlc::zeros(1, 3);
    assert!(acc.add_row_in_place(0, &[1.0, 2.0]).is_err());
}

#[test]
fn add_row_in_place_two_stage_reconstruction_reduces_error_each_stage() -> Result<()> {
    // Target that the RVQ decoder approximates by residual sum over 2 stages.
    // The codes are picked by hand (as the encoder-side nearest-code
    // search would) to approximate the target more and more
    // closely: the distance to the target must decrease at each stage.
    let target = [1.0_f32, 2.0, 2.1];
    let stage1_code = [1.5_f32, 2.5, 2.5]; // coarse approximation (stage 1)
    let stage2_code = [-0.5_f32, -0.5, -0.4]; // corrects the residual of stage 1

    let mut acc = Nlc::zeros(1, 3);
    let dist_before_any_stage = l2_distance(&target, acc.row(0));

    acc.add_row_in_place(0, &stage1_code)?;
    let dist_after_stage1 = l2_distance(&target, acc.row(0));

    acc.add_row_in_place(0, &stage2_code)?;
    let dist_after_stage2 = l2_distance(&target, acc.row(0));

    assert!(dist_after_stage1 < dist_before_any_stage);
    assert!(dist_after_stage2 < dist_after_stage1);
    // The codes were picked to reconstruct the target exactly.
    assert!(dist_after_stage2 < 1.0e-5);
    Ok(())
}
