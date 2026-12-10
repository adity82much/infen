//! Safe, allocation-free scalar reference kernels.

use crate::error::{Error, Result};
use crate::tensor::MatrixRef;

fn invalid_tensor(message: impl Into<String>) -> Error {
    Error::InvalidTensor(message.into())
}

fn numeric(message: impl Into<String>) -> Error {
    Error::Numeric(message.into())
}

fn checked_product(label: &str, factors: &[usize]) -> Result<usize> {
    factors.iter().try_fold(1usize, |product, &factor| {
        product.checked_mul(factor).ok_or_else(|| {
            invalid_tensor(format!("{label} dimensions overflow addressable storage"))
        })
    })
}

/// Computes the dot product of two equally sized vectors.
pub(crate) fn dot(lhs: &[f32], rhs: &[f32]) -> Result<f32> {
    if lhs.len() != rhs.len() {
        return Err(invalid_tensor(format!(
            "dot operands have different lengths: {} and {}",
            lhs.len(),
            rhs.len()
        )));
    }
    if lhs.is_empty() {
        return Err(invalid_tensor("dot product width must be nonzero"));
    }

    Ok(lhs
        .iter()
        .zip(rhs)
        .fold(0.0f32, |sum, (&left, &right)| sum + left * right))
}

/// Computes `output = weights * input` for row-major `[out, in]` weights.
///
/// `output` is completely overwritten after all shapes have been validated.
pub(crate) fn gemv(
    weights: MatrixRef<'_>,
    input: &[f32],
    output: &mut [f32],
) -> Result<()> {
    if input.len() != weights.cols() {
        return Err(invalid_tensor(format!(
            "GEMV input length is {}, expected {}",
            input.len(),
            weights.cols()
        )));
    }
    if output.len() != weights.rows() {
        return Err(invalid_tensor(format!(
            "GEMV output length is {}, expected {}",
            output.len(),
            weights.rows()
        )));
    }

    for (row, destination) in weights
        .as_slice()
        .chunks_exact(weights.cols())
        .zip(output.iter_mut())
    {
        *destination = row
            .iter()
            .zip(input)
            .fold(0.0f32, |sum, (&weight, &value)| sum + weight * value);
    }
    Ok(())
}

/// Computes `output = input * weights^T`.
///
/// `input` is `[batch, in]`, `weights` is `[out, in]`, and the caller-provided
/// row-major `output` is `[batch, out]`.
pub(crate) fn gemm(
    input: MatrixRef<'_>,
    weights: MatrixRef<'_>,
    output: &mut [f32],
) -> Result<()> {
    if input.cols() != weights.cols() {
        return Err(invalid_tensor(format!(
            "GEMM inner dimensions differ: input has {}, weights have {}",
            input.cols(),
            weights.cols()
        )));
    }
    let expected_output = checked_product("GEMM output", &[input.rows(), weights.rows()])?;
    if output.len() != expected_output {
        return Err(invalid_tensor(format!(
            "GEMM output length is {}, expected {}",
            output.len(),
            expected_output
        )));
    }

    for (input_row, output_row) in input
        .as_slice()
        .chunks_exact(input.cols())
        .zip(output.chunks_exact_mut(weights.rows()))
    {
        for (weight_row, destination) in weights
            .as_slice()
            .chunks_exact(weights.cols())
            .zip(output_row)
        {
            *destination = weight_row
                .iter()
                .zip(input_row)
                .fold(0.0f32, |sum, (&weight, &value)| sum + weight * value);
        }
    }
    Ok(())
}

/// Applies RMSNorm independently to each flattened row in `input`.
///
/// The learned `weight` determines the row width. Squares are accumulated in
/// `f32`, matching the baseline model's numeric contract.
pub(crate) fn rms_norm(
    input: &[f32],
    weight: &[f32],
    epsilon: f32,
    output: &mut [f32],
) -> Result<()> {
    if weight.is_empty() {
        return Err(invalid_tensor("RMSNorm width must be nonzero"));
    }
    if input.is_empty() {
        return Err(invalid_tensor("RMSNorm requires at least one row"));
    }
    if input.len() % weight.len() != 0 {
        return Err(invalid_tensor(format!(
            "RMSNorm input length {} is not a multiple of width {}",
            input.len(),
            weight.len()
        )));
    }
    if output.len() != input.len() {
        return Err(invalid_tensor(format!(
            "RMSNorm output length is {}, expected {}",
            output.len(),
            input.len()
        )));
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(numeric(format!(
            "RMSNorm epsilon must be finite and positive, got {epsilon}"
        )));
    }

    let inverse_width = 1.0 / weight.len() as f32;
    for (input_row, output_row) in input
        .chunks_exact(weight.len())
        .zip(output.chunks_exact_mut(weight.len()))
    {
        let mean_square = input_row
            .iter()
            .fold(0.0f32, |sum, &value| sum + value * value)
            * inverse_width;
        if !mean_square.is_finite() {
            return Err(numeric("RMSNorm mean square is not finite"));
        }
        let inverse_rms = (mean_square + epsilon).sqrt().recip();
        if !inverse_rms.is_finite() {
            return Err(numeric("RMSNorm produced a non-finite scale"));
        }
        for (((destination, &value), &scale), index) in output_row
            .iter_mut()
            .zip(input_row)
            .zip(weight)
            .zip(0..)
        {
            let normalized = value * inverse_rms * scale;
            if !normalized.is_finite() {
                return Err(numeric(format!(
                    "RMSNorm produced a non-finite value at row element {index}"
                )));
            }
            *destination = normalized;
        }
    }
    Ok(())
}

/// The SiLU activation, evaluated without overflowing for large negative input.
pub(crate) fn silu(value: f32) -> f32 {
    if value >= 0.0 {
        value / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        value * exponential / (1.0 + exponential)
    }
}

/// Computes the elementwise SwiGLU merge `SiLU(gate) * up`.
pub(crate) fn swiglu(gate: &[f32], up: &[f32], output: &mut [f32]) -> Result<()> {
    if gate.len() != up.len() || output.len() != gate.len() {
        return Err(invalid_tensor(format!(
            "SwiGLU lengths differ: gate {}, up {}, output {}",
            gate.len(),
            up.len(),
            output.len()
        )));
    }
    if gate.is_empty() {
        return Err(invalid_tensor("SwiGLU requires at least one element"));
    }

    for ((destination, &gate_value), &up_value) in output.iter_mut().zip(gate).zip(up) {
        *destination = silu(gate_value) * up_value;
    }
    Ok(())
}

/// Replaces a score row with its stable softmax.
///
/// Negative infinity is accepted as a causal mask. NaN, positive infinity, an
/// empty row, and an all-masked row are rejected before the slice is modified.
pub(crate) fn softmax_in_place(values: &mut [f32]) -> Result<()> {
    if values.is_empty() {
        return Err(invalid_tensor("softmax requires a nonempty row"));
    }

    let mut maximum = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value.is_nan() || value == f32::INFINITY {
            return Err(numeric(format!(
                "softmax input at index {index} is not finite or a mask"
            )));
        }
        maximum = maximum.max(value);
    }
    if maximum == f32::NEG_INFINITY {
        return Err(numeric("softmax row is entirely masked"));
    }

    let mut denominator = 0.0f32;
    for &value in values.iter() {
        denominator += (value - maximum).exp();
    }
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(numeric("softmax normalization is not finite and positive"));
    }

    let inverse_denominator = denominator.recip();
    for value in values {
        *value = (*value - maximum).exp() * inverse_denominator;
    }
    Ok(())
}

/// Applies Qwen3's split-half RoPE convention in place.
///
/// `values` is row-major `[tokens, heads, head_dim]`. For each head, component
/// `i` is paired with `i + head_dim / 2`, matching Transformers' `rotate_half`.
pub(crate) fn apply_rope(
    values: &mut [f32],
    positions: &[usize],
    heads: usize,
    head_dim: usize,
    theta: f32,
) -> Result<()> {
    if positions.is_empty() {
        return Err(invalid_tensor("RoPE requires at least one token"));
    }
    if heads == 0 || head_dim == 0 || head_dim % 2 != 0 {
        return Err(invalid_tensor(format!(
            "RoPE requires nonzero heads and a positive even head dimension, got {heads} heads and {head_dim} dimensions"
        )));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(numeric(format!(
            "RoPE theta must be finite and positive, got {theta}"
        )));
    }
    let expected_values = checked_product("RoPE input", &[positions.len(), heads, head_dim])?;
    if values.len() != expected_values {
        return Err(invalid_tensor(format!(
            "RoPE input length is {}, expected {}",
            values.len(),
            expected_values
        )));
    }
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(numeric(format!(
            "RoPE input contains a non-finite value at index {index}"
        )));
    }

    let half = head_dim / 2;
    for (token, &position) in values
        .chunks_exact_mut(heads * head_dim)
        .zip(positions)
    {
        for head in token.chunks_exact_mut(head_dim) {
            let (first, second) = head.split_at_mut(half);
            for pair_index in 0..half {
                let exponent = (2 * pair_index) as f32 / head_dim as f32;
                let angle = position as f32 / theta.powf(exponent);
                let (sin, cos) = angle.sin_cos();
                let left = first[pair_index];
                let right = second[pair_index];
                let rotated_left = left * cos - right * sin;
                let rotated_right = right * cos + left * sin;
                if !rotated_left.is_finite() || !rotated_right.is_finite() {
                    return Err(numeric(format!(
                        "RoPE produced a non-finite pair at frequency index {pair_index}"
                    )));
                }
                first[pair_index] = rotated_left;
                second[pair_index] = rotated_right;
            }
        }
    }
    Ok(())
}

/// Computes exact causal grouped-query attention without allocating.
///
/// `query` is `[query_len, query_heads, head_dim]`; `key` and `value` are
/// `[kv_len, kv_heads, head_dim]`. Queries begin at absolute `query_start`, and
/// cache positions are indexed from zero. `score_workspace` must hold one score
/// row. The complete current chunk's K/V values may already be in the cache;
/// causal masking still restricts each query to its own absolute position.
#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_gqa(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_len: usize,
    kv_len: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    query_start: usize,
    score_workspace: &mut [f32],
    output: &mut [f32],
) -> Result<()> {
    validate_attention(query, key, value, query_len, kv_len, query_heads,
        kv_heads, head_dim, query_start, score_workspace, output)?;
    for (row, destination) in output.chunks_exact_mut(head_dim).enumerate() {
        attention_row(query, key, value, query_heads, kv_heads, head_dim,
            query_start, row, score_workspace, destination)?;
    }
    Ok(())
}

/// Validate the complete invocation before either implementation writes output.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_attention(
    query: &[f32], key: &[f32], value: &[f32], query_len: usize, kv_len: usize,
    query_heads: usize, kv_heads: usize, head_dim: usize, query_start: usize,
    score_workspace: &[f32], output: &[f32],
) -> Result<()> {
    if query_len == 0 || kv_len == 0 || query_heads == 0 || kv_heads == 0 || head_dim == 0 {
        return Err(invalid_tensor("attention dimensions must be nonzero"));
    }
    if query_heads % kv_heads != 0 {
        return Err(invalid_tensor(format!(
            "query head count {query_heads} is not divisible by KV head count {kv_heads}"
        )));
    }
    let query_end = query_start
        .checked_add(query_len)
        .ok_or_else(|| invalid_tensor("attention query positions overflow usize"))?;
    if query_end > kv_len {
        return Err(invalid_tensor(format!(
            "query range {query_start}..{query_end} extends beyond KV length {kv_len}"
        )));
    }

    let expected_query = checked_product("attention query", &[query_len, query_heads, head_dim])?;
    let expected_kv = checked_product("attention KV", &[kv_len, kv_heads, head_dim])?;
    if query.len() != expected_query {
        return Err(invalid_tensor(format!(
            "attention query length is {}, expected {}",
            query.len(),
            expected_query
        )));
    }
    if key.len() != expected_kv || value.len() != expected_kv {
        return Err(invalid_tensor(format!(
            "attention K/V lengths are {}/{}, expected {expected_kv}",
            key.len(),
            value.len()
        )));
    }
    if output.len() != expected_query {
        return Err(invalid_tensor(format!(
            "attention output length is {}, expected {}",
            output.len(),
            expected_query
        )));
    }
    if score_workspace.len() < kv_len {
        return Err(invalid_tensor(format!(
            "attention score workspace length is {}, need at least {kv_len}",
            score_workspace.len()
        )));
    }
    if let Some((name, index)) = [
        ("query", query),
        ("key", key),
        ("value", value),
    ]
    .into_iter()
    .find_map(|(name, slice)| {
        slice
            .iter()
            .position(|element| !element.is_finite())
            .map(|index| (name, index))
    }) {
        return Err(numeric(format!(
            "attention {name} contains a non-finite value at index {index}"
        )));
    }

    Ok(())
}

/// One independent query/head row, retaining scalar QK and value reduction order.
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_row(
    query: &[f32], key: &[f32], value: &[f32], query_heads: usize,
    kv_heads: usize, head_dim: usize, query_start: usize, row: usize,
    score_workspace: &mut [f32], destination: &mut [f32],
) -> Result<()> {
    let queries_per_kv_head = query_heads / kv_heads;
    let scale = (head_dim as f32).sqrt().recip();
    let kv_token_width = kv_heads * head_dim;
    let allowed_keys = query_start + row / query_heads + 1;
    let kv_head = (row % query_heads) / queries_per_kv_head;
    let query_vector = &query[row * head_dim..(row + 1) * head_dim];
    let scores = &mut score_workspace[..allowed_keys];
    for (key_index, score) in scores.iter_mut().enumerate() {
        let key_offset = key_index * kv_token_width + kv_head * head_dim;
        let key_vector = &key[key_offset..key_offset + head_dim];
        *score = query_vector.iter().zip(key_vector)
            .fold(0.0f32, |sum, (&q, &k)| sum + q * k) * scale;
    }
    softmax_in_place(scores)?;

    destination.fill(0.0);
    for (key_index, &probability) in scores.iter().enumerate() {
        let value_offset = key_index * kv_token_width + kv_head * head_dim;
        let value_vector = &value[value_offset..value_offset + head_dim];
        for (element, &value_element) in destination.iter_mut().zip(value_vector) {
            *element += probability * value_element;
        }
    }
    if destination.iter().any(|v| !v.is_finite()) {
        return Err(numeric("attention produced a non-finite output"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "element {index}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn dot_and_linear_known_answers() {
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, -1.0, 2.0]).unwrap(), 8.0);

        let weights = MatrixRef::new(&[1.0, 2.0, 3.0, 4.0, -1.0, 0.5], 2, 3).unwrap();
        let mut vector_output = [99.0; 2];
        gemv(weights, &[2.0, -1.0, 0.5], &mut vector_output).unwrap();
        assert_eq!(vector_output, [1.5, 9.25]);

        let input = MatrixRef::new(&[2.0, -1.0, 0.5, 0.0, 1.0, 2.0], 2, 3).unwrap();
        let mut matrix_output = [99.0; 4];
        gemm(input, weights, &mut matrix_output).unwrap();
        assert_eq!(matrix_output, [1.5, 9.25, 8.0, 0.0]);
    }

    #[test]
    fn linear_shape_errors_do_not_mutate_output() {
        let weights = MatrixRef::new(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let mut output = [7.0, 8.0];
        assert!(gemv(weights, &[1.0], &mut output).is_err());
        assert_eq!(output, [7.0, 8.0]);

        let input = MatrixRef::new(&[1.0, 2.0], 1, 2).unwrap();
        assert!(gemm(input, weights, &mut output[..1]).is_err());
        assert_eq!(output, [7.0, 8.0]);
    }

    #[test]
    fn rms_norm_handles_multiple_rows() {
        let input = [3.0, 4.0, 0.0, 0.0];
        let weight = [1.0, 2.0];
        let mut output = [0.0; 4];
        rms_norm(&input, &weight, 1.0e-6, &mut output).unwrap();
        let inverse_rms = (12.5f32 + 1.0e-6).sqrt().recip();
        assert_close(
            &output,
            &[3.0 * inverse_rms, 8.0 * inverse_rms, 0.0, 0.0],
            1.0e-6,
        );
    }

    #[test]
    fn rms_norm_shape_error_does_not_mutate_output() {
        let mut output = [3.0; 3];
        assert!(rms_norm(&[1.0, 2.0, 3.0], &[1.0, 1.0], 1.0e-6, &mut output).is_err());
        assert_eq!(output, [3.0; 3]);
    }

    #[test]
    fn silu_and_swiglu_known_answers() {
        assert_eq!(silu(0.0), 0.0);
        assert!(silu(-1000.0).is_finite());
        assert_close(&[silu(1.0)], &[0.731_058_6], 1.0e-6);

        let mut output = [0.0; 3];
        swiglu(&[0.0, 1.0, -1.0], &[2.0, 3.0, 4.0], &mut output).unwrap();
        assert_close(&output, &[0.0, 2.193_175_8, -1.075_765_7], 1.0e-6);
    }

    #[test]
    fn stable_softmax_handles_large_values_and_masks() {
        let mut values = [1000.0, 1001.0, 1002.0, f32::NEG_INFINITY];
        softmax_in_place(&mut values).unwrap();
        assert_close(
            &values,
            &[0.090_030_57, 0.244_728_48, 0.665_240_94, 0.0],
            1.0e-6,
        );
        assert_close(&[values.iter().sum()], &[1.0], 1.0e-6);
    }

    #[test]
    fn invalid_softmax_does_not_mutate_input() {
        for original in [
            vec![f32::NEG_INFINITY, f32::NEG_INFINITY],
            vec![0.0, f32::NAN],
            vec![0.0, f32::INFINITY],
        ] {
            let mut values = original.clone();
            assert!(softmax_in_place(&mut values).is_err());
            for (&actual, &expected) in values.iter().zip(&original) {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_eq!(actual, expected);
                }
            }
        }
    }

    #[test]
    fn rope_uses_qwen_split_halves_and_absolute_positions() {
        let original = [1.0, 2.0, 3.0, 4.0];
        let mut values = original;
        apply_rope(&mut values, &[0], 1, 4, 10_000.0).unwrap();
        assert_eq!(values, original);

        apply_rope(&mut values, &[1], 1, 4, 10_000.0).unwrap();
        let (sin0, cos0) = 1.0f32.sin_cos();
        let (sin1, cos1) = 0.01f32.sin_cos();
        assert_close(
            &values,
            &[
                cos0 - 3.0 * sin0,
                2.0 * cos1 - 4.0 * sin1,
                3.0 * cos0 + sin0,
                4.0 * cos1 + 2.0 * sin1,
            ],
            1.0e-6,
        );
    }

    #[test]
    fn rope_shape_error_does_not_mutate_input() {
        let mut values = [1.0, 2.0, 3.0];
        assert!(apply_rope(&mut values, &[0], 1, 4, 10_000.0).is_err());
        assert_eq!(values, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn causal_gqa_maps_heads_and_masks_future_chunk_keys() {
        // Two query heads share one KV head. The second query is strongly
        // aligned with its future key, which the first query must not observe.
        let query = [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let key = [1.0, 0.0, 0.0, 10.0];
        let value = [2.0, 3.0, 20.0, 30.0];
        let mut workspace = [0.0; 2];
        let mut output = [99.0; 8];
        causal_gqa(
            &query,
            &key,
            &value,
            2,
            2,
            2,
            1,
            2,
            0,
            &mut workspace,
            &mut output,
        )
        .unwrap();

        assert_eq!(&output[..4], &[2.0, 3.0, 2.0, 3.0]);
        assert!(output[4] > 19.9);
        assert!(output[6] > 2.0 && output[6] < 20.0);
    }

    #[test]
    fn causal_gqa_decode_includes_new_kv_pair() {
        let query = [1.0];
        let key = [0.0, 10.0];
        let value = [2.0, 8.0];
        let mut workspace = [0.0; 2];
        let mut output = [0.0];
        causal_gqa(
            &query,
            &key,
            &value,
            1,
            2,
            1,
            1,
            1,
            1,
            &mut workspace,
            &mut output,
        )
        .unwrap();
        assert!(output[0] > 7.99);
    }

    #[test]
    fn causal_gqa_maps_each_query_head_group_to_its_kv_head() {
        let query = [0.0; 4];
        let key = [0.0; 2];
        let value = [2.0, 7.0];
        let mut workspace = [0.0];
        let mut output = [0.0; 4];
        causal_gqa(
            &query,
            &key,
            &value,
            1,
            1,
            4,
            2,
            1,
            0,
            &mut workspace,
            &mut output,
        )
        .unwrap();
        assert_eq!(output, [2.0, 2.0, 7.0, 7.0]);
    }

    #[test]
    fn attention_shape_errors_do_not_mutate_buffers() {
        let mut workspace = [4.0; 2];
        let mut output = [5.0; 2];
        assert!(causal_gqa(
            &[1.0, 2.0],
            &[1.0, 2.0],
            &[1.0, 2.0],
            1,
            1,
            2,
            1,
            1,
            0,
            &mut workspace,
            &mut output[..1],
        )
        .is_err());
        assert_eq!(workspace, [4.0; 2]);
        assert_eq!(output, [5.0; 2]);
    }
}
