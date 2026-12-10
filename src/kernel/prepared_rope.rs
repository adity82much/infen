//! Reusable position factors for the CPU forward path.

use crate::error::{Error, Result};

pub(crate) fn prepare(
    start_position: usize,
    head_dim: usize,
    theta: f32,
    cos: &mut [f32],
    sin: &mut [f32],
) -> Result<()> {
    let half = head_dim / 2;
    if head_dim == 0
        || head_dim % 2 != 0
        || cos.len() != sin.len()
        || cos.len() % half != 0
    {
        return Err(Error::InvalidTensor("invalid prepared RoPE shape".into()));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(Error::Numeric("RoPE theta must be finite and positive".into()));
    }
    for (token, (cos_row, sin_row)) in cos
        .chunks_exact_mut(half)
        .zip(sin.chunks_exact_mut(half))
        .enumerate()
    {
        let position = start_position
            .checked_add(token)
            .ok_or_else(|| Error::InvalidTensor("RoPE position overflow".into()))?;
        for pair in 0..half {
            // Match the scalar oracle's f32 arithmetic and operation order.
            let exponent = (2 * pair) as f32 / head_dim as f32;
            let angle = position as f32 / theta.powf(exponent);
            let (s, c) = angle.sin_cos();
            if !s.is_finite() || !c.is_finite() {
                return Err(Error::Numeric(format!(
                    "RoPE factor is not finite at position {position}, frequency {pair}"
                )));
            }
            cos_row[pair] = c;
            sin_row[pair] = s;
        }
    }
    Ok(())
}

pub(crate) fn apply(
    values: &mut [f32],
    heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) -> Result<()> {
    let half = head_dim / 2;
    if heads == 0
        || head_dim == 0
        || head_dim % 2 != 0
        || cos.len() != sin.len()
        || cos.len() % half != 0
    {
        return Err(Error::InvalidTensor("invalid prepared RoPE shape".into()));
    }
    let tokens = cos.len() / half;
    if tokens == 0
        || tokens.checked_mul(heads).and_then(|n| n.checked_mul(head_dim)) != Some(values.len())
    {
        return Err(Error::InvalidTensor("prepared RoPE input length mismatch".into()));
    }
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(Error::Numeric(format!(
            "RoPE input contains a non-finite value at index {index}"
        )));
    }
    for ((token_values, cos_row), sin_row) in values
        .chunks_exact_mut(heads * head_dim)
        .zip(cos.chunks_exact(half))
        .zip(sin.chunks_exact(half))
    {
        for head in token_values.chunks_exact_mut(head_dim) {
            let (first, second) = head.split_at_mut(half);
            for pair in 0..half {
                let left = first[pair];
                let right = second[pair];
                let rotated_left = left * cos_row[pair] - right * sin_row[pair];
                let rotated_right = right * cos_row[pair] + left * sin_row[pair];
                if !rotated_left.is_finite() || !rotated_right.is_finite() {
                    return Err(Error::Numeric(format!(
                        "RoPE produced a non-finite pair at frequency index {pair}"
                    )));
                }
                first[pair] = rotated_left;
                second[pair] = rotated_right;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::scalar::apply_rope;

    #[test]
    fn matches_scalar_across_positions_and_head_counts() {
        let head_dim = 10;
        let positions: Vec<usize> = (73..80).collect();
        let mut cos = vec![0.; positions.len() * head_dim / 2];
        let mut sin = cos.clone();
        prepare(73, head_dim, 10000., &mut cos, &mut sin).unwrap();
        for heads in [1, 3, 8] {
            let input: Vec<f32> = (0..positions.len() * heads * head_dim)
                .map(|i| (i as f32 * 0.019).sin())
                .collect();
            let mut expected = input.clone();
            let mut actual = input;
            apply_rope(&mut expected, &positions, heads, head_dim, 10000.).unwrap();
            apply(&mut actual, heads, head_dim, &cos, &sin).unwrap();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn invalid_input_is_not_mutated() {
        let mut values = [1., f32::NAN, 3., 4.];
        let old = values;
        assert!(apply(&mut values, 1, 4, &[1., 1.], &[0., 0.]).is_err());
        assert_eq!(values[0], old[0]);
        assert!(values[1].is_nan());
        assert_eq!(values[2..], old[2..]);
    }
}
