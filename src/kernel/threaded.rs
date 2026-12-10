//! Persistent, safe CPU projection kernels.
use super::scalar;
use crate::error::{Error, Result};
use crate::tensor::MatrixRef;
use rayon::ThreadPool;
use rayon::prelude::*;

const MIN_PARALLEL_MULTIPLIES: usize = 256 * 1024;
const TOKEN_TILE: usize = 4;
const OUTPUT_ROW_TILE: usize = 64;
/// Bound score scratch independently of token count and worker count.
pub(crate) const ATTENTION_WORKSPACES: usize = 4;

#[allow(clippy::too_many_arguments)]
pub(crate) fn causal_gqa(
    pool: &ThreadPool, query: &[f32], key: &[f32], value: &[f32],
    query_len: usize, kv_len: usize, query_heads: usize, kv_heads: usize,
    head_dim: usize, query_start: usize, scores: &mut [f32], output: &mut [f32],
) -> Result<()> {
    scalar::validate_attention(query, key, value, query_len, kv_len,
        query_heads, kv_heads, head_dim, query_start, scores, output)?;
    let rows = query_len * query_heads;
    let workers = pool.current_num_threads().min(ATTENTION_WORKSPACES)
        .min(scores.len() / kv_len).min(rows);
    if workers <= 1 || output.len().saturating_mul(kv_len) < MIN_PARALLEL_MULTIPLIES {
        // Already validated; avoid rescanning the entire cache on the fallback.
        for (row, destination) in output.chunks_exact_mut(head_dim).enumerate() {
            scalar::attention_row(query, key, value, query_heads, kv_heads,
                head_dim, query_start, row, scores, destination)?;
        }
        return Ok(());
    }
    let rows_per_job = rows.div_ceil(workers);
    pool.install(|| {
        output.par_chunks_mut(rows_per_job * head_dim)
            .zip(scores[..workers * kv_len].par_chunks_mut(kv_len))
            .enumerate().try_for_each(|(job, (destinations, workspace))| {
                for (offset, destination) in destinations.chunks_exact_mut(head_dim).enumerate() {
                    scalar::attention_row(query, key, value, query_heads, kv_heads,
                        head_dim, query_start, job * rows_per_job + offset,
                        workspace, destination)?;
                }
                Ok(())
            })
    })
}

pub(crate) fn gemv(
    pool: &ThreadPool,
    optimized: bool,
    weights: MatrixRef<'_>,
    input: &[f32],
    output: &mut [f32],
) -> Result<()> {
    validate_gemv(weights, input, output)?;
    if output.len().saturating_mul(input.len()) < MIN_PARALLEL_MULTIPLIES {
        if !optimized {
            return scalar::gemv(weights, input, output);
        }
        for (row, destination) in weights.as_slice().chunks_exact(weights.cols()).zip(output) {
            *destination = lane_dot(row, input);
        }
        return Ok(());
    }
    let width = input.len();
    let values = weights.as_slice();
    pool.install(|| {
        output
            .par_iter_mut()
            .enumerate()
            .for_each(|(row, destination)| {
                let w = &values[row * width..(row + 1) * width];
                *destination = if optimized {
                    lane_dot(w, input)
                } else {
                    exact_dot(w, input)
                };
            })
    });
    Ok(())
}

pub(crate) fn gemm(
    pool: &ThreadPool,
    optimized: bool,
    input: MatrixRef<'_>,
    weights: MatrixRef<'_>,
    output: &mut [f32],
) -> Result<()> {
    validate_gemm(input, weights, output)?;
    if input.rows() == 1 {
        return gemv(pool, optimized, weights, input.as_slice(), output);
    }
    let multiplies = output.len().saturating_mul(input.cols());
    if multiplies < MIN_PARALLEL_MULTIPLIES && !optimized {
        return scalar::gemm(input, weights, output);
    }
    let input_width = input.cols();
    let output_width = weights.rows();
    let input_values = input.as_slice();
    let weight_values = weights.as_slice();
    if !optimized
        || multiplies < MIN_PARALLEL_MULTIPLIES
        || output_width < OUTPUT_ROW_TILE
    {
        pool.install(|| {
            output
                .par_iter_mut()
                .enumerate()
                .for_each(|(index, destination)| {
                    let token = index / output_width;
                    let out_row = index % output_width;
                    let x = &input_values[token * input_width..(token + 1) * input_width];
                    let w = &weight_values[out_row * input_width..(out_row + 1) * input_width];
                    *destination = if optimized {
                        lane_dot(w, x)
                    } else {
                        exact_dot(w, x)
                    };
                })
        });
    } else {
        // Split token tiles first, then recursively split each of the four
        // disjoint token rows by output row. Every leaf reuses one weight row
        // across its tokens and writes directly into the caller's output.
        pool.install(|| {
            output
                .par_chunks_mut(TOKEN_TILE * output_width)
                .enumerate()
                .for_each(|(tile, destinations)| {
                    let tokens = destinations.len() / output_width;
                    let first_token = tile * TOKEN_TILE;
                    let inputs = &input_values[first_token * input_width
                        ..(first_token + tokens) * input_width];
                    let mut rows = destinations.chunks_exact_mut(output_width);
                    let r0 = rows.next().expect("nonempty token tile");
                    let r1 = rows.next().unwrap_or(&mut []);
                    let r2 = rows.next().unwrap_or(&mut []);
                    let r3 = rows.next().unwrap_or(&mut []);
                    gemm_tile_rows([r0, r1, r2, r3], 0, output_width,
                        input_width, inputs, weight_values, tokens);
                });
        });
    }
    Ok(())
}

fn gemm_tile_rows(
    rows: [&mut [f32]; TOKEN_TILE],
    first_row: usize,
    last_row: usize,
    input_width: usize,
    inputs: &[f32],
    weights: &[f32],
    tokens: usize,
) {
    let width = last_row - first_row;
    if width > OUTPUT_ROW_TILE {
        let left_width = width / 2;
        let middle = first_row + left_width;
        let [r0, r1, r2, r3] = rows;
        let (l0, h0) = r0.split_at_mut(left_width);
        let (l1, h1) = if tokens > 1 { r1.split_at_mut(left_width) } else { (r1, &mut [][..]) };
        let (l2, h2) = if tokens > 2 { r2.split_at_mut(left_width) } else { (r2, &mut [][..]) };
        let (l3, h3) = if tokens > 3 { r3.split_at_mut(left_width) } else { (r3, &mut [][..]) };
        rayon::join(
            || gemm_tile_rows([l0, l1, l2, l3], first_row, middle, input_width, inputs, weights, tokens),
            || gemm_tile_rows([h0, h1, h2, h3], middle, last_row, input_width, inputs, weights, tokens),
        );
        return;
    }
    let [r0, r1, r2, r3] = rows;
    for offset in 0..width {
        let out_row = first_row + offset;
        let w = &weights[out_row * input_width..(out_row + 1) * input_width];
        let sums = lane_dot_tile(w, inputs, tokens);
        r0[offset] = sums[0];
        if tokens > 1 { r1[offset] = sums[1]; }
        if tokens > 2 { r2[offset] = sums[2]; }
        if tokens > 3 { r3[offset] = sums[3]; }
    }
}

#[inline]
fn exact_dot(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter().zip(rhs).fold(0., |sum, (&a, &b)| sum + a * b)
}
#[inline]
fn lane_dot(lhs: &[f32], rhs: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let mut left = lhs.chunks_exact(8);
    let mut right = rhs.chunks_exact(8);
    // Bounded chunks let LLVM vectorize the independent lanes without unsafe
    // intrinsics, target-specific flags, FMA, or changing the reduction order.
    for (a, b) in left.by_ref().zip(right.by_ref()) {
        accumulate_lanes(&mut s, a, b);
    }
    let mut sum = sum_lanes(s);
    for (&a, &b) in left.remainder().iter().zip(right.remainder()) {
        sum += a * b;
    }
    sum
}
#[inline]
fn lane_dot_tile(weights: &[f32], inputs: &[f32], tokens: usize) -> [f32; TOKEN_TILE] {
    match tokens {
        1 => lane_dot_tile_n::<1>(weights, inputs),
        2 => lane_dot_tile_n::<2>(weights, inputs),
        3 => lane_dot_tile_n::<3>(weights, inputs),
        4 => lane_dot_tile_n::<4>(weights, inputs),
        _ => unreachable!("token tiles contain one to four rows"),
    }
}

#[inline(always)]
fn accumulate_lanes(s: &mut [f32; 8], a: &[f32], b: &[f32]) {
    for lane in 0..8 {
        s[lane] += a[lane] * b[lane];
    }
}

#[inline(always)]
fn sum_lanes(s: [f32; 8]) -> f32 {
    (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7])
}

#[inline]
fn lane_dot_tile_n<const N: usize>(weights: &[f32], inputs: &[f32]) -> [f32; TOKEN_TILE] {
    let width = weights.len();
    let mut lanes = [[0f32; 8]; TOKEN_TILE];
    let row = |token| {
        if token < N { &inputs[token * width..(token + 1) * width] } else { &[] }
    };
    let mut x0 = row(0).chunks_exact(8);
    let mut x1 = row(1).chunks_exact(8);
    let mut x2 = row(2).chunks_exact(8);
    let mut x3 = row(3).chunks_exact(8);
    for w in weights.chunks_exact(8) {
        accumulate_lanes(&mut lanes[0], w, x0.next().expect("validated input row"));
        if N > 1 { accumulate_lanes(&mut lanes[1], w, x1.next().expect("validated input row")); }
        if N > 2 { accumulate_lanes(&mut lanes[2], w, x2.next().expect("validated input row")); }
        if N > 3 { accumulate_lanes(&mut lanes[3], w, x3.next().expect("validated input row")); }
    }
    let mut sums = [0f32; TOKEN_TILE];
    for token in 0..N {
        sums[token] = sum_lanes(lanes[token]);
        for (&w, &x) in weights.chunks_exact(8).remainder().iter()
            .zip(&row(token)[width / 8 * 8..]) {
            sums[token] += w * x;
        }
    }
    sums
}
#[inline]
fn validate_gemv(weights: MatrixRef<'_>, input: &[f32], output: &[f32]) -> Result<()> {
    if input.len() != weights.cols() {
        return Err(Error::InvalidTensor(format!(
            "GEMV input length is {}, expected {}",
            input.len(),
            weights.cols()
        )));
    }
    if output.len() != weights.rows() {
        return Err(Error::InvalidTensor(format!(
            "GEMV output length is {}, expected {}",
            output.len(),
            weights.rows()
        )));
    }
    Ok(())
}
fn validate_gemm(input: MatrixRef<'_>, weights: MatrixRef<'_>, output: &[f32]) -> Result<()> {
    if input.cols() != weights.cols() {
        return Err(Error::InvalidTensor(format!(
            "GEMM inner dimensions differ: input has {}, weights have {}",
            input.cols(),
            weights.cols()
        )));
    }
    let expected = input.rows().checked_mul(weights.rows()).ok_or_else(|| {
        Error::InvalidTensor("GEMM output dimensions overflow addressable storage".into())
    })?;
    if output.len() != expected {
        return Err(Error::InvalidTensor(format!(
            "GEMM output length is {}, expected {expected}",
            output.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    // Frozen pre-optimization lane order, also used for matched kernel timing.
    #[inline(never)]
    fn legacy_dot(lhs: &[f32], rhs: &[f32]) -> f32 {
        let mut s = [0f32; 8];
        for i in 0..lhs.len() / 8 {
            let o = i * 8;
            s[0] += lhs[o] * rhs[o];
            s[1] += lhs[o + 1] * rhs[o + 1];
            s[2] += lhs[o + 2] * rhs[o + 2];
            s[3] += lhs[o + 3] * rhs[o + 3];
            s[4] += lhs[o + 4] * rhs[o + 4];
            s[5] += lhs[o + 5] * rhs[o + 5];
            s[6] += lhs[o + 6] * rhs[o + 6];
            s[7] += lhs[o + 7] * rhs[o + 7];
        }
        let mut sum = sum_lanes(s);
        for i in lhs.len() / 8 * 8..lhs.len() { sum += lhs[i] * rhs[i]; }
        sum
    }
    #[inline(never)]
    fn legacy_tile(weights: &[f32], inputs: &[f32], tokens: usize) -> [f32; TOKEN_TILE] {
        let width = weights.len();
        let mut lanes = [[0f32; 8]; TOKEN_TILE];
        for chunk in 0..width / 8 {
            let o = chunk * 8;
            for token in 0..tokens {
                let x = &inputs[token * width..];
                for lane in 0..8 { lanes[token][lane] += weights[o + lane] * x[o + lane]; }
            }
        }
        let mut sums = [0f32; TOKEN_TILE];
        for token in 0..tokens {
            sums[token] = sum_lanes(lanes[token]);
            for i in width / 8 * 8..width { sums[token] += weights[i] * inputs[token * width + i]; }
        }
        sums
    }
    fn random_values(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n).map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            // Mixed magnitudes and signs exercise cancellation without overflow.
            ((state >> 8) as f32 / 16777216.0 - 0.5) * [1., 64., 0.015625][i % 3]
        }).collect()
    }
    fn pool(n: usize) -> ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    }
    #[test]
    fn awkward_tiled_gemm_is_close() {
        // 13 tokens, 259 input lanes, and 1025 output rows force the tiled
        // branch for both pools, with tails along all three axes.
        let x: Vec<_> = (0..13 * 259).map(|i| (i as f32 * 0.013).sin()).collect();
        let w: Vec<_> = (0..1025 * 259).map(|i| (i as f32 * 0.007).cos()).collect();
        let i = MatrixRef::new(&x, 13, 259).unwrap();
        let m = MatrixRef::new(&w, 1025, 259).unwrap();
        for threads in [1, 3] {
            let (mut e, mut a) = (vec![0.; 13 * 1025], vec![0.; 13 * 1025]);
            scalar::gemm(i, m, &mut e).unwrap();
            gemm(&pool(threads), true, i, m, &mut a).unwrap();
            for (x, y) in a.iter().zip(e) {
                assert!((x - y).abs() <= 2e-4 + 2e-5 * y.abs())
            }
        }
    }
    #[test]
    fn threaded_gemm_preserves_scalar_reduction_order_with_awkward_tails() {
        let x: Vec<_> = (0..5 * 259).map(|i| (i as f32 * 0.013).sin()).collect();
        let w: Vec<_> = (0..1025 * 259).map(|i| (i as f32 * 0.007).cos()).collect();
        let i = MatrixRef::new(&x, 5, 259).unwrap();
        let m = MatrixRef::new(&w, 1025, 259).unwrap();
        let (mut expected, mut actual) = (vec![0.; 5 * 1025], vec![0.; 5 * 1025]);
        scalar::gemm(i, m, &mut expected).unwrap();
        gemm(&pool(3), false, i, m, &mut actual).unwrap();
        assert_eq!(actual, expected);
    }
    #[test]
    fn exact_mode_is_exact() {
        let x: Vec<_> = (0..257).map(|i| (i as f32 * 0.013).sin()).collect();
        let w: Vec<_> = (0..1025 * 257).map(|i| (i as f32 * 0.007).cos()).collect();
        let m = MatrixRef::new(&w, 1025, 257).unwrap();
        let (mut e, mut a) = (vec![0.; 1025], vec![0.; 1025]);
        scalar::gemv(m, &x, &mut e).unwrap();
        gemv(&pool(2), false, m, &x, &mut a).unwrap();
        assert_eq!(a, e)
    }
    #[test]
    fn lane_tails_match_with_one_and_many_workers() {
        for threads in [1, 3] {
            for width in [1, 7, 8, 9, 15, 17] {
                let x: Vec<_> = (0..width).map(|i| i as f32 - 3.).collect();
                let w: Vec<_> = (0..11 * width).map(|i| (i as f32 * 0.1).sin()).collect();
                let m = MatrixRef::new(&w, 11, width).unwrap();
                let (mut e, mut a) = (vec![0.; 11], vec![0.; 11]);
                scalar::gemv(m, &x, &mut e).unwrap();
                gemv(&pool(threads), true, m, &x, &mut a).unwrap();
                for (x, y) in a.iter().zip(e) {
                    assert!((x - y).abs() < 1e-5)
                }
            }
        }
    }
    #[test]
    fn malformed_shapes_do_not_mutate_output() {
        let weights = MatrixRef::new(&[1., 2., 3., 4.], 2, 2).unwrap();
        let mut out = [9., 8.];
        assert!(gemv(&pool(2), true, weights, &[1.], &mut out).is_err());
        assert_eq!(out, [9., 8.]);
        let input = MatrixRef::new(&[1., 2., 3.], 1, 3).unwrap();
        assert!(gemm(&pool(2), true, input, weights, &mut out).is_err());
        assert_eq!(out, [9., 8.]);
        let valid_input = MatrixRef::new(&[1., 2., 3., 4.], 2, 2).unwrap();
        for threads in [1, 4, 8] {
            let p = pool(threads);
            for optimized in [false, true] {
                assert!(gemv(&p, optimized, weights, &[1., 2.], &mut out[..1]).is_err());
                assert_eq!(out, [9., 8.]);
                assert!(gemm(&p, optimized, valid_input, weights, &mut out).is_err());
                assert_eq!(out, [9., 8.]);
            }
        }
    }
    #[test]
    fn vectorized_lanes_are_bit_identical_including_cancellation_and_tails() {
        for width in [1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 259, 1024, 1025, 3072, 3073] {
            let w = random_values(width, 57);
            for tokens in 1..=4 {
                let x = random_values(tokens * width, 13);
                let actual = lane_dot_tile(&w, &x, tokens);
                let expected = legacy_tile(&w, &x, tokens);
                for token in 0..tokens {
                    assert_eq!(actual[token].to_bits(), expected[token].to_bits(), "width {width}, token {token}");
                    assert_eq!(lane_dot(&w, &x[token * width..(token + 1) * width]).to_bits(),
                        legacy_dot(&w, &x[token * width..(token + 1) * width]).to_bits());
                }
            }
        }
    }
    #[test]
    fn optimized_gemm_matches_frozen_lanes_for_one_four_eight_workers() {
        let width = 259;
        let rows = 1025;
        let w = random_values(rows * width, 72);
        let weights = MatrixRef::new(&w, rows, width).unwrap();
        for threads in [1, 4, 8] {
            let p = pool(threads);
            for tokens in [1, 2, 3, 4, 5, 7, 8, 9] {
                let x = random_values(tokens * width, 42);
                let input = MatrixRef::new(&x, tokens, width).unwrap();
                let mut out = vec![f32::NAN; rows * tokens];
                gemm(&p, true, input, weights, &mut out).unwrap();
                for (token, row) in out.chunks_exact(rows).enumerate() {
                    for (index, value) in row.iter().enumerate() {
                        assert_eq!(value.to_bits(), legacy_dot(&w[index * width..(index + 1) * width],
                            &x[token * width..(token + 1) * width]).to_bits());
                    }
                }
            }
        }
    }
    #[test]
    fn parallel_attention_is_exact_at_causal_gqa_and_context_tails() {
        for (query_len, kv_len, dim) in [(1, 1, 1), (1, 63, 7), (2, 64, 70),
            (7, 65, 70), (8, 128, 128), (1, 512, 128), (1, 2048, 128), (64, 512, 70)] {
            let q = random_values(query_len * 16 * dim, 12);
            let k = random_values(kv_len * 8 * dim, 17);
            let v = random_values(kv_len * 8 * dim, 22);
            let mut expected = vec![0.; q.len()];
            let mut workspace = vec![0.; kv_len * ATTENTION_WORKSPACES];
            scalar::causal_gqa(&q, &k, &v, query_len, kv_len, 16, 8, dim,
                kv_len - query_len, &mut workspace, &mut expected).unwrap();
            for threads in [1, 4, 8] {
                let mut actual = vec![f32::NAN; q.len()];
                causal_gqa(&pool(threads), &q, &k, &v, query_len, kv_len, 16, 8,
                    dim, kv_len - query_len, &mut workspace, &mut actual).unwrap();
                assert_eq!(actual, expected, "threads {threads}, queries {query_len}, context {kv_len}, dim {dim}");
            }
        }
    }
    #[test]
    fn attention_validation_does_not_mutate_output_or_scratch() {
        let p = pool(4);
        let mut output = [9.; 4];
        let mut scratch = [8.; 4];
        for (q, heads, start) in [([1., 2., 3., 4.], 3, 0),
            ([1., 2., 3., 4.], 2, usize::MAX), ([1., f32::NAN, 3., 4.], 2, 0)] {
            assert!(causal_gqa(&p, &q, &[1.; 4], &[1.; 4], 1, 2, heads,
                1, 2, start, &mut scratch, &mut output).is_err());
            assert_eq!(output, [9.; 4]);
            assert_eq!(scratch, [8.; 4]);
        }
        assert!(causal_gqa(&p, &[1.; 4], &[1.; 4], &[1.; 4], 1, 2, 2,
            1, 2, 0, &mut scratch[..1], &mut output).is_err());
        assert_eq!(output, [9.; 4]);
        assert_eq!(scratch, [8.; 4]);
    }

    #[test]
    #[ignore = "explicit matched release CPU kernel benchmark"]
    fn matched_cpu_kernel_benchmark() {
        use std::{hint::black_box, time::Instant};
        fn time(mut f: impl FnMut(), repeats: usize) -> f64 {
            for _ in 0..3 { f(); }
            let start = Instant::now();
            for _ in 0..repeats { f(); }
            start.elapsed().as_secs_f64() * 1000. / repeats as f64
        }
        for width in [1024, 3072] {
            let w = random_values(1024 * width, 55);
            let x = random_values(4 * width, 11);
            for round in 0..3 {
                let legacy = time(|| { for row in w.chunks_exact(width) {
                    black_box(legacy_dot(black_box(row), black_box(&x[..width])));
                } }, 50);
                let simd = time(|| { for row in w.chunks_exact(width) {
                    black_box(lane_dot(black_box(row), black_box(&x[..width])));
                } }, 50);
                let old_tile = time(|| { for row in w.chunks_exact(width) {
                    black_box(legacy_tile(black_box(row), black_box(&x), 4));
                } }, 10);
                let tile = time(|| { for row in w.chunks_exact(width) {
                    black_box(lane_dot_tile(black_box(row), black_box(&x), 4));
                } }, 10);
                println!("projection round={round} rows=1024 width={width} old_dot_ms={legacy:.4} simd_dot_ms={simd:.4} old_tile4_ms={old_tile:.4} simd_tile4_ms={tile:.4}");
            }
        }
        let p = pool(4);
        for (queries, context) in [(1, 64), (1, 512), (1, 2048), (64, 512)] {
            let (heads, kv_heads, dim) = (16, 8, 128);
            let q = random_values(queries * heads * dim, 3);
            let k = random_values(context * kv_heads * dim, 4);
            let v = random_values(context * kv_heads * dim, 5);
            let mut scores = vec![0.; context * ATTENTION_WORKSPACES];
            let mut output = vec![0.; q.len()];
            for round in 0..3 {
                let scalar = time(|| { scalar::causal_gqa(black_box(&q), &k, &v, queries,
                    context, heads, kv_heads, dim, context - queries, &mut scores, &mut output).unwrap();
                    black_box(&output); }, 10);
                let parallel = time(|| { causal_gqa(&p, black_box(&q), &k, &v, queries,
                    context, heads, kv_heads, dim, context - queries, &mut scores, &mut output).unwrap();
                    black_box(&output); }, 10);
                println!("attention round={round} queries={queries} context={context} scalar_ms={scalar:.4} threaded4_ms={parallel:.4}");
            }
        }
    }
}
