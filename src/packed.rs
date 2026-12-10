//! Byte layouts for Vulkan weight buffers. All multi-byte fields are little endian.

use crate::engine::WeightRepresentation;
use crate::error::{Error, Result};

const BLOCK: usize = 32;

/// Storage size for a flattened tensor, including any final block padding.
pub(crate) fn encoded_bytes(
    elements: usize,
    representation: WeightRepresentation,
) -> Result<usize> {
    let size = match representation {
        WeightRepresentation::F32 => elements.checked_mul(4),
        WeightRepresentation::PackedBf16 => elements
            .checked_add(1)
            .map(|n| n / 2)
            .and_then(|n| n.checked_mul(4)),
        WeightRepresentation::Q8 => elements
            .checked_add(BLOCK - 1)
            .map(|n| n / BLOCK)
            .and_then(|n| n.checked_mul(36)),
        WeightRepresentation::Q4 => elements
            .checked_add(BLOCK - 1)
            .map(|n| n / BLOCK)
            .and_then(|n| n.checked_mul(20)),
    };
    size.ok_or_else(|| Error::InvalidTensor("packed weight byte size overflows usize".into()))
}

/// Shader format identifier.
pub(crate) const fn format_id(representation: WeightRepresentation) -> u32 {
    match representation {
        WeightRepresentation::F32 => 0,
        WeightRepresentation::PackedBf16 => 1,
        WeightRepresentation::Q8 => 2,
        WeightRepresentation::Q4 => 3,
    }
}

/// Encode one flattened tensor. Q8 and Q4 quantize each group of 32 values.
pub(crate) fn encode(values: &[f32], representation: WeightRepresentation) -> Result<Vec<u8>> {
    let bytes = encoded_bytes(values.len(), representation)?;
    let mut output = Vec::new();
    output.try_reserve_exact(bytes).map_err(|error| {
        Error::InvalidTensor(format!("cannot allocate packed weight buffer: {error}"))
    })?;
    for (index, &value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::Numeric(format!("weight {index} is not finite")));
        }
    }
    match representation {
        WeightRepresentation::F32 => {
            for &value in values {
                output.extend_from_slice(&value.to_le_bytes());
            }
        }
        WeightRepresentation::PackedBf16 => {
            for pair in values.chunks(2) {
                let mut word = 0u32;
                for (lane, &value) in pair.iter().enumerate() {
                    let packed = half::bf16::from_f32(value);
                    if packed.to_f32().to_bits() != value.to_bits() {
                        return Err(Error::InvalidTensor(format!(
                            "weight value {value} at BF16 pair {} is not exactly representable",
                            output.len() / 4
                        )));
                    }
                    word |= u32::from(packed.to_bits()) << (lane * 16);
                }
                output.extend_from_slice(&word.to_le_bytes());
            }
        }
        WeightRepresentation::Q8 => encode_quantized(values, 127, 8, &mut output),
        WeightRepresentation::Q4 => encode_quantized(values, 7, 4, &mut output),
    }
    debug_assert_eq!(output.len(), bytes);
    Ok(output)
}

fn encode_quantized(values: &[f32], max_code: i32, bits: usize, output: &mut Vec<u8>) {
    for block in values.chunks(BLOCK) {
        let max_abs = block.iter().fold(0.0f32, |max, value| max.max(value.abs()));
        // A tiny, nonzero scale can underflow when divided by the code range.
        // Keep it representable; this sacrifices precision only for subnormals.
        let mut scale = if max_abs == 0.0 {
            0.0
        } else {
            let divided = max_abs / max_code as f32;
            if divided == 0.0 { max_abs } else { divided }
        };
        // A rounded-up scale can make max_code * scale overflow f32 even
        // though every input is finite. Move down one ULP where needed.
        while (scale as f64) * (max_code as f64) > f32::MAX as f64 {
            scale = f32::from_bits(scale.to_bits() - 1);
        }
        output.extend_from_slice(&scale.to_le_bytes());
        for word_index in 0..(BLOCK * bits / 32) {
            let mut word = 0u32;
            for lane in 0..(32 / bits) {
                let index = word_index * (32 / bits) + lane;
                let value = block.get(index).copied().unwrap_or(0.0);
                let quantized = if scale == 0.0 {
                    0
                } else {
                    (value as f64 / scale as f64)
                        .round()
                        .clamp(-(max_code as f64), max_code as f64) as i32
                };
                let code = if bits == 8 {
                    quantized as i8 as u8 as u32
                } else {
                    (quantized + 8) as u32
                };
                word |= code << (lane * bits);
            }
            output.extend_from_slice(&word.to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_and_padding_are_stable() {
        assert_eq!(encode(&[1.0, -2.0, 0.0], WeightRepresentation::F32).unwrap(),
            [1.0f32.to_le_bytes(), (-2.0f32).to_le_bytes(), 0.0f32.to_le_bytes()].concat());
        assert_eq!(encode(&[1.0, -2.0, 0.5], WeightRepresentation::PackedBf16).unwrap(),
            [0x3f80u16.to_le_bytes(), 0xc000u16.to_le_bytes(), 0x3f00u16.to_le_bytes(), 0u16.to_le_bytes()].concat());
        assert!(encode(&[1.0001], WeightRepresentation::PackedBf16).is_err());
        assert_eq!(encoded_bytes(33, WeightRepresentation::Q8).unwrap(), 72);
        assert_eq!(encoded_bytes(33, WeightRepresentation::Q4).unwrap(), 40);
        assert_eq!(encoded_bytes(3, WeightRepresentation::PackedBf16).unwrap(), 8);
        assert!(encoded_bytes(usize::MAX, WeightRepresentation::Q4).is_err());
    }

    #[test]
    fn quantized_codes_and_reconstruction() {
        for (representation, bits, max_code) in [(WeightRepresentation::Q8, 8, 127.0), (WeightRepresentation::Q4, 4, 7.0)] {
            let values = [1.0f32, -1.0, 0.0, 0.4, -0.6];
            let encoded = encode(&values, representation).unwrap();
            let scale = f32::from_le_bytes(encoded[0..4].try_into().unwrap());
            assert_eq!(scale, 1.0 / max_code);
            let first = u32::from_le_bytes(encoded[4..8].try_into().unwrap());
            let mask = (1u32 << bits) - 1;
            let decode = |index: usize| {
                let word_start = 4 + (index * bits / 32) * 4;
                let word = u32::from_le_bytes(encoded[word_start..word_start + 4].try_into().unwrap());
                let code = ((word >> (index * bits % 32)) & mask) as i32;
                let signed = if bits == 8 { code as u8 as i8 as i32 } else { code - 8 };
                signed as f32 * scale
            };
            assert_eq!(first & mask, if bits == 8 { 127 } else { 15 });
            assert_eq!((first >> bits) & mask, if bits == 8 { 129 } else { 1 });
            for (index, &expected) in values.iter().enumerate() {
                assert!((decode(index) - expected).abs() <= scale * 0.51);
            }
            assert_eq!(decode(31), 0.0);
        }
    }

    #[test]
    fn nonfinite_and_subnormal_values() {
        assert!(encode(&[f32::NAN], WeightRepresentation::Q8).is_err());
        assert!(encode(&[f32::INFINITY], WeightRepresentation::F32).is_err());
        let tiny = f32::from_bits(1);
        for representation in [WeightRepresentation::Q8, WeightRepresentation::Q4] {
            let bytes = encode(&[tiny], representation).unwrap();
            let scale = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
            assert!(scale > 0.0);
            let code = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            let signed = if representation == WeightRepresentation::Q8 {
                code as u8 as i8 as i32
            } else {
                (code & 15) as i32 - 8
            };
            assert!((signed as f32 * scale).is_finite());
            let extremes = encode(&[f32::MAX, -f32::MAX], representation).unwrap();
            let scale = f32::from_le_bytes(extremes[0..4].try_into().unwrap());
            let word = u32::from_le_bytes(extremes[4..8].try_into().unwrap());
            let high = if representation == WeightRepresentation::Q8 {
                word as u8 as i8 as i32
            } else {
                (word & 15) as i32 - 8
            };
            let low = if representation == WeightRepresentation::Q8 {
                (word >> 8) as u8 as i8 as i32
            } else {
                ((word >> 4) & 15) as i32 - 8
            };
            assert!((high as f32 * scale).is_finite());
            assert!((low as f32 * scale).is_finite());
        }
    }
}
