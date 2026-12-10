//! Checkpoint scalar dtypes and explicit conversion to the f32 baseline.

use half::{bf16, f16};

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DType {
    Bf16,
    F16,
    F32,
}

impl DType {
    pub(crate) fn from_safetensors_name(name: &str) -> Result<Self> {
        match name {
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            other => Err(Error::Unsupported(format!(
                "safetensors dtype {other} is unsupported"
            ))),
        }
    }

    pub(crate) const fn element_size(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }

    pub(crate) fn convert_le_bytes(self, bytes: &[u8], output: &mut [f32]) -> Result<()> {
        let expected = output
            .len()
            .checked_mul(self.element_size())
            .ok_or_else(|| Error::InvalidTensor("converted byte length overflows usize".into()))?;
        if bytes.len() != expected {
            return Err(Error::InvalidTensor(format!(
                "dtype conversion expected {expected} bytes, got {}",
                bytes.len()
            )));
        }

        match self {
            Self::Bf16 => {
                for (dst, chunk) in output.iter_mut().zip(bytes.chunks_exact(2)) {
                    *dst = bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                }
            }
            Self::F16 => {
                for (dst, chunk) in output.iter_mut().zip(bytes.chunks_exact(2)) {
                    *dst = f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                }
            }
            Self::F32 => {
                for (dst, chunk) in output.iter_mut().zip(bytes.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_bf16_little_endian() {
        let values = [bf16::from_f32(1.5), bf16::from_f32(-2.25)];
        let bytes: Vec<_> = values.iter().flat_map(|value| value.to_bits().to_le_bytes()).collect();
        let mut output = [0.0; 2];
        DType::Bf16.convert_le_bytes(&bytes, &mut output).unwrap();
        assert_eq!(output, [1.5, -2.25]);
    }

    #[test]
    fn rejects_wrong_byte_length_before_writing() {
        let mut output = [7.0; 2];
        assert!(DType::F32.convert_le_bytes(&[0; 4], &mut output).is_err());
        assert_eq!(output, [7.0; 2]);
    }
}
