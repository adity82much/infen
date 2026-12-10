//! A small validating parser for the subset of safetensors used by Infen.
//!
//! Offsets in a safetensors header are relative to the byte immediately after
//! the JSON header. This parser validates the entire inventory before exposing
//! any tensor data.

use std::collections::{BTreeMap, HashMap};

use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::dtype::DType;
use crate::error::{Error, Result};

const PREFIX_BYTES: usize = 8;
const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TensorInfo {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    data_start: usize,
    data_end: usize,
}

impl TensorInfo {
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn dtype(&self) -> DType {
        self.dtype
    }

    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub(crate) fn element_count(&self) -> usize {
        // Checked while parsing.
        self.shape.iter().product()
    }

    pub(crate) fn byte_len(&self) -> usize {
        self.data_end - self.data_start
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct TensorView<'a> {
    info: &'a TensorInfo,
    bytes: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub(crate) fn info(&self) -> &'a TensorInfo {
        self.info
    }

    pub(crate) fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub(crate) fn write_f32(&self, output: &mut [f32]) -> Result<()> {
        if output.len() != self.info.element_count() {
            return Err(Error::InvalidTensor(format!(
                "tensor {} has {} elements but output has {}",
                self.info.name,
                self.info.element_count(),
                output.len()
            )));
        }
        self.info.dtype.convert_le_bytes(self.bytes, output)
    }
}

#[derive(Debug)]
pub(crate) struct SafeTensors<'a> {
    // Each view retains its own validated shard slice. Merging inventories does
    // not copy payloads or require a self-referential owned allocation.
    tensors: BTreeMap<String, (TensorInfo, &'a [u8])>,
}

impl<'a> SafeTensors<'a> {
    pub(crate) fn parse(file: &'a [u8]) -> Result<Self> {
        if file.len() < PREFIX_BYTES {
            return Err(Error::InvalidTensor(
                "safetensors file is shorter than its 8-byte prefix".into(),
            ));
        }
        let header_len_u64 = u64::from_le_bytes(file[..PREFIX_BYTES].try_into().unwrap());
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| Error::InvalidTensor("header length does not fit usize".into()))?;
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(Error::InvalidTensor(format!(
                "safetensors header length {header_len} is outside 1..={MAX_HEADER_BYTES}"
            )));
        }
        let data_start = PREFIX_BYTES
            .checked_add(header_len)
            .ok_or_else(|| Error::InvalidTensor("header end overflows usize".into()))?;
        let header = file
            .get(PREFIX_BYTES..data_start)
            .ok_or_else(|| Error::InvalidTensor("truncated safetensors header".into()))?;
        let raw: UniqueObject = serde_json::from_slice(header).map_err(|error| {
            Error::InvalidTensor(format!("invalid safetensors header: {error}"))
        })?;
        let data = &file[data_start..];

        let mut tensors = BTreeMap::new();
        let mut ranges = Vec::new();
        for (name, value) in raw.0 {
            if name == "__metadata__" {
                validate_metadata(value)?;
                continue;
            }
            if name.is_empty() {
                return Err(Error::InvalidTensor("tensor name must not be empty".into()));
            }
            let raw_tensor: RawTensor = serde_json::from_value(value).map_err(|error| {
                Error::InvalidTensor(format!("invalid descriptor for tensor {name}: {error}"))
            })?;
            let dtype = DType::from_safetensors_name(&raw_tensor.dtype)?;
            let [start, end] = raw_tensor.data_offsets;
            if start > end || end > data.len() {
                return Err(Error::InvalidTensor(format!(
                    "tensor {name} has out-of-range offsets [{start}, {end}) for {} data bytes",
                    data.len()
                )));
            }
            let elements = checked_element_count(&name, &raw_tensor.shape)?;
            let expected_bytes = elements.checked_mul(dtype.element_size()).ok_or_else(|| {
                Error::InvalidTensor(format!("tensor {name} byte length overflows usize"))
            })?;
            if end - start != expected_bytes {
                return Err(Error::InvalidTensor(format!(
                    "tensor {name} shape/dtype requires {expected_bytes} bytes, offsets cover {}",
                    end - start
                )));
            }

            ranges.push((start, end, name.clone()));
            tensors.insert(
                name.clone(),
                (
                    TensorInfo {
                        name,
                        dtype,
                        shape: raw_tensor.shape,
                        data_start: start,
                        data_end: end,
                    },
                    &data[start..end],
                ),
            );
        }
        if tensors.is_empty() {
            return Err(Error::InvalidTensor(
                "checkpoint contains no tensors".into(),
            ));
        }

        ranges.sort_unstable_by_key(|range| (range.0, range.1));
        let mut cursor = 0;
        for (start, end, name) in ranges {
            if start != cursor {
                let issue = if start < cursor {
                    "overlaps a prior tensor"
                } else {
                    "leaves a data hole"
                };
                return Err(Error::InvalidTensor(format!(
                    "tensor {name} begins at {start}, expected {cursor}; it {issue}"
                )));
            }
            cursor = end;
        }
        if cursor != data.len() {
            return Err(Error::InvalidTensor(format!(
                "checkpoint has {} trailing unclaimed data bytes",
                data.len() - cursor
            )));
        }

        Ok(Self { tensors })
    }

    pub(crate) fn merge(shards: Vec<Self>) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        for shard in shards {
            for (name, view) in shard.tensors {
                if tensors.insert(name.clone(), view).is_some() {
                    return Err(Error::InvalidTensor(format!(
                        "tensor {name} occurs in multiple safetensors shards"
                    )));
                }
            }
        }
        if tensors.is_empty() {
            return Err(Error::InvalidTensor(
                "checkpoint contains no tensors".into(),
            ));
        }
        Ok(Self { tensors })
    }

    pub(crate) fn len(&self) -> usize {
        self.tensors.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub(crate) fn inventory(&self) -> impl ExactSizeIterator<Item = &TensorInfo> {
        self.tensors.values().map(|(info, _)| info)
    }

    pub(crate) fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let (info, bytes) = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::InvalidTensor(format!("missing tensor {name}")))?;
        Ok(TensorView { info, bytes })
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTensor {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn checked_element_count(name: &str, shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1_usize, |total, &dimension| {
        total.checked_mul(dimension).ok_or_else(|| {
            Error::InvalidTensor(format!("tensor {name} element count overflows usize"))
        })
    })
}

fn validate_metadata(value: serde_json::Value) -> Result<()> {
    serde_json::from_value::<HashMap<String, String>>(value)
        .map(|_| ())
        .map_err(|error| Error::InvalidTensor(format!("invalid __metadata__: {error}")))
}

struct UniqueObject(BTreeMap<String, serde_json::Value>);

impl<'de> Deserialize<'de> for UniqueObject {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct UniqueObjectVisitor;

        impl<'de> Visitor<'de> for UniqueObjectVisitor {
            type Value = UniqueObject;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a safetensors JSON object with unique keys")
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut values = BTreeMap::new();
                while let Some((name, value)) = map.next_entry::<String, serde_json::Value>()? {
                    if values.insert(name.clone(), value).is_some() {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate top-level key {name}"
                        )));
                    }
                }
                Ok(UniqueObject(values))
            }
        }

        deserializer.deserialize_map(UniqueObjectVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(header: &str, data: &[u8]) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(&(header.len() as u64).to_le_bytes());
        file.extend_from_slice(header.as_bytes());
        file.extend_from_slice(data);
        file
    }

    #[test]
    fn parses_and_converts_valid_inventory() {
        let header = r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"__metadata__":{"format":"pt"}}"#;
        let bytes = [0x80, 0x3f, 0x00, 0xc0];
        let file = file(header, &bytes);
        let checkpoint = SafeTensors::parse(&file).unwrap();
        assert_eq!(checkpoint.len(), 1);
        let tensor = checkpoint.tensor("a").unwrap();
        assert_eq!(tensor.info().shape(), &[2]);
        let mut values = [0.0; 2];
        tensor.write_f32(&mut values).unwrap();
        assert_eq!(values, [1.0, -2.0]);
    }

    #[test]
    fn rejects_duplicate_names() {
        let header = r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        assert!(SafeTensors::parse(&file(header, &[0, 0])).is_err());
    }

    #[test]
    fn rejects_overlap_holes_and_trailing_bytes() {
        let overlap = r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"dtype":"BF16","shape":[1],"data_offsets":[1,3]}}"#;
        assert!(SafeTensors::parse(&file(overlap, &[0; 3])).is_err());
        let hole = r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[1,3]}}"#;
        assert!(SafeTensors::parse(&file(hole, &[0; 3])).is_err());
        let trailing = r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        assert!(SafeTensors::parse(&file(trailing, &[0; 3])).is_err());
    }

    #[test]
    fn rejects_shape_byte_mismatch_before_exposing_data() {
        let header = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#;
        assert!(SafeTensors::parse(&file(header, &[0; 4])).is_err());
    }

    #[test]
    fn rejects_truncated_prefix_and_header() {
        assert!(SafeTensors::parse(&[0; 7]).is_err());
        let mut truncated = 10_u64.to_le_bytes().to_vec();
        truncated.extend_from_slice(b"{}");
        assert!(SafeTensors::parse(&truncated).is_err());
    }

    #[test]
    fn merged_views_keep_their_shard_data_and_reject_duplicate_names() {
        let first = file(
            r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
            &[0x80, 0x3f],
        );
        let second = file(
            r#"{"b":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#,
            &[0x00, 0xc0],
        );
        let merged = SafeTensors::merge(vec![
            SafeTensors::parse(&first).unwrap(),
            SafeTensors::parse(&second).unwrap(),
        ])
        .unwrap();
        assert_eq!(merged.len(), 2);
        let mut value = [0.0];
        merged.tensor("a").unwrap().write_f32(&mut value).unwrap();
        assert_eq!(value, [1.0]);
        merged.tensor("b").unwrap().write_f32(&mut value).unwrap();
        assert_eq!(value, [-2.0]);
        assert!(
            SafeTensors::merge(vec![
                SafeTensors::parse(&first).unwrap(),
                SafeTensors::parse(&first).unwrap()
            ])
            .is_err()
        );
    }
}
