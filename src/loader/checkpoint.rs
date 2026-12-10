//! Validated single-file or indexed sharded checkpoints; no payload merging.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path};

use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use super::safetensors::SafeTensors;
use crate::error::{Error, Result};

/// Own checkpoint bytes separately from the borrowed validated tensor views.
pub(crate) struct CheckpointFiles {
    files: Vec<(String, Vec<u8>)>,
    index: Option<Index>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    #[serde(default)]
    metadata: Metadata,
    #[serde(deserialize_with = "unique_weight_map")]
    weight_map: BTreeMap<String, String>,
}

#[derive(Default, Deserialize)]
struct Metadata {
    total_size: Option<u64>,
}

impl CheckpointFiles {
    /// Preserve the original single-file path when both representations exist.
    pub(crate) fn load(directory: &Path) -> Result<Self> {
        let single = directory.join("model.safetensors");
        if single
            .try_exists()
            .map_err(|source| io_error(&single, source))?
        {
            return Ok(Self {
                files: vec![("model.safetensors".into(), read(&single)?)],
                index: None,
            });
        }
        let index_path = directory.join("model.safetensors.index.json");
        let index: Index = serde_json::from_slice(&read(&index_path)?).map_err(|error| {
            Error::InvalidTensor(format!(
                "invalid checkpoint index at {}: {error}",
                index_path.display()
            ))
        })?;
        if index.weight_map.is_empty() {
            return Err(Error::InvalidTensor(
                "checkpoint index has an empty weight_map".into(),
            ));
        }
        let mut names = BTreeSet::new();
        for (tensor, filename) in &index.weight_map {
            if tensor.is_empty() {
                return Err(Error::InvalidTensor(
                    "index tensor name must not be empty".into(),
                ));
            }
            validate_filename(filename)?;
            names.insert(filename.clone());
        }
        let root = directory
            .canonicalize()
            .map_err(|source| io_error(directory, source))?;
        let mut paths = Vec::new();
        for name in names {
            let path = root.join(&name);
            let canonical = path
                .canonicalize()
                .map_err(|source| io_error(&path, source))?;
            if canonical.parent() != Some(root.as_path()) {
                return Err(Error::InvalidTensor(format!(
                    "checkpoint shard {name} resolves outside its model directory"
                )));
            }
            paths.push((name, canonical));
        }
        // Shards are independent files; reading them concurrently overlaps I/O.
        let files = std::thread::scope(|scope| {
            let reads: Vec<_> = paths.iter().map(|(_, path)| scope.spawn(move || read(path))).collect();
            paths.iter().zip(reads).map(|((name, _), handle)| {
                Ok((name.clone(), handle.join().expect("checkpoint reader thread panicked")?))
            }).collect::<Result<Vec<_>>>()
        })?;
        Ok(Self {
            files,
            index: Some(index),
        })
    }

    /// Check the exact index/file inventory before model materialization.
    pub(crate) fn parse(&self) -> Result<SafeTensors<'_>> {
        let mut shards = Vec::new();
        let mut seen = BTreeSet::new();
        let mut total_size = 0_u64;
        for (filename, bytes) in &self.files {
            let shard = SafeTensors::parse(bytes).map_err(|error| {
                Error::InvalidTensor(format!("checkpoint file {filename}: {error}"))
            })?;
            if let Some(index) = &self.index {
                for tensor in shard.inventory() {
                    if !seen.insert(tensor.name().to_owned()) {
                        return Err(Error::InvalidTensor(format!(
                            "tensor {} occurs in multiple checkpoint shards",
                            tensor.name()
                        )));
                    }
                    match index.weight_map.get(tensor.name()) {
                        Some(owner) if owner == filename => {}
                        Some(owner) => {
                            return Err(Error::InvalidTensor(format!(
                                "tensor {} is in {filename}, but the index maps it to {owner}",
                                tensor.name()
                            )));
                        }
                        None => {
                            return Err(Error::InvalidTensor(format!(
                                "unindexed tensor {} in {filename}",
                                tensor.name()
                            )));
                        }
                    }
                    total_size = total_size
                        .checked_add(tensor.byte_len() as u64)
                        .ok_or_else(|| {
                            Error::InvalidTensor("checkpoint total_size overflows u64".into())
                        })?;
                }
            }
            shards.push(shard);
        }
        if let Some(index) = &self.index {
            for name in index.weight_map.keys() {
                if !seen.contains(name) {
                    return Err(Error::InvalidTensor(format!(
                        "indexed tensor {name} is missing from its checkpoint shard"
                    )));
                }
            }
            if let Some(expected) = index.metadata.total_size {
                if expected != total_size {
                    return Err(Error::InvalidTensor(format!(
                        "checkpoint index total_size is {expected}, but shard tensors contain {total_size} bytes"
                    )));
                }
            }
        }
        SafeTensors::merge(shards)
    }
}

fn validate_filename(name: &str) -> Result<()> {
    let mut components = Path::new(name).components();
    if name.is_empty()
        || name.contains(['/', '\\', ':'])
        || !name.ends_with(".safetensors")
        || !matches!(components.next(), Some(Component::Normal(_)))
        || components.next().is_some()
    {
        return Err(Error::InvalidTensor(format!(
            "unsafe checkpoint shard filename {name:?}; expected a local .safetensors filename"
        )));
    }
    Ok(())
}

fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(|source| io_error(path, source))
}

fn io_error(path: &Path, source: std::io::Error) -> Error {
    Error::Io {
        context: format!("reading model checkpoint at {}", path.display()),
        source,
    }
}

fn unique_weight_map<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct UniqueMap;
    impl<'de> Visitor<'de> for UniqueMap {
        type Value = BTreeMap<String, String>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a weight_map with unique tensor names and string filenames")
        }
        fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut values = BTreeMap::new();
            while let Some((name, filename)) = map.next_entry::<String, String>()? {
                if values.insert(name.clone(), filename).is_some() {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate index tensor name {name}"
                    )));
                }
            }
            Ok(values)
        }
    }
    deserializer.deserialize_map(UniqueMap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct TestDirectory(std::path::PathBuf);
    impl TestDirectory {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "infen-shard-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn write(&self, name: &str, bytes: &[u8]) {
            fs::write(self.0.join(name), bytes).unwrap();
        }
        fn index(&self, map: serde_json::Value, size: u64) {
            self.write(
                "model.safetensors.index.json",
                serde_json::to_string(
                    &serde_json::json!({"metadata":{"total_size":size}, "weight_map":map}),
                )
                .unwrap()
                .as_bytes(),
            );
        }
    }
    impl Drop for TestDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn tensor(name: &str, value: u16) -> Vec<u8> {
        let header = serde_json::to_vec(
            &serde_json::json!({name: {"dtype":"BF16", "shape":[1], "data_offsets":[0,2]}}),
        )
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&value.to_le_bytes());
        bytes
    }

    #[test]
    fn preserves_single_file_and_prefers_it_over_an_index() {
        let dir = TestDirectory::new();
        dir.write("model.safetensors", &tensor("a", 0x3f80));
        dir.write("model.safetensors.index.json", b"not JSON");
        let files = CheckpointFiles::load(&dir.0).unwrap();
        let parsed = files.parse().unwrap();
        let mut value = [0.0];
        parsed.tensor("a").unwrap().write_f32(&mut value).unwrap();
        assert_eq!(value, [1.0]);
    }

    #[test]
    fn loads_two_shards_and_checks_every_index_entry() {
        let dir = TestDirectory::new();
        dir.write("first.safetensors", &tensor("a", 0x3f80));
        dir.write("second.safetensors", &tensor("b", 0xc000));
        dir.index(
            serde_json::json!({"a":"first.safetensors","b":"second.safetensors"}),
            4,
        );
        let files = CheckpointFiles::load(&dir.0).unwrap();
        let parsed = files.parse().unwrap();
        assert_eq!(
            parsed.inventory().map(|t| t.name()).collect::<Vec<_>>(),
            ["a", "b"]
        );
        let mut value = [0.0];
        parsed.tensor("b").unwrap().write_f32(&mut value).unwrap();
        assert_eq!(value, [-2.0]);
    }

    #[test]
    fn rejects_missing_unindexed_misplaced_and_duplicate_tensors() {
        for map in [
            serde_json::json!({"a":"first.safetensors","b":"second.safetensors","missing":"first.safetensors"}),
            serde_json::json!({"a":"first.safetensors"}),
            serde_json::json!({"a":"second.safetensors","b":"first.safetensors"}),
        ] {
            let files = CheckpointFiles {
                files: vec![
                    ("first.safetensors".into(), tensor("a", 0)),
                    ("second.safetensors".into(), tensor("b", 0)),
                ],
                index: Some(serde_json::from_value(serde_json::json!({"weight_map":map})).unwrap()),
            };
            assert!(files.parse().is_err());
        }
        let files = CheckpointFiles {
            files: vec![
                ("first.safetensors".into(), tensor("a", 0)),
                ("second.safetensors".into(), tensor("a", 0)),
            ],
            index: Some(
                serde_json::from_value(serde_json::json!({"weight_map":{"a":"first.safetensors"}}))
                    .unwrap(),
            ),
        };
        assert!(files.parse().unwrap_err().to_string().contains("multiple"));
    }

    #[test]
    fn rejects_bad_total_size_and_missing_files() {
        let dir = TestDirectory::new();
        dir.write("first.safetensors", &tensor("a", 0));
        dir.index(serde_json::json!({"a":"first.safetensors"}), 3);
        assert!(
            CheckpointFiles::load(&dir.0)
                .unwrap()
                .parse()
                .unwrap_err()
                .to_string()
                .contains("total_size")
        );
        dir.index(serde_json::json!({"a":"missing.safetensors"}), 2);
        let error = CheckpointFiles::load(&dir.0).err().unwrap().to_string();
        assert!(error.contains("missing.safetensors"));
    }

    #[test]
    fn rejects_duplicate_index_keys_empty_maps_and_unsafe_paths() {
        let dir = TestDirectory::new();
        dir.write(
            "model.safetensors.index.json",
            br#"{"weight_map":{"a":"x.safetensors","a":"y.safetensors"}}"#,
        );
        assert!(
            CheckpointFiles::load(&dir.0)
                .err()
                .unwrap()
                .to_string()
                .contains("duplicate")
        );
        dir.index(serde_json::json!({}), 0);
        assert!(CheckpointFiles::load(&dir.0).is_err());
        for name in [
            "../escape.safetensors",
            "sub/file.safetensors",
            "sub\\file.safetensors",
            "C:\\escape.safetensors",
            "x.safetensors:stream",
            "",
            "file.bin",
        ] {
            dir.index(serde_json::json!({"a":name}), 2);
            assert!(
                CheckpointFiles::load(&dir.0)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("unsafe"),
                "{name}"
            );
        }
    }

    #[test]
    fn parses_index_without_optional_metadata() {
        let dir = TestDirectory::new();
        dir.write("first.safetensors", &tensor("a", 0));
        dir.write(
            "model.safetensors.index.json",
            br#"{"weight_map":{"a":"first.safetensors"}}"#,
        );
        assert!(CheckpointFiles::load(&dir.0).unwrap().parse().is_ok());
    }

    #[test]
    fn rejects_empty_names_bad_index_types_and_malformed_shards() {
        let dir = TestDirectory::new();
        for json in [
            br#"{"weight_map":{"":"first.safetensors"}}"#.as_slice(),
            br#"{"weight_map":{"a":4}}"#,
            br#"{"weight_map":{},"weight_map":{}}"#,
            br#"{"metadata":{"total_size":"two"},"weight_map":{"a":"first.safetensors"}}"#,
        ] {
            dir.write("model.safetensors.index.json", json);
            assert!(CheckpointFiles::load(&dir.0).is_err());
        }
        dir.write("first.safetensors", &[0; 7]);
        dir.index(serde_json::json!({"a":"first.safetensors"}), 2);
        assert!(
            CheckpointFiles::load(&dir.0)
                .unwrap()
                .parse()
                .unwrap_err()
                .to_string()
                .contains("first.safetensors")
        );
    }
}
