//! Find local checkpoints and execution devices for the interactive launcher.
//!
//! Discovery only inspects file names and sizes; `Engine::load` still performs
//! the complete checkpoint validation once a model is chosen.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum DeviceChoice {
    #[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
    Gpu { index: usize, name: String },
    Cpu { threads: usize },
}

/// Search roots in priority order: `$INFEN_HOME`, the executable's ancestors (so
/// `target/release/infen.exe` finds `../../checkpoints`), then the working directory.
pub(super) fn search_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(home) = env::var_os("INFEN_HOME") { roots.push(PathBuf::from(home)); }
    if let Ok(exe) = env::current_exe() {
        roots.extend(exe.ancestors().skip(1).take(4).map(Path::to_path_buf));
    }
    if let Ok(cwd) = env::current_dir() { roots.push(cwd); }
    roots
}

/// Accepts `checkpoints/<name>/<revision>/` and `checkpoints/<name>/` layouts.
/// Smallest first, so the fast default model is preselected.
pub(super) fn models(roots: &[PathBuf]) -> Vec<ModelEntry> {
    let mut found: Vec<(PathBuf, ModelEntry)> = Vec::new();
    let mut add = |name: String, path: PathBuf| {
        let key = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !found.iter().any(|(seen, _)| *seen == key) {
            found.push((key, ModelEntry { name, bytes: weight_bytes(&path), path }));
        }
    };
    for root in roots {
        let Ok(families) = fs::read_dir(root.join("checkpoints")) else { continue };
        for family in families.flatten() {
            let name = family.file_name().to_string_lossy().into_owned();
            let family = family.path();
            if is_model_dir(&family) { add(name.clone(), family.clone()); }
            let Ok(revisions) = fs::read_dir(&family) else { continue };
            for revision in revisions.flatten() {
                if is_model_dir(&revision.path()) { add(name.clone(), revision.path()); }
            }
        }
    }
    let mut models: Vec<_> = found.into_iter().map(|(_, model)| model).collect();
    models.sort_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.name.cmp(&b.name)));
    models
}

fn is_model_dir(path: &Path) -> bool {
    path.join("config.json").is_file() && path.join("tokenizer.json").is_file()
        && (path.join("model.safetensors").is_file() || path.join("model.safetensors.index.json").is_file())
}

pub(super) fn weight_bytes(path: &Path) -> u64 {
    fs::read_dir(path).into_iter().flatten().flatten()
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "safetensors"))
        .filter_map(|entry| entry.metadata().ok())
        .map(|metadata| metadata.len())
        .sum()
}

/// Resolve `--model 0.6B`-style shorthands against discovered model names.
pub(super) fn find<'a>(models: &'a [ModelEntry], query: &str) -> Option<&'a ModelEntry> {
    let query = query.to_ascii_lowercase();
    models.iter().find(|m| m.name.to_ascii_lowercase() == query)
        .or_else(|| models.iter().find(|m| m.name.to_ascii_lowercase().ends_with(&format!("-{query}"))))
}

/// A readable model name; pinned revision directories are named by commit hash.
pub(super) fn model_label(path: &Path) -> String {
    let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned());
    match name(path) {
        Some(leaf) if leaf.len() >= 32 && leaf.chars().all(|c| c.is_ascii_hexdigit()) =>
            path.parent().and_then(name).unwrap_or(leaf),
        Some(leaf) => leaf,
        None => path.display().to_string(),
    }
}

pub(super) fn format_bytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// Hardware GPUs first (discrete before integrated), then the CPU.
pub(super) fn devices() -> Vec<DeviceChoice> {
    let mut devices = gpus();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    devices.push(DeviceChoice::Cpu { threads });
    devices
}

#[cfg(feature = "vulkan")]
fn gpus() -> Vec<DeviceChoice> {
    use wgpu::DeviceType;
    let mut adapters: Vec<_> = infen::backend::vulkan::adapters().into_iter()
        .filter(|a| matches!(a.device_type, DeviceType::DiscreteGpu | DeviceType::IntegratedGpu))
        .collect();
    adapters.sort_by_key(|a| (a.device_type != DeviceType::DiscreteGpu, a.index));
    // Some drivers expose one physical GPU through several Vulkan layers.
    adapters.dedup_by(|a, b| a.vendor == b.vendor && a.device == b.device);
    adapters.into_iter().map(|a| DeviceChoice::Gpu { index: a.index, name: a.name }).collect()
}

#[cfg(not(feature = "vulkan"))]
fn gpus() -> Vec<DeviceChoice> { Vec::new() }

/// Shorten `Engine::backend_description()` for the header bar.
pub(super) fn short_backend(description: &str) -> String {
    if let Some(rest) = description.strip_prefix("Vulkan ") {
        let name = rest.split_once(": ").map_or(rest, |(_, name)| name);
        return format!("GPU · {}", name.split(" (vendor=").next().unwrap_or(name));
    }
    match description.strip_prefix("CPU ") {
        Some(kind) => format!("CPU · {}", kind.to_ascii_lowercase()),
        None => description.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!("infen-discover-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    fn fake_model(dir: &Path, weight_bytes: usize) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("config.json"), "{}").unwrap();
        fs::write(dir.join("tokenizer.json"), "{}").unwrap();
        fs::write(dir.join("model.safetensors"), vec![0u8; weight_bytes]).unwrap();
    }

    #[test]
    fn finds_pinned_revisions_smallest_first_without_duplicates() {
        let root = temp_dir("models");
        fake_model(&root.join("checkpoints/Qwen3-1.7B").join("a".repeat(40)), 30);
        fake_model(&root.join("checkpoints/Qwen3-0.6B").join("b".repeat(40)), 10);
        fs::create_dir_all(root.join("checkpoints/incomplete/rev")).unwrap();
        let models = models(&[root.clone(), root.clone()]);
        assert_eq!(models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["Qwen3-0.6B", "Qwen3-1.7B"]);
        assert_eq!(models[0].bytes, 10);
        assert_eq!(find(&models, "1.7b").unwrap().name, "Qwen3-1.7B");
        assert_eq!(find(&models, "qwen3-0.6B").unwrap().name, "Qwen3-0.6B");
        assert!(find(&models, "7B").is_none());
        assert_eq!(model_label(&models[1].path), "Qwen3-1.7B");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn labels_and_backend_names_are_short() {
        assert_eq!(model_label(Path::new("models/my-model")), "my-model");
        assert_eq!(short_backend("Vulkan 0: NVIDIA GeForce RTX 3050 (vendor=0x10de, device=0x25ec)"),
            "GPU · NVIDIA GeForce RTX 3050");
        assert_eq!(short_backend("CPU Optimized"), "CPU · optimized");
        assert_eq!(format_bytes(1_503_300_328), "1.5 GB");
    }
}
