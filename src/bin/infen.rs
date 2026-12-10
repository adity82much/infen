//! Command-line interface for local Infen chat and text generation.

#[path = "infen/chat.rs"]
mod chat;
#[path = "infen/discover.rs"]
mod discover;
#[path = "infen/launcher.rs"]
mod launcher;
#[path = "infen/ui.rs"]
mod ui;

use std::env;
use std::fmt;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use infen::{
    CpuDispatch, Engine, ExecutionDevice, GenerationConfig, IncrementalDecoder, LoadOptions,
    SamplingConfig, SessionOptions, SpecialTokenPolicy, SpeculativeNgramConfig, Step, TokenId,
    WeightRepresentation,
};

const DEFAULT_MAX_NEW_TOKENS: usize = 32;
const DEFAULT_PREFILL_CHUNK_SIZE: usize = 512;
// Avoid silently allocating a cache at the model's (potentially very large)
// architectural maximum. Callers can opt into a larger cache explicitly.
const DEFAULT_CONTEXT_CAPACITY: usize = 2_048;

fn main() -> ExitCode {
    match run(env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(CliError::Io(error)) if error.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("infen: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: impl IntoIterator<Item = String>) -> Result<(), CliError> {
    match parse(arguments)? {
        Command::Help => {
            print!("{HELP}");
            io::stdout().flush()?;
            Ok(())
        }
        Command::Version => {
            println!("infen {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Devices => devices(),
        Command::Launch => launcher::run(),
        Command::Generate(mut options) => {
            resolve_model(&mut options.model)?;
            generate(options)
        }
        Command::Chat(mut options) => {
            resolve_model(&mut options.generation.model)?;
            chat::run(options)
        }
    }
}

/// Accept `--model 0.6B` or `--model Qwen3-1.7B` as names of discovered checkpoints.
fn resolve_model(model: &mut PathBuf) -> Result<(), CliError> {
    if model.exists() { return Ok(()); }
    let models = discover::models(&discover::search_roots());
    match discover::find(&models, &model.to_string_lossy()) {
        Some(found) => { *model = found.path.clone(); Ok(()) }
        None => {
            let known = models.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(", ");
            Err(CliError::Usage(format!("model `{}` was not found{}", model.display(),
                if known.is_empty() { String::new() } else { format!("; available: {known}") })))
        }
    }
}

fn devices() -> Result<(), CliError> {
    #[cfg(feature = "vulkan")]
    {
        let adapters = infen::backend::vulkan::adapters();
        if adapters.is_empty() {
            println!("No Vulkan adapters found.");
        } else {
            for adapter in adapters {
                println!("{adapter}");
            }
        }
        Ok(())
    }
    #[cfg(not(feature = "vulkan"))]
    {
        infen::backend::vulkan_unavailable().map_err(CliError::Engine)
    }
}

fn generate(options: GenerateOptions) -> Result<(), CliError> {
    eprintln!("loading model from {}", options.model.display());
    let load_started = Instant::now();
    let engine = Engine::load(
        &options.model,
        LoadOptions {
            cpu_dispatch: options.cpu_dispatch,
            cpu_threads: options.cpu_threads,
            execution_device: options.execution_device,
            weight_representation: options.weights,
            ..LoadOptions::default()
        },
    )
    .map_err(CliError::Engine)?;
    let load_elapsed = load_started.elapsed();
    eprintln!("selected backend: {} weights={:?}", engine.backend_description(), options.weights);
    let context_capacity = options
        .context
        .unwrap_or_else(|| DEFAULT_CONTEXT_CAPACITY.min(engine.config().max_position_embeddings()));
    if context_capacity > engine.config().max_position_embeddings() {
        return Err(CliError::Usage(format!(
            "--context {context_capacity} exceeds the model maximum of {} tokens",
            engine.config().max_position_embeddings()
        )));
    }

    let tokenize_started = Instant::now();
    let prompt = engine
        .tokenizer()
        .encode(&options.prompt, SpecialTokenPolicy::Allow)
        .map_err(CliError::Engine)?;
    let tokenize_elapsed = tokenize_started.elapsed();
    if prompt.is_empty() && options.max_new_tokens != 0 {
        return Err(CliError::Usage(
            "--prompt encoded to zero tokens; provide a non-empty raw completion prompt".into(),
        ));
    }
    if prompt.len() > context_capacity {
        return Err(CliError::Usage(format!(
            "prompt contains {} tokens but --context is {context_capacity}; increase --context or shorten the prompt",
            prompt.len()
        )));
    }

    let stop_token_ids = vec![TokenId::new(engine.config().eos_token_id())];
    let session_started = Instant::now();
    let mut session = engine
        .session(SessionOptions {
            context_capacity,
            max_prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE.min(context_capacity.max(1)),
            generation: GenerationConfig {
                sampling: SamplingConfig::Greedy,
                max_new_tokens: options.max_new_tokens,
                stop_token_ids,
            },
        })
        .map_err(CliError::Engine)?;
    if options.speculative_ngram {
        session.enable_speculative_ngram(SpeculativeNgramConfig::default())
            .map_err(CliError::Engine)?;
    }
    let session_elapsed = session_started.elapsed();

    if options.max_new_tokens == 0 {
        eprintln!("finished: generation limit (0 tokens requested)");
        report_timings(
            options.timings,
            load_elapsed,
            tokenize_elapsed,
            session_elapsed,
            Duration::ZERO,
            prompt.len(),
            Duration::ZERO,
            0,
        );
        return Ok(());
    }

    eprintln!(
        "prefilling {} prompt tokens (context capacity {context_capacity})",
        prompt.len()
    );
    let prefill_started = Instant::now();
    session.prefill(&prompt).map_err(CliError::Engine)?;
    let prefill_elapsed = prefill_started.elapsed();

    let stdout = io::stdout();
    let mut output = stdout.lock();
    let mut decoder = IncrementalDecoder::new();
    let mut decode_elapsed = Duration::ZERO;
    let mut decode_steps = 0usize;
    let mut first_token_seen = false;
    loop {
        let step_started = Instant::now();
        let step = session.next_token().map_err(CliError::Engine)?;
        let step_elapsed = step_started.elapsed();
        if first_token_seen {
            decode_elapsed += step_elapsed;
        }
        match step {
            Step::Token(token) => {
                if first_token_seen { decode_steps += 1; } else { first_token_seen = true; }
                let bytes = engine
                    .tokenizer()
                    .decode_bytes(&[token], true)
                    .map_err(CliError::Engine)?;
                let text = decoder.push(&bytes).map_err(|error| {
                    CliError::Output(format!("could not decode generated token: {error}"))
                })?;
                output.write_all(text.as_bytes())?;
                output.flush()?;
            }
            Step::Finished(reason) => {
                let trailing = decoder.finish().map_err(|error| {
                    CliError::Output(format!("could not finish generated text: {error}"))
                })?;
                output.write_all(trailing.as_bytes())?;
                output.flush()?;
                eprintln!("finished: {reason}");
                report_timings(
                    options.timings,
                    load_elapsed,
                    tokenize_elapsed,
                    session_elapsed,
                    prefill_elapsed,
                    prompt.len(),
                    decode_elapsed,
                    decode_steps,
                );
                if options.timings && options.speculative_ngram {
                    let stats = session.stats();
                    eprintln!("speculation: proposed={} accepted={} verification_rounds={}",
                        stats.speculative_proposed_tokens(),
                        stats.speculative_accepted_tokens(),
                        stats.speculative_verification_rounds());
                }
                return Ok(());
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Version,
    Devices,
    Launch,
    Generate(GenerateOptions),
    Chat(chat::ChatOptions),
}

#[derive(Debug, PartialEq, Eq)]
struct GenerateOptions {
    model: PathBuf,
    prompt: String,
    context: Option<usize>,
    max_new_tokens: usize,
    timings: bool,
    cpu_dispatch: CpuDispatch,
    cpu_threads: Option<usize>,
    execution_device: ExecutionDevice,
    weights: WeightRepresentation,
    speculative_ngram: bool,
}

fn parse(arguments: impl IntoIterator<Item = String>) -> Result<Command, CliError> {
    let mut arguments = arguments.into_iter().collect::<Vec<_>>().into_iter();
    let Some(command) = arguments.next() else {
        return Ok(Command::Launch);
    };
    if command == "chat" && arguments.len() == 0 {
        return Ok(Command::Launch);
    }

    match command.as_str() {
        "-h" | "--help" | "help" => return Ok(Command::Help),
        "-V" | "--version" => return Ok(Command::Version),
        "devices" => {
            if arguments.next().is_some() {
                return Err(CliError::Usage("`infen devices` accepts no options".into()));
            }
            return Ok(Command::Devices);
        }
        "generate" | "chat" => {}
        option if option.starts_with('-') => {
            arguments = std::iter::once(command.clone()).chain(arguments).collect::<Vec<_>>().into_iter();
        }
        other => {
            return Err(CliError::Usage(format!(
                "unknown command `{other}`; expected chat, generate, or devices"
            )));
        }
    }
    let is_chat = command != "generate";

    let mut model = None;
    let mut prompt = None;
    let mut context = None;
    let mut max_new_tokens = None;
    let mut sampling = None;
    let mut timings = false;
    let mut cpu_dispatch = None;
    let mut cpu_threads = None;
    let mut device = None;
    let mut weights = None;
    let mut vulkan_adapter = None;
    let mut allow_software_vulkan = false;
    let mut speculative_ngram = false;
    let mut system = None;

    while let Some(flag) = arguments.next() {
        if flag == "-h" || flag == "--help" {
            return Ok(Command::Help);
        }
        if flag == "--timings" {
            if timings {
                return Err(CliError::Usage(
                    "option `--timings` was provided more than once".into(),
                ));
            }
            timings = true;
            continue;
        }
        if flag == "--allow-software-vulkan" {
            if allow_software_vulkan {
                return Err(CliError::Usage(
                    "option `--allow-software-vulkan` was provided more than once".into(),
                ));
            }
            allow_software_vulkan = true;
            continue;
        }
        if flag == "--speculative-ngram" {
            if speculative_ngram {
                return Err(CliError::Usage("option `--speculative-ngram` was provided more than once".into()));
            }
            speculative_ngram = true;
            continue;
        }
        let value = arguments.next().ok_or_else(|| {
            CliError::Usage(format!(
                "missing value for `{flag}`; run `infen --help` for usage"
            ))
        })?;
        match flag.as_str() {
            "--model" => set_once(&mut model, PathBuf::from(value), "--model")?,
            "--prompt" => set_once(&mut prompt, value, "--prompt")?,
            "--system" if is_chat => set_once(&mut system, value, "--system")?,
            "--context" => set_once(
                &mut context,
                positive_usize(&value, "--context")?,
                "--context",
            )?,
            "--max-new-tokens" => {
                let value = value.parse().map_err(|_| {
                    CliError::Usage(format!(
                        "invalid --max-new-tokens value `{value}`; expected a non-negative integer"
                    ))
                })?;
                set_once(&mut max_new_tokens, value, "--max-new-tokens")?;
            }
            "--sampling" => set_once(&mut sampling, value, "--sampling")?,
            "--cpu" => {
                let value = match value.as_str() {
                    "auto" => CpuDispatch::Auto,
                    "scalar" => CpuDispatch::Scalar,
                    "threaded" => CpuDispatch::Threaded,
                    "optimized" => CpuDispatch::Optimized,
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unsupported --cpu value `{value}`; expected auto, scalar, threaded, or optimized"
                        )));
                    }
                };
                set_once(&mut cpu_dispatch, value, "--cpu")?;
            }
            "--threads" => set_once(
                &mut cpu_threads,
                positive_usize(&value, "--threads")?,
                "--threads",
            )?,
            "--device" => set_once(&mut device, value, "--device")?,
            "--weights" => {
                let representation = match value.as_str() {
                    "f32" => WeightRepresentation::F32,
                    "bf16" => WeightRepresentation::PackedBf16,
                    "q8" => WeightRepresentation::Q8,
                    "q4" => WeightRepresentation::Q4,
                    _ => return Err(CliError::Usage(format!("unsupported --weights value `{value}`; expected f32, bf16, q8, or q4"))),
                };
                set_once(&mut weights, representation, "--weights")?;
            }
            "--vulkan-adapter" => set_once(
                &mut vulkan_adapter,
                value.parse::<usize>().map_err(|_| {
                    CliError::Usage(format!("invalid --vulkan-adapter value `{value}`"))
                })?,
                "--vulkan-adapter",
            )?,
            _ if flag.starts_with('-') => {
                return Err(CliError::Usage(format!("unknown option `{flag}`")));
            }
            _ => {
                return Err(CliError::Usage(format!(
                    "unexpected positional argument `{flag}`"
                )));
            }
        }
    }

    let model = model.ok_or_else(|| CliError::Usage("missing required option `--model`".into()))?;
    let prompt = if is_chat {
        if prompt.is_some() {
            return Err(CliError::Usage("--prompt is for raw generation; type your message in the chat interface instead".into()));
        }
        String::new()
    } else {
        prompt.ok_or_else(|| CliError::Usage("missing required option `--prompt`".into()))?
    };
    match sampling.as_deref().unwrap_or("greedy") {
        "greedy" => {}
        unsupported => {
            return Err(CliError::Usage(format!(
                "unsupported sampling mode `{unsupported}`; currently only `greedy` is available"
            )));
        }
    }

    let execution_device = match device.as_deref().unwrap_or("cpu") {
        "cpu" => {
            if vulkan_adapter.is_some() || allow_software_vulkan {
                return Err(CliError::Usage(
                    "Vulkan options require `--device vulkan`".into(),
                ));
            }
            ExecutionDevice::Cpu
        }
        "vulkan" => ExecutionDevice::Vulkan {
            adapter_index: vulkan_adapter,
            allow_software: allow_software_vulkan,
        },
        other => {
            return Err(CliError::Usage(format!(
                "unsupported --device value `{other}`; expected cpu or vulkan"
            )));
        }
    };
    let weights = weights.unwrap_or_default();
    if execution_device == ExecutionDevice::Cpu && weights != WeightRepresentation::F32 {
        return Err(CliError::Usage("packed weights require `--device vulkan`".into()));
    }
    let options = GenerateOptions {
        model,
        prompt,
        context,
        // A chat with a small explicit context keeps half of it for the reply.
        max_new_tokens: max_new_tokens.unwrap_or(if is_chat {
            context.map_or(chat::DEFAULT_MAX_NEW_TOKENS, |capacity| chat::DEFAULT_MAX_NEW_TOKENS.min(capacity / 2))
        } else { DEFAULT_MAX_NEW_TOKENS }),
        timings,
        cpu_dispatch: cpu_dispatch.unwrap_or_default(),
        cpu_threads,
        execution_device,
        weights,
        speculative_ngram,
    };
    if is_chat {
        if options.max_new_tokens == 0 {
            return Err(CliError::Usage("chat requires --max-new-tokens greater than zero".into()));
        }
        if options.context.is_some_and(|capacity| capacity <= options.max_new_tokens) {
            return Err(CliError::Usage("chat needs --context larger than --max-new-tokens to leave room for messages".into()));
        }
        Ok(Command::Chat(chat::ChatOptions {
            generation: options,
            system: system.unwrap_or_else(|| chat::DEFAULT_SYSTEM.into()),
        }))
    } else {
        Ok(Command::Generate(options))
    }
}

#[allow(clippy::too_many_arguments)]
fn report_timings(
    enabled: bool,
    load: Duration,
    tokenize: Duration,
    session: Duration,
    prefill: Duration,
    prompt_tokens: usize,
    decode: Duration,
    decode_steps: usize,
) {
    if !enabled {
        return;
    }
    let prefill_rate = rate(prompt_tokens, prefill);
    let decode_rate = rate(decode_steps, decode);
    eprintln!(
        "timings: load={load:.3?} tokenize={tokenize:.3?} session={session:.3?} prefill={prefill:.3?} ({prefill_rate:.2} tok/s) decode={decode:.3?} ({decode_steps} steps, {decode_rate:.2} tok/s)"
    );
}

fn rate(items: usize, elapsed: Duration) -> f64 {
    if elapsed.is_zero() {
        return 0.0;
    }
    items as f64 / elapsed.as_secs_f64()
}

fn set_once<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<(), CliError> {
    if slot.replace(value).is_some() {
        return Err(CliError::Usage(format!(
            "option `{flag}` was provided more than once"
        )));
    }
    Ok(())
}

fn positive_usize(value: &str, flag: &str) -> Result<usize, CliError> {
    let value: usize = value.parse().map_err(|_| {
        CliError::Usage(format!(
            "invalid {flag} value `{value}`; expected a positive integer"
        ))
    })?;
    if value == 0 {
        return Err(CliError::Usage(format!(
            "invalid {flag} value `0`; expected a positive integer"
        )));
    }
    Ok(value)
}

#[derive(Debug)]
enum CliError {
    Usage(String),
    Engine(infen::Error),
    Output(String),
    Io(io::Error),
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(message) | Self::Output(message) => formatter.write_str(message),
            Self::Engine(error) => write!(formatter, "{error}"),
            Self::Io(error) => write!(formatter, "I/O error: {error}"),
        }
    }
}

impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

const HELP: &str = "\
Infen — local Qwen3 chat and inference

Usage:
  infen                     Open the launcher: pick a model and GPU/CPU, then chat
  infen --model <MODEL> [OPTIONS]
  infen chat --model <MODEL> [OPTIONS]
  infen generate --model <MODEL> --prompt <TEXT> [OPTIONS]
  infen devices

Required:
  --model <MODEL>           Model directory, or a discovered name such as 0.6B or Qwen3-1.7B
  --prompt <TEXT>           Required for generate only (raw completion, no chat template)

Models are discovered under checkpoints\\ in $INFEN_HOME, next to the executable,
or in the current directory.

Options:
  --context <TOKENS>        KV-cache capacity (chat: 4096; generate: 2048; capped to model maximum)
  --max-new-tokens <COUNT>  Maximum reply tokens (chat: 1024; generate: 32)
  --system <TEXT>           Chat system instruction (default: helpful, concise assistant)
  --sampling greedy         Token selection policy (only greedy is currently supported)
  --cpu <BACKEND>           CPU backend: auto, scalar, threaded, or optimized (default: auto)
  --threads <COUNT>         Persistent CPU workers (default: available parallelism)
  --device <cpu|vulkan>     Execution device (default: cpu)
  --weights <FORMAT>        f32 (default), bf16, q8, or q4; packed formats require Vulkan
  --vulkan-adapter <INDEX>  Exact index from `infen devices`
  --allow-software-vulkan   Explicitly allow lavapipe for correctness testing
  --speculative-ngram       Verify up to four prompt/history n-gram guesses per round
  --timings                 Report load, prefill, decode, and speculation timings
  -h, --help                Print this help
  -V, --version             Print the version

Raw generation writes text to stdout and diagnostics to stderr.
Chat runs in your terminal, using the same engine with no tools or external server.
Enter sends; Alt+Enter adds a line; Esc cancels; Ctrl+C cancels or quits when idle.
Up/Down and PageUp/PageDown scroll; Tab inserts an example or completes a /command.
F1 help, F2 telemetry panel, F3 painting backdrop (/panel, /bg).
/new clears the conversation; /model switches models and keeps it; /quit exits.
At the context limit, the engine may emit one final token predicted by the last committed input.
";

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn chat_is_the_default_and_alias_uses_same_options() {
        let shorthand = parse(strings(&["--model", "model", "--cpu", "optimized", "--system", "Be kind."])).unwrap();
        let explicit = parse(strings(&["chat", "--model", "model", "--cpu", "optimized", "--system", "Be kind."])).unwrap();
        assert_eq!(shorthand, explicit);
        let Command::Chat(options) = shorthand else { panic!("expected chat") };
        assert_eq!(options.system, "Be kind.");
        assert_eq!(options.generation.max_new_tokens, chat::DEFAULT_MAX_NEW_TOKENS);
        let Command::Chat(small) = parse(strings(&["--model", "model", "--context", "512"])).unwrap() else { panic!("expected chat") };
        assert_eq!(small.generation.max_new_tokens, 256);
        assert_eq!(options.generation.cpu_dispatch, CpuDispatch::Optimized);
        assert!(options.generation.prompt.is_empty());
        assert_eq!(parse(Vec::<String>::new()).unwrap(), Command::Launch);
        assert_eq!(parse(strings(&["chat"])).unwrap(), Command::Launch);
        assert_eq!(parse(strings(&["help"])).unwrap(), Command::Help);
    }

    #[test]
    fn chat_validates_reply_budget_and_rejects_generate_only_flags() {
        for arguments in [
            vec!["chat", "--model", "model", "--max-new-tokens", "0"],
            vec!["chat", "--model", "model", "--context", "64", "--max-new-tokens", "64"],
            vec!["chat", "--model", "model", "--prompt", "hello"],
            vec!["generate", "--model", "model", "--prompt", "hello", "--system", "hi"],
            vec!["chat", "--model", "model", "--system", "one", "--system", "two"],
            vec!["chat", "--model", "model", "--weights", "q4"],
        ] {
            assert!(parse(strings(&arguments)).is_err(), "{arguments:?}");
        }
        let Command::Chat(options) = parse(strings(&["chat", "--model", "model", "--device", "vulkan", "--vulkan-adapter", "2", "--weights", "bf16"])).unwrap()
            else { panic!("expected chat") };
        assert_eq!(options.generation.weights, WeightRepresentation::PackedBf16);
        assert_eq!(options.generation.execution_device, ExecutionDevice::Vulkan { adapter_index: Some(2), allow_software: false });
    }

    #[test]
    fn parses_documented_generate_command() {
        let command = parse(strings(&[
            "generate",
            "--model",
            "/models/qwen",
            "--prompt",
            "Explain a KV cache",
            "--context",
            "512",
            "--max-new-tokens",
            "32",
            "--sampling",
            "greedy",
            "--cpu",
            "threaded",
            "--timings",
        ]))
        .unwrap();
        assert_eq!(
            command,
            Command::Generate(GenerateOptions {
                model: PathBuf::from("/models/qwen"),
                prompt: "Explain a KV cache".into(),
                context: Some(512),
                max_new_tokens: 32,
                timings: true,
                cpu_dispatch: CpuDispatch::Threaded,
                cpu_threads: None,
                execution_device: ExecutionDevice::Cpu,
                weights: WeightRepresentation::F32,
                speculative_ngram: false,
            })
        );
    }

    #[test]
    fn supplies_documented_defaults() {
        let command = parse(strings(&[
            "generate", "--model", "model", "--prompt", "hello",
        ]))
        .unwrap();
        let Command::Generate(options) = command else {
            panic!("expected generate command")
        };
        assert_eq!(options.context, None);
        assert_eq!(options.max_new_tokens, DEFAULT_MAX_NEW_TOKENS);
        assert!(!options.timings);
        assert_eq!(options.cpu_dispatch, CpuDispatch::Auto);
        assert_eq!(options.cpu_threads, None);
        assert_eq!(options.execution_device, ExecutionDevice::Cpu);
        assert_eq!(options.weights, WeightRepresentation::F32);
        assert!(!options.speculative_ngram);
    }

    #[test]
    fn reports_missing_required_options() {
        let error = parse(strings(&["generate", "--model", "model"])).unwrap_err();
        assert!(error.to_string().contains("--prompt"));
    }

    #[test]
    fn rejects_zero_context_and_unknown_sampling() {
        let error = parse(strings(&[
            "generate",
            "--model",
            "model",
            "--prompt",
            "hi",
            "--context",
            "0",
        ]))
        .unwrap_err();
        assert!(error.to_string().contains("positive integer"));

        let error = parse(strings(&[
            "generate",
            "--model",
            "model",
            "--prompt",
            "hi",
            "--sampling",
            "random",
        ]))
        .unwrap_err();
        assert!(error.to_string().contains("only `greedy`"));
    }

    #[test]
    fn rejects_duplicate_and_unknown_options() {
        let duplicate = parse(strings(&[
            "generate", "--model", "one", "--model", "two", "--prompt", "hi",
        ]))
        .unwrap_err();
        assert!(duplicate.to_string().contains("more than once"));

        let unknown = parse(strings(&[
            "generate", "--model", "model", "--prompt", "hi", "--seed", "1",
        ]))
        .unwrap_err();
        assert!(unknown.to_string().contains("unknown option"));
    }

    #[test]
    fn parses_explicit_vulkan_selection_and_software_opt_in() {
        let command = parse(strings(&[
            "generate",
            "--model",
            "model",
            "--prompt",
            "hi",
            "--device",
            "vulkan",
            "--vulkan-adapter",
            "2",
            "--allow-software-vulkan",
        ]))
        .unwrap();
        let Command::Generate(options) = command else {
            panic!("expected generate")
        };
        assert_eq!(
            options.execution_device,
            ExecutionDevice::Vulkan {
                adapter_index: Some(2),
                allow_software: true
            }
        );
    }

    #[test]
    fn parses_speculative_ngram_opt_in() {
        let command = parse(strings(&[
            "generate", "--model", "model", "--prompt", "hi", "--speculative-ngram",
        ])).unwrap();
        let Command::Generate(options) = command else { panic!("expected generate") };
        assert!(options.speculative_ngram);
    }

    #[test]
    fn packed_weights_need_vulkan_and_parse_explicitly() {
        let command = parse(strings(&[
            "generate", "--model", "model", "--prompt", "hi",
            "--device", "vulkan", "--weights", "q4",
        ])).unwrap();
        let Command::Generate(options) = command else { panic!("expected generate") };
        assert_eq!(options.weights, WeightRepresentation::Q4);
        let error = parse(strings(&[
            "generate", "--model", "model", "--prompt", "hi", "--weights", "bf16",
        ])).unwrap_err();
        assert!(error.to_string().contains("require `--device vulkan`"));
    }
}
