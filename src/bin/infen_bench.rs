//! Warmed CPU/Vulkan generation benchmark, including speculative decoding.
use std::path::PathBuf;
use std::time::{Duration, Instant};

use infen::{
    CpuDispatch, Engine, ExecutionDevice, GenerationConfig, LoadOptions, SessionOptions,
    SpeculativeNgramConfig, Step,
    WeightRepresentation, Session,
};

const USAGE: &str = "usage: infen_bench MODEL PROMPT [TRIALS=5] [BACKEND=threaded] [THREADS_OR_VULKAN_ADAPTER=auto] [--context N] [--chunk N] [--max-new-tokens N] [--warmups N] [--weights f32|bf16|q8|q4] [--speculative-ngram] [--cold-sessions]";

#[derive(Debug)]
struct Args {
    model: PathBuf,
    prompt: String,
    trials: usize,
    backend: String,
    selection: Option<usize>,
    context: Option<usize>,
    chunk: Option<usize>,
    new_tokens: usize,
    warmups: usize,
    speculative: bool,
    weights: WeightRepresentation,
    cold_sessions: bool,
}

impl Args {
    fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, String> {
        let mut args = args.into_iter().peekable();
        let model = PathBuf::from(args.next().ok_or(USAGE)?);
        let prompt = args.next().ok_or(USAGE)?;
        let mut positional = Vec::new();
        while args.peek().is_some_and(|v| !v.starts_with("--")) {
            positional.push(args.next().unwrap());
        }
        if positional.len() > 3 {
            return Err(USAGE.into());
        }
        let mut parsed = Self {
            model,
            prompt,
            trials: positional.first().map_or(Ok(5), |v| positive(v, "trials"))?,
            backend: positional.get(1).cloned().unwrap_or_else(|| "threaded".into()),
            selection: positional.get(2).map(|v| {
                v.parse::<usize>().map_err(|_| "threads/adapter must be a nonnegative integer".to_string())
            }).transpose()?,
            context: None,
            chunk: None,
            new_tokens: 8,
            warmups: 1,
            speculative: false,
            weights: WeightRepresentation::F32,
            cold_sessions: false,
        };
        let mut seen = std::collections::HashSet::new();
        while let Some(flag) = args.next() {
            if !seen.insert(flag.clone()) {
                return Err(format!("duplicate option {flag}"));
            }
            if flag == "--speculative-ngram" {
                parsed.speculative = true;
                continue;
            }
            if flag == "--cold-sessions" {
                parsed.cold_sessions = true;
                continue;
            }
            if !matches!(flag.as_str(), "--context" | "--chunk" | "--max-new-tokens" | "--warmups" | "--weights") {
                return Err(format!("unknown option {flag}; {USAGE}"));
            }
            let value = args.next().ok_or_else(|| format!("missing value for {flag}"))?;
            if flag == "--weights" {
                parsed.weights = match value.as_str() {
                    "f32" => WeightRepresentation::F32,
                    "bf16" => WeightRepresentation::PackedBf16,
                    "q8" => WeightRepresentation::Q8,
                    "q4" => WeightRepresentation::Q4,
                    _ => return Err("weights must be f32, bf16, q8, or q4".into()),
                };
                continue;
            }
            let value = positive(&value, &flag)?;
            match flag.as_str() {
                "--context" => parsed.context = Some(value),
                "--chunk" => parsed.chunk = Some(value),
                "--max-new-tokens" => parsed.new_tokens = value,
                "--warmups" => parsed.warmups = value,
                _ => unreachable!(),
            }
        }
        if !matches!(parsed.backend.as_str(), "scalar" | "threaded" | "optimized" | "vulkan") {
            return Err("backend must be scalar, threaded, optimized, or vulkan".into());
        }
        if parsed.backend != "vulkan" && parsed.selection == Some(0) {
            return Err("CPU threads must be positive".into());
        }
        if parsed.backend != "vulkan" && parsed.weights != WeightRepresentation::F32 {
            return Err("packed weights require the vulkan backend".into());
        }
        Ok(parsed)
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("infen_bench: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse(std::env::args().skip(1))?;
    let dispatch = match args.backend.as_str() {
        "scalar" => CpuDispatch::Scalar,
        "threaded" => CpuDispatch::Threaded,
        "optimized" => CpuDispatch::Optimized,
        "vulkan" => CpuDispatch::Auto,
        _ => unreachable!(),
    };
    let is_vulkan = args.backend == "vulkan";
    let load_start = Instant::now();
    let engine = Engine::load(
        &args.model,
        LoadOptions {
            cpu_dispatch: dispatch,
            weight_representation: args.weights,
            cpu_threads: if is_vulkan { None } else { args.selection },
            execution_device: if is_vulkan {
                ExecutionDevice::Vulkan { adapter_index: args.selection, allow_software: false }
            } else { ExecutionDevice::Cpu },
            ..LoadOptions::default()
        },
    ).map_err(|error| error.to_string())?;
    let load = load_start.elapsed();
    eprintln!("execution_backend={} weights={:?}", engine.backend_description(), args.weights);
    let prompt = engine.tokenizer().encode(&args.prompt, infen::SpecialTokenPolicy::Allow)
        .map_err(|error| error.to_string())?;
    if prompt.is_empty() { return Err("prompt encoded to zero tokens".into()); }
    let required = prompt.len().checked_add(args.new_tokens - 1)
        .ok_or("requested context overflows usize")?;
    let capacity = args.context.unwrap_or(64usize.max(required));
    if capacity < required {
        return Err(format!("context {capacity} cannot hold prompt and requested generation (need {required})"));
    }
    let chunk = args.chunk.unwrap_or(capacity.min(512));
    let options = SessionOptions::new(capacity, chunk, GenerationConfig::greedy(args.new_tokens));
    let setup_start = Instant::now();
    let mut session = Some(create_session(&engine, &options, args.speculative)?);
    let setup = setup_start.elapsed();
    if args.cold_sessions { session = None; }
    let mut measure_trial = || {
        if args.cold_sessions {
            let mut cold = create_session(&engine, &options, args.speculative)?;
            measure(&mut cold, &prompt)
        } else {
            measure(session.as_mut().expect("reused benchmark session"), &prompt)
        }
    };
    let mut expected = None;
    for _ in 0..args.warmups {
        let measured = measure_trial()?;
        check_tokens(&mut expected, &measured.tokens)?;
    }
    let mut prefill = Vec::with_capacity(args.trials);
    let mut decode = Vec::with_capacity(args.trials);
    let mut rates = Vec::with_capacity(args.trials);
    println!("trial,prefill_ms,first_token_ms,decode_ms,decode_tokens,decode_tok_s,draft_proposed,draft_accepted,verification_rounds");
    for trial in 1..=args.trials {
        let m = measure_trial()?;
        check_tokens(&mut expected, &m.tokens)?;
        let rate = rate(m.tokens.len().saturating_sub(1), m.decode);
        println!("{trial},{:.3},{:.3},{:.3},{},{:.3},{},{},{}",
            millis(m.prefill), millis(m.first_token), millis(m.decode),
            m.tokens.len().saturating_sub(1), rate, m.proposed, m.accepted, m.rounds);
        prefill.push(m.prefill);
        decode.push(m.decode);
        rates.push(rate);
    }
    prefill.sort(); decode.sort(); rates.sort_by(f64::total_cmp);
    let threads = if is_vulkan { "n/a".into() } else if dispatch == CpuDispatch::Scalar {
        "1".into()
    } else {
        args.selection.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from)).to_string()
    };
    println!("summary load_ms={:.3} execution_backend=\"{}\" weights={:?} threads={} prompt_tokens={} context={} chunk={} requested_new_tokens={} speculative_ngram={} warmups={} trials={} prefill_p50_ms={:.3} prefill_p95_ms={:.3} decode_p50_tok_s={:.3} decode_p95_latency_ms={:.3} session_mode={} session_setup_ms={:.3}",
        millis(load), engine.backend_description(), args.weights, threads, prompt.len(), capacity, chunk, args.new_tokens,
        args.speculative, args.warmups, args.trials, millis(percentile(&prefill, 50)),
        millis(percentile(&prefill, 95)), percentile(&rates, 50), millis(percentile(&decode, 95)),
        if args.cold_sessions { "cold" } else { "reset-reused" }, millis(setup));
    eprintln!("generated_token_ids={:?}", expected.unwrap_or_default().iter().map(|t| t.get()).collect::<Vec<_>>());
    Ok(())
}

struct Measurement {
    prefill: Duration,
    first_token: Duration,
    decode: Duration,
    tokens: Vec<infen::TokenId>,
    proposed: usize,
    accepted: usize,
    rounds: usize,
}

fn create_session<'a>(engine: &'a Engine, options: &SessionOptions, speculative: bool) -> Result<Session<'a>, String> {
    let mut session = engine.session(options.clone()).map_err(|e| e.to_string())?;
    if speculative {
        session.enable_speculative_ngram(SpeculativeNgramConfig::default()).map_err(|e| e.to_string())?;
    }
    Ok(session)
}

fn measure(session: &mut Session<'_>, prompt: &[infen::TokenId]) -> Result<Measurement, String> {
    // Reset is outside timed inference. The same GPU arena/bind groups and CPU
    // scratch survive warmups and trials, unlike the explicit cold-session mode.
    session.reset();
    let started = Instant::now();
    session.prefill(prompt).map_err(|e| e.to_string())?;
    let prefill = started.elapsed();
    let mut tokens = Vec::new();
    let first_started = Instant::now();
    let first = session.next_token().map_err(|e| e.to_string())?;
    let first_token = first_started.elapsed();
    if let Step::Token(token) = first { tokens.push(token); }
    let decode_start = Instant::now();
    if !matches!(first, Step::Finished(_)) {
        while let Step::Token(token) = session.next_token().map_err(|e| e.to_string())? {
            tokens.push(token);
        }
    }
    let decode = decode_start.elapsed();
    let stats = session.stats();
    Ok(Measurement { prefill, first_token, decode, tokens,
        proposed: stats.speculative_proposed_tokens(),
        accepted: stats.speculative_accepted_tokens(),
        rounds: stats.speculative_verification_rounds(),
    })
}

fn check_tokens(expected: &mut Option<Vec<infen::TokenId>>, actual: &[infen::TokenId]) -> Result<(), String> {
    if let Some(expected) = expected {
        if expected != actual { return Err("generation changed between benchmark trials".into()); }
    } else { *expected = Some(actual.to_vec()); }
    Ok(())
}
fn positive(value: &str, name: &str) -> Result<usize, String> {
    value.parse::<usize>().ok().filter(|v| *v != 0)
        .ok_or_else(|| format!("{name} must be a positive integer"))
}
fn percentile<T: Copy>(values: &[T], percentile: usize) -> T {
    values[(values.len() * percentile).div_ceil(100).saturating_sub(1)]
}
fn millis(value: Duration) -> f64 { value.as_secs_f64() * 1000.0 }
fn rate(items: usize, elapsed: Duration) -> f64 {
    if items == 0 || elapsed.is_zero() { 0.0 } else { items as f64 / elapsed.as_secs_f64() }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(args: &[&str]) -> Result<Args, String> {
        Args::parse(args.iter().map(|s| s.to_string()))
    }
    #[test]
    fn parses_cpu_and_vulkan_workloads() {
        let a = parse(&["model", "prompt", "3", "vulkan", "0", "--context", "2048", "--max-new-tokens", "64", "--speculative-ngram"]).unwrap();
        assert_eq!(a.selection, Some(0)); assert_eq!(a.context, Some(2048));
        assert_eq!(a.new_tokens, 64); assert!(a.speculative);
        assert_eq!(parse(&["model", "prompt"]).unwrap().backend, "threaded");
        assert!(!parse(&["model", "prompt"]).unwrap().cold_sessions);
        assert!(parse(&["model", "prompt", "--cold-sessions"]).unwrap().cold_sessions);
    }
    #[test]
    fn rejects_ambiguous_and_invalid_options() {
        for args in [vec!["--chunk", "0"], vec!["--context"], vec!["--context", "64", "--context", "128"], vec!["--bad", "1"]] {
            let mut all = vec!["model", "prompt"]; all.extend(args);
            assert!(parse(&all).is_err());
        }
        assert!(parse(&["model", "prompt", "3", "threaded", "0"]).is_err());
        assert_eq!(rate(0, Duration::ZERO), 0.0);
        assert_eq!(parse(&["model", "prompt", "3", "vulkan", "0", "--weights", "q8"]).unwrap().weights, WeightRepresentation::Q8);
        assert!(parse(&["model", "prompt", "3", "threaded", "8", "--weights", "q8"]).is_err());
    }
}
