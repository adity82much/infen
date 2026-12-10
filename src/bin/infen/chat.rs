//! A chat-only terminal client embedded in the inference executable.
//!
//! The worker owns the engine and reusable session. The terminal thread never
//! performs inference, so editing, scrolling and cancellation remain responsive.

use std::io::{self, IsTerminal, Stdout};
use std::path::PathBuf;
use std::sync::{Arc, atomic::{AtomicBool, Ordering}, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use crossterm::{
    event::{self, DisableBracketedPaste, EnableBracketedPaste, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute,
    terminal::{self, EnterAlternateScreen, LeaveAlternateScreen},
};
use infen::{ChatMessage, ChatTemplateOptions, Engine, ExecutionDevice, GenerationConfig, IncrementalDecoder,
    LoadOptions, SamplingConfig, Session, SessionOptions, SpecialTokenPolicy, SpeculativeNgramConfig,
    Step, StopReason, TokenId, Tokenizer, render_qwen3_chat};
use ratatui::{
    Frame, Terminal, backend::CrosstermBackend,
    layout::{Alignment, Constraint, Layout, Position, Rect},
    style::{Modifier, Style, Stylize},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Padding, Paragraph},
};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::discover;
use super::ui::{self, GOLD, IVORY, OLIVE, SHADOW, STONE, WINE, display_text};
use super::{CliError, GenerateOptions};

pub(super) const DEFAULT_MAX_NEW_TOKENS: usize = 1024;
/// Chat keeps room for long answers plus a few turns of history; the f32 KV
/// cache for Qwen3-1.7B at this size is 896 MiB.
pub(super) const DEFAULT_CHAT_CONTEXT: usize = 4096;
const PREFILL_CHUNK_SIZE: usize = 64;
pub(super) const DEFAULT_SYSTEM: &str =
    "You are a helpful, friendly assistant. Answer clearly and concisely. You have no tools; respond in text only.";
const SUGGESTIONS: [&str; 4] = [
    "Explain what a KV cache is, in two sentences.",
    "What is the difference between a CPU and a GPU?",
    "Write a short poem about the School of Athens.",
    "Give me three tips for presenting a project to professors.",
];
const COMMANDS: [(&str, &str); 7] = [
    ("/new", "start a fresh conversation"),
    ("/model", "switch to another model"),
    ("/clear", "same as /new"),
    ("/panel", "show or hide the statistics panel"),
    ("/bg", "show or hide the painting"),
    ("/help", "keys and commands"),
    ("/quit", "exit infen"),
];
const NOTICE_FOR: Duration = Duration::from_secs(4);
const PANEL_WIDTH: u16 = 32;
/// The conversation is set in a readable measure, centred on wide screens.
const COLUMN_WIDTH: u16 = 100;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct ChatOptions {
    pub generation: GenerateOptions,
    pub system: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Message {
    role: &'static str,
    text: String,
    /// Shown under a finished reply: speed, length and why it stopped.
    meta: Option<String>,
}

impl Message {
    fn user(text: impl Into<String>) -> Self { Self { role: "user", text: text.into(), meta: None } }
    fn assistant(text: impl Into<String>) -> Self { Self { role: "assistant", text: text.into(), meta: None } }
    /// A line in the transcript only, such as a model switch; never sent to a model.
    fn note(text: impl Into<String>) -> Self { Self { role: "note", text: text.into(), meta: None } }
}

/// What one reply cost; decode excludes the first token, which prefill produced.
#[derive(Clone, Debug, Default, PartialEq)]
struct Summary {
    ending: &'static str,
    tokens: usize,
    prompt_tokens: usize,
    dropped: usize,
    prefill: Duration,
    decode: Duration,
    decode_steps: usize,
    elapsed: Duration,
    proposed: usize,
    accepted: usize,
}

impl Summary {
    fn rate(&self) -> Option<f64> {
        (self.decode_steps > 0 && !self.decode.is_zero()).then(|| self.decode_steps as f64 / self.decode.as_secs_f64())
    }
    fn line(&self, details: bool) -> String {
        let mut parts = Vec::new();
        if let Some(rate) = self.rate() { parts.push(format!("{rate:.1} tok/s")); }
        parts.push(format!("{} tokens", self.tokens));
        parts.push(format!("{:.1}s", self.elapsed.as_secs_f64()));
        if !self.ending.is_empty() { parts.push(self.ending.to_owned()); }
        if self.dropped > 0 { parts.push(format!("{} older turns outside context", self.dropped)); }
        if details {
            parts.push(format!("prefill {} tokens in {:.2}s", self.prompt_tokens, self.prefill.as_secs_f64()));
            if self.proposed > 0 { parts.push(format!("speculation {}/{} accepted", self.accepted, self.proposed)); }
        }
        parts.join(" · ")
    }
}

/// What the terminal asks of the inference worker.
#[derive(Debug, PartialEq, Eq)]
enum Request {
    Reply(Vec<Message>),
    /// Unload the current model and load this checkpoint directory instead.
    Switch(PathBuf),
}

enum Update {
    Ready { backend: String, capacity: usize, model: String },
    Reading { tokens: usize, dropped: usize },
    Replying,
    Text { text: String, tokens: usize },
    Done(Summary),
    Failed(String),
    Fatal(String),
}

struct Worker {
    requests: mpsc::Sender<Request>,
    updates: mpsc::Receiver<Update>,
    cancel: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    _thread: thread::JoinHandle<()>,
}

impl Worker {
    fn spawn(options: ChatOptions) -> io::Result<Self> {
        let (requests, inbox) = mpsc::channel();
        // Bound streaming backpressure even when the terminal is slow or suspended.
        let (outbox, updates) = mpsc::sync_channel(32);
        let cancel = Arc::new(AtomicBool::new(false));
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let worker_shutdown = shutdown.clone();
        let handle = thread::Builder::new().name("infen-chat".into()).spawn(move || {
            if let Err(error) = worker_loop(options, inbox, &outbox, &worker_cancel, &worker_shutdown) {
                let _ = outbox.send(Update::Fatal(error.to_string()));
            }
        })?;
        Ok(Self { requests, updates, cancel, shutdown, _thread: handle })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.cancel.store(true, Ordering::Relaxed);
        // Dropping both channels wakes blocked sends/receives. Do not wait for an
        // uncancellable device call while holding the terminal in raw mode.
    }
}

/// Serve one model at a time. A switch request ends `serve`, which drops the
/// old engine (freeing its GPU memory) before the next one loads; if the new
/// model fails to load, the previous one is loaded again.
fn worker_loop(
    options: ChatOptions,
    inbox: mpsc::Receiver<Request>,
    outbox: &mpsc::SyncSender<Update>,
    cancel: &AtomicBool,
    shutdown: &AtomicBool,
) -> Result<(), CliError> {
    let ChatOptions { generation: mut settings, system } = options;
    let mut fallback: Option<PathBuf> = None;
    loop {
        match serve(&settings, &system, &inbox, outbox, cancel, shutdown, &mut fallback) {
            Ok(Some(next)) => fallback = Some(std::mem::replace(&mut settings.model, next)),
            Ok(None) => return Ok(()),
            Err(error) => {
                let Some(previous) = fallback.take() else { return Err(error) };
                let failed = discover::model_label(&settings.model);
                if outbox.send(Update::Failed(format!("Could not load {failed}: {error}"))).is_err() { return Ok(()); }
                settings.model = previous;
            }
        }
    }
}

/// Load `settings.model` and answer requests until a switch (returning the
/// next model) or shutdown (returning `None`).
fn serve(
    settings: &GenerateOptions,
    system: &str,
    inbox: &mpsc::Receiver<Request>,
    outbox: &mpsc::SyncSender<Update>,
    cancel: &AtomicBool,
    shutdown: &AtomicBool,
    fallback: &mut Option<PathBuf>,
) -> Result<Option<PathBuf>, CliError> {
    let engine = Engine::load(&settings.model, LoadOptions {
        cpu_dispatch: settings.cpu_dispatch,
        cpu_threads: settings.cpu_threads,
        execution_device: settings.execution_device,
        weight_representation: settings.weights,
        ..LoadOptions::default()
    }).map_err(CliError::Engine)?;
    if shutdown.load(Ordering::Relaxed) { return Ok(None); }
    let capacity = settings.context.unwrap_or_else(||
        DEFAULT_CHAT_CONTEXT.min(engine.config().max_position_embeddings()));
    if capacity > engine.config().max_position_embeddings() {
        return Err(CliError::Usage(format!("--context {capacity} exceeds the model maximum of {} tokens",
            engine.config().max_position_embeddings())));
    }
    if settings.max_new_tokens >= capacity {
        return Err(CliError::Usage("chat needs --context larger than --max-new-tokens to leave room for messages".into()));
    }
    let mut stop_ids = vec![TokenId::new(engine.config().eos_token_id())];
    for marker in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = engine.tokenizer().special_token_id(marker) {
            if !stop_ids.contains(&id) { stop_ids.push(id); }
        }
    }
    let mut session = engine.session(SessionOptions {
        context_capacity: capacity,
        max_prefill_chunk_size: PREFILL_CHUNK_SIZE.min(capacity),
        generation: GenerationConfig {
            sampling: SamplingConfig::Greedy,
            max_new_tokens: settings.max_new_tokens,
            stop_token_ids: stop_ids,
        },
    }).map_err(CliError::Engine)?;
    if settings.speculative_ngram {
        session.enable_speculative_ngram(SpeculativeNgramConfig::default()).map_err(CliError::Engine)?;
    }
    let backend = format!("{} · {:?}", engine.backend_description(), settings.weights);
    let model = discover::model_label(&settings.model);
    if outbox.send(Update::Ready { backend, capacity, model }).is_err() { return Ok(None); }
    *fallback = None;
    while let Ok(request) = inbox.recv() {
        if shutdown.load(Ordering::Relaxed) { break; }
        let messages = match request {
            Request::Switch(next) => return Ok(Some(next)),
            Request::Reply(messages) => messages,
        };
        // The UI clears cancellation BEFORE submitting a request, never here:
        // clearing it here could lose an Esc pressed during the handoff.
        session.reset();
        match generate_reply(&engine, &mut session, system, &messages,
            capacity - settings.max_new_tokens, outbox, cancel) {
            Ok(true) => {}
            Ok(false) => break,
            Err(error) => {
                if outbox.send(Update::Failed(error.to_string())).is_err() { break; }
            }
        }
    }
    Ok(None)
}

fn generate_reply(
    engine: &Engine,
    session: &mut Session<'_>,
    system: &str,
    messages: &[Message],
    prompt_budget: usize,
    outbox: &mpsc::SyncSender<Update>,
    cancel: &AtomicBool,
) -> Result<bool, CliError> {
    let started = Instant::now();
    let (tokens, dropped) = fit_prompt(engine.tokenizer(), system, messages, prompt_budget)?;
    if outbox.send(Update::Reading { tokens: tokens.len(), dropped }).is_err() { return Ok(false); }
    let mut summary = Summary { prompt_tokens: tokens.len(), dropped, ..Summary::default() };
    if !session.prefill_cancellable(&tokens, || cancel.load(Ordering::Relaxed)).map_err(CliError::Engine)? {
        summary.ending = "stopped";
        summary.elapsed = started.elapsed();
        return Ok(outbox.send(Update::Done(summary)).is_ok());
    }
    summary.prefill = started.elapsed();
    if outbox.send(Update::Replying).is_err() { return Ok(false); }
    let mut decoder = IncrementalDecoder::new();
    summary.ending = loop {
        if cancel.load(Ordering::Relaxed) { break "stopped"; }
        let step_started = Instant::now();
        match session.next_token().map_err(CliError::Engine)? {
            Step::Token(token) => {
                if summary.tokens > 0 {
                    summary.decode += step_started.elapsed();
                    summary.decode_steps += 1;
                }
                summary.tokens += 1;
                let bytes = engine.tokenizer().decode_bytes(&[token], true).map_err(CliError::Engine)?;
                let text = decoder.push(&bytes).map_err(|e| CliError::Output(e.to_string()))?;
                if !text.is_empty() && outbox.send(Update::Text { text, tokens: summary.tokens }).is_err() {
                    return Ok(false);
                }
            }
            Step::Finished(reason) => break match reason {
                StopReason::StopToken(_) => "",
                StopReason::MaxNewTokens => "reply limit reached",
                StopReason::ContextLimit => "context full",
            },
        }
    };
    let trailing = decoder.finish().map_err(|e| CliError::Output(e.to_string()))?;
    if !trailing.is_empty() && outbox.send(Update::Text { text: trailing, tokens: summary.tokens }).is_err() {
        return Ok(false);
    }
    let stats = session.stats();
    summary.proposed = stats.speculative_proposed_tokens();
    summary.accepted = stats.speculative_accepted_tokens();
    summary.elapsed = started.elapsed();
    Ok(outbox.send(Update::Done(summary)).is_ok())
}

/// Keep the system instruction and latest user message, dropping only complete
/// older exchanges. The displayed transcript is untouched. Reserve reply space
/// before inference instead of failing midway through a conversation.
fn fit_prompt(tokenizer: &Tokenizer, system: &str, messages: &[Message], budget: usize)
    -> Result<(Vec<TokenId>, usize), CliError>
{
    fit_prompt_with(system, messages, budget, |text|
        tokenizer.encode(text, SpecialTokenPolicy::Allow).map_err(CliError::Engine))
}

fn fit_prompt_with(
    system: &str,
    messages: &[Message],
    budget: usize,
    mut encode: impl FnMut(&str) -> Result<Vec<TokenId>, CliError>,
) -> Result<(Vec<TokenId>, usize), CliError> {
    let mut start = 0;
    let mut removed = 0;
    loop {
        let mut formatted = vec![ChatMessage::text("system", system)];
        formatted.extend(messages[start..].iter().map(|m| ChatMessage::text(m.role, &m.text)));
        let prompt = render_qwen3_chat(&formatted, ChatTemplateOptions::default())
            .map_err(|e| CliError::Output(e.to_string()))?;
        let tokens = encode(&prompt)?;
        if tokens.len() <= budget { return Ok((tokens, removed)); }
        let next_user = messages.iter().enumerate().skip(start + 1)
            .find(|(_, message)| message.role == "user").map(|(i, _)| i);
        let Some(next) = next_user else {
            return Err(CliError::Usage(format!(
                "Latest message and system instruction need {} prompt tokens, but only {budget} fit. Shorten the message/system, lower --max-new-tokens, or increase --context.", tokens.len())));
        };
        start = next;
        removed += 1;
    }
}

#[derive(Default)]
struct Editor {
    text: String,
    // UTF-8 byte boundary, moved and deleted by grapheme rather than byte.
    cursor: usize,
}

impl Editor {
    fn insert(&mut self, text: &str) {
        let clean = display_text(&text.replace("\r\n", "\n").replace('\r', "\n"));
        self.text.insert_str(self.cursor, &clean);
        self.cursor += clean.len();
        self.align_cursor();
    }
    fn align_cursor(&mut self) {
        // Pasting before a combining mark can merge graphemes around the cursor.
        if !self.text.grapheme_indices(true).any(|(i, _)| i == self.cursor) {
            self.cursor = self.text.grapheme_indices(true).find(|(i, _)| *i > self.cursor)
                .map_or(self.text.len(), |(i, _)| i);
        }
    }
    fn left(&mut self) {
        self.cursor = self.text[..self.cursor].grapheme_indices(true).next_back().map_or(0, |(i, _)| i);
    }
    fn right(&mut self) {
        if let Some(g) = self.text[self.cursor..].graphemes(true).next() { self.cursor += g.len(); }
    }
    fn backspace(&mut self) {
        let end = self.cursor;
        self.left();
        self.text.replace_range(self.cursor..end, "");
        self.align_cursor();
    }
    fn delete(&mut self) {
        let start = self.cursor;
        self.right();
        self.text.replace_range(start..self.cursor, "");
        self.cursor = start;
        self.align_cursor();
    }
    fn take(&mut self) -> String {
        self.cursor = 0;
        std::mem::take(&mut self.text)
    }
    fn set(&mut self, text: &str) {
        self.take();
        self.insert(text);
    }
    // Hard-wrap input ourselves so the cursor and double-width graphemes use
    // exactly the same layout as the rendered text, including trailing spaces.
    fn layout(&self, width: usize) -> (Vec<String>, usize, usize) {
        let width = width.max(2);
        let mut lines = vec![String::new()];
        let mut col = 0;
        let mut cursor = (0, 0);
        for (byte, g) in self.text.grapheme_indices(true) {
            let cells = g.width();
            if g != "\n" && col + cells > width { lines.push(String::new()); col = 0; }
            if byte == self.cursor { cursor = (lines.len() - 1, col); }
            if g == "\n" { lines.push(String::new()); col = 0; }
            else {
                lines.last_mut().unwrap().push_str(g);
                col += cells;
                if col == width { lines.push(String::new()); col = 0; }
            }
        }
        if self.cursor == self.text.len() { cursor = (lines.len() - 1, col); }
        (lines, cursor.0, cursor.1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase { Loading, Idle, Reading { tokens: usize }, Replying }

/// Facts about the chosen model and device known before loading finishes.
#[derive(Clone, Debug)]
struct Info {
    model: String,
    path: PathBuf,
    device: String,
    model_bytes: u64,
    gpu: bool,
    reply_limit: usize,
    details: bool,
}

#[derive(Default)]
struct Totals {
    replies: usize,
    tokens: usize,
    decode: Duration,
    decode_steps: usize,
}

struct App {
    info: Info,
    messages: Vec<Message>,
    editor: Editor,
    device: String,
    weights: String,
    capacity: usize,
    prompt_tokens: usize,
    reply_tokens: usize,
    phase: Phase,
    started: Instant,
    phase_started: Instant,
    status: String,
    status_error: bool,
    notice: Option<(String, Instant)>,
    scroll_from_bottom: usize,
    show_help: bool,
    show_panel: bool,
    show_backdrop: bool,
    suggestion: usize,
    totals: Totals,
    last: Option<Summary>,
    /// Models that `/model` can switch to.
    models: Vec<discover::ModelEntry>,
    /// The open model picker and its highlighted row.
    picker: Option<usize>,
    /// A switch was requested and its model is loading.
    switching: bool,
}

impl App {
    fn new(info: Info, models: Vec<discover::ModelEntry>) -> Self {
        let now = Instant::now();
        Self { device: info.device.clone(), info, messages: vec![], editor: Editor::default(), weights: String::new(),
            capacity: 0, prompt_tokens: 0, reply_tokens: 0, phase: Phase::Loading, started: now, phase_started: now,
            status: String::new(), status_error: false, notice: None, scroll_from_bottom: 0, show_help: false,
            show_panel: false, show_backdrop: true, suggestion: 0, totals: Totals::default(), last: None,
            models, picker: None, switching: false }
    }
    fn busy(&self) -> bool { matches!(self.phase, Phase::Reading { .. } | Phase::Replying) }
    fn set_phase(&mut self, phase: Phase) { self.phase = phase; self.phase_started = Instant::now(); }
    fn notify(&mut self, text: impl Into<String>) { self.notice = Some((text.into(), Instant::now())); }

    fn update(&mut self, update: Update) -> Result<(), CliError> {
        match update {
            Update::Ready { backend, capacity, model } => {
                let (description, weights) = backend.rsplit_once(" · ").unwrap_or((&backend, ""));
                self.device = discover::short_backend(description);
                self.weights = match weights { "PackedBf16" => "BF16".into(), other => other.to_ascii_uppercase() };
                self.capacity = capacity;
                let seconds = self.started.elapsed().as_secs_f64();
                if self.switching {
                    self.status = format!("Switched to {model} in {seconds:.1}s");
                    if !self.messages.is_empty() { self.messages.push(Message::note(format!("now {model}"))); }
                    self.switching = false;
                } else if !self.status_error {
                    self.status = format!("Loaded in {seconds:.1}s");
                }
                if let Some(entry) = self.models.iter().find(|m| m.name == model) {
                    self.info.path = entry.path.clone();
                    self.info.model_bytes = entry.bytes;
                }
                self.info.model = model;
                self.set_phase(Phase::Idle);
            }
            Update::Reading { tokens, dropped } => {
                self.prompt_tokens = tokens;
                self.reply_tokens = 0;
                if dropped > 0 { self.notify(format!("{dropped} older turns no longer fit in the context")); }
                self.set_phase(Phase::Reading { tokens });
            }
            Update::Replying => self.set_phase(Phase::Replying),
            Update::Text { text, tokens } => {
                self.reply_tokens = tokens;
                if let Some(message) = self.messages.last_mut() { message.text.push_str(&text); }
            }
            Update::Done(summary) => {
                self.status = if summary.ending == "stopped" { "Stopped".into() } else { "Ready".into() };
                self.status_error = false;
                if let Some(message) = self.messages.last_mut().filter(|m| m.role == "assistant") {
                    message.meta = Some(summary.line(self.info.details));
                }
                if summary.tokens > 0 { self.totals.replies += 1; }
                self.totals.tokens += summary.tokens;
                self.totals.decode += summary.decode;
                self.totals.decode_steps += summary.decode_steps;
                self.last = Some(summary);
                self.set_phase(Phase::Idle);
            }
            Update::Failed(error) if self.switching => {
                // The worker now reloads the previous model; its Ready ends the switch.
                self.status = format!("Error: {error}");
                self.status_error = true;
                self.switching = false;
                self.notify("Going back to the previous model");
                self.started = Instant::now();
            }
            Update::Failed(error) => {
                self.status = format!("Error: {error}");
                self.status_error = true;
                self.set_phase(Phase::Idle);
                // A rejected prompt is not a conversation turn. Restore it to
                // the editor for correction; retain a partial generated reply.
                if self.messages.last().is_some_and(|m| m.role == "assistant" && m.text.is_empty()) {
                    self.messages.pop();
                    if let Some(user) = self.messages.pop() {
                        if self.editor.text.is_empty() { self.editor.insert(&user.text); }
                    }
                }
            }
            Update::Fatal(error) => return Err(CliError::Output(error)),
        }
        Ok(())
    }

    /// Completions for the message line: commands, or model names after `/model `.
    fn palette(&self) -> Vec<(String, String)> {
        let text = self.editor.text.as_str();
        if let Some(query) = text.strip_prefix("/model ") {
            if query.contains('\n') { return Vec::new(); }
            let query = query.trim().to_ascii_lowercase();
            return self.models.iter().filter(|m| m.name.to_ascii_lowercase().contains(&query)).map(|m| {
                let current = if m.path == self.info.path { " · current" } else { "" };
                (format!("/model {}", m.name), format!("{}{current}", discover::format_bytes(m.bytes)))
            }).collect();
        }
        if !text.starts_with('/') || text.contains(char::is_whitespace) { return Vec::new(); }
        COMMANDS.iter().filter(|(name, _)| name.starts_with(text)).map(|(n, a)| (n.to_string(), a.to_string())).collect()
    }

    /// Ask the worker to swap models; returns whether the switch started. The
    /// transcript stays; the next reply re-reads it with the new model.
    fn switch_to(&mut self, index: usize, worker: &Worker) -> Result<bool, CliError> {
        let Some(entry) = self.models.get(index).cloned() else { return Ok(false) };
        if self.busy() { self.notify("Stop the reply first (esc), then switch"); return Ok(false); }
        if self.phase == Phase::Loading { self.notify("Wait for the current model to finish loading"); return Ok(false); }
        if entry.path == self.info.path { self.notify(format!("Already using {}", entry.name)); return Ok(false); }
        worker.requests.send(Request::Switch(entry.path.clone())).map_err(|_| CliError::Output("Inference worker stopped".into()))?;
        self.status = format!("Switching to {}", entry.name);
        self.status_error = false;
        self.info.model = entry.name;
        self.info.model_bytes = entry.bytes;
        self.switching = true;
        self.started = Instant::now();
        self.set_phase(Phase::Loading);
        Ok(true)
    }

    fn open_picker(&mut self) {
        if self.models.is_empty() { self.notify("No other models were found"); return; }
        self.picker = Some(self.models.iter().position(|m| m.path == self.info.path).unwrap_or(0));
    }

    fn submit(&mut self, worker: &Worker) -> Result<bool, CliError> {
        match self.editor.text.trim() {
            "/quit" | "/exit" => return Ok(true),
            "/help" | "/?" => { self.editor.take(); self.show_help = true; return Ok(false); }
            "/panel" => { self.editor.take(); self.show_panel = !self.show_panel; return Ok(false); }
            "/bg" => { self.editor.take(); self.show_backdrop = !self.show_backdrop; return Ok(false); }
            "/model" => { self.editor.take(); self.open_picker(); return Ok(false); }
            text if text.starts_with("/model ") => {
                let query = text["/model ".len()..].trim().to_ascii_lowercase();
                let found = discover::find(&self.models, &query).map(|m| m.path.clone()).or_else(|| {
                    let mut matches = self.models.iter().filter(|m| m.name.to_ascii_lowercase().contains(&query));
                    match (matches.next(), matches.next()) { (Some(only), None) => Some(only.path.clone()), _ => None }
                });
                match found.and_then(|path| self.models.iter().position(|m| m.path == path)) {
                    Some(index) => if self.switch_to(index, worker)? { self.editor.take(); },
                    None => self.notify(format!("No model matches \u{201c}{}\u{201d}; type /model to choose", query)),
                }
                return Ok(false);
            }
            "/new" | "/clear" => {
                if self.busy() { self.notify("Stop the reply first (esc)"); }
                else {
                    self.editor.take(); self.messages.clear(); self.scroll_from_bottom = 0;
                    self.prompt_tokens = 0; self.reply_tokens = 0;
                    self.status = "New conversation · the model stays loaded".into();
                    self.status_error = false;
                }
                return Ok(false);
            }
            "" => return Ok(false),
            _ => {}
        }
        if self.phase == Phase::Loading { self.notify("Still loading · your message is kept"); return Ok(false); }
        if self.busy() { self.notify("A reply is in progress · esc stops it"); return Ok(false); }
        let text = self.editor.take();
        self.messages.push(Message::user(text));
        let history = self.messages.iter()
            .filter(|m| m.role != "note" && (m.role != "assistant" || !m.text.is_empty())).cloned().collect();
        worker.cancel.store(false, Ordering::Relaxed);
        worker.requests.send(Request::Reply(history)).map_err(|_| CliError::Output("Inference worker stopped".into()))?;
        self.messages.push(Message::assistant(""));
        self.scroll_from_bottom = 0;
        self.status_error = false;
        self.set_phase(Phase::Reading { tokens: 0 });
        Ok(false)
    }

    fn stop(&mut self, worker: &Worker) {
        worker.cancel.store(true, Ordering::Relaxed);
        self.notify("Stopping after the current step");
    }

    fn key(&mut self, key: KeyEvent, worker: &Worker) -> Result<bool, CliError> {
        if key.kind == KeyEventKind::Release { return Ok(false); }
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        if ctrl && key.code == KeyCode::Char('c') {
            if self.busy() { self.stop(worker); return Ok(false); }
            return Ok(true);
        }
        if self.show_help { self.show_help = false; return Ok(false); }
        if let Some(selected) = self.picker {
            let count = self.models.len().max(1);
            match key.code {
                KeyCode::Up | KeyCode::Char('k') => self.picker = Some((selected + count - 1) % count),
                KeyCode::Down | KeyCode::Char('j') | KeyCode::Tab => self.picker = Some((selected + 1) % count),
                KeyCode::Enter => { self.picker = None; self.switch_to(selected, worker)?; }
                KeyCode::Esc | KeyCode::Char('q') => self.picker = None,
                _ => {}
            }
            return Ok(false);
        }
        match key.code {
            KeyCode::F(1) => self.show_help = true,
            KeyCode::F(2) => self.show_panel = !self.show_panel,
            KeyCode::F(3) => self.show_backdrop = !self.show_backdrop,
            KeyCode::Esc => if self.busy() { self.stop(worker) } else if self.editor.text.starts_with('/') { self.editor.take(); },
            KeyCode::Enter if key.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) => self.editor.insert("\n"),
            KeyCode::Enter => return self.submit(worker),
            KeyCode::Char('j') if ctrl => self.editor.insert("\n"),
            KeyCode::Char('u') if ctrl => { self.editor.take(); }
            KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => self.editor.insert(&c.to_string()),
            KeyCode::Tab => {
                if let Some((name, _)) = self.palette().first() { let name = name.clone(); self.editor.set(&name); }
                else if self.editor.text.is_empty() {
                    self.editor.insert(SUGGESTIONS[self.suggestion % SUGGESTIONS.len()]);
                    self.suggestion += 1;
                }
            }
            KeyCode::Backspace => self.editor.backspace(),
            KeyCode::Delete => self.editor.delete(),
            KeyCode::Left => self.editor.left(),
            KeyCode::Right => self.editor.right(),
            KeyCode::Home => self.editor.cursor = 0,
            KeyCode::End => self.editor.cursor = self.editor.text.len(),
            KeyCode::Up => self.scroll_from_bottom = self.scroll_from_bottom.saturating_add(3),
            KeyCode::Down => self.scroll_from_bottom = self.scroll_from_bottom.saturating_sub(3),
            KeyCode::PageUp => self.scroll_from_bottom = self.scroll_from_bottom.saturating_add(10),
            KeyCode::PageDown => self.scroll_from_bottom = self.scroll_from_bottom.saturating_sub(10),
            _ => {}
        }
        Ok(false)
    }

    fn live_rate(&self) -> f64 {
        let elapsed = self.phase_started.elapsed().as_secs_f64();
        if self.phase != Phase::Replying || elapsed < 0.25 { return 0.0; }
        self.reply_tokens as f64 / elapsed
    }

    /// A rough share of the typical load time, from measured seconds per GB.
    fn load_estimate(&self) -> Option<f64> {
        if self.info.model_bytes == 0 { return None; }
        let per_gb = if self.info.gpu { 2.0 } else { 2.5 };
        let expected = self.info.model_bytes as f64 / 1e9 * per_gb + 1.5;
        Some((self.started.elapsed().as_secs_f64() / expected).min(0.95))
    }

    fn draw(&mut self, frame: &mut Frame) {
        let area = frame.area();
        if area.width < 30 || area.height < 10 {
            frame.render_widget(Paragraph::new("Enlarge the terminal").fg(STONE), area);
            return;
        }
        // The painting recedes once a conversation is under way.
        let painting = self.show_backdrop.then(||
            ui::backdrop(frame.buffer_mut(), area, if self.messages.is_empty() { 0.34 } else { 0.24 }));
        let panel = self.show_panel && area.width >= 64 + PANEL_WIDTH;
        let usable = Rect { width: area.width.saturating_sub(if panel { PANEL_WIDTH } else { 0 }), ..area };
        let column_width = usable.width.saturating_sub(6).min(COLUMN_WIDTH);
        let column_x = usable.x + (usable.width - column_width) / 2;
        let (input_lines, cursor_row, cursor_col) = self.editor.layout(column_width.saturating_sub(2) as usize);
        let input_height = (input_lines.len() as u16).clamp(1, 6).min(area.height.saturating_sub(8));
        let [header, top_rule, body, bottom_rule, input, footer] = Layout::vertical([
            Constraint::Length(1), Constraint::Length(1), Constraint::Min(1),
            Constraint::Length(1), Constraint::Length(input_height), Constraint::Length(1),
        ]).areas(usable);
        let column = |row: Rect| Rect { x: column_x, width: column_width, ..row };
        self.draw_header(frame, column(header));
        for rule in [top_rule, bottom_rule] {
            frame.render_widget(Paragraph::new(Span::styled("─".repeat(column_width as usize), Style::new().fg(SHADOW))), column(rule));
        }
        let body_area = column(Rect { y: body.y + 1, height: body.height.saturating_sub(1), ..body });
        if self.messages.is_empty() { self.draw_welcome(frame, body_area); }
        else { self.draw_transcript(frame, body_area); }
        self.draw_input(frame, column(input), input_lines, cursor_row, cursor_col);
        self.draw_footer(frame, column(footer));
        if panel { self.draw_panel(frame, Rect { x: area.right() - PANEL_WIDTH, width: PANEL_WIDTH, ..area }); }
        self.draw_palette(frame, column(input));
        if let Some(selected) = self.picker { self.draw_picker(frame, area, selected); }
        if self.show_help { draw_help(frame, area); }
        if let Some(painting) = painting { painting.settle(frame.buffer_mut()); }
    }

    fn status_word(&self) -> Span<'static> {
        match self.phase {
            Phase::Loading => Span::styled(format!("loading {:.0}s", self.started.elapsed().as_secs_f64()), Style::new().fg(STONE)),
            Phase::Idle if self.status_error => Span::styled("error", Style::new().fg(WINE)),
            Phase::Idle => Span::styled("ready", Style::new().fg(OLIVE)),
            Phase::Reading { .. } => Span::styled("reading", Style::new().fg(STONE)),
            Phase::Replying => {
                let rate = self.live_rate();
                Span::styled(if rate > 0.0 { format!("{rate:.1} tok/s") } else { "writing".into() }, Style::new().fg(GOLD))
            }
        }
    }

    fn draw_header(&self, frame: &mut Frame, area: Rect) {
        let status = self.status_word();
        let status_width = status.content.width() as u16;
        let mut details = display_text(&self.info.model);
        details.push_str(&format!(" · {}", display_text(&self.device)));
        if !self.weights.is_empty() { details.push_str(&format!(" · {}", self.weights)); }
        let room = (area.width as usize).saturating_sub(ui::WORDMARK.len() + 4 + status_width as usize + 2);
        let left = Line::from(vec![
            Span::styled(ui::WORDMARK, Style::new().fg(GOLD).add_modifier(Modifier::BOLD)),
            Span::raw("    "),
            Span::styled(ui::truncate(&details, room), Style::new().fg(STONE)),
        ]);
        let [left_area, right_area] = Layout::horizontal([Constraint::Min(1), Constraint::Length(status_width)]).areas(area);
        frame.render_widget(Paragraph::new(left), left_area);
        frame.render_widget(Paragraph::new(Line::from(status)), right_area);
    }

    fn draw_welcome(&self, frame: &mut Frame, area: Rect) {
        let mut lines = vec![
            Line::from(Span::styled(ui::WORDMARK, Style::new().fg(GOLD).add_modifier(Modifier::BOLD))),
            Line::from(Span::styled(ui::TAGLINE, Style::new().fg(STONE).add_modifier(Modifier::ITALIC))),
            Line::from(""),
        ];
        let mut facts = vec![display_text(&self.info.model), ui::truncate(&display_text(&self.device), 44)];
        if self.capacity > 0 { facts.push(format!("{} token context", self.capacity)); }
        lines.push(Line::from(Span::styled(facts.join("  ·  "), Style::new().fg(STONE))));
        if self.phase == Phase::Loading {
            let seconds = self.started.elapsed().as_secs_f64();
            lines.push(Line::from(Span::styled(format!("Loading the model onto the {}{}",
                if self.info.gpu { "GPU" } else { "CPU" }, ui::ellipsis(self.started.elapsed())), Style::new().fg(IVORY))));
            let mut progress = match self.load_estimate() { Some(ratio) => ui::bar(ratio, 28, GOLD), None => ui::bar(0.0, 28, GOLD) };
            progress.push(Span::styled(format!("  {seconds:.0}s"), Style::new().fg(SHADOW)));
            lines.push(Line::from(progress));
        } else {
            lines.push(Line::from(Span::styled("Ready.", Style::new().fg(OLIVE))));
            lines.push(Line::from(""));
        }
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled("Some things to ask", Style::new().fg(STONE).add_modifier(Modifier::ITALIC))));
        // Padded to one width so the centred list stays left-aligned.
        let longest = SUGGESTIONS.iter().map(|s| s.width()).max().unwrap_or(0);
        let next = self.suggestion % SUGGESTIONS.len();
        for (i, suggestion) in SUGGESTIONS.iter().enumerate() {
            let style = if i == next { Style::new().fg(IVORY) } else { Style::new().fg(STONE) };
            lines.push(Line::from(vec![Span::styled(format!("{}  ", i + 1), Style::new().fg(GOLD)),
                Span::styled(format!("{suggestion:<longest$}"), style)]));
        }
        lines.push(Line::from(Span::styled("tab inserts the next one", Style::new().fg(STONE).add_modifier(Modifier::ITALIC))));
        let top = area.height.saturating_sub(lines.len() as u16) / 2;
        let block = Rect { y: area.y + top, height: area.height - top, ..area };
        frame.render_widget(Paragraph::new(lines).alignment(Alignment::Center), block);
    }

    /// Every visual row of the conversation, wrapped to `width` cells.
    fn transcript(&self, width: usize) -> Vec<Line<'static>> {
        let mut lines = Vec::new();
        let last = self.messages.len().saturating_sub(1);
        let elapsed = self.phase_started.elapsed();
        let text_width = width.saturating_sub(2);
        for (index, message) in self.messages.iter().enumerate() {
            let text = display_text(&message.text);
            if message.role == "note" {
                lines.push(Line::from(Span::styled(format!("— {text} —"), Style::new().fg(SHADOW).add_modifier(Modifier::ITALIC))).centered());
                lines.push(Line::from(""));
                continue;
            }
            let user = message.role == "user";
            let active = !user && index == last && self.busy();
            let label = if user { Span::styled("You", Style::new().fg(GOLD).add_modifier(Modifier::BOLD)) }
                else { Span::styled("Infen", Style::new().fg(STONE).add_modifier(Modifier::BOLD)) };
            lines.push(Line::from(label));
            let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
            if user {
                for line in text.split('\n') {
                    rows.extend(ui::wrap(&[Span::styled(line.to_owned(), Style::new().fg(IVORY))], text_width, 0));
                }
            } else if !text.is_empty() {
                for rendered in ui::markdown(&text) { rows.extend(ui::wrap(&rendered.spans, text_width, rendered.hang)); }
            }
            if active && text.is_empty() {
                let waiting = match self.phase {
                    Phase::Reading { tokens } if tokens > 0 => format!("reading {tokens} tokens"),
                    Phase::Reading { .. } => "preparing".into(),
                    _ => "thinking".into(),
                };
                rows.push(vec![Span::styled(format!("{waiting}{}", ui::ellipsis(elapsed)), Style::new().fg(STONE).add_modifier(Modifier::ITALIC))]);
            } else if active && (elapsed.as_millis() / 500) % 2 == 0 {
                if let Some(row) = rows.last_mut() { row.push(Span::styled("▍", Style::new().fg(GOLD))); }
            }
            for row in rows {
                let mut spans = vec![Span::raw("  ")];
                spans.extend(row);
                lines.push(Line::from(spans));
            }
            if let Some(meta) = &message.meta {
                let text = if message.text.is_empty() { format!("{meta} · stopped before replying") } else { meta.clone() };
                lines.push(Line::from(Span::styled(format!("  {text}"), Style::new().fg(SHADOW).add_modifier(Modifier::ITALIC))));
            }
            lines.push(Line::from(""));
        }
        lines
    }

    fn draw_transcript(&mut self, frame: &mut Frame, area: Rect) {
        let lines = self.transcript(area.width as usize);
        let max_scroll = lines.len().saturating_sub(area.height as usize);
        self.scroll_from_bottom = self.scroll_from_bottom.min(max_scroll);
        let top = max_scroll - self.scroll_from_bottom;
        let total = lines.len();
        frame.render_widget(Paragraph::new(lines).scroll((top.min(u16::MAX as usize) as u16, 0)), area);
        if self.scroll_from_bottom > 0 {
            let hint = format!("{} more lines below · page down", total - (top + area.height as usize).min(total));
            let width = hint.width() as u16;
            if width < area.width {
                frame.render_widget(Paragraph::new(Span::styled(hint, Style::new().fg(STONE).add_modifier(Modifier::ITALIC))),
                    Rect::new(area.right() - width, area.bottom() - 1, width, 1));
            }
        }
    }

    fn draw_panel(&self, frame: &mut Frame, area: Rect) {
        frame.render_widget(Clear, area);
        let block = Block::new().borders(Borders::LEFT).border_style(Style::new().fg(SHADOW)).padding(Padding::new(2, 1, 1, 0));
        let inner = block.inner(area);
        frame.render_widget(block, area);
        let width = inner.width as usize;
        let label = |text: &'static str| Line::from(Span::styled(text, Style::new().fg(SHADOW).add_modifier(Modifier::BOLD)));
        let value = |text: String| Line::from(Span::styled(text, Style::new().fg(IVORY)));
        let quiet = |text: String| Line::from(Span::styled(text, Style::new().fg(STONE)));
        let rate = match self.phase {
            Phase::Replying => Some(self.live_rate()).filter(|r| *r > 0.0),
            _ => self.last.as_ref().and_then(Summary::rate),
        };
        let used = (self.prompt_tokens + self.reply_tokens).min(self.capacity.max(1));
        let ratio = if self.capacity == 0 { 0.0 } else { used as f64 / self.capacity as f64 };
        let mut lines = vec![label("SPEED"),
            value(rate.map_or("—".into(), |r| format!("{r:.1} tok/s"))), Line::from(""),
            label("CONTEXT"), Line::from(ui::bar(ratio, width.saturating_sub(1), GOLD)),
            quiet(format!("{used} of {} tokens", self.capacity.max(used))), Line::from(""), label("LAST REPLY")];
        match &self.last {
            Some(last) => {
                lines.push(value(format!("{} tokens in {:.1}s", last.tokens, last.elapsed.as_secs_f64())));
                lines.push(quiet(format!("read {} tokens in {:.2}s", last.prompt_tokens, last.prefill.as_secs_f64())));
            }
            None => lines.push(quiet("none yet".into())),
        }
        lines.push(Line::from(""));
        lines.push(label("SESSION"));
        lines.push(value(format!("{} replies · {} tokens", self.totals.replies, self.totals.tokens)));
        if self.totals.decode_steps > 0 && !self.totals.decode.is_zero() {
            lines.push(quiet(format!("average {:.1} tok/s", self.totals.decode_steps as f64 / self.totals.decode.as_secs_f64())));
        }
        lines.push(Line::from(""));
        lines.push(label("ENGINE"));
        lines.push(value(ui::truncate(&display_text(&self.info.model), width)));
        lines.push(quiet(ui::truncate(&display_text(&self.device), width)));
        let weights = if self.weights.is_empty() { "…".to_owned() } else { self.weights.clone() };
        lines.push(quiet(format!("{weights} · greedy · offline")));
        lines.push(quiet(format!("replies up to {} tokens", self.info.reply_limit)));
        frame.render_widget(Paragraph::new(lines), inner);
    }

    fn draw_input(&self, frame: &mut Frame, area: Rect, lines: Vec<String>, cursor_row: usize, cursor_col: usize) {
        let idle = !self.busy() && self.phase != Phase::Loading;
        let [prompt, text] = Layout::horizontal([Constraint::Length(2), Constraint::Min(1)]).areas(area);
        frame.render_widget(Paragraph::new(Span::styled("›", Style::new().fg(if idle { GOLD } else { SHADOW }).add_modifier(Modifier::BOLD))), prompt);
        let visible_rows = area.height as usize;
        let first_line = cursor_row.saturating_sub(visible_rows.saturating_sub(1));
        let content: Vec<Line> = if self.editor.text.is_empty() {
            let placeholder = match self.phase {
                Phase::Loading => "The model is loading; you can start typing",
                Phase::Reading { .. } | Phase::Replying => "esc stops the reply",
                Phase::Idle => "Write a message",
            };
            vec![Line::from(Span::styled(placeholder, Style::new().fg(SHADOW).add_modifier(Modifier::ITALIC)))]
        } else {
            lines.into_iter().skip(first_line).map(|line| Line::from(Span::styled(line, Style::new().fg(IVORY)))).collect()
        };
        frame.render_widget(Paragraph::new(content), text);
        if !self.show_help {
            frame.set_cursor_position(Position::new(text.x + cursor_col as u16, text.y + (cursor_row - first_line) as u16));
        }
    }

    /// The `/model` chooser: the conversation stays and continues with the new model.
    fn draw_picker(&self, frame: &mut Frame, area: Rect, selected: usize) {
        let name_width = self.models.iter().map(|m| m.name.width()).max().unwrap_or(0) + 3;
        let mut lines = vec![Line::from(Span::styled("The conversation continues with the model you choose.",
            Style::new().fg(STONE).add_modifier(Modifier::ITALIC))), Line::from("")];
        for (i, model) in self.models.iter().enumerate() {
            let current = model.path == self.info.path;
            let (marker, style) = if i == selected { ("› ", Style::new().fg(IVORY).add_modifier(Modifier::BOLD)) } else { ("  ", Style::new().fg(STONE)) };
            lines.push(Line::from(vec![Span::styled(marker, Style::new().fg(GOLD)),
                Span::styled(format!("{:<name_width$}", model.name), style),
                Span::styled(discover::format_bytes(model.bytes), Style::new().fg(SHADOW)),
                Span::styled(if current { "   current" } else { "" }, Style::new().fg(GOLD).add_modifier(Modifier::ITALIC))]));
        }
        lines.push(Line::from(""));
        lines.push(ui::hints(&[("↑↓", "choose"), ("enter", "switch"), ("esc", "cancel")]));
        let popup = ui::centered(area, 62, lines.len() as u16 + 4);
        frame.render_widget(Clear, popup);
        frame.render_widget(Paragraph::new(lines).block(Block::bordered().border_style(Style::new().fg(SHADOW))
            .title(Line::from(Span::styled(" Model ", Style::new().fg(IVORY)))).padding(Padding::new(3, 3, 1, 1))), popup);
    }

    /// Slash-command suggestions just above the message line.
    fn draw_palette(&self, frame: &mut Frame, input: Rect) {
        let matches = self.palette();
        if matches.is_empty() || self.show_help { return; }
        let height = matches.len() as u16 + 2;
        let name_width = matches.iter().map(|(name, _)| name.width()).max().unwrap_or(0) + 2;
        let width = (name_width as u16 + 30).max(50).min(input.width);
        if input.y < height + 1 || width < 24 { return; }
        let popup = Rect::new(input.x, input.y - height - 1, width, height);
        let lines: Vec<Line> = matches.iter().enumerate().map(|(i, (name, about))| Line::from(vec![
            Span::styled(if i == 0 { "› " } else { "  " }, Style::new().fg(GOLD)),
            Span::styled(format!("{name:<name_width$}"), Style::new().fg(if i == 0 { IVORY } else { STONE })),
            Span::styled(about.clone(), Style::new().fg(SHADOW)),
        ])).collect();
        frame.render_widget(Clear, popup);
        frame.render_widget(Paragraph::new(lines).block(Block::bordered().border_style(Style::new().fg(SHADOW))
            .title_bottom(Line::from(Span::styled(" tab completes ", Style::new().fg(SHADOW))).right_aligned())), popup);
    }

    fn draw_footer(&self, frame: &mut Frame, area: Rect) {
        let notice = self.notice.as_ref().filter(|(_, at)| at.elapsed() < NOTICE_FOR).map(|(text, _)| text.clone());
        let left = match (notice, self.phase) {
            (Some(text), _) => Span::styled(display_text(&text), Style::new().fg(IVORY)),
            (None, Phase::Idle) => Span::styled(display_text(&self.status), Style::new().fg(if self.status_error { WINE } else { SHADOW })),
            (None, Phase::Loading) => Span::styled(format!("Loading {}", display_text(&self.info.model)), Style::new().fg(SHADOW)),
            (None, Phase::Reading { tokens }) => Span::styled(format!("Reading {tokens} prompt tokens"), Style::new().fg(SHADOW)),
            (None, Phase::Replying) => Span::styled(format!("{} tokens written", self.reply_tokens), Style::new().fg(SHADOW)),
        };
        let all = [("enter", "send"), ("esc", "stop"), ("F1", "help"), ("ctrl+c", "quit")];
        let mut keys = ui::hints(&all);
        let mut count = all.len();
        while count > 1 && keys.width() as u16 + 20 > area.width { count -= 1; keys = ui::hints(&all[..count]); }
        let keys_width = keys.width() as u16;
        let [left_area, right_area] = Layout::horizontal([Constraint::Min(1), Constraint::Length(keys_width)]).areas(area);
        frame.render_widget(Paragraph::new(Line::from(left)), left_area);
        if area.width > keys_width + 10 { frame.render_widget(Paragraph::new(keys), right_area); }
    }
}

fn draw_help(frame: &mut Frame, area: Rect) {
    let key = |k: &'static str, what: &'static str| Line::from(vec![
        Span::styled(format!("{k:<18}"), Style::new().fg(STONE)), Span::styled(what, Style::new().fg(IVORY))]);
    let heading = |text: &'static str| Line::from(Span::styled(text, Style::new().fg(GOLD).add_modifier(Modifier::BOLD)));
    let lines = vec![
        heading("Keys"),
        key("enter", "send your message"),
        key("alt+enter", "new line (also ctrl+j)"),
        key("esc", "stop the reply"),
        key("ctrl+c", "stop, or quit when idle"),
        key("↑ ↓  pgup pgdn", "scroll the conversation"),
        key("tab", "a suggestion, or complete a /command"),
        key("ctrl+u", "clear the message"),
        key("F2", "statistics panel"),
        key("F3", "the painting"),
        Line::from(""),
        heading("Commands"),
        key("/new", "fresh conversation, model stays loaded"),
        key("/model", "switch model, keeping the conversation"),
        key("/panel  /bg", "toggle the panel or the painting"),
        key("/quit", "exit infen"),
        Line::from(""),
        Line::from(Span::styled("Greedy decoding. No tools. Nothing leaves this machine.", Style::new().fg(SHADOW).add_modifier(Modifier::ITALIC))),
    ];
    let popup = ui::centered(area, 66, lines.len() as u16 + 4);
    frame.render_widget(Clear, popup);
    frame.render_widget(Paragraph::new(lines).block(Block::bordered().border_style(Style::new().fg(SHADOW))
        .title(Line::from(Span::styled(" Help ", Style::new().fg(IVORY))))
        .title_bottom(Line::from(Span::styled(" any key closes ", Style::new().fg(SHADOW))).right_aligned())
        .padding(Padding::new(3, 3, 1, 1))), popup);
}

pub(super) struct Screen {
    pub terminal: Terminal<CrosstermBackend<Stdout>>,
}

fn restore_terminal() {
    let _ = execute!(io::stdout(), DisableBracketedPaste, LeaveAlternateScreen, crossterm::cursor::Show);
    let _ = terminal::disable_raw_mode();
}

impl Screen {
    pub(super) fn enter() -> io::Result<Self> {
        terminal::enable_raw_mode()?;
        let result = (|| {
            execute!(io::stdout(), EnterAlternateScreen, EnableBracketedPaste)?;
            let terminal = Terminal::new(CrosstermBackend::new(io::stdout()))?;
            Ok(Self { terminal })
        })();
        if result.is_err() { restore_terminal(); }
        result
    }
}

impl Drop for Screen {
    fn drop(&mut self) { restore_terminal(); }
}

pub(super) fn run(options: ChatOptions) -> Result<(), CliError> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(CliError::Usage("chat needs an interactive terminal; use `infen generate --model … --prompt …` for pipes".into()));
    }
    let mut screen = Screen::enter()?;
    run_on(&mut screen, options)
}

/// Chat in an already-entered screen, so the launcher hands over without flicker.
pub(super) fn run_on(screen: &mut Screen, options: ChatOptions) -> Result<(), CliError> {
    let generation = &options.generation;
    let gpu = matches!(generation.execution_device, ExecutionDevice::Vulkan { .. });
    let models = discover::models(&discover::search_roots());
    let info = Info {
        model: discover::model_label(&generation.model),
        path: generation.model.clone(),
        device: if gpu { "GPU".into() } else { "CPU".into() },
        model_bytes: discover::weight_bytes(&generation.model),
        gpu,
        reply_limit: generation.max_new_tokens,
        details: generation.timings,
    };
    let worker = Worker::spawn(options)?;
    let mut app = App::new(info, models);
    loop {
        // Limit per-frame processing to keep keyboard latency bounded under load.
        for _ in 0..256 {
            match worker.updates.try_recv() {
                Ok(update) => app.update(update)?,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Err(CliError::Output("Inference worker stopped unexpectedly".into())),
            }
        }
        screen.terminal.draw(|frame| app.draw(frame))?;
        if event::poll(Duration::from_millis(40))? {
            match event::read()? {
                Event::Key(key) if app.key(key, &worker)? => return Ok(()),
                Event::Paste(text) => app.editor.insert(&text),
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;

    fn models() -> Vec<discover::ModelEntry> {
        ["0.6", "1.7"].iter().enumerate().map(|(i, size)| discover::ModelEntry {
            name: format!("Qwen3-{size}B"), path: PathBuf::from(format!("checkpoints/Qwen3-{size}B")),
            bytes: 1_500_000_000 * (i as u64 + 1),
        }).collect()
    }

    fn app() -> App {
        App::new(Info { model: "Qwen3-0.6B".into(), path: PathBuf::from("checkpoints/Qwen3-0.6B"), device: "GPU".into(),
            model_bytes: 1_500_000_000, gpu: true, reply_limit: DEFAULT_MAX_NEW_TOKENS, details: false }, models())
    }

    fn render(app: &mut App, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| app.draw(frame)).unwrap();
        terminal.backend().buffer().content.iter().map(|c| c.symbol()).collect()
    }

    fn test_worker() -> (Worker, mpsc::Receiver<Request>, mpsc::SyncSender<Update>) {
        let (requests, inbox) = mpsc::channel();
        let (outbox, updates) = mpsc::sync_channel(32);
        let worker = Worker { requests, updates, cancel: Arc::new(AtomicBool::new(false)),
            shutdown: Arc::new(AtomicBool::new(false)), _thread: thread::spawn(|| {}) };
        (worker, inbox, outbox)
    }

    fn ready(app: &mut App) {
        ready_as(app, "Qwen3-0.6B");
    }

    fn ready_as(app: &mut App, model: &str) {
        app.update(Update::Ready { backend: "Vulkan 0: NVIDIA GeForce RTX 3050 6GB Laptop GPU (vendor=0x10de) · PackedBf16".into(),
            capacity: 4096, model: model.into() }).unwrap();
    }

    #[test]
    fn editor_moves_and_deletes_whole_graphemes() {
        let mut editor = Editor::default();
        editor.insert("a界e\u{301}👩‍💻");
        editor.left(); editor.backspace();
        assert_eq!(editor.text, "a界👩‍💻");
        editor.left(); editor.delete();
        assert_eq!(editor.text, "a👩‍💻");
        editor.right(); editor.backspace();
        assert_eq!(editor.text, "a");
        editor.insert("\r\nnext\u{1b}\u{7}");
        assert_eq!(editor.text, "a\nnext");
        editor.text = "a\n\u{301}".into();
        editor.cursor = 1;
        editor.delete();
        assert_eq!(editor.text, "a\u{301}");
        assert_eq!(editor.cursor, editor.text.len());
        editor.backspace();
        assert!(editor.text.is_empty());
    }

    #[test]
    fn editor_wraps_wide_text_and_places_cursor() {
        let mut editor = Editor::default();
        editor.insert("a界bc\n界");
        let (lines, row, col) = editor.layout(4);
        assert_eq!(lines, ["a界b", "c", "界"]);
        assert_eq!((row, col), (2, 2));
        editor.cursor = "a界".len();
        assert_eq!(editor.layout(4).1, 0);
        assert_eq!(editor.layout(4).2, 3);
    }

    #[test]
    fn formatting_keeps_history_and_non_thinking_template() {
        let messages = vec![Message::user("hello"), Message::assistant("hi"), Message::user("remember?")];
        let mut captured = String::new();
        let (_, removed) = fit_prompt_with("be helpful", &messages, 1000, |text| {
            captured = text.into(); Ok(vec![TokenId::new(0); text.len()])
        }).unwrap();
        assert_eq!(removed, 0);
        assert!(captured.contains("<|im_start|>system\nbe helpful<|im_end|>"));
        assert!(captured.contains("<|im_start|>assistant\nhi<|im_end|>"));
        assert!(captured.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn context_drops_complete_turns_not_system_or_latest_question() {
        let messages = vec![Message::user("old question".repeat(20)), Message::assistant("old answer".repeat(20)),
            Message::user("latest")];
        let mut captured = String::new();
        let (_, removed) = fit_prompt_with("system", &messages, 150, |text| {
            captured = text.into(); Ok(vec![TokenId::new(0); text.len()])
        }).unwrap();
        assert_eq!(removed, 1);
        assert!(captured.contains("system")); assert!(captured.contains("latest"));
        assert!(!captured.contains("old question")); assert!(!captured.contains("old answer"));
        let error = fit_prompt_with("system", &messages, 1, |text| Ok(vec![TokenId::new(0); text.len()])).unwrap_err();
        assert!(error.to_string().contains("Latest message"));
        assert_eq!(messages.len(), 3);
    }

    #[test]
    fn rejected_prompt_is_restored_and_streaming_updates_are_retained() {
        let mut app = app();
        app.messages = vec![Message::user("too long"), Message::assistant("")];
        app.phase = Phase::Replying;
        app.update(Update::Failed("limit".into())).unwrap();
        assert!(!app.busy()); assert!(app.messages.is_empty()); assert_eq!(app.editor.text, "too long");
        assert!(app.status_error);
        app.messages.push(Message::assistant(""));
        app.update(Update::Text { text: "partial".into(), tokens: 1 }).unwrap();
        app.update(Update::Done(Summary { ending: "stopped", tokens: 1, ..Summary::default() })).unwrap();
        assert_eq!(app.messages[0].text, "partial"); assert!(!app.busy());
        assert_eq!(app.status, "Stopped");
        assert_eq!(app.messages[0].meta.as_deref(), Some("1 tokens · 0.0s · stopped"));
        assert_eq!(app.totals.replies, 1);
    }

    #[test]
    fn summary_reports_decode_rate_and_optional_details() {
        let summary = Summary { tokens: 65, decode_steps: 64, decode: Duration::from_secs(2), prompt_tokens: 39,
            prefill: Duration::from_millis(440), elapsed: Duration::from_millis(2500), dropped: 1,
            proposed: 8, accepted: 5, ..Summary::default() };
        assert_eq!(summary.line(false), "32.0 tok/s · 65 tokens · 2.5s · 1 older turns outside context");
        assert!(summary.line(true).ends_with("prefill 39 tokens in 0.44s · speculation 5/8 accepted"));
    }

    #[test]
    fn controls_submit_history_cancel_and_reset_without_reloading() {
        let (worker, inbox, outbox) = test_worker();
        let mut app = app();
        app.editor.insert("too early");
        app.submit(&worker).unwrap();
        assert_eq!(app.editor.text, "too early", "kept while loading");
        app.editor.take();
        ready(&mut app);
        assert_eq!(app.device, "GPU · NVIDIA GeForce RTX 3050 6GB Laptop GPU");
        assert_eq!(app.weights, "BF16");
        app.editor.insert("hello");
        assert!(!app.submit(&worker).unwrap());
        assert_eq!(inbox.recv().unwrap(), Request::Reply(vec![Message::user("hello")]));
        assert!(app.busy()); assert!(app.editor.text.is_empty());
        assert!(!app.key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE), &worker).unwrap());
        assert!(worker.cancel.load(Ordering::Relaxed));
        app.update(Update::Text { text: "hi".into(), tokens: 1 }).unwrap();
        app.update(Update::Done(Summary { ending: "stopped", ..Summary::default() })).unwrap();
        app.editor.insert("second");
        app.submit(&worker).unwrap();
        let Request::Reply(history) = inbox.recv().unwrap() else { panic!("expected a reply request") };
        assert_eq!(history.len(), 3);
        assert!(!worker.cancel.load(Ordering::Relaxed));
        app.update(Update::Done(Summary::default())).unwrap();
        app.editor.insert("/new");
        app.submit(&worker).unwrap();
        assert!(app.messages.is_empty());
        assert_ne!(app.phase, Phase::Loading);
        app.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &worker).unwrap();
        assert_eq!(app.editor.text, SUGGESTIONS[0]);
        app.editor.take();
        app.editor.insert("/pa");
        assert_eq!(app.palette(), vec![("/panel".to_owned(), "show or hide the statistics panel".to_owned())]);
        app.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &worker).unwrap();
        assert_eq!(app.editor.text, "/panel");
        app.submit(&worker).unwrap();
        assert!(app.show_panel);
        app.key(KeyEvent::new(KeyCode::F(2), KeyModifiers::NONE), &worker).unwrap();
        assert!(!app.show_panel);
        app.key(KeyEvent::new(KeyCode::F(3), KeyModifiers::NONE), &worker).unwrap();
        assert!(!app.show_backdrop);
        app.key(KeyEvent::new(KeyCode::F(1), KeyModifiers::NONE), &worker).unwrap();
        assert!(app.show_help);
        app.key(KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE), &worker).unwrap();
        assert!(!app.show_help); assert!(app.editor.text.is_empty(), "closing help swallows the key");
        app.editor.insert("/quit");
        assert!(app.submit(&worker).unwrap());
        drop(outbox);
    }

    #[test]
    fn model_switch_keeps_the_conversation_and_marks_it() {
        let (worker, inbox, _outbox) = test_worker();
        let mut app = app();
        ready(&mut app);
        app.messages = vec![Message::user("hello"), Message::assistant("hi")];
        app.editor.insert("/model q");
        assert_eq!(app.palette().len(), 2, "both models complete");
        app.editor.set("/model");
        app.submit(&worker).unwrap();
        assert_eq!(app.picker, Some(0), "picker opens on the current model");
        assert!(render(&mut app, 110, 30).contains("The conversation continues"));
        app.key(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE), &worker).unwrap();
        app.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE), &worker).unwrap();
        assert_eq!(inbox.try_recv().unwrap(), Request::Switch(PathBuf::from("checkpoints/Qwen3-1.7B")));
        assert_eq!((app.phase, app.picker, app.info.model.as_str()), (Phase::Loading, None, "Qwen3-1.7B"));
        assert_eq!(app.messages.len(), 2, "transcript is kept");
        ready_as(&mut app, "Qwen3-1.7B");
        assert_eq!(app.messages.last().unwrap(), &Message::note("now Qwen3-1.7B"));
        assert!(app.status.starts_with("Switched to Qwen3-1.7B"));
        assert!(render(&mut app, 110, 30).contains("— now Qwen3-1.7B —"));
        // The note never reaches the model.
        app.editor.insert("and now?");
        app.submit(&worker).unwrap();
        let Request::Reply(history) = inbox.try_recv().unwrap() else { panic!("expected a reply") };
        assert_eq!(history.iter().map(|m| m.role).collect::<Vec<_>>(), ["user", "assistant", "user"]);
        // Busy, same-model and unknown-model requests are refused without a request.
        app.editor.insert("/model 0.6B");
        app.submit(&worker).unwrap();
        assert!(inbox.try_recv().is_err() && app.editor.text == "/model 0.6B", "refused while replying");
        app.update(Update::Done(Summary::default())).unwrap();
        app.editor.set("/model 1.7B");
        app.submit(&worker).unwrap();
        assert!(inbox.try_recv().is_err(), "already using it");
        app.editor.set("/model 9B");
        app.submit(&worker).unwrap();
        assert!(inbox.try_recv().is_err() && app.notice.as_ref().unwrap().0.contains("No model matches"));
        // A failed switch waits for the previous model to come back.
        app.editor.set("/model 0.6B");
        app.submit(&worker).unwrap();
        assert!(matches!(inbox.try_recv().unwrap(), Request::Switch(_)));
        app.update(Update::Failed("Could not load Qwen3-0.6B: out of memory".into())).unwrap();
        assert_eq!(app.phase, Phase::Loading);
        ready_as(&mut app, "Qwen3-1.7B");
        assert_eq!((app.phase, app.info.model.as_str(), app.status_error), (Phase::Idle, "Qwen3-1.7B", true));
    }

    /// Real checkpoints on the first discrete Vulkan GPU: load, reply, switch
    /// models mid-conversation, reply again with the history.
    /// `cargo test --release --features vulkan --bin infen -- --ignored --nocapture real_model_switch`
    #[test]
    #[ignore]
    fn real_model_switch_on_gpu() {
        let models = discover::models(&discover::search_roots());
        assert!(models.len() >= 2, "needs two checkpoints under checkpoints/");
        let worker = Worker::spawn(ChatOptions {
            generation: GenerateOptions {
                model: models[0].path.clone(), prompt: String::new(), context: Some(1024), max_new_tokens: 24,
                timings: false, cpu_dispatch: infen::CpuDispatch::Auto, cpu_threads: None,
                execution_device: ExecutionDevice::Vulkan { adapter_index: None, allow_software: false },
                weights: infen::WeightRepresentation::PackedBf16, speculative_ngram: false,
            },
            system: DEFAULT_SYSTEM.into(),
        }).unwrap();
        let wait_ready = || loop {
            match worker.updates.recv_timeout(Duration::from_secs(180)).unwrap() {
                Update::Ready { model, .. } => break model,
                Update::Failed(error) | Update::Fatal(error) => panic!("{error}"),
                _ => {}
            }
        };
        let reply = |messages: Vec<Message>| {
            worker.requests.send(Request::Reply(messages)).unwrap();
            let mut text = String::new();
            loop {
                match worker.updates.recv_timeout(Duration::from_secs(180)).unwrap() {
                    Update::Text { text: piece, .. } => text.push_str(&piece),
                    Update::Done(_) => break text,
                    Update::Failed(error) | Update::Fatal(error) => panic!("{error}"),
                    _ => {}
                }
            }
        };
        let started = Instant::now();
        let first = wait_ready();
        eprintln!("{first} loaded in {:.1}s", started.elapsed().as_secs_f64());
        let question = Message::user("What is the capital of France? Answer in one word.");
        let answer = reply(vec![question.clone()]);
        eprintln!("{first}: {answer}");
        worker.requests.send(Request::Switch(models[1].path.clone())).unwrap();
        let switched = Instant::now();
        let second = wait_ready();
        eprintln!("switched to {second} in {:.1}s", switched.elapsed().as_secs_f64());
        assert_eq!(second, models[1].name);
        let follow_up = reply(vec![question, Message::assistant(answer.clone()),
            Message::user("And the capital of Italy? Answer in one word.")]);
        eprintln!("{second}: {follow_up}");
        assert!(answer.contains("Paris"), "{answer}");
        assert!(follow_up.contains("Rome"), "{follow_up}");
    }

    #[test]
    fn welcome_shows_loading_then_ready_and_suggestions() {
        let mut app = app();
        let loading = render(&mut app, 120, 34);
        assert!(loading.contains("Loading the model onto the GPU"));
        assert!(loading.contains("loading 0s"));
        ready(&mut app);
        let ready_screen = render(&mut app, 120, 34);
        for expected in ["I N F E N", "ready", "4096 token context", "Ready.", "KV cache", "tab inserts the next one", "enter send"] {
            assert!(ready_screen.contains(expected), "missing {expected}");
        }
    }

    #[test]
    fn conversation_renders_labels_markdown_panel_and_survives_resizes() {
        let mut app = app();
        ready(&mut app);
        app.messages.push(Message::user("Say hello"));
        app.messages.push(Message::assistant("Hello, **世界**\n- first point"));
        app.update(Update::Reading { tokens: 40, dropped: 0 }).unwrap();
        app.update(Update::Replying).unwrap();
        app.update(Update::Text { text: "".into(), tokens: 2 }).unwrap();
        app.editor.insert("ask something");
        app.show_panel = true;
        let rendered = render(&mut app, 140, 30);
        // A double-width glyph's second cell is a separate buffer cell.
        for expected in ["You", "Say hello", "Infen", "Hello, 世", "· first point", "42 of 4096 tokens", "ask something", "writing"] {
            assert!(rendered.contains(expected), "missing {expected}");
        }
        assert!(!rendered.contains("**"));
        app.show_help = true;
        assert!(render(&mut app, 90, 30).contains("fresh conversation"));
        app.show_help = false;
        app.editor.set("/");
        assert!(render(&mut app, 90, 30).contains("tab completes"));
        for (width, height) in [(1, 1), (6, 6), (10, 7), (30, 10), (60, 14), (99, 20), (200, 60)] {
            render(&mut app, width, height);
        }
    }

    #[test]
    fn long_transcripts_scroll_and_show_a_hint() {
        let mut app = app();
        ready(&mut app);
        for i in 0..20 { app.messages.push(Message::user(format!("question {i}"))); }
        app.scroll_from_bottom = 5;
        let rendered = render(&mut app, 60, 16);
        assert!(rendered.contains("more lines below"));
        assert!(!rendered.contains("question 19"));
        app.scroll_from_bottom = 0;
        assert!(render(&mut app, 60, 16).contains("question 19"));
    }

    /// Writes cell-by-cell colour dumps of a few screens to `target/tui-snapshots`,
    /// for rendering to images with `tools/render-tui-snapshots.ps1`.
    #[test]
    #[ignore]
    fn snapshot_chat_screens() {
        let dump = |app: &mut App, name: &str| {
            let mut terminal = Terminal::new(TestBackend::new(120, 34)).unwrap();
            terminal.draw(|frame| app.draw(frame)).unwrap();
            ui::write_snapshot(terminal.backend().buffer(), name);
        };
        let mut app = app();
        dump(&mut app, "chat-loading");
        ready(&mut app);
        dump(&mut app, "chat-welcome");
        app.messages.push(Message::user("What is a KV cache?"));
        app.messages.push(Message::assistant("A **KV cache** stores the keys and values of earlier tokens so the model never recomputes them.\n\n## Why it matters\n- Decode reads it instead of re-running the whole prompt, which keeps each new token cheap.\n- It is allocated once, up front.\n\n```rust\nlet bytes = layers * 2 * kv_heads * head_dim * 4;\n```"));
        app.update(Update::Done(Summary { tokens: 61, decode_steps: 60, decode: Duration::from_millis(1720), prompt_tokens: 25,
            prefill: Duration::from_millis(300), elapsed: Duration::from_millis(2100), ..Summary::default() })).unwrap();
        app.messages.push(Message::user("Thanks! And prefill?"));
        app.messages.push(Message::assistant("Prefill reads your whole prompt"));
        app.update(Update::Reading { tokens: 112, dropped: 0 }).unwrap();
        app.update(Update::Replying).unwrap();
        app.update(Update::Text { text: " at once, in chunks of 64 tokens.".into(), tokens: 9 }).unwrap();
        dump(&mut app, "chat-conversation");
        app.show_panel = true;
        dump(&mut app, "chat-panel");
        app.show_panel = false;
        app.editor.insert("/");
        dump(&mut app, "chat-commands");
        app.editor.take();
        app.show_help = true;
        dump(&mut app, "chat-help");
    }
}
