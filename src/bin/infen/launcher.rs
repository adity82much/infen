//! Start screen shown by a bare `infen`: pick a local model and a device, then
//! hand the same terminal to the chat screen.

use std::io::{self, IsTerminal};
use std::path::PathBuf;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use infen::{CpuDispatch, ExecutionDevice, WeightRepresentation};
use ratatui::{
    Frame,
    layout::Alignment,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Clear, Padding, Paragraph},
};

use super::chat::{self, ChatOptions, Screen};
use super::discover::{self, DeviceChoice, ModelEntry};
use super::ui::{self, GOLD, IVORY, SHADOW, STONE, WINE};
use super::{CliError, GenerateOptions};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Focus { Model, Device }

struct Launcher {
    models: Vec<ModelEntry>,
    devices: Vec<DeviceChoice>,
    roots: Vec<PathBuf>,
    model: usize,
    device: usize,
    focus: Focus,
}

enum Action { Continue, Start, Quit }

/// "0.6B parameters" from a name such as Qwen3-0.6B.
fn parameters(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    let size = lower.split(['-', '_', ' ']).find_map(|part| part.strip_suffix('b')?.parse::<f32>().ok())?;
    Some(format!("{size}B parameters"))
}

impl Launcher {
    fn new(models: Vec<ModelEntry>, devices: Vec<DeviceChoice>, roots: Vec<PathBuf>) -> Self {
        Self { models, devices, roots, model: 0, device: 0, focus: Focus::Model }
    }

    fn key(&mut self, key: KeyEvent) -> Action {
        if key.kind == KeyEventKind::Release { return Action::Continue; }
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') { return Action::Quit; }
        let (selected, count) = match self.focus {
            Focus::Model => (&mut self.model, self.models.len().max(1)),
            Focus::Device => (&mut self.device, self.devices.len().max(1)),
        };
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => return Action::Quit,
            KeyCode::Enter if !self.models.is_empty() => return Action::Start,
            KeyCode::Up | KeyCode::Char('k') => *selected = (*selected + count - 1) % count,
            KeyCode::Down | KeyCode::Char('j') => *selected = (*selected + 1) % count,
            KeyCode::Tab | KeyCode::BackTab | KeyCode::Left | KeyCode::Right =>
                self.focus = if self.focus == Focus::Model { Focus::Device } else { Focus::Model },
            _ => {}
        }
        Action::Continue
    }

    fn options(&self) -> ChatOptions {
        let model = &self.models[self.model];
        let (execution_device, weights, cpu_dispatch) = match self.devices[self.device] {
            DeviceChoice::Gpu { index, .. } => (
                ExecutionDevice::Vulkan { adapter_index: Some(index), allow_software: false },
                WeightRepresentation::PackedBf16, CpuDispatch::Auto),
            // The measured optimized CPU path is the fastest; exact-order `auto`
            // remains the default only for explicit `--model` invocations.
            DeviceChoice::Cpu { .. } => (ExecutionDevice::Cpu, WeightRepresentation::F32, CpuDispatch::Optimized),
        };
        ChatOptions {
            generation: GenerateOptions {
                model: model.path.clone(),
                prompt: String::new(),
                context: None,
                max_new_tokens: chat::DEFAULT_MAX_NEW_TOKENS,
                timings: false,
                cpu_dispatch,
                cpu_threads: None,
                execution_device,
                weights,
                speculative_ngram: false,
            },
            system: chat::DEFAULT_SYSTEM.into(),
        }
    }

    fn draw(&self, frame: &mut Frame) {
        let area = frame.area();
        let painting = ui::backdrop(frame.buffer_mut(), area, 0.46);
        let width = (area.width.saturating_sub(8) as usize).clamp(24, 64);
        let mut lines = vec![
            Line::from(Span::styled(ui::WORDMARK, Style::new().fg(GOLD).add_modifier(Modifier::BOLD))).centered(),
            Line::from(Span::styled(ui::TAGLINE, Style::new().fg(STONE).add_modifier(Modifier::ITALIC))).centered(),
            Line::from(""),
        ];
        if self.models.is_empty() {
            lines.push(Line::from(Span::styled("No models found", Style::new().fg(WINE))).centered());
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled("Looked for a checkpoints folder in:", Style::new().fg(STONE))));
            for root in self.roots.iter().take(4) {
                lines.push(Line::from(Span::styled(ui::truncate(&root.display().to_string(), width), Style::new().fg(SHADOW))));
            }
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled("Set INFEN_HOME to the folder that contains checkpoints,", Style::new().fg(IVORY))));
            lines.push(Line::from(Span::styled("or run  infen --model <directory>", Style::new().fg(IVORY))));
            lines.push(Line::from(""));
            lines.push(ui::hints(&[("esc", "quit")]).centered());
        } else {
            let models: Vec<(String, String)> = self.models.iter().map(|m| (m.name.clone(),
                [parameters(&m.name), Some(discover::format_bytes(m.bytes))].into_iter().flatten().collect::<Vec<_>>().join(" · "))).collect();
            let devices: Vec<(String, String)> = self.devices.iter().map(|d| match d {
                DeviceChoice::Gpu { name, .. } => ("GPU".to_owned(), name.clone()),
                DeviceChoice::Cpu { threads } => ("CPU".to_owned(), format!("{threads} threads")),
            }).collect();
            for (title, focus, rows) in [("MODEL", Focus::Model, &models), ("DEVICE", Focus::Device, &devices)] {
                let active = self.focus == focus;
                lines.push(Line::from(Span::styled(title, Style::new().fg(if active { GOLD } else { SHADOW }).add_modifier(Modifier::BOLD))));
                let name_width = rows.iter().map(|(name, _)| name.len()).max().unwrap_or(0) + 3;
                for (i, (name, detail)) in rows.iter().enumerate() {
                    let selected = i == if focus == Focus::Model { self.model } else { self.device };
                    let (marker, name_style, detail_style) = match (selected, active) {
                        (true, true) => ("› ", Style::new().fg(IVORY).add_modifier(Modifier::BOLD), Style::new().fg(STONE)),
                        (true, false) => ("· ", Style::new().fg(IVORY), Style::new().fg(SHADOW)),
                        _ => ("  ", Style::new().fg(STONE), Style::new().fg(SHADOW)),
                    };
                    let detail = ui::truncate(detail, width.saturating_sub(name_width + 2));
                    lines.push(Line::from(vec![Span::styled(marker, Style::new().fg(GOLD)),
                        Span::styled(format!("{name:<name_width$}"), name_style), Span::styled(detail, detail_style)]));
                }
                lines.push(Line::from(""));
            }
            lines.push(ui::hints(&[("↑↓", "choose"), ("tab", "switch"), ("enter", "start"), ("esc", "quit")]).centered());
        }
        let height = lines.len() as u16 + 4;
        let panel = ui::centered(area, width as u16 + 8, height);
        frame.render_widget(Clear, panel);
        frame.render_widget(Paragraph::new(lines).alignment(Alignment::Left)
            .block(Block::bordered().border_style(Style::new().fg(SHADOW)).padding(Padding::new(3, 3, 1, 1))), panel);
        painting.settle(frame.buffer_mut());
    }
}

/// `infen` with no arguments: discover models and devices, let the user pick,
/// then open chat in the same alternate screen.
pub(super) fn run() -> Result<(), CliError> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(CliError::Usage("the launcher needs an interactive terminal; use `infen generate --model … --prompt …` for pipes".into()));
    }
    let roots = discover::search_roots();
    let models = discover::models(&roots);
    let devices = discover::devices();
    let mut launcher = Launcher::new(models, devices, roots);
    let mut screen = Screen::enter()?;
    loop {
        screen.terminal.draw(|frame| launcher.draw(frame))?;
        if !event::poll(Duration::from_millis(250))? { continue; }
        if let Event::Key(key) = event::read()? {
            match launcher.key(key) {
                Action::Continue => {}
                Action::Quit => return Ok(()),
                Action::Start => break,
            }
        }
    }
    chat::run_on(&mut screen, launcher.options())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::{Terminal, backend::TestBackend};

    fn launcher(models: usize) -> Launcher {
        let models = (0..models).map(|i| ModelEntry {
            name: format!("Qwen3-{}B", ["0.6", "1.7"][i % 2]),
            path: PathBuf::from(format!("checkpoints/m{i}")),
            bytes: 1_500_000_000 * (i as u64 + 1),
        }).collect();
        Launcher::new(models,
            vec![DeviceChoice::Gpu { index: 3, name: "NVIDIA GeForce RTX 3050 6GB Laptop GPU".into() }, DeviceChoice::Cpu { threads: 8 }],
            vec![PathBuf::from("C:\\infen")])
    }

    fn press(launcher: &mut Launcher, code: KeyCode) -> Action { launcher.key(KeyEvent::new(code, KeyModifiers::NONE)) }

    fn render(l: &Launcher, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|frame| l.draw(frame)).unwrap();
        terminal.backend().buffer().content.iter().map(|c| c.symbol()).collect()
    }

    #[test]
    fn keys_choose_model_and_device_then_build_chat_options() {
        let mut l = launcher(2);
        press(&mut l, KeyCode::Down);
        assert_eq!(l.model, 1);
        press(&mut l, KeyCode::Down);
        assert_eq!(l.model, 0, "wraps around");
        press(&mut l, KeyCode::Up);
        press(&mut l, KeyCode::Tab);
        assert!(matches!(press(&mut l, KeyCode::Down), Action::Continue));
        assert_eq!((l.model, l.device), (1, 1));
        assert!(matches!(press(&mut l, KeyCode::Enter), Action::Start));
        let options = l.options();
        assert_eq!(options.generation.model, PathBuf::from("checkpoints/m1"));
        assert_eq!(options.generation.execution_device, ExecutionDevice::Cpu);
        assert_eq!(options.generation.cpu_dispatch, CpuDispatch::Optimized);
        assert_eq!(options.generation.max_new_tokens, chat::DEFAULT_MAX_NEW_TOKENS);
        press(&mut l, KeyCode::Up);
        let gpu = l.options().generation;
        assert_eq!(gpu.execution_device, ExecutionDevice::Vulkan { adapter_index: Some(3), allow_software: false });
        assert_eq!(gpu.weights, WeightRepresentation::PackedBf16);
        assert!(matches!(press(&mut l, KeyCode::Esc), Action::Quit));
    }

    #[test]
    fn parameter_counts_come_from_the_name() {
        assert_eq!(parameters("Qwen3-0.6B").as_deref(), Some("0.6B parameters"));
        assert_eq!(parameters("Qwen3-4B").as_deref(), Some("4B parameters"));
        assert_eq!(parameters("custom"), None);
    }

    #[test]
    fn without_models_enter_does_nothing_and_screen_explains_why() {
        let mut l = launcher(0);
        assert!(matches!(press(&mut l, KeyCode::Enter), Action::Continue));
        let rendered = render(&l, 80, 24);
        assert!(rendered.contains("No models found"));
        assert!(rendered.contains("INFEN_HOME"));
    }

    #[test]
    fn renders_choices_and_survives_tiny_terminals() {
        let l = launcher(2);
        let rendered = render(&l, 100, 30);
        for expected in ["I N F E N", "Qwen3-0.6B", "1.7B parameters · 3.0 GB", "RTX 3050", "8 threads", "enter start"] {
            assert!(rendered.contains(expected), "missing {expected}");
        }
        for (width, height) in [(1, 1), (10, 5), (30, 12), (64, 22), (200, 60)] {
            render(&l, width, height);
        }
    }

    #[test]
    #[ignore]
    fn snapshot_launcher_screen() {
        let mut terminal = Terminal::new(TestBackend::new(120, 34)).unwrap();
        terminal.draw(|frame| launcher(2).draw(frame)).unwrap();
        ui::write_snapshot(terminal.backend().buffer(), "launcher");
    }
}
