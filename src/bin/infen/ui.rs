//! Shared look and feel for the launcher and chat screens: a restrained
//! palette drawn from the painting, the painted backdrop, light Markdown
//! rendering and word wrapping with styled spans.

use std::time::Duration;

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

/// Body text.
pub(super) const IVORY: Color = Color::Rgb(236, 229, 214);
/// The single accent: labels, the prompt, selection.
pub(super) const GOLD: Color = Color::Rgb(201, 169, 110);
/// Secondary text.
pub(super) const STONE: Color = Color::Rgb(160, 151, 136);
/// Rules and the quietest hints.
pub(super) const SHADOW: Color = Color::Rgb(104, 97, 88);
pub(super) const OLIVE: Color = Color::Rgb(156, 170, 122);
pub(super) const WINE: Color = Color::Rgb(186, 98, 90);
/// Code in replies.
pub(super) const PARCHMENT: Color = Color::Rgb(218, 196, 150);
/// The dark the painting is dimmed toward.
const INK: [f32; 3] = [18.0, 16.0, 14.0];

pub(super) const WORDMARK: &str = "I N F E N";
pub(super) const TAGLINE: &str = "a local inference engine for Qwen3";

/// "The School of Athens", Raphael, 1509–1511 (public domain; Wikimedia
/// Commons scan), cropped to the fresco and stored as 480-pixel-wide RGB8.
/// `assets/school-of-athens.png` is the same image for reference.
const ART: &[u8] = include_bytes!("assets/school-of-athens.rgb");
const ART_WIDTH: usize = 480;
const ART_HEIGHT: usize = ART.len() / 3 / ART_WIDTH;

/// Average of the art pixels covering `[x0, x1) × [y0, y1)` in art space.
/// Area averaging (rather than point sampling) keeps the downscaled painting
/// smooth instead of speckled.
fn art_area(x0: f32, x1: f32, y0: f32, y1: f32) -> [f32; 3] {
    let clamp_x = |v: f32| (v.max(0.0) as usize).min(ART_WIDTH - 1);
    let clamp_y = |v: f32| (v.max(0.0) as usize).min(ART_HEIGHT - 1);
    let (xa, xb) = (clamp_x(x0.floor()), clamp_x((x1.ceil() - 1.0).max(x0.floor())));
    let (ya, yb) = (clamp_y(y0.floor()), clamp_y((y1.ceil() - 1.0).max(y0.floor())));
    let mut sum = [0.0f32; 3];
    let mut count = 0.0;
    for y in ya..=yb {
        for x in xa..=xb {
            let i = (y * ART_WIDTH + x) * 3;
            for (c, total) in sum.iter_mut().enumerate() { *total += ART[i + c] as f32; }
            count += 1.0;
        }
    }
    sum.map(|v| v / count)
}

/// The painting as laid out for one area: the top and bottom half-cell colour
/// of every cell, row by row.
pub(super) struct Backdrop {
    area: Rect,
    cells: Vec<(Color, Color, Color)>,
}

/// Paint the painting behind `area` as half-block pixels, scaled to cover the
/// area and centred, dimmed toward ink by `strength` (how much of the painting
/// shows, 0–1). Call [`Backdrop::settle`] after drawing widgets on top.
pub(super) fn backdrop(buffer: &mut Buffer, area: Rect, strength: f32) -> Backdrop {
    let area = area.intersection(buffer.area);
    let mut cells = Vec::with_capacity(area.area() as usize);
    if area.is_empty() { return Backdrop { area, cells }; }
    let (width, height) = (area.width as f32, area.height as f32 * 2.0);
    let scale = (width / ART_WIDTH as f32).max(height / ART_HEIGHT as f32);
    let (left, top) = ((ART_WIDTH as f32 - width / scale) / 2.0, (ART_HEIGHT as f32 - height / scale) / 2.0);
    let tone = |pixel: [f32; 3]| {
        let mix = |c: usize| (INK[c] + (pixel[c] - INK[c]) * strength).round() as u8;
        Color::Rgb(mix(0), mix(1), mix(2))
    };
    // Each half-cell averages a footprint a little wider than itself, a gentle
    // blur that softens the hard edges between neighbouring cells.
    let soften = 0.35 / scale;
    for row in 0..area.height {
        for col in 0..area.width {
            let x0 = left + col as f32 / scale - soften;
            let x1 = left + (col + 1) as f32 / scale + soften;
            let y = |half: f32| top + (row as f32 * 2.0 + half) / scale;
            let upper = art_area(x0, x1, y(0.0) - soften, y(1.0) + soften);
            let lower = art_area(x0, x1, y(1.0) - soften, y(2.0) + soften);
            let middle = std::array::from_fn(|c| (upper[c] + lower[c]) / 2.0);
            let colors = (tone(upper), tone(lower), tone(middle));
            buffer[(area.x + col, area.y + row)].set_symbol("▀").set_fg(colors.0).set_bg(colors.1);
            cells.push(colors);
        }
    }
    Backdrop { area, cells }
}

impl Backdrop {
    /// Cells a widget wrote text into keep only their background, which would
    /// show the lower half-pixel and break the picture into a patchwork. Give
    /// them the average of both halves instead. Opaque widgets (cleared cells
    /// with their own background) are left alone.
    pub(super) fn settle(&self, buffer: &mut Buffer) {
        for row in 0..self.area.height {
            for col in 0..self.area.width {
                let (_, lower, middle) = self.cells[(row * self.area.width + col) as usize];
                let cell = &mut buffer[(self.area.x + col, self.area.y + row)];
                if cell.symbol() != "▀" && cell.bg == lower { cell.set_bg(middle); }
            }
        }
    }
}

/// A quiet animated ellipsis for waiting states.
pub(super) fn ellipsis(elapsed: Duration) -> &'static str {
    ["   ", ".  ", ".. ", "..."][(elapsed.as_millis() / 350) as usize % 4]
}

/// A thin determinate bar of `width` cells.
pub(super) fn bar(ratio: f64, width: usize, color: Color) -> Vec<Span<'static>> {
    let filled = ((ratio.clamp(0.0, 1.0) * width as f64).round() as usize).min(width);
    vec![Span::styled("━".repeat(filled), Style::new().fg(color)),
        Span::styled("─".repeat(width - filled), Style::new().fg(SHADOW))]
}

/// `key action · key action`, keys in stone and actions in shadow.
pub(super) fn hints(keys: &[(&str, &str)]) -> Line<'static> {
    let mut spans = Vec::new();
    for (i, (key, action)) in keys.iter().enumerate() {
        if i > 0 { spans.push(Span::styled("  ·  ", Style::new().fg(SHADOW))); }
        spans.push(Span::styled(key.to_string(), Style::new().fg(STONE)));
        spans.push(Span::styled(format!(" {action}"), Style::new().fg(SHADOW)));
    }
    Line::from(spans)
}

pub(super) fn truncate(text: &str, width: usize) -> String {
    if text.width() <= width { return text.to_owned(); }
    let mut out = String::new();
    for g in text.graphemes(true) {
        if out.width() + g.width() + 1 > width { break; }
        out.push_str(g);
    }
    out + "…"
}

pub(super) fn centered(area: Rect, width: u16, height: u16) -> Rect {
    let (width, height) = (width.min(area.width), height.min(area.height));
    Rect::new(area.x + (area.width - width) / 2, area.y + (area.height - height) / 2, width, height)
}

/// Terminal controls from user/model text must never become terminal commands.
pub(super) fn display_text(text: &str) -> String {
    text.chars().filter_map(|c| match c {
        '\t' => Some(' '),
        '\n' => Some(c),
        c if c.is_control() => None,
        c => Some(c),
    }).collect()
}

/// One logical line of rendered text plus the hanging indent for wrapped rows.
pub(super) struct Rendered {
    pub spans: Vec<Span<'static>>,
    pub hang: usize,
}

/// A deliberately small Markdown subset that Qwen uses constantly: headings,
/// bullets, rules, fenced code, `**bold**` and `inline code`. Anything else is
/// shown as typed, so a half-streamed reply never disappears.
pub(super) fn markdown(text: &str) -> Vec<Rendered> {
    let body = Style::new().fg(IVORY);
    let mut in_code = false;
    let mut out = Vec::new();
    for line in text.split('\n') {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") {
            in_code = !in_code;
            let label = trimmed.trim_start_matches('`').trim();
            if in_code && !label.is_empty() {
                out.push(Rendered { spans: vec![Span::styled(label.to_owned(), Style::new().fg(SHADOW).add_modifier(Modifier::ITALIC))], hang: 0 });
            }
            continue;
        }
        if in_code {
            out.push(Rendered { spans: vec![Span::styled("│ ", Style::new().fg(SHADOW)), Span::styled(line.to_owned(), Style::new().fg(PARCHMENT))], hang: 2 });
            continue;
        }
        let indent = line.len() - trimmed.len();
        let hashes = trimmed.chars().take_while(|&c| c == '#').count();
        if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
            out.push(Rendered { spans: inline(trimmed[hashes..].trim(), Style::new().fg(GOLD).add_modifier(Modifier::BOLD)), hang: 0 });
        } else if matches!(trimmed.trim_end(), "---" | "***" | "___") {
            out.push(Rendered { spans: vec![Span::styled("─".repeat(24), Style::new().fg(SHADOW))], hang: 0 });
        } else if let Some(rest) = ["- ", "* ", "+ "].iter().find_map(|m| trimmed.strip_prefix(m)) {
            let mut spans = vec![Span::raw(" ".repeat(indent)), Span::styled("· ", Style::new().fg(GOLD))];
            spans.extend(inline(rest, body));
            out.push(Rendered { spans, hang: indent + 2 });
        } else {
            let numbered = trimmed.find(". ").filter(|&i| i > 0 && trimmed[..i].chars().all(|c| c.is_ascii_digit()));
            let mut spans = Vec::new();
            if let Some(i) = numbered {
                spans.push(Span::raw(" ".repeat(indent)));
                spans.push(Span::styled(trimmed[..i + 2].to_owned(), Style::new().fg(GOLD)));
                spans.extend(inline(&trimmed[i + 2..], body));
            } else {
                spans = inline(line, body);
            }
            out.push(Rendered { spans, hang: numbered.map_or(0, |i| indent + i + 2) });
        }
    }
    out
}

fn inline(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let (mut bold, mut code) = (false, false);
    let mut current = String::new();
    let style = |bold: bool, code: bool| {
        if code { Style::new().fg(PARCHMENT) }
        else if bold { base.add_modifier(Modifier::BOLD) }
        else { base }
    };
    let mut rest = text;
    while !rest.is_empty() {
        let (toggle_bold, toggle_code) = (!code && rest.starts_with("**"), rest.starts_with('`'));
        if toggle_bold || toggle_code {
            if !current.is_empty() { spans.push(Span::styled(std::mem::take(&mut current), style(bold, code))); }
            if toggle_bold { bold = !bold; rest = &rest[2..]; } else { code = !code; rest = &rest[1..]; }
            continue;
        }
        let c = rest.chars().next().expect("non-empty");
        current.push(c);
        rest = &rest[c.len_utf8()..];
    }
    if !current.is_empty() { spans.push(Span::styled(current, style(bold, code))); }
    spans
}

/// Greedy word wrap that keeps span styles. Words wider than a row are broken
/// by grapheme; continuation rows start with `hang` spaces.
pub(super) fn wrap(spans: &[Span<'static>], width: usize, hang: usize) -> Vec<Vec<Span<'static>>> {
    let width = width.max(4);
    let hang = if hang + 4 > width { 0 } else { hang };
    let mut rows: Vec<Vec<Span<'static>>> = vec![Vec::new()];
    let mut col = 0;
    // Whitespace is held back and only emitted between words on the same row,
    // so wrapped rows never start or end with stray spaces.
    let mut pending: Option<Span<'static>> = None;
    let new_row = |rows: &mut Vec<Vec<Span<'static>>>, col: &mut usize| {
        rows.push(if hang > 0 { vec![Span::raw(" ".repeat(hang))] } else { Vec::new() });
        *col = hang;
    };
    for span in spans {
        for piece in pieces(&span.content) {
            if piece.chars().all(char::is_whitespace) {
                if rows.len() > 1 && col == hang { continue; }
                match &mut pending {
                    Some(space) => space.content.to_mut().push_str(piece),
                    None => pending = Some(Span::styled(piece.to_owned(), span.style)),
                }
                continue;
            }
            let gap = pending.as_ref().map_or(0, |space| space.content.width());
            let cells = piece.width();
            if col + gap + cells > width && col > hang {
                new_row(&mut rows, &mut col);
                pending = None;
            }
            if let Some(space) = pending.take() {
                col += space.content.width();
                rows.last_mut().unwrap().push(space);
            }
            if col + cells <= width {
                rows.last_mut().unwrap().push(Span::styled(piece.to_owned(), span.style));
                col += cells;
                continue;
            }
            for grapheme in piece.graphemes(true) {
                let cells = grapheme.width();
                if col + cells > width && col > hang { new_row(&mut rows, &mut col); }
                rows.last_mut().unwrap().push(Span::styled(grapheme.to_owned(), span.style));
                col += cells;
            }
        }
    }
    rows
}

/// Alternating runs of whitespace and non-whitespace.
fn pieces(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut previous = None;
    for (i, c) in text.char_indices() {
        let blank = c.is_whitespace();
        if previous.is_some_and(|p| p != blank) { out.push(&text[start..i]); start = i; }
        previous = Some(blank);
    }
    if start < text.len() { out.push(&text[start..]); }
    out
}

/// Test-only: dump every cell as `symbol<TAB>fg<TAB>bg<TAB>bold`, one row per
/// line, to `target/tui-snapshots/<name>.cells` so screens can be rendered to
/// images and reviewed with their colours.
#[cfg(test)]
pub(super) fn write_snapshot(buffer: &Buffer, name: &str) {
    let rgb = |color: Color, default: &str| match color {
        Color::Rgb(r, g, b) => format!("{r:02x}{g:02x}{b:02x}"),
        Color::Reset => default.to_owned(),
        other => format!("{other:?}"),
    };
    let mut out = format!("{} {}\n", buffer.area.width, buffer.area.height);
    for y in 0..buffer.area.height {
        let row: Vec<String> = (0..buffer.area.width).map(|x| {
            let cell = &buffer[(x, y)];
            format!("{}\t{}\t{}\t{}", cell.symbol(), rgb(cell.fg, "ece5d6"), rgb(cell.bg, "12100e"),
                u8::from(cell.modifier.contains(Modifier::BOLD)))
        }).collect();
        out.push_str(&row.join("\u{1f}"));
        out.push('\n');
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tui-snapshots");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(format!("{name}.cells")), out).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(rows: &[Vec<Span<'static>>]) -> Vec<String> {
        rows.iter().map(|row| row.iter().map(|s| s.content.as_ref()).collect()).collect()
    }

    #[test]
    fn wraps_words_keeps_hanging_indent_and_breaks_long_words() {
        let spans = [Span::raw("· alpha beta gamma"), Span::styled(" delta", Style::new().fg(GOLD))];
        assert_eq!(plain(&wrap(&spans, 12, 2)), ["· alpha beta", "  gamma", "  delta"]);
        assert_eq!(plain(&wrap(&[Span::raw("abcdefghij")], 4, 0)), ["abcd", "efgh", "ij"]);
        assert_eq!(plain(&wrap(&[Span::raw("界界界")], 4, 0)), ["界界", "界"]);
        assert_eq!(plain(&wrap(&[Span::raw("    indented code")], 40, 0)), ["    indented code"]);
    }

    #[test]
    fn renders_the_markdown_subset_qwen_uses() {
        let text = |r: &Rendered| r.spans.iter().map(|s| s.content.as_ref()).collect::<String>();
        let lines = markdown("## Title\n- **bold** and `code`\n1. first\n```rust\nlet x = 1;\n```\n---\nhalf **open");
        let rendered: Vec<_> = lines.iter().map(text).collect();
        assert_eq!(rendered, ["Title", "· bold and code", "1. first", "rust", "│ let x = 1;", "─".repeat(24).as_str(), "half open"]);
        assert!(lines[1].spans.iter().any(|s| s.content == "bold" && s.style.add_modifier.contains(Modifier::BOLD)));
        assert!(lines[1].spans.iter().any(|s| s.content == "code" && s.style.fg == Some(PARCHMENT)));
        assert_eq!(lines[1].hang, 2);
        assert_eq!(lines[2].hang, 3);
        assert_eq!(markdown("**").len(), 1);
    }

    #[test]
    fn backdrop_is_smooth_dimmed_and_settles_under_text() {
        assert_eq!(ART.len(), ART_WIDTH * ART_HEIGHT * 3);
        let mut buffer = Buffer::empty(Rect::new(0, 0, 40, 12));
        let painted = backdrop(&mut buffer, Rect::new(2, 1, 30, 8), 0.3);
        let Color::Rgb(r, g, b) = buffer[(10, 4)].bg else { panic!("expected an RGB pixel") };
        assert!(r < 120 && g < 120 && b < 120, "dimmed toward ink");
        assert_eq!(buffer[(0, 0)].symbol(), " ", "outside the area is untouched");
        buffer[(10, 4)].set_symbol("x");
        buffer[(11, 4)].set_symbol("y").set_bg(OLIVE);
        painted.settle(&mut buffer);
        assert_eq!(buffer[(10, 4)].bg, painted.cells[(3 * 30 + 8) as usize].2, "text cell takes the blended colour");
        assert_eq!(buffer[(11, 4)].bg, OLIVE, "explicit backgrounds are kept");
        backdrop(&mut buffer, Rect::new(35, 10, 20, 20), 1.0); // clipped, no panic
    }

    #[test]
    fn helpers_have_exact_widths() {
        assert_eq!(bar(0.25, 12, GOLD).iter().map(|s| s.content.width()).sum::<usize>(), 12);
        assert_eq!(truncate("NVIDIA GeForce RTX 3050", 10).width(), 10);
    }

    #[test]
    fn terminal_control_characters_are_never_rendered() {
        assert_eq!(display_text("hi\u{1b}[2J\u{7}\r\n界"), "hi[2J\n界");
    }
}
