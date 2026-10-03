//! Just enough Markdown for the AI assistant's replies: headings, bullet
//! and numbered lists, fenced code blocks, and inline `code`, **bold** and
//! *italic*. Models write these constantly; shown raw, the asterisks and
//! backticks make a reply hard to read.

use egui::text::{LayoutJob, TextFormat};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Span {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
}

/// Splits one line into styled spans. A delimiter with no closing partner
/// is kept as literal text, and `_` is never treated as emphasis, so names
/// like `residual_motion_mps` survive intact.
pub fn parse_inline(line: &str) -> Vec<Span> {
    let mut spans: Vec<Span> = Vec::new();
    let mut plain = String::new();
    let mut rest = line;
    let flush = |plain: &mut String, spans: &mut Vec<Span>| {
        if !plain.is_empty() {
            spans.push(Span {
                text: std::mem::take(plain),
                ..Span::default()
            });
        }
    };
    while let Some(c) = rest.chars().next() {
        let delimited = |open: &str| -> Option<(&str, &str)> {
            let inner = rest.strip_prefix(open)?;
            let end = inner.find(open)?;
            let body = &inner[..end];
            // Emphasis must hug its text: "a * b * c" is arithmetic.
            let hugs = !body.is_empty()
                && !body.starts_with(char::is_whitespace)
                && !body.ends_with(char::is_whitespace);
            (open == "`" || hugs).then(|| (body, &inner[end + open.len()..]))
        };
        let styled = if c == '`' {
            delimited("`").map(|(body, after)| (body, after, false, false, true))
        } else if rest.starts_with("**") {
            delimited("**").map(|(body, after)| (body, after, true, false, false))
        } else if c == '*' {
            delimited("*").map(|(body, after)| (body, after, false, true, false))
        } else {
            None
        };
        match styled {
            Some((body, after, bold, italic, code)) if !body.is_empty() => {
                flush(&mut plain, &mut spans);
                spans.push(Span {
                    text: body.to_string(),
                    bold,
                    italic,
                    code,
                });
                rest = after;
            }
            _ => {
                plain.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    flush(&mut plain, &mut spans);
    spans
}

/// Characters models like to use that egui's bundled fonts can't draw
/// (they'd show as boxes), with plain stand-ins.
const MISSING_GLYPHS: [(char, &str); 6] = [
    ('→', "->"),
    ('←', "<-"),
    ('↔', "<->"),
    ('⇒', "=>"),
    ('⟶', "->"),
    ('➜', "->"),
];

fn substitute_missing_glyphs(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains(|c| MISSING_GLYPHS.iter().any(|(missing, _)| *missing == c)) {
        return text.into();
    }
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match MISSING_GLYPHS.iter().find(|(missing, _)| *missing == c) {
            Some((_, stand_in)) => out.push_str(stand_in),
            None => out.push(c),
        }
    }
    out.into()
}

/// One block-level line, classified.
#[derive(Debug, PartialEq)]
enum Line<'a> {
    Blank,
    Heading(&'a str),
    /// Nesting depth, marker to draw ("•" or "3."), text.
    Item(usize, String, &'a str),
    Text(&'a str),
}

fn classify(line: &str) -> Line<'_> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() {
        return Line::Blank;
    }
    let depth = (line.len() - trimmed.len()) / 2;
    if let Some(heading) = trimmed.strip_prefix('#') {
        return Line::Heading(heading.trim_start_matches('#').trim());
    }
    for bullet in ["- ", "* ", "• "] {
        if let Some(text) = trimmed.strip_prefix(bullet) {
            return Line::Item(depth, "•".into(), text);
        }
    }
    let digits = trimmed.chars().take_while(char::is_ascii_digit).count();
    if digits > 0 {
        if let Some(text) = trimmed[digits..].strip_prefix(". ") {
            return Line::Item(depth, trimmed[..digits + 1].into(), text);
        }
    }
    Line::Text(trimmed)
}

fn layout(ui: &egui::Ui, spans: &[Span], size_boost: f32) -> LayoutJob {
    let visuals = ui.visuals();
    let mut body = egui::TextStyle::Body.resolve(ui.style());
    body.size += size_boost;
    let mono = egui::TextStyle::Monospace.resolve(ui.style());
    let mut job = LayoutJob::default();
    job.wrap.max_width = ui.available_width();
    for span in spans {
        let mut format = TextFormat {
            font_id: if span.code {
                mono.clone()
            } else {
                body.clone()
            },
            color: if span.bold || size_boost > 0.0 {
                visuals.strong_text_color()
            } else {
                visuals.text_color()
            },
            italics: span.italic,
            ..TextFormat::default()
        };
        if span.code {
            format.background = visuals.code_bg_color;
            format.color = crate::ai_panel::CODE_TEXT;
        }
        job.append(&span.text, 0.0, format);
    }
    job
}

/// Renders `text` as Markdown into `ui`.
pub fn show(ui: &mut egui::Ui, text: &str) {
    let text = substitute_missing_glyphs(text);
    let mut code_block: Option<Vec<&str>> = None;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            match code_block.take() {
                Some(lines) => show_code_block(ui, &lines.join("\n")),
                None => code_block = Some(Vec::new()),
            }
            continue;
        }
        if let Some(lines) = &mut code_block {
            lines.push(line);
            continue;
        }
        match classify(line) {
            Line::Blank => ui.add_space(4.0),
            Line::Heading(heading) => {
                ui.add_space(2.0);
                let job = layout(ui, &parse_inline(heading), 1.5);
                ui.label(job);
            }
            Line::Item(depth, marker, item) => {
                ui.horizontal_top(|ui| {
                    ui.add_space(4.0 + depth as f32 * 14.0);
                    ui.label(egui::RichText::new(marker).weak());
                    ui.vertical(|ui| {
                        let job = layout(ui, &parse_inline(item), 0.0);
                        ui.label(job);
                    });
                });
            }
            Line::Text(paragraph) => {
                let job = layout(ui, &parse_inline(paragraph), 0.0);
                ui.label(job);
            }
        }
    }
    // An unterminated fence still shows what it had.
    if let Some(lines) = code_block {
        show_code_block(ui, &lines.join("\n"));
    }
}

fn show_code_block(ui: &mut egui::Ui, code: &str) {
    egui::Frame::new()
        .fill(ui.visuals().code_bg_color)
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(
                egui::RichText::new(code)
                    .monospace()
                    .color(crate::ai_panel::CODE_TEXT),
            );
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn styles(line: &str) -> Vec<(String, &'static str)> {
        parse_inline(line)
            .into_iter()
            .map(|span| {
                let style = match (span.bold, span.italic, span.code) {
                    (true, _, _) => "bold",
                    (_, true, _) => "italic",
                    (_, _, true) => "code",
                    _ => "plain",
                };
                (span.text, style)
            })
            .collect()
    }

    #[test]
    fn inline_styles_are_recognised() {
        assert_eq!(
            styles("Set **damping** to `0.9` for *calmer* hair"),
            vec![
                ("Set ".into(), "plain"),
                ("damping".into(), "bold"),
                (" to ".into(), "plain"),
                ("0.9".into(), "code"),
                (" for ".into(), "plain"),
                ("calmer".into(), "italic"),
                (" hair".into(), "plain"),
            ]
        );
    }

    #[test]
    fn unmatched_or_spaced_delimiters_stay_literal() {
        assert_eq!(
            styles("residual_motion_mps fell, 2 * 3 * 4, a ` tick"),
            vec![(
                "residual_motion_mps fell, 2 * 3 * 4, a ` tick".into(),
                "plain"
            )]
        );
    }

    #[test]
    fn undrawable_arrows_are_replaced() {
        assert_eq!(substitute_missing_glyphs("0.98 → 0.9"), "0.98 -> 0.9");
        assert!(matches!(
            substitute_missing_glyphs("plain"),
            std::borrow::Cow::Borrowed(_)
        ));
    }

    #[test]
    fn block_lines_are_classified() {
        assert_eq!(classify("## Result"), Line::Heading("Result"));
        assert_eq!(classify("- one"), Line::Item(0, "•".into(), "one"));
        assert_eq!(classify("  * two"), Line::Item(1, "•".into(), "two"));
        assert_eq!(
            classify("12. twelve"),
            Line::Item(0, "12.".into(), "twelve")
        );
        assert_eq!(classify("2025 was"), Line::Text("2025 was"));
        assert_eq!(classify("   "), Line::Blank);
    }
}
