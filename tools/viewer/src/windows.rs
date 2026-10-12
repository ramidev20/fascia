//! Floating tool windows and dialogs over the editor:
//!
//! - **Inspector**: everything about the clip that's playing — an overview,
//!   its keys, the plan it was made from drawn as a timeline per body part,
//!   and a motion check (`evaluate.rs`) whose findings jump to their time.
//! - **Plan editor**: builds animation plans by hand — the same plans the
//!   assistant writes — with templates, live validation and a timeline
//!   preview, and sends them through the same `plan_animation` path.
//! - **Settings**: general and viewport preferences, the tools the assistant
//!   and Claude get, the MCP server and connecting Claude, and shortcuts.
//! - **MCP activity**: every call an MCP client made, with input and result.
//! - **About**, and a confirmation before a clip is deleted.
//!
//! Windows only read and change what `UiContext` lends them; anything that
//! needs the whole app (running a plan, MCP actions) goes back to `main.rs`
//! through `UiOutcome`.

use crate::animation::AnimationClip;
use crate::evaluate::{self, Report, Severity};
use crate::exchange::{bake, Source};
use crate::keyframe::{CustomClip, Interpolation};
use crate::ui::{
    section, Character, McpAction, RightTab, UiContext, UiOutcome, ACCENT_BRIGHT, DISPLAY_MODES,
    KEY_COLOR,
};
use egui::{Color32, Pos2, Rect, Sense, Stroke};
use fascia_ai::plan::{self, AnimationPlan, Channel};
use fascia_ai::tools::PlanRequest;
use serde_json::{json, Map, Value};
use std::time::{Duration, Instant};

const GOOD: Color32 = Color32::from_rgb(78, 186, 101);
const WARN: Color32 = Color32::from_rgb(230, 170, 60);
const BAD: Color32 = Color32::from_rgb(230, 90, 80);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum InspectorTab {
    Overview,
    Keys,
    Plan,
    Check,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SettingsTab {
    General,
    Viewport,
    Tools,
    Claude,
    Shortcuts,
}

/// Which windows are open, and what they remember between frames.
pub struct Windows {
    pub inspector: bool,
    pub inspector_tab: InspectorTab,
    pub plan_editor: bool,
    pub settings: bool,
    pub settings_tab: SettingsTab,
    pub mcp_log: bool,
    pub about: bool,
    /// A clip waiting for the user to confirm its deletion.
    pub confirm_delete: Option<usize>,
    pub draft: PlanDraft,
    /// What the last plan the editor sent came back with (set by `main.rs`).
    pub plan_result: Option<Result<Value, String>>,
    check: Check,
    /// The MCP call selected in the activity window, newest first.
    selected_call: Option<usize>,
    /// The port typed in settings, applied with a button.
    port_field: Option<u16>,
}

impl Default for Windows {
    fn default() -> Self {
        Self {
            inspector: false,
            inspector_tab: InspectorTab::Overview,
            plan_editor: false,
            settings: false,
            settings_tab: SettingsTab::General,
            mcp_log: false,
            about: false,
            confirm_delete: None,
            draft: PlanDraft::template(0),
            plan_result: None,
            check: Check::default(),
            selected_call: None,
            port_field: None,
        }
    }
}

impl Windows {
    /// Opens the inspector on `tab`.
    pub fn inspect(&mut self, tab: InspectorTab) {
        self.inspector = true;
        self.inspector_tab = tab;
    }

    /// Opens the plan editor on the plan clip `clip` was made from.
    pub fn edit_plan_of(&mut self, clip: &CustomClip) {
        if let Some(draft) = PlanDraft::from_clip(clip) {
            self.draft = draft;
            self.plan_result = None;
        }
        self.plan_editor = true;
    }
}

/// Draws every open window and dialog.
pub fn show(egui: &egui::Context, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    if ctx.windows.inspector {
        inspector_window(egui, ctx);
    }
    if ctx.windows.plan_editor {
        plan_editor_window(egui, ctx, outcome);
    }
    if ctx.windows.settings {
        settings_window(egui, ctx, outcome);
    }
    if ctx.windows.mcp_log {
        mcp_log_window(egui, ctx, outcome);
    }
    if ctx.windows.about {
        about_dialog(egui, ctx);
    }
    if ctx.windows.confirm_delete.is_some() {
        confirm_delete_dialog(egui, ctx);
    }
}

// --- shared ---------------------------------------------------------------

/// Moves the playhead of whatever's playing to `time`, paused.
fn seek(ctx: &mut UiContext, time: f32) {
    if ctx.editor.active.is_some() {
        ctx.editor.time = time;
        ctx.editor.playing = false;
    } else {
        ctx.animation.time = time;
        ctx.animation.playing = false;
    }
}

fn r(value: f32) -> String {
    format!("{value:.2}")
}

fn channel_color(channel: Channel) -> Color32 {
    match channel {
        Channel::Body => Color32::from_rgb(70, 130, 200),
        Channel::Torso => Color32::from_rgb(150, 110, 200),
        Channel::Head => Color32::from_rgb(70, 170, 150),
        Channel::LeftArm => Color32::from_rgb(80, 140, 230),
        Channel::RightArm => Color32::from_rgb(220, 90, 90),
    }
}

const CHANNELS: [Channel; 5] = [
    Channel::Body,
    Channel::Torso,
    Channel::Head,
    Channel::LeftArm,
    Channel::RightArm,
];

/// A plan as rows of bars, one row per body part, with a playhead. Returns
/// a time if the user clicked somewhere on it.
fn plan_timeline(ui: &mut egui::Ui, plan: &AnimationPlan, playhead: Option<f32>) -> Option<f32> {
    let row = 20.0;
    let label_width = 70.0;
    let width = ui.available_width().max(200.0);
    let height = row * CHANNELS.len() as f32 + 16.0;
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, height), Sense::click());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 4.0, ui.visuals().extreme_bg_color);
    let track = Rect::from_min_max(
        Pos2::new(rect.left() + label_width, rect.top() + 14.0),
        Pos2::new(rect.right() - 6.0, rect.bottom() - 2.0),
    );
    let duration = plan.duration.max(0.1);
    let x_of = |t: f32| track.left() + t / duration * track.width();

    // Seconds along the top.
    let step = if duration > 20.0 {
        5
    } else if duration > 8.0 {
        2
    } else {
        1
    };
    let mut second = 0;
    while second as f32 <= duration {
        let x = x_of(second as f32);
        painter.line_segment(
            [
                Pos2::new(x, track.top() - 4.0),
                Pos2::new(x, track.bottom()),
            ],
            Stroke::new(1.0, Color32::from_gray(55)),
        );
        painter.text(
            Pos2::new(x + 2.0, rect.top() + 1.0),
            egui::Align2::LEFT_TOP,
            format!("{second}s"),
            egui::FontId::monospace(9.0),
            Color32::from_gray(130),
        );
        second += step;
    }

    let mut hovered = None;
    for (row_index, channel) in CHANNELS.into_iter().enumerate() {
        let top = track.top() + row_index as f32 * row;
        painter.text(
            Pos2::new(rect.left() + 6.0, top + row * 0.5),
            egui::Align2::LEFT_CENTER,
            channel.label(),
            egui::FontId::proportional(11.0),
            Color32::from_gray(170),
        );
        for (index, action) in plan.actions.iter().enumerate() {
            if !action.kind.channels().contains(&channel) {
                continue;
            }
            let bar = Rect::from_min_max(
                Pos2::new(x_of(action.start), top + 2.0),
                Pos2::new(
                    x_of(action.end()).max(x_of(action.start) + 2.0),
                    top + row - 2.0,
                ),
            );
            painter.rect_filled(bar, 3.0, channel_color(channel).gamma_multiply(0.85));
            if bar.width() > 30.0 {
                painter.text(
                    bar.left_center() + egui::vec2(4.0, 0.0),
                    egui::Align2::LEFT_CENTER,
                    action.kind.type_name(),
                    egui::FontId::proportional(10.5),
                    Color32::WHITE,
                );
            }
            if response.hover_pos().is_some_and(|p| bar.contains(p)) {
                hovered = Some(index);
            }
        }
    }
    if let Some(time) = playhead {
        let x = x_of(time.min(duration));
        painter.line_segment(
            [
                Pos2::new(x, track.top() - 6.0),
                Pos2::new(x, track.bottom()),
            ],
            Stroke::new(2.0, ACCENT_BRIGHT),
        );
    }
    let clicked = response
        .interact_pointer_pos()
        .filter(|_| response.clicked())
        .map(|p| ((p.x - track.left()) / track.width() * duration).clamp(0.0, duration));
    if let Some(index) = hovered {
        let action = &plan.actions[index];
        let parameters = plan.to_json()["actions"][index].clone();
        response.on_hover_text(format!(
            "actions[{index}] {}  {:.2}-{:.2} s\n{}",
            action.kind.type_name(),
            action.start,
            action.end(),
            parameters
        ));
    }
    clicked
}

// --- inspector ------------------------------------------------------------

/// What a motion check was run on, to know when it's out of date.
#[derive(Clone, PartialEq)]
enum CheckKey {
    Builtin(AnimationClip, Character, u32),
    Custom(Box<CustomClip>, Character, u32),
}

#[derive(Default)]
struct Check {
    key: Option<CheckKey>,
    report: Option<Report>,
    /// When the clip last changed, to wait for editing to pause.
    changed: Option<(CheckKey, Instant)>,
    took: Duration,
}

fn check_key(ctx: &UiContext) -> CheckKey {
    let height = (ctx.state.body_height * 100.0).round() as u32;
    match ctx.editor.active_clip() {
        Some(clip) => CheckKey::Custom(Box::new(clip.clone()), ctx.state.character, height),
        None => CheckKey::Builtin(ctx.animation.clip, ctx.state.character, height),
    }
}

/// Runs the motion check when what's playing has changed and stayed put
/// for a moment (so dragging a key doesn't re-check every frame), or now
/// if `force`.
fn update_check(ctx: &mut UiContext, force: bool) {
    let key = check_key(ctx);
    if !force && ctx.windows.check.key.as_ref() == Some(&key) {
        ctx.windows.check.changed = None;
        return;
    }
    let settled = match &ctx.windows.check.changed {
        Some((pending, since)) if *pending == key => since.elapsed() > Duration::from_millis(400),
        _ => {
            ctx.windows.check.changed = Some((key.clone(), Instant::now()));
            ctx.windows.check.key.is_none()
        }
    };
    if !(force || settled) {
        return;
    }
    let started = Instant::now();
    let (skeleton, rig) = (ctx.figure.skeleton, ctx.figure.rig);
    let source = match &key {
        CheckKey::Custom(clip, ..) => Source::Custom(clip),
        CheckKey::Builtin(clip, ..) => Source::Builtin(*clip),
    };
    let metres = ctx.figure.scale(ctx.state.body_height);
    let report = evaluate::evaluate(&bake(&source, skeleton, rig), skeleton, rig, metres);
    ctx.windows.check = Check {
        key: Some(key),
        report: Some(report),
        changed: None,
        took: started.elapsed(),
    };
}

fn inspector_window(egui: &egui::Context, ctx: &mut UiContext) {
    let mut open = true;
    egui::Window::new("Inspector")
        .open(&mut open)
        .default_size([460.0, 520.0])
        .default_pos([340.0, 90.0])
        .show(egui, |ui| {
            ui.horizontal(|ui| {
                let tab = &mut ctx.windows.inspector_tab;
                ui.selectable_value(tab, InspectorTab::Overview, "Overview");
                ui.selectable_value(tab, InspectorTab::Keys, "Keys");
                ui.selectable_value(tab, InspectorTab::Plan, "Plan");
                ui.selectable_value(tab, InspectorTab::Check, "Motion check");
            });
            ui.separator();
            egui::ScrollArea::vertical()
                .id_salt("inspector_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| match ctx.windows.inspector_tab {
                    InspectorTab::Overview => inspector_overview(ui, ctx),
                    InspectorTab::Keys => inspector_keys(ui, ctx),
                    InspectorTab::Plan => inspector_plan(ui, ctx),
                    InspectorTab::Check => inspector_check(ui, ctx),
                });
        });
    ctx.windows.inspector &= open;
}

fn info_grid(ui: &mut egui::Ui, id: &str, rows: &[(&str, String)]) {
    egui::Grid::new(id)
        .num_columns(2)
        .striped(true)
        .spacing([16.0, 4.0])
        .show(ui, |ui| {
            for (label, value) in rows {
                ui.weak(*label);
                ui.label(value);
                ui.end_row();
            }
        });
}

fn inspector_overview(ui: &mut egui::Ui, ctx: &mut UiContext) {
    match ctx.editor.active_clip().cloned() {
        Some(clip) => {
            section(ui, &format!("Custom clip · {}", clip.name));
            let joints: std::collections::BTreeSet<&String> =
                clip.keys.iter().flat_map(|k| k.joints.keys()).collect();
            let mut rows = vec![
                ("Length", format!("{} s", r(clip.duration))),
                (
                    "Loops",
                    if clip.looping {
                        "yes"
                    } else {
                        "no, plays once"
                    }
                    .into(),
                ),
                (
                    "Easing",
                    match clip.interpolation {
                        Interpolation::Smooth => "smooth",
                        Interpolation::Linear => "linear",
                    }
                    .into(),
                ),
                ("Keys", clip.keys.len().to_string()),
                ("Joints keyed", joints.len().to_string()),
            ];
            match &clip.plan {
                Some(plan) => {
                    rows.push(("Made from", format!("a plan, revision {}", plan.revision)));
                    rows.push((
                        "Hand edits",
                        if plan.keys_edited {
                            "keys edited since the plan made them"
                        } else {
                            "none"
                        }
                        .into(),
                    ));
                }
                None => rows.push(("Made from", "keys set by hand or imported".into())),
            }
            info_grid(ui, "overview_custom", &rows);
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if clip.plan.is_some() && ui.button("Edit plan...").clicked() {
                    ctx.windows.edit_plan_of(&clip);
                }
                if ui.button("Check motion").clicked() {
                    ctx.windows.inspector_tab = InspectorTab::Check;
                    update_check(ctx, true);
                }
            });
        }
        None => {
            let clip = ctx.animation.clip;
            section(ui, &format!("Built-in clip · {}", clip.label()));
            ui.label(clip.description());
            ui.add_space(4.0);
            info_grid(
                ui,
                "overview_builtin",
                &[
                    (
                        "Kind",
                        if clip.is_gait() {
                            "procedural gait"
                        } else {
                            "keyed action"
                        }
                        .into(),
                    ),
                    ("Length", format!("{} s", r(clip.duration()))),
                    (
                        "Loops",
                        if clip.looping() {
                            "yes"
                        } else {
                            "no, plays once"
                        }
                        .into(),
                    ),
                    ("Speed", format!("{}x", r(ctx.animation.speed))),
                ],
            );
            ui.add_space(6.0);
            ui.weak("Built-in clips are generated, not keyed. Start a custom clip from any of their poses, or plan a new motion.");
            ui.horizontal(|ui| {
                if ui.button("Plan a motion...").clicked() {
                    ctx.windows.plan_editor = true;
                }
                if ui.button("Check motion").clicked() {
                    ctx.windows.inspector_tab = InspectorTab::Check;
                    update_check(ctx, true);
                }
            });
        }
    }

    section(ui, "Character");
    info_grid(
        ui,
        "overview_character",
        &[
            (
                "Model",
                match ctx.state.character {
                    Character::Male => "male",
                    Character::Female => "female",
                }
                .into(),
            ),
            ("Height", format!("{} m", r(ctx.state.body_height))),
            ("Joints", ctx.figure.skeleton.joints.len().to_string()),
            ("Vertices", ctx.stats.vertices.to_string()),
        ],
    );
}

fn inspector_keys(ui: &mut egui::Ui, ctx: &mut UiContext) {
    let Some(clip) = ctx.editor.active_clip().cloned() else {
        ui.weak("Built-in clips have no keys. Play a custom clip to see its keys here.");
        return;
    };
    section(ui, &format!("{} keys", clip.keys.len()));
    let now = ctx.editor.time;
    let mut go = None;
    let mut delete = None;
    egui::Grid::new("keys_table")
        .num_columns(4)
        .striped(true)
        .spacing([14.0, 4.0])
        .show(ui, |ui| {
            ui.strong("Time");
            ui.strong("Joints turned");
            ui.strong("");
            ui.strong("");
            ui.end_row();
            for (index, key) in clip.keys.iter().enumerate() {
                let here = (key.time - now).abs() < crate::keyframe::KEY_EPSILON;
                let time = egui::RichText::new(format!("{:.2} s", key.time)).monospace();
                ui.label(if here { time.color(KEY_COLOR) } else { time });
                let turned: Vec<&str> = key
                    .joints
                    .iter()
                    .filter(|(name, pose)| {
                        !name.starts_with("Foot")
                            && pose.rotation.angle_between(glam::Quat::IDENTITY) > 0.01
                    })
                    .map(|(name, _)| name.as_str())
                    .collect();
                let summary = match turned.len() {
                    0 => "rest".to_string(),
                    n if n <= 3 => turned.join(", "),
                    n => format!("{}, {} +{} more", turned[0], turned[1], n - 2),
                };
                ui.label(summary).on_hover_text(turned.join("\n"));
                if ui
                    .small_button("Go")
                    .on_hover_text("Move the playhead here")
                    .clicked()
                {
                    go = Some(key.time);
                }
                if ui
                    .add_enabled(clip.keys.len() > 1, egui::Button::new("Delete").small())
                    .clicked()
                {
                    delete = Some(index);
                }
                ui.end_row();
            }
        });
    if let Some(time) = go {
        seek(ctx, time);
    }
    if let Some(index) = delete {
        ctx.editor.delete_key(index);
    }
    ui.add_space(6.0);
    let (skeleton, rig) = (ctx.figure.skeleton, ctx.figure.rig);
    if ui
        .button(egui::RichText::new("+ Key at playhead").color(KEY_COLOR))
        .clicked()
    {
        ctx.editor.add_key(skeleton, rig);
    }
}

fn inspector_plan(ui: &mut egui::Ui, ctx: &mut UiContext) {
    let clip = ctx.editor.active_clip().cloned();
    let plan = clip
        .as_ref()
        .and_then(|clip| clip.plan.as_ref())
        .and_then(|stored| AnimationPlan::from_json(&stored.spec).ok());
    let (Some(clip), Some(plan)) = (clip, plan) else {
        ui.weak("This clip wasn't made from a plan. Plans are semantic timelines (walk, wave, jump...) that Fascia turns into motion; make one with the Plan editor or by asking the assistant.");
        if ui.button("Open the Plan editor").clicked() {
            ctx.windows.plan_editor = true;
        }
        return;
    };
    let stored = clip.plan.as_ref().expect("checked above");
    section(
        ui,
        &format!(
            "{} actions · {} s · revision {}",
            plan.actions.len(),
            r(plan.duration),
            stored.revision
        ),
    );
    if stored.keys_edited {
        ui.colored_label(
            WARN,
            "The keys have been edited by hand since; revising the plan would replace those edits.",
        );
    }
    if let Some(time) = plan_timeline(ui, &plan, Some(ctx.editor.time)) {
        seek(ctx, time);
    }
    ui.add_space(6.0);
    egui::Grid::new("plan_actions")
        .num_columns(4)
        .striped(true)
        .spacing([12.0, 3.0])
        .show(ui, |ui| {
            ui.strong("#");
            ui.strong("Action");
            ui.strong("Time");
            ui.strong("Parameters");
            ui.end_row();
            let json = plan.to_json();
            for (index, action) in plan.actions.iter().enumerate() {
                ui.monospace(index.to_string());
                ui.label(action.kind.type_name());
                ui.monospace(format!("{:.2}-{:.2}", action.start, action.end()));
                let mut parameters = json["actions"][index].clone();
                if let Some(map) = parameters.as_object_mut() {
                    for key in ["type", "start", "duration"] {
                        map.remove(key);
                    }
                }
                let text = parameters.to_string();
                ui.label(if text == "{}" { String::new() } else { text });
                ui.end_row();
            }
        });
    ui.add_space(6.0);
    if ui.button("Edit this plan...").clicked() {
        ctx.windows.edit_plan_of(&clip);
    }
}

fn inspector_check(ui: &mut egui::Ui, ctx: &mut UiContext) {
    update_check(ctx, false);
    ui.horizontal(|ui| {
        if ui.button("Re-check").clicked() {
            update_check(ctx, true);
        }
        let took = ctx.windows.check.took.as_secs_f32() * 1000.0;
        ui.weak(format!(
            "Measured as it plays, from its keys · {took:.0} ms"
        ));
    });
    let Some(report) = &ctx.windows.check.report else {
        ui.weak("Checking...");
        return;
    };
    let plan = ctx
        .editor
        .active_clip()
        .and_then(|clip| clip.plan.as_ref())
        .and_then(|stored| AnimationPlan::from_json(&stored.spec).ok());
    let (errors, warnings) = report
        .findings
        .iter()
        .fold((0, 0), |(e, w), f| match f.severity {
            Severity::Error => (e + 1, w),
            Severity::Warning => (e, w + 1),
            Severity::Info => (e, w),
        });
    let (verdict, color) = match (errors, warnings) {
        (0, 0) => ("No problems found".to_string(), GOOD),
        (0, w) => (format!("{w} warning(s)"), WARN),
        (e, w) => (format!("{e} problem(s), {w} warning(s)"), BAD),
    };
    ui.add_space(4.0);
    ui.label(egui::RichText::new(verdict).strong().color(color));

    section(ui, "Measurements");
    let m = &report.metrics;
    let optional = |value: Option<f32>, unit: &str| match value {
        Some(v) => format!("{v:.3} {unit}"),
        None => "n/a".into(),
    };
    info_grid(
        ui,
        "check_metrics",
        &[
            (
                "Foot sliding (worst)",
                optional(m.foot_sliding_m_per_s, "m/s"),
            ),
            (
                "Ground speed in place",
                optional(m.in_place_ground_speed_m_per_s, "m/s"),
            ),
            (
                "Floor penetration",
                format!("{:.3} m", m.floor_penetration_m),
            ),
            (
                "Knees bent backwards",
                optional(m.knee_hyperextension_deg, "deg"),
            ),
            (
                "Elbows bent backwards",
                optional(m.elbow_hyperextension_deg, "deg"),
            ),
            (
                "Balance (outside support)",
                format!("{:.3} m", m.balance_excess_m),
            ),
            ("Time in the air", format!("{:.2} s", m.airborne_s)),
            ("Pops", m.pops.to_string()),
            (
                "Fastest joint",
                format!("{:.1} m/s", m.peak_joint_speed_m_per_s),
            ),
        ],
    );

    section(ui, "Findings");
    if report.findings.is_empty() {
        ui.weak("Nothing to report.");
        return;
    }
    let mut go = None;
    for finding in &report.findings {
        let color = match finding.severity {
            Severity::Error => BAD,
            Severity::Warning => WARN,
            Severity::Info => Color32::from_gray(150),
        };
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(color, "•");
            let text = format!(
                "{:.2}-{:.2} s  {}  (worst {:.2} {})",
                finding.from, finding.to, finding.what, finding.worst, finding.unit
            );
            if ui.link(text).on_hover_text("Jump there").clicked() {
                go = Some(finding.from);
            }
            if let Some(plan) = &plan {
                let during: Vec<&str> = plan
                    .actions
                    .iter()
                    .filter(|a| a.start <= finding.to && finding.from <= a.end())
                    .map(|a| a.kind.type_name())
                    .collect();
                if !during.is_empty() {
                    ui.weak(format!("during {}", during.join(", ")));
                }
            }
        });
    }
    if let Some(time) = go {
        seek(ctx, time);
    }
}

// --- plan editor ----------------------------------------------------------

/// One action being edited: its type, optional timing, and parameters as
/// they'd be written in a plan.
#[derive(Clone)]
pub struct DraftAction {
    pub kind: String,
    pub start: Option<f32>,
    pub duration: Option<f32>,
    pub parameters: Map<String, Value>,
}

/// A plan being built in the editor.
pub struct PlanDraft {
    pub name: String,
    pub looping: bool,
    pub total: Option<f32>,
    pub actions: Vec<DraftAction>,
    pub selected: Option<usize>,
    pub replace: bool,
    /// The revision of the clip this was loaded from.
    pub revision: Option<u32>,
}

/// Starting points for the plan editor: name and actions.
const TEMPLATES: &[(&str, &str)] = &[
    (
        "Wave hello",
        r#"[{"type":"idle","duration":0.5},{"type":"wave","hand":"right","cycles":3},{"type":"idle","duration":0.5}]"#,
    ),
    (
        "Walk, wave, jump",
        r#"[{"type":"walk","duration":3},{"type":"wave","hand":"right","start":0.5,"duration":2},{"type":"jump"}]"#,
    ),
    (
        "Look around",
        r#"[{"type":"look","direction":"left","duration":1.2},{"type":"look","direction":"right","duration":1.2},{"type":"nod","cycles":2}]"#,
    ),
    (
        "Crouch and reach",
        r#"[{"type":"crouch","depth":0.7,"duration":2},{"type":"reach","hand":"right","direction":"forward_down","start":0.4,"duration":1.2}]"#,
    ),
    (
        "Impatient",
        r#"[{"type":"hands_on_hips","duration":2.5},{"type":"shake_head","start":0.5,"cycles":2},{"type":"lean","forward_deg":10,"twist_deg":20,"start":1,"duration":1.5}]"#,
    ),
    (
        "Knocked down",
        r#"[{"type":"idle","duration":0.5},{"type":"pushed"}]"#,
    ),
    (
        "Stumble while running",
        r#"[{"type":"sprint","duration":4},{"type":"stumble","severity":0.8,"start":1.5},{"type":"look","direction":"left","degrees":70,"start":0.6,"duration":0.8}]"#,
    ),
    (
        "Trip and run on",
        r#"[{"type":"sprint","duration":2.5},{"type":"look","direction":"left","degrees":70,"start":1.2,"duration":0.8},{"type":"trip","duration":2.5},{"type":"look","direction":"left","degrees":75,"start":3.2,"duration":1},{"type":"sprint","duration":3}]"#,
    ),
];

fn default_parameters(kind: &str) -> Map<String, Value> {
    let value = match kind {
        "walk" | "run" | "sprint" | "crouch_walk" => json!({ "speed": 1.0 }),
        "crouch" => json!({ "depth": 0.6 }),
        "jump" => json!({ "count": 1, "height": 1.0 }),
        "wave" => json!({ "hand": "right", "cycles": 3.0 }),
        "reach" => json!({ "hand": "right", "direction": "forward", "extension": 0.95 }),
        "look" => json!({ "direction": "left", "degrees": 50.0 }),
        "nod" | "shake_head" => json!({ "cycles": 2.0 }),
        "lean" => json!({ "forward_deg": 20.0, "side_deg": 0.0, "twist_deg": 0.0 }),
        "stumble" => json!({ "severity": 0.7 }),
        _ => json!({}),
    };
    value.as_object().cloned().unwrap_or_default()
}

/// The length a new action of `kind` starts with; `None` where the action
/// has a natural length.
fn default_duration(kind: &str) -> Option<f32> {
    match kind {
        "jump" | "pushed" | "trip" | "stumble" | "wave" | "nod" | "shake_head" => None,
        "fall" => Some(1.0),
        "idle" => Some(1.0),
        _ => Some(1.5),
    }
}

impl DraftAction {
    fn new(kind: &str) -> Self {
        Self {
            kind: kind.to_string(),
            start: None,
            duration: default_duration(kind),
            parameters: default_parameters(kind),
        }
    }

    fn from_json(value: &Value) -> Self {
        let mut parameters = value.as_object().cloned().unwrap_or_default();
        let kind = parameters
            .remove("type")
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_else(|| "idle".into());
        let number = |v: Option<Value>| v.and_then(|v| v.as_f64()).map(|v| v as f32);
        let start = number(parameters.remove("start"));
        let duration = number(parameters.remove("duration"));
        let mut defaults = default_parameters(&kind);
        defaults.extend(parameters);
        Self {
            kind,
            start,
            duration,
            parameters: defaults,
        }
    }

    fn to_json(&self) -> Value {
        let mut map = self.parameters.clone();
        map.insert("type".into(), json!(self.kind));
        if let Some(start) = self.start {
            map.insert("start".into(), json!(start));
        }
        if let Some(duration) = self.duration {
            map.insert("duration".into(), json!(duration));
        }
        Value::Object(map)
    }
}

impl PlanDraft {
    fn template(index: usize) -> Self {
        let (name, actions) = TEMPLATES[index.min(TEMPLATES.len() - 1)];
        let actions: Value = serde_json::from_str(actions).expect("templates are valid JSON");
        Self {
            name: name.to_string(),
            looping: false,
            total: None,
            actions: actions
                .as_array()
                .map(|a| a.iter().map(DraftAction::from_json).collect())
                .unwrap_or_default(),
            selected: Some(0),
            replace: false,
            revision: None,
        }
    }

    fn from_clip(clip: &CustomClip) -> Option<Self> {
        let stored = clip.plan.as_ref()?;
        let spec = &stored.spec;
        Some(Self {
            name: clip.name.clone(),
            looping: spec["looping"].as_bool().unwrap_or(false),
            total: spec["duration"].as_f64().map(|d| d as f32),
            actions: spec["actions"]
                .as_array()?
                .iter()
                .map(DraftAction::from_json)
                .collect(),
            selected: Some(0),
            replace: stored.keys_edited,
            revision: Some(stored.revision),
        })
    }

    fn actions_json(&self) -> Value {
        Value::Array(self.actions.iter().map(DraftAction::to_json).collect())
    }

    fn validate(&self) -> Result<(AnimationPlan, Vec<String>), String> {
        plan::parse_plan(&self.name, self.looping, self.total, &self.actions_json())
    }

    fn to_json(&self) -> Value {
        let mut value = json!({
            "name": self.name,
            "looping": self.looping,
            "actions": self.actions_json(),
        });
        if let Some(total) = self.total {
            value["duration"] = json!(total);
        }
        value
    }

    fn from_json(value: &Value) -> Result<Self, String> {
        let actions = value["actions"]
            .as_array()
            .ok_or("expected a plan with an `actions` array")?;
        Ok(Self {
            name: value["name"].as_str().unwrap_or("Pasted plan").to_string(),
            looping: value["looping"].as_bool().unwrap_or(false),
            total: value["duration"].as_f64().map(|d| d as f32),
            actions: actions.iter().map(DraftAction::from_json).collect(),
            selected: Some(0),
            replace: false,
            revision: None,
        })
    }
}

fn plan_editor_window(egui: &egui::Context, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    let mut open = true;
    egui::Window::new("Plan editor")
        .open(&mut open)
        .default_size([620.0, 600.0])
        .default_pos([380.0, 70.0])
        .show(egui, |ui| plan_editor(ui, ctx, outcome));
    ctx.windows.plan_editor &= open;
}

fn plan_editor(ui: &mut egui::Ui, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    ui.label("Describe a motion as actions on a timeline; Fascia generates it with IK, like the assistant's plans.");
    ui.horizontal(|ui| {
        ui.menu_button("Templates", |ui| {
            for (index, (name, _)) in TEMPLATES.iter().enumerate() {
                if ui.button(*name).clicked() {
                    ctx.windows.draft = PlanDraft::template(index);
                    ctx.windows.plan_result = None;
                    ui.close();
                }
            }
        });
        let plan_clip = ctx
            .editor
            .active_clip()
            .filter(|clip| clip.plan.is_some())
            .cloned();
        if ui
            .add_enabled(plan_clip.is_some(), egui::Button::new("Load playing clip"))
            .on_hover_text("Edit the plan of the plan clip that's playing")
            .clicked()
        {
            if let Some(clip) = plan_clip {
                ctx.windows.edit_plan_of(&clip);
            }
        }
        if ui.button("Copy JSON").clicked() {
            let text = serde_json::to_string_pretty(&ctx.windows.draft.to_json()).unwrap_or_default();
            ui.ctx().copy_text(text);
        }
        let paste_id = ui.make_persistent_id("plan_paste");
        if ui.button("Paste JSON...").clicked() {
            ui.data_mut(|d| d.insert_temp(paste_id, String::new()));
        }
        if let Some(mut text) = ui.data(|d| d.get_temp::<String>(paste_id)) {
            let mut keep = true;
            egui::Modal::new(paste_id.with("modal")).show(ui.ctx(), |ui| {
                ui.set_width(460.0);
                ui.heading("Paste a plan");
                ui.label("A plan as JSON: an object with `name` and `actions`, as Copy JSON or the assistant's plans write it.");
                ui.add(
                    egui::TextEdit::multiline(&mut text)
                        .code_editor()
                        .desired_rows(12)
                        .desired_width(f32::INFINITY),
                );
                let parsed = serde_json::from_str::<Value>(&text)
                    .map_err(|e| e.to_string())
                    .and_then(|v| PlanDraft::from_json(&v));
                if let Err(error) = &parsed {
                    if !text.trim().is_empty() {
                        ui.colored_label(BAD, error);
                    }
                }
                ui.horizontal(|ui| {
                    if ui.add_enabled(parsed.is_ok(), egui::Button::new("Use this plan")).clicked() {
                        if let Ok(draft) = parsed {
                            ctx.windows.draft = draft;
                            ctx.windows.plan_result = None;
                        }
                        keep = false;
                    }
                    if ui.button("Cancel").clicked() {
                        keep = false;
                    }
                });
            });
            ui.data_mut(|d| {
                if keep {
                    d.insert_temp(paste_id, text);
                } else {
                    d.remove::<String>(paste_id);
                }
            });
        }
    });
    ui.separator();

    let draft = &mut ctx.windows.draft;
    egui::Grid::new("plan_header")
        .num_columns(2)
        .spacing([12.0, 6.0])
        .show(ui, |ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut draft.name);
            ui.end_row();
            ui.label("Loop");
            ui.checkbox(&mut draft.looping, "blend the end back into the start");
            ui.end_row();
            ui.label("Total length");
            ui.horizontal(|ui| {
                let mut fixed = draft.total.is_some();
                ui.checkbox(&mut fixed, "fixed");
                if fixed {
                    let total = draft.total.get_or_insert(4.0);
                    ui.add(
                        egui::DragValue::new(total)
                            .range(plan::PLAN_SECONDS)
                            .speed(0.05)
                            .suffix(" s"),
                    );
                } else {
                    draft.total = None;
                    ui.weak("until the last action ends");
                }
            });
            ui.end_row();
        });

    section(ui, "Actions");
    let mut remove = None;
    let mut swap = None;
    for index in 0..draft.actions.len() {
        let selected = draft.selected == Some(index);
        ui.horizontal(|ui| {
            let action = &draft.actions[index];
            let timing = match (action.start, action.duration) {
                (Some(s), Some(d)) => format!("{s:.2} s, {d:.2} s"),
                (None, Some(d)) => format!("after, {d:.2} s"),
                (Some(s), None) => format!("{s:.2} s, natural length"),
                (None, None) => "after, natural length".into(),
            };
            if ui
                .selectable_label(selected, format!("{index}. {}  ({timing})", action.kind))
                .clicked()
            {
                draft.selected = if selected { None } else { Some(index) };
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("x").on_hover_text("Remove").clicked() {
                    remove = Some(index);
                }
                if ui
                    .add_enabled(
                        index + 1 < draft.actions.len(),
                        egui::Button::new("v").small(),
                    )
                    .on_hover_text("Move down")
                    .clicked()
                {
                    swap = Some((index, index + 1));
                }
                if ui
                    .add_enabled(index > 0, egui::Button::new("^").small())
                    .on_hover_text("Move up")
                    .clicked()
                {
                    swap = Some((index - 1, index));
                }
            });
        });
        if selected {
            egui::Frame::new()
                .fill(ui.visuals().extreme_bg_color)
                .corner_radius(6.0)
                .inner_margin(8.0)
                .show(ui, |ui| action_editor(ui, &mut draft.actions[index], index));
        }
    }
    if let Some(index) = remove {
        draft.actions.remove(index);
        draft.selected = None;
    }
    if let Some((a, b)) = swap {
        draft.actions.swap(a, b);
        draft.selected = Some(if draft.selected == Some(a) { b } else { a });
    }
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("add_action")
            .selected_text("+ Add action")
            .show_ui(ui, |ui| {
                for (kind, what) in plan::ACTION_TYPES {
                    if ui
                        .selectable_label(false, *kind)
                        .on_hover_text(*what)
                        .clicked()
                    {
                        draft.actions.push(DraftAction::new(kind));
                        draft.selected = Some(draft.actions.len() - 1);
                    }
                }
            });
        ui.weak(format!("{} / {}", draft.actions.len(), plan::MAX_ACTIONS));
    });

    // Live validation, and the timeline it implies.
    section(ui, "Timeline");
    let validated = draft.validate();
    match &validated {
        Ok((plan, warnings)) => {
            plan_timeline(ui, plan, None);
            for warning in warnings {
                ui.colored_label(WARN, warning);
            }
        }
        Err(error) => {
            ui.colored_label(BAD, error);
        }
    }

    ui.add_space(6.0);
    let exists = ctx.editor.find_clip(&draft.name).is_some();
    ui.horizontal(|ui| {
        ui.checkbox(&mut draft.replace, "Allow replacing hand-made clips")
            .on_hover_text("Needed to overwrite a same-named clip that wasn't made from a plan, or whose keys were edited by hand");
    });
    let mut send = None;
    ui.horizontal(|ui| {
        let valid = validated.is_ok();
        if ui
            .add_enabled(valid, egui::Button::new("Check only"))
            .on_hover_text("Generate and evaluate the motion without changing anything")
            .clicked()
        {
            send = Some(true);
        }
        let label = if exists { "Update clip" } else { "Create clip" };
        if ui
            .add_enabled(
                valid,
                egui::Button::new(egui::RichText::new(label).strong()),
            )
            .clicked()
        {
            send = Some(false);
        }
        if let Some(revision) = draft.revision {
            ui.weak(format!("editing revision {revision}"));
        }
    });
    if let (Some(validate_only), Ok((plan, _))) = (send, validated) {
        outcome.plan = Some(PlanRequest {
            plan,
            validate_only,
            replace: draft.replace,
            revision: draft.revision.filter(|_| exists),
        });
    }

    if let Some(result) = &ctx.windows.plan_result {
        section(ui, "Result");
        plan_result(ui, result);
    }
}

/// The parameters of one action, as widgets.
fn action_editor(ui: &mut egui::Ui, action: &mut DraftAction, index: usize) {
    egui::Grid::new(("action_editor", index))
        .num_columns(2)
        .spacing([12.0, 5.0])
        .show(ui, |ui| {
            ui.label("Type");
            let before = action.kind.clone();
            egui::ComboBox::from_id_salt(("action_type", index))
                .selected_text(action.kind.as_str())
                .show_ui(ui, |ui| {
                    for (kind, what) in plan::ACTION_TYPES {
                        ui.selectable_value(&mut action.kind, kind.to_string(), *kind)
                            .on_hover_text(*what);
                    }
                });
            if action.kind != before {
                let start = action.start;
                *action = DraftAction::new(&action.kind.clone());
                action.start = start;
            }
            ui.end_row();

            ui.label("Starts");
            ui.horizontal(|ui| {
                let mut explicit = action.start.is_some();
                ui.checkbox(&mut explicit, "at");
                if explicit {
                    let start = action.start.get_or_insert(0.0);
                    ui.add(
                        egui::DragValue::new(start)
                            .range(plan::START_SECONDS)
                            .speed(0.02)
                            .suffix(" s"),
                    );
                    ui.weak("(runs alongside what's before)");
                } else {
                    action.start = None;
                    ui.weak("after everything before it");
                }
            });
            ui.end_row();

            ui.label("Length");
            ui.horizontal(|ui| {
                let natural = default_duration(&action.kind).is_none();
                let mut fixed = action.duration.is_some() || !natural;
                if natural {
                    ui.checkbox(&mut fixed, "fixed");
                }
                if fixed {
                    let duration = action.duration.get_or_insert(1.5);
                    ui.add(
                        egui::DragValue::new(duration)
                            .range(plan::ACTION_SECONDS)
                            .speed(0.02)
                            .suffix(" s"),
                    );
                } else {
                    action.duration = None;
                    ui.weak("natural length");
                }
            });
            ui.end_row();

            let keys: Vec<String> = action.parameters.keys().cloned().collect();
            for key in keys {
                ui.label(key.replace('_', " "));
                parameter_widget(ui, &action.kind, &key, &mut action.parameters, index);
                ui.end_row();
            }
        });
}

fn parameter_widget(
    ui: &mut egui::Ui,
    kind: &str,
    key: &str,
    parameters: &mut Map<String, Value>,
    index: usize,
) {
    let choices: Option<&[&str]> = match (kind, key) {
        (_, "hand") => Some(&["left", "right", "both"]),
        ("look", "direction") => Some(&["left", "right", "up", "down"]),
        ("reach", "direction") => Some(&[
            "forward",
            "forward_up",
            "up",
            "side",
            "forward_down",
            "down",
            "across",
            "back",
        ]),
        _ => None,
    };
    if let Some(choices) = choices {
        let mut current = parameters[key].as_str().unwrap_or(choices[0]).to_string();
        egui::ComboBox::from_id_salt(("parameter", index, key))
            .selected_text(current.as_str())
            .show_ui(ui, |ui| {
                for choice in choices {
                    ui.selectable_value(&mut current, choice.to_string(), *choice);
                }
            });
        parameters.insert(key.into(), json!(current));
        return;
    }
    let range = match key {
        "speed" => plan::GAIT_SPEED,
        "depth" => plan::CROUCH_DEPTH,
        "count" => plan::JUMP_COUNT,
        "height" => plan::JUMP_HEIGHT,
        "cycles" => plan::CYCLES,
        "extension" => plan::REACH_EXTENSION,
        "degrees" => plan::LOOK_DEGREES,
        "forward_deg" => plan::LEAN_FORWARD_DEGREES,
        "side_deg" => plan::LEAN_SIDE_DEGREES,
        "twist_deg" => plan::LEAN_TWIST_DEGREES,
        "severity" => plan::STUMBLE_SEVERITY,
        _ => 0.0..=100.0,
    };
    let mut value = parameters[key].as_f64().unwrap_or(*range.start() as f64) as f32;
    let slider = egui::Slider::new(&mut value, range);
    let slider = if key == "count" {
        slider.integer()
    } else {
        slider.max_decimals(2)
    };
    ui.add(slider);
    let value = if key == "count" {
        json!(value.round() as u32)
    } else {
        json!((value * 100.0).round() / 100.0)
    };
    parameters.insert(key.into(), value);
}

/// What `plan_animation` answered, for people rather than models.
fn plan_result(ui: &mut egui::Ui, result: &Result<Value, String>) {
    let value = match result {
        Ok(value) => value,
        Err(error) => {
            ui.colored_label(BAD, error);
            return;
        }
    };
    let evaluation = &value["evaluation"];
    let valid = evaluation["valid"].as_bool().unwrap_or(false);
    let made = if value.get("validated_only").is_some() {
        "Checked, nothing changed".to_string()
    } else {
        format!(
            "Saved as {:?}, revision {}",
            value["clip"]["name"].as_str().unwrap_or("?"),
            value["revision"]
        )
    };
    ui.label(
        egui::RichText::new(made)
            .strong()
            .color(if valid { GOOD } else { WARN }),
    );
    ui.label(format!(
        "{} s, {} keys · motion check: {}",
        value["duration_s"],
        value["keys"],
        if valid { "no problems" } else { "see findings" }
    ));
    for note in value["notes"].as_array().into_iter().flatten() {
        ui.colored_label(Color32::from_gray(170), note.as_str().unwrap_or_default());
    }
    for finding in evaluation["findings"].as_array().into_iter().flatten() {
        let color = match finding["severity"].as_str() {
            Some("error") => BAD,
            Some("warning") => WARN,
            _ => Color32::from_gray(150),
        };
        ui.colored_label(
            color,
            format!(
                "{}-{} s  {}  (worst {} {})",
                finding["from_s"],
                finding["to_s"],
                finding["what"].as_str().unwrap_or_default(),
                finding["worst"],
                finding["unit"].as_str().unwrap_or_default()
            ),
        );
    }
}

// --- settings -------------------------------------------------------------

fn settings_window(egui: &egui::Context, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    let mut open = true;
    egui::Window::new("Settings")
        .open(&mut open)
        .default_size([560.0, 480.0])
        .collapsible(false)
        .show(egui, |ui| {
            ui.horizontal(|ui| {
                let tab = &mut ctx.windows.settings_tab;
                ui.selectable_value(tab, SettingsTab::General, "General");
                ui.selectable_value(tab, SettingsTab::Viewport, "Viewport");
                ui.selectable_value(tab, SettingsTab::Tools, "AI tools");
                ui.selectable_value(tab, SettingsTab::Claude, "Claude & MCP");
                ui.selectable_value(tab, SettingsTab::Shortcuts, "Shortcuts");
            });
            ui.separator();
            egui::ScrollArea::vertical()
                .id_salt("settings_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| match ctx.windows.settings_tab {
                    SettingsTab::General => settings_general(ui, ctx, outcome),
                    SettingsTab::Viewport => settings_viewport(ui, ctx, outcome),
                    SettingsTab::Tools => settings_tools(ui, ctx),
                    SettingsTab::Claude => settings_claude(ui, ctx, outcome),
                    SettingsTab::Shortcuts => shortcuts(ui),
                });
        });
    ctx.windows.settings &= open;
}

fn folder_row(ui: &mut egui::Ui, label: &str, folder: Option<std::path::PathBuf>) {
    ui.horizontal(|ui| {
        ui.weak(label);
        match folder {
            Some(folder) => {
                ui.monospace(folder.display().to_string());
                if ui.small_button("Open").clicked() {
                    let _ = std::fs::create_dir_all(&folder);
                    let _ = fascia_ai::oauth::open_browser(&folder.display().to_string());
                }
            }
            None => {
                ui.weak("not available on this system");
            }
        }
    });
}

fn settings_general(ui: &mut egui::Ui, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    section(ui, "Character");
    ui.horizontal(|ui| {
        ui.selectable_value(&mut ctx.state.character, Character::Male, "Male");
        ui.selectable_value(&mut ctx.state.character, Character::Female, "Female");
    });
    ui.add(egui::Slider::new(&mut ctx.state.body_height, 0.5..=3.0).text("Height (m)"));

    section(ui, "Folders");
    folder_row(ui, "Clips", crate::settings::clips_dir());
    folder_row(ui, "Exports", crate::settings::exports_dir());
    folder_row(ui, "Settings", crate::settings::config_dir());
    ui.weak("Custom clips save themselves a moment after every edit. FASCIA_EXPORT_DIR moves the export folder.");

    section(ui, "Panels");
    ui.checkbox(&mut ctx.state.show_right_dock, "AI / statistics dock");
    ui.horizontal(|ui| {
        if ui.button("Close all windows").clicked() {
            let windows = &mut *ctx.windows;
            windows.inspector = false;
            windows.plan_editor = false;
            windows.mcp_log = false;
        }
        if ui.button("Save clips now").clicked() {
            ctx.editor.save_now();
        }
        if ui.button("Reset camera").clicked() {
            outcome.reset_camera_requested = true;
        }
    });
}

fn settings_viewport(ui: &mut egui::Ui, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    section(ui, "Display");
    for (mode, label, hint) in DISPLAY_MODES {
        ui.radio_value(&mut ctx.state.display, mode, label)
            .on_hover_text(hint);
    }
    section(ui, "Overlays");
    ui.checkbox(&mut ctx.state.show_joints, "Joint points");
    ui.checkbox(&mut ctx.state.show_skeleton, "Skeleton lines");
    ui.checkbox(&mut ctx.state.ghosts, "Ghost poses (onion skin)");
    ui.checkbox(&mut ctx.state.show_grid, "Ground grid");
    section(ui, "Camera");
    ui.add(
        egui::Slider::new(&mut ctx.camera.distance, 0.5..=20.0)
            .text("Distance (m)")
            .logarithmic(true),
    );
    if ui.button("Reset camera").clicked() {
        outcome.reset_camera_requested = true;
    }
}

fn settings_tools(ui: &mut egui::Ui, ctx: &mut UiContext) {
    ui.label("The assistant and any MCP client (Claude Code, Claude Desktop) operate Fascia through the same typed tools. Every call is checked and range-limited before it touches the scene.");
    if ui.button("Open the AI assistant").clicked() {
        ctx.state.show_right_dock = true;
        ctx.state.right_tab = RightTab::Ai;
    }
    section(ui, "Tools");
    for spec in fascia_ai::tool_specs(&[]) {
        egui::CollapsingHeader::new(egui::RichText::new(spec.name).monospace())
            .id_salt(("tool", spec.name))
            .show(ui, |ui| {
                ui.label(
                    spec.description
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" "),
                );
                if let Some(properties) = spec.parameters["properties"].as_object() {
                    if !properties.is_empty() {
                        let names: Vec<&str> = properties.keys().map(String::as_str).collect();
                        ui.weak(format!("Arguments: {}", names.join(", ")));
                    }
                }
            });
    }
    section(ui, "Plan actions");
    egui::Grid::new("plan_actions_help")
        .num_columns(2)
        .striped(true)
        .show(ui, |ui| {
            for (kind, what) in plan::ACTION_TYPES {
                ui.monospace(*kind);
                ui.label(*what);
                ui.end_row();
            }
        });
}

fn settings_claude(ui: &mut egui::Ui, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    let mcp = &ctx.mcp;
    section(ui, "MCP server");
    ui.label("Lets Claude (or any MCP client) operate Fascia with the same tools as the built-in assistant. It listens on this computer only and refuses requests from web pages.");
    match (&mcp.url, mcp.error) {
        (Some(url), _) => {
            ui.colored_label(GOOD, format!("Listening on {url}"));
        }
        (None, Some(error)) => {
            ui.colored_label(BAD, error);
        }
        (None, None) => {
            ui.weak("Off");
        }
    }
    let mut enabled = mcp.enabled;
    if ui.checkbox(&mut enabled, "Enabled").changed() {
        outcome.mcp = Some(McpAction::SetEnabled(enabled));
    }
    ui.horizontal(|ui| {
        ui.label("Port");
        let port = ctx.windows.port_field.get_or_insert(mcp.port);
        ui.add(egui::DragValue::new(port).range(1024..=65535));
        let port = *port;
        if ui
            .add_enabled(port != mcp.port, egui::Button::new("Apply"))
            .clicked()
        {
            outcome.mcp = Some(McpAction::SetPort(port));
            ctx.windows.port_field = None;
        }
    });
    match &mcp.client {
        Some(client) => ui.label(format!("Last client: {client} · {} calls", mcp.calls.len())),
        None => ui.weak("No client has connected yet."),
    };
    if ui.button("Open MCP activity").clicked() {
        ctx.windows.mcp_log = true;
    }

    section(ui, "Claude Code");
    ui.label("Register Fascia with Claude Code for all your projects:");
    let url = crate::bundle::mcp_url(mcp.port);
    let command = format!(
        "claude {}",
        crate::bundle::claude_code_add_args(mcp.port).join(" ")
    );
    code_block(ui, &command);
    ui.horizontal(|ui| {
        if ui
            .button("Add to Claude Code now")
            .on_hover_text("Runs that command with your Claude Code installation")
            .clicked()
        {
            outcome.mcp = Some(McpAction::AddToClaudeCode);
        }
        if ui.button("Copy command").clicked() {
            ui.ctx().copy_text(command.clone());
        }
    });
    ui.add_space(4.0);
    ui.label("Or for one project only: write a .mcp.json into its folder (merged with any servers already there). Claude Code offers to use it when it opens that project.");
    ui.horizontal(|ui| {
        if ui.button("Write .mcp.json to a project...").clicked() {
            outcome.mcp = Some(McpAction::WriteProjectConfig);
        }
        if ui.button("Copy .mcp.json").clicked() {
            let text = crate::bundle::merge_project_config(None, mcp.port).unwrap_or_default();
            ui.ctx().copy_text(text);
        }
    });
    ui.weak(format!(
        "Claude Code connects to {url} while Fascia is open."
    ));

    section(ui, "Claude Desktop");
    ui.label("Install Fascia as a Claude Desktop extension: Claude can then use Fascia in any chat, and opens it when needed.");
    ui.horizontal(|ui| {
        if ui
            .button("Create extension (.mcpb)")
            .on_hover_text("Saves Fascia.mcpb to the export folder: double-click it, then Install")
            .clicked()
        {
            outcome.mcp = Some(McpAction::CreateDesktopExtension);
        }
        if ui
            .button("Copy config entry")
            .on_hover_text(
                "For claude_desktop_config.json (Claude > Settings > Developer > Edit Config)",
            )
            .clicked()
        {
            if let Ok(exe) = std::env::current_exe() {
                ui.ctx()
                    .copy_text(crate::bundle::desktop_config_entry(&exe));
            }
        }
        if ui.button("Open config folder").clicked() {
            outcome.mcp = Some(McpAction::OpenClaudeConfigFolder);
        }
    });
    ui.weak("claude.ai in the browser can't reach an app on your computer; use Claude Code or Claude Desktop.");
}

fn code_block(ui: &mut egui::Ui, text: &str) {
    egui::Frame::new()
        .fill(ui.visuals().extreme_bg_color)
        .corner_radius(4.0)
        .inner_margin(6.0)
        .show(ui, |ui| {
            ui.add(egui::Label::new(egui::RichText::new(text).monospace().small()).wrap());
        });
}

/// Every keyboard shortcut.
pub const SHORTCUTS: [(&str, &str); 14] = [
    ("Space", "Play / pause"),
    ("1 2 3 4", "Shaded / wire / x-ray / bones"),
    ("J  B  G", "Joints / skeleton / ghosts"),
    ("K", "Add key at the playhead"),
    ("Del", "Delete the key at the playhead"),
    ("Left Right", "Previous / next key"),
    ("F", "Focus the selected joint"),
    ("Esc", "Deselect"),
    ("Ctrl+I", "Inspector"),
    ("Ctrl+P", "Plan editor"),
    ("Ctrl+M", "MCP activity"),
    ("Ctrl+,", "Settings"),
    ("Ctrl+S", "Save clips now"),
    ("F1", "About Fascia"),
];

pub fn shortcuts(ui: &mut egui::Ui) {
    egui::Grid::new("shortcuts_grid")
        .num_columns(2)
        .striped(true)
        .spacing([20.0, 4.0])
        .show(ui, |ui| {
            for (key, what) in SHORTCUTS {
                ui.monospace(key);
                ui.label(what);
                ui.end_row();
            }
        });
}

// --- MCP activity ---------------------------------------------------------

fn mcp_log_window(egui: &egui::Context, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    let mut open = true;
    egui::Window::new("MCP activity")
        .open(&mut open)
        .default_size([520.0, 420.0])
        .show(egui, |ui| {
            let mcp = &ctx.mcp;
            ui.horizontal(|ui| {
                match &mcp.url {
                    Some(url) => ui.colored_label(GOOD, format!("Listening on {url}")),
                    None => ui.colored_label(BAD, "Server off"),
                };
                if let Some(client) = &mcp.client {
                    ui.weak(format!("· {client}"));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Clear").clicked() {
                        outcome.mcp = Some(McpAction::ClearLog);
                        ctx.windows.selected_call = None;
                    }
                    if ui.button("Settings...").clicked() {
                        ctx.windows.settings = true;
                        ctx.windows.settings_tab = SettingsTab::Claude;
                    }
                });
            });
            ui.separator();
            if mcp.calls.is_empty() {
                ui.weak("No calls yet. Connect Claude Code or Claude Desktop (Settings > Claude & MCP) and ask it to animate in Fascia.");
                return;
            }
            let calls: Vec<_> = mcp.calls.iter().rev().collect();
            egui::ScrollArea::vertical()
                .id_salt("mcp_calls")
                .max_height(200.0)
                .show(ui, |ui| {
                    egui::Grid::new("mcp_calls_grid")
                        .num_columns(4)
                        .striped(true)
                        .spacing([14.0, 3.0])
                        .show(ui, |ui| {
                            for (index, call) in calls.iter().enumerate() {
                                let selected = ctx.windows.selected_call == Some(index);
                                ui.colored_label(
                                    if call.ok { GOOD } else { BAD },
                                    if call.ok { "ok" } else { "failed" },
                                );
                                if ui.selectable_label(selected, call.tool).clicked() {
                                    ctx.windows.selected_call = Some(index);
                                }
                                ui.weak(format!("{:.0} ms", call.millis));
                                ui.weak(format!("{}s ago", call.at.elapsed().as_secs()));
                                ui.end_row();
                            }
                        });
                });
            if let Some(call) = ctx.windows.selected_call.and_then(|i| calls.get(i)) {
                ui.separator();
                ui.strong(call.tool);
                ui.label("Input");
                code_block(ui, &call.input);
                ui.label(if call.ok { "Result" } else { "Error" });
                egui::ScrollArea::vertical()
                    .id_salt("mcp_call_result")
                    .max_height(160.0)
                    .show(ui, |ui| code_block(ui, &call.result));
            }
        });
    ctx.windows.mcp_log &= open;
}

// --- dialogs --------------------------------------------------------------

fn about_dialog(egui: &egui::Context, ctx: &mut UiContext) {
    let response = egui::Modal::new(egui::Id::new("about_dialog")).show(egui, |ui| {
        ui.set_width(380.0);
        ui.heading("Fascia");
        ui.label(format!("Version {}", env!("CARGO_PKG_VERSION")));
        ui.add_space(6.0);
        ui.label("An open-source character animation tool with an AI-native workflow: procedural IK clips, a keyframe editor, animation plans, motion checks, and export to glTF and BVH.");
        ui.add_space(6.0);
        ui.hyperlink_to("Source code", env!("CARGO_PKG_REPOSITORY"));
        ui.weak("MIT licence. Character models: see assets/ATTRIBUTION.md.");
        ui.add_space(8.0);
        ui.button("Close").clicked()
    });
    if response.inner || response.should_close() {
        ctx.windows.about = false;
    }
}

fn confirm_delete_dialog(egui: &egui::Context, ctx: &mut UiContext) {
    let Some(index) = ctx.windows.confirm_delete else {
        return;
    };
    let Some(name) = ctx.editor.clips.get(index).map(|clip| clip.name.clone()) else {
        ctx.windows.confirm_delete = None;
        return;
    };
    let mut decision = None;
    let response = egui::Modal::new(egui::Id::new("confirm_delete")).show(egui, |ui| {
        ui.set_width(340.0);
        ui.heading("Delete clip?");
        ui.label(format!(
            "\"{name}\" and its saved file will be deleted. This can't be undone."
        ));
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui
                .button(egui::RichText::new("Delete").color(BAD))
                .clicked()
            {
                decision = Some(true);
            }
            if ui.button("Cancel").clicked() {
                decision = Some(false);
            }
        });
    });
    if response.should_close() {
        decision = decision.or(Some(false));
    }
    match decision {
        Some(true) => {
            ctx.editor.delete_clip(index);
            ctx.windows.confirm_delete = None;
        }
        Some(false) => ctx.windows.confirm_delete = None,
        None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_template_is_a_valid_plan() {
        for (index, (name, _)) in TEMPLATES.iter().enumerate() {
            let draft = PlanDraft::template(index);
            draft
                .validate()
                .unwrap_or_else(|e| panic!("template {name}: {e}"));
        }
    }

    #[test]
    fn a_new_action_of_every_type_validates_on_its_own() {
        for (kind, _) in plan::ACTION_TYPES {
            let draft = PlanDraft {
                name: "T".into(),
                looping: false,
                total: None,
                actions: vec![DraftAction::new(kind)],
                selected: None,
                replace: false,
                revision: None,
            };
            draft.validate().unwrap_or_else(|e| panic!("{kind}: {e}"));
        }
    }

    #[test]
    fn drafts_round_trip_through_json_and_plans() {
        let draft = PlanDraft::template(1);
        let back = PlanDraft::from_json(&draft.to_json()).unwrap();
        assert_eq!(back.to_json(), draft.to_json());

        let (plan, _) = draft.validate().unwrap();
        let mut clip = CustomClip::new(
            "Walk, wave, jump".into(),
            plan.duration,
            false,
            crate::keyframe::Keyframe {
                time: 0.0,
                joints: Default::default(),
            },
        );
        clip.plan = Some(crate::keyframe::ClipPlan {
            spec: plan.to_json(),
            revision: 4,
            keys_edited: false,
        });
        let loaded = PlanDraft::from_clip(&clip).unwrap();
        assert_eq!(loaded.revision, Some(4));
        let (reloaded, _) = loaded.validate().unwrap();
        assert_eq!(reloaded.to_json(), plan.to_json());
    }
}
