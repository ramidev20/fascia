//! The editor chrome around the viewport: menu bar, toolbar, the left
//! hierarchy/inspector dock (body, skeleton tree + joint inspector,
//! animations, scene), the right dock (AI assistant, statistics), and the
//! timeline with its keyframe track. Floating windows and dialogs are in
//! `windows.rs`.

use crate::ai_panel::{AiAction, AiPanel};
use crate::animation::{AnimationClip, AnimationState};
use crate::camera::Camera;
use crate::editor::Editor;
use crate::keyframe::{is_poseable, joint_label, Interpolation};
use crate::scene::{side_color, Figure};
use crate::skeleton::JointPose;
use crate::viewport::{self, ViewportScene, ViewportState};
use crate::windows::{InspectorTab, SettingsTab, Windows};
use egui::{Color32, Pos2, Rect, Sense, Stroke};
use fascia_ai::tools::{DisplayMode, ExportFormat, PlanRequest};
use glam::{EulerRot, Mat4, Quat, Vec3};
use std::f32::consts::FRAC_PI_2;

/// Camera angles for the toolbar's view buttons (and the AI's `set_view`):
/// label, yaw, pitch in radians.
pub const VIEW_PRESETS: [(&str, f32, f32); 4] = [
    ("Front", 0.0, 0.0),
    ("Side", FRAC_PI_2, 0.0),
    ("Top", 0.0, FRAC_PI_2 - 0.05),
    ("Persp", 0.6, 0.35),
];

pub const DISPLAY_MODES: [(DisplayMode, &str, &str); 4] = [
    (DisplayMode::Shaded, "Shaded", "Solid shaded mesh (1)"),
    (DisplayMode::Wireframe, "Wire", "Mesh edges only (2)"),
    (
        DisplayMode::XRay,
        "X-ray",
        "See-through mesh with the skeleton inside (3)",
    ),
    (
        DisplayMode::Bones,
        "Bones",
        "Hide the mesh: skeleton and joints only (4)",
    ),
];

const ACCENT: Color32 = Color32::from_rgb(0, 92, 128);
pub(crate) const ACCENT_BRIGHT: Color32 = Color32::from_rgb(90, 175, 230);
pub(crate) const KEY_COLOR: Color32 = Color32::from_rgb(230, 190, 70);

/// Which page the right-hand dock shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RightTab {
    Ai,
    Statistics,
}

/// Which hierarchy item the inspector is showing — the same "select an
/// item, edit it in the inspector" pattern as Unity's or Godot's editors.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HierarchyItem {
    Body,
    Skeleton,
    Animations,
    Scene,
}

impl HierarchyItem {
    pub const ALL: [HierarchyItem; 4] = [
        HierarchyItem::Body,
        HierarchyItem::Skeleton,
        HierarchyItem::Animations,
        HierarchyItem::Scene,
    ];

    pub fn label(self) -> &'static str {
        match self {
            HierarchyItem::Body => "Body",
            HierarchyItem::Skeleton => "Skeleton",
            HierarchyItem::Animations => "Clips",
            HierarchyItem::Scene => "Scene",
        }
    }
}

/// Which of the two rigged characters bundled in the asset is displayed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Character {
    Male,
    Female,
}

#[derive(Clone)]
pub struct UiState {
    /// Target body height in metres; the mesh is scaled to it each frame.
    pub body_height: f32,
    pub display: DisplayMode,
    pub show_grid: bool,
    /// Bones drawn as lines over the mesh.
    pub show_skeleton: bool,
    /// Joint points over the mesh.
    pub show_joints: bool,
    /// Onion skinning: faded poses before and after the current time.
    pub ghosts: bool,
    pub show_right_dock: bool,
    pub right_tab: RightTab,
    pub selected: HierarchyItem,
    pub character: Character,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            body_height: 1.8,
            display: DisplayMode::Shaded,
            show_grid: true,
            show_skeleton: false,
            show_joints: false,
            ghosts: false,
            show_right_dock: true,
            right_tab: RightTab::Ai,
            selected: HierarchyItem::Animations,
            character: Character::Male,
        }
    }
}

/// Live per-frame numbers for the statistics panel.
#[derive(Clone, Copy, Default)]
pub struct Stats {
    pub fps: f32,
    pub frame_ms: f32,
    pub joints: usize,
    pub vertices: usize,
}

#[derive(Default)]
pub struct UiOutcome {
    pub reset_camera_requested: bool,
    pub ai_action: Option<AiAction>,
    /// The 3D view's rect, in points.
    pub viewport: Option<Rect>,
    pub file: Option<FileAction>,
    pub mcp: Option<McpAction>,
    /// A plan from the plan editor, to run like the assistant's.
    pub plan: Option<PlanRequest>,
}

/// File operations that need a dialog (opened by `main.rs`).
pub enum FileAction {
    Import,
    /// Export what's playing.
    Export(ExportFormat),
    OpenExportFolder,
}

pub enum McpAction {
    SetEnabled(bool),
    SetPort(u16),
    /// Build `Fascia.mcpb` for one-click install in Claude Desktop.
    CreateDesktopExtension,
    OpenClaudeConfigFolder,
    /// Run `claude mcp add` to register Fascia with Claude Code.
    AddToClaudeCode,
    /// Ask for a project folder and write Fascia into its `.mcp.json`.
    WriteProjectConfig,
    ClearLog,
}

/// One tool call an MCP client made.
pub struct McpCall {
    pub tool: &'static str,
    pub ok: bool,
    pub at: std::time::Instant,
    /// The parsed command, and the result or error, abbreviated.
    pub input: String,
    pub result: String,
    pub millis: f32,
}

/// The MCP server, for its menu.
pub struct McpStatus<'a> {
    pub enabled: bool,
    pub port: u16,
    /// Where it's listening, if it is.
    pub url: Option<String>,
    pub error: Option<&'a str>,
    /// The last client that connected, e.g. "claude-code 2.1.240".
    pub client: Option<String>,
    pub calls: &'a [McpCall],
}

/// The three export formats, for menus: format, label, hint.
const EXPORT_FORMATS: [(ExportFormat, &str, &str); 3] = [
    (
        ExportFormat::Glb,
        "glTF (.glb) for Unity, Unreal, Godot, Blender",
        "Character, skeleton and animation in the open glTF 2.0 standard. In Unity, install the glTFast package and set Animation Method to Mecanim.",
    ),
    (
        ExportFormat::Bvh,
        "BVH (.bvh) motion capture",
        "Skeleton and motion for Blender, MotionBuilder, Maya, Cascadeur",
    ),
    (
        ExportFormat::Fanim,
        "Fascia animation (.fanim)",
        "Fascia's own format: keys and easing intact, to re-import later",
    ),
];

/// Everything the UI reads or changes this frame.
pub struct UiContext<'a> {
    pub state: &'a mut UiState,
    pub animation: &'a mut AnimationState,
    pub editor: &'a mut Editor,
    pub ai: &'a mut AiPanel,
    pub camera: &'a mut Camera,
    pub viewport: &'a mut ViewportState,
    pub figure: Figure<'a>,
    /// The pose on screen, and every joint's world position in it.
    pub pose: &'a [JointPose],
    pub positions: &'a [Vec3],
    pub view_proj: Mat4,
    pub stats: Stats,
    pub mcp: McpStatus<'a>,
    /// A message about the last import or export.
    pub notice: Option<&'a str>,
    /// A file operation asked for while drawing.
    pub file_action: Option<FileAction>,
    pub windows: &'a mut Windows,
}

impl UiContext<'_> {
    fn playing(&self) -> bool {
        if self.editor.active.is_some() {
            self.editor.playing
        } else {
            self.animation.playing
        }
    }

    fn toggle_play(&mut self) {
        if self.editor.active.is_some() {
            self.editor.playing = !self.editor.playing;
        } else {
            self.animation.playing = !self.animation.playing;
        }
    }

    fn stop(&mut self) {
        if self.editor.active.is_some() {
            self.editor.playing = false;
            self.editor.time = 0.0;
        } else {
            self.animation.stop();
        }
    }

    fn play_builtin(&mut self, clip: AnimationClip) {
        self.editor.active = None;
        self.animation.set_clip(clip);
        self.animation.playing = true;
    }

    /// Starts a custom clip from the pose on screen (or rest) and switches
    /// to editing it.
    fn new_clip(&mut self, from_rest: bool) {
        let pose = if from_rest {
            self.figure.rig.new_pose()
        } else {
            self.pose.to_vec()
        };
        self.editor.new_clip(
            "Clip",
            2.0,
            true,
            &pose,
            self.figure.skeleton,
            self.figure.rig,
        );
        self.state.selected = HierarchyItem::Animations;
    }

    fn status(&self) -> String {
        match self.editor.active_clip() {
            Some(clip) => {
                let key = clip
                    .key_at(self.editor.time)
                    .map(|k| format!(" · key {}/{}", k + 1, clip.keys.len()))
                    .unwrap_or_default();
                format!(
                    "Editing  {}   {:.2}s / {:.2}s{key}",
                    clip.name, self.editor.time, clip.duration
                )
            }
            None => format!(
                "{} {}  {:.2}s",
                if self.animation.playing { "▶" } else { "⏸" },
                self.animation.clip.label(),
                self.animation.time
            ),
        }
    }
}

/// Draws the whole editor around the viewport.
pub fn draw_editor_ui(ui: &mut egui::Ui, ctx: &mut UiContext) -> UiOutcome {
    let mut outcome = UiOutcome::default();
    handle_shortcuts(ui, ctx);

    draw_menu_bar(ui, ctx, &mut outcome);
    draw_toolbar(ui, ctx, &mut outcome);
    draw_timeline(ui, ctx);
    if ctx.state.show_right_dock {
        draw_right_dock(ui, ctx, &mut outcome);
    }
    draw_left_dock(ui, ctx);

    egui::CentralPanel::no_frame().show(ui, |ui| {
        let scene = ViewportScene {
            skeleton: ctx.figure.skeleton,
            rig: ctx.figure.rig,
            positions: ctx.positions,
            view_proj: ctx.view_proj,
            status: ctx.status(),
            notice: ctx.notice.map(str::to_string),
            activity: mcp_activity(&ctx.mcp),
        };
        outcome.viewport = Some(viewport::show(
            ui,
            &scene,
            ctx.camera,
            ctx.editor,
            ctx.viewport,
        ));
    });
    let egui = ui.ctx().clone();
    crate::windows::show(&egui, ctx, &mut outcome);
    outcome.file = ctx.file_action.take();
    outcome
}

fn handle_shortcuts(ui: &mut egui::Ui, ctx: &mut UiContext) {
    let command = |key| ui.input(|i| i.modifiers.command && i.key_pressed(key));
    let windows = &mut *ctx.windows;
    if command(egui::Key::I) {
        windows.inspector = !windows.inspector;
    }
    if command(egui::Key::P) {
        windows.plan_editor = !windows.plan_editor;
    }
    if command(egui::Key::M) {
        windows.mcp_log = !windows.mcp_log;
    }
    if command(egui::Key::Comma) {
        windows.settings = !windows.settings;
    }
    if command(egui::Key::S) {
        ctx.editor.save_now();
    }
    if ui.input(|i| i.key_pressed(egui::Key::F1)) {
        ctx.windows.about = true;
    }
    if ui.ctx().egui_wants_keyboard_input() || ui.input(|i| i.modifiers.command) {
        return;
    }
    let pressed = |key| ui.input(|i| i.key_pressed(key));
    if pressed(egui::Key::Space) {
        ctx.toggle_play();
    }
    for (key, (mode, ..)) in [
        egui::Key::Num1,
        egui::Key::Num2,
        egui::Key::Num3,
        egui::Key::Num4,
    ]
    .into_iter()
    .zip(DISPLAY_MODES)
    {
        if pressed(key) {
            ctx.state.display = mode;
        }
    }
    if pressed(egui::Key::J) {
        ctx.state.show_joints = !ctx.state.show_joints;
    }
    if pressed(egui::Key::B) {
        ctx.state.show_skeleton = !ctx.state.show_skeleton;
    }
    if pressed(egui::Key::G) {
        ctx.state.ghosts = !ctx.state.ghosts;
    }
    if pressed(egui::Key::Escape) {
        ctx.editor.selected_joint = None;
    }
    if pressed(egui::Key::F) {
        if let Some(joint) = ctx.editor.selected_joint {
            ctx.camera.target = ctx.positions[joint];
        }
    }
    if ctx.editor.active.is_some() {
        let (skeleton, rig) = (ctx.figure.skeleton, ctx.figure.rig);
        if pressed(egui::Key::K) {
            ctx.editor.add_key(skeleton, rig);
        }
        if pressed(egui::Key::Delete) {
            let key = ctx
                .editor
                .active_clip()
                .and_then(|c| c.key_at(ctx.editor.time));
            if let Some(key) = key {
                ctx.editor.delete_key(key);
            }
        }
        if pressed(egui::Key::ArrowLeft) {
            ctx.editor.step_key(-1);
        }
        if pressed(egui::Key::ArrowRight) {
            ctx.editor.step_key(1);
        }
    }
}

fn draw_menu_bar(ui: &mut egui::Ui, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    egui::Panel::top("menu_bar")
        .exact_size(24.0)
        .show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Import animation...").clicked() {
                        ctx.file_action = Some(FileAction::Import);
                        ui.close();
                    }
                    ui.menu_button("Export current clip", |ui| {
                        for (format, label, hint) in EXPORT_FORMATS {
                            if ui.button(label).on_hover_text(hint).clicked() {
                                ctx.file_action = Some(FileAction::Export(format));
                                ui.close();
                            }
                        }
                    });
                    if ui.button("Open export folder").clicked() {
                        ctx.file_action = Some(FileAction::OpenExportFolder);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("New clip from current pose").clicked() {
                        ctx.new_clip(false);
                        ui.close();
                    }
                    if ui.button("New clip from rest pose").clicked() {
                        ctx.new_clip(true);
                        ui.close();
                    }
                    if ui.button("Save clips now (Ctrl+S)").clicked() {
                        ctx.editor.save_now();
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Settings... (Ctrl+,)").clicked() {
                        ctx.windows.settings = true;
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Exit").clicked() {
                        ctx.editor.save_now();
                        std::process::exit(0);
                    }
                });
                ui.menu_button("Key", |ui| {
                    let editing = ctx.editor.active.is_some();
                    let (skeleton, rig) = (ctx.figure.skeleton, ctx.figure.rig);
                    if ui
                        .add_enabled(editing, egui::Button::new("Add key here (K)"))
                        .clicked()
                    {
                        ctx.editor.add_key(skeleton, rig);
                        ui.close();
                    }
                    let key = ctx
                        .editor
                        .active_clip()
                        .and_then(|c| c.key_at(ctx.editor.time));
                    if ui
                        .add_enabled(key.is_some(), egui::Button::new("Delete key (Del)"))
                        .clicked()
                    {
                        if let Some(key) = key {
                            ctx.editor.delete_key(key);
                        }
                        ui.close();
                    }
                    if ui
                        .add_enabled(editing, egui::Button::new("Previous key (Left)"))
                        .clicked()
                    {
                        ctx.editor.step_key(-1);
                    }
                    if ui
                        .add_enabled(editing, egui::Button::new("Next key (Right)"))
                        .clicked()
                    {
                        ctx.editor.step_key(1);
                    }
                });
                ui.menu_button("View", |ui| {
                    for (mode, label, hint) in DISPLAY_MODES {
                        ui.radio_value(&mut ctx.state.display, mode, label)
                            .on_hover_text(hint);
                    }
                    ui.separator();
                    ui.checkbox(&mut ctx.state.show_joints, "Joints (J)");
                    ui.checkbox(&mut ctx.state.show_skeleton, "Skeleton (B)");
                    ui.checkbox(&mut ctx.state.ghosts, "Ghost poses (G)");
                    ui.checkbox(&mut ctx.state.show_grid, "Grid");
                    ui.checkbox(&mut ctx.state.show_right_dock, "AI / statistics dock");
                    ui.separator();
                    if ui.button("Reset camera").clicked() {
                        outcome.reset_camera_requested = true;
                    }
                });
                ui.menu_button("Character", |ui| {
                    ui.selectable_value(&mut ctx.state.character, Character::Male, "Male");
                    ui.selectable_value(&mut ctx.state.character, Character::Female, "Female");
                });
                ui.menu_button("Window", |ui| {
                    let windows = &mut *ctx.windows;
                    ui.checkbox(&mut windows.inspector, "Inspector (Ctrl+I)");
                    ui.checkbox(&mut windows.plan_editor, "Plan editor (Ctrl+P)");
                    ui.checkbox(&mut windows.mcp_log, "MCP activity (Ctrl+M)");
                    ui.checkbox(&mut ctx.state.show_right_dock, "AI / statistics dock");
                    ui.separator();
                    if ui.button("Motion check").clicked() {
                        windows.inspect(InspectorTab::Check);
                        ui.close();
                    }
                    if ui.button("Settings... (Ctrl+,)").clicked() {
                        windows.settings = true;
                        ui.close();
                    }
                });
                draw_mcp_menu(ui, ctx, outcome);
                ui.menu_button("Help", |ui| {
                    ui.strong("Fascia");
                    ui.label("Character animation viewer and keyframe editor.");
                    ui.separator();
                    crate::windows::shortcuts(ui);
                    ui.separator();
                    if ui.button("About Fascia (F1)").clicked() {
                        ctx.windows.about = true;
                        ui.close();
                    }
                });
            });
        });
}

fn draw_toolbar(ui: &mut egui::Ui, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    egui::Panel::top("toolbar").exact_size(36.0).show(ui, |ui| {
        ui.horizontal_centered(|ui| {
            let icon = if ctx.playing() { "⏸" } else { "▶" };
            if ui
                .button(icon)
                .on_hover_text("Play / pause (Space)")
                .clicked()
            {
                ctx.toggle_play();
            }
            if ui.button("⏹").on_hover_text("Stop and rewind").clicked() {
                ctx.stop();
            }

            ui.separator();
            ui.selectable_value(&mut ctx.state.character, Character::Male, "Male");
            ui.selectable_value(&mut ctx.state.character, Character::Female, "Female");

            ui.separator();
            for (mode, label, hint) in DISPLAY_MODES {
                ui.selectable_value(&mut ctx.state.display, mode, label)
                    .on_hover_text(hint);
            }

            ui.separator();
            ui.toggle_value(&mut ctx.state.show_joints, "Joints")
                .on_hover_text("Joint points (J)");
            ui.toggle_value(&mut ctx.state.show_skeleton, "Bones")
                .on_hover_text("Skeleton lines (B)");
            ui.toggle_value(&mut ctx.state.ghosts, "Ghosts")
                .on_hover_text(
                    "Onion skinning: poses just before (blue) and after (green) now (G)",
                );
            ui.toggle_value(&mut ctx.state.show_grid, "Grid");

            ui.separator();
            for (label, yaw, pitch) in VIEW_PRESETS {
                if ui.small_button(label).clicked() {
                    ctx.camera.yaw = yaw;
                    ctx.camera.pitch = pitch;
                }
            }
            if ui
                .small_button("Reset")
                .on_hover_text("Reset the camera")
                .clicked()
            {
                outcome.reset_camera_requested = true;
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let windows = &mut *ctx.windows;
                if ui
                    .button("Settings")
                    .on_hover_text("Settings (Ctrl+,)")
                    .clicked()
                {
                    windows.settings = !windows.settings;
                }
                ui.toggle_value(&mut windows.plan_editor, "Plan")
                    .on_hover_text("Plan editor: build a motion from actions (Ctrl+P)");
                ui.toggle_value(&mut windows.inspector, "Inspector")
                    .on_hover_text("Clip overview, keys, plan and motion check (Ctrl+I)");
            });
        });
    });
}

// --- timeline -------------------------------------------------------------

fn draw_timeline(ui: &mut egui::Ui, ctx: &mut UiContext) {
    egui::Panel::bottom("timeline")
        .exact_size(112.0)
        .show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let icon = if ctx.playing() { "⏸" } else { "▶" };
                if ui
                    .button(icon)
                    .on_hover_text("Play / pause (Space)")
                    .clicked()
                {
                    ctx.toggle_play();
                }
                if ui.button("⏹").on_hover_text("Stop and rewind").clicked() {
                    ctx.stop();
                }
                ui.separator();
                egui::ScrollArea::horizontal()
                    .id_salt("clip_strip")
                    .max_width(ui.available_width() - 210.0)
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            for clip in AnimationClip::ALL {
                                let active =
                                    ctx.editor.active.is_none() && ctx.animation.clip == clip;
                                if ui.selectable_label(active, clip.label()).clicked() {
                                    ctx.play_builtin(clip);
                                }
                            }
                            if !ctx.editor.clips.is_empty() {
                                ui.separator();
                            }
                            for index in 0..ctx.editor.clips.len() {
                                let active = ctx.editor.active == Some(index);
                                // Custom clips in gold, like their keys.
                                let label = egui::RichText::new(&ctx.editor.clips[index].name)
                                    .color(if active { Color32::WHITE } else { KEY_COLOR });
                                if ui.selectable_label(active, label).clicked() {
                                    ctx.editor.activate(index);
                                }
                            }
                        });
                    });
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let speed = if ctx.editor.active.is_some() {
                        &mut ctx.editor.speed
                    } else {
                        &mut ctx.animation.speed
                    };
                    ui.add(egui::Slider::new(speed, 0.1..=3.0).max_decimals(2));
                    ui.label("Speed");
                });
            });
            ui.add_space(4.0);

            ui.horizontal(|ui| {
                let controls_width = if ctx.editor.active.is_some() {
                    300.0
                } else {
                    120.0
                };
                let track_width = (ui.available_width() - controls_width).max(120.0);
                draw_track(ui, ctx, track_width);
                ui.add_space(8.0);
                let (time, duration) = match ctx.editor.active_clip() {
                    Some(clip) => (ctx.editor.time, clip.duration),
                    None => (ctx.animation.time, ctx.animation.clip.duration()),
                };
                ui.monospace(format!("{time:5.2} / {duration:.2} s"));
                if ctx.editor.active.is_some() {
                    ui.separator();
                    let (skeleton, rig) = (ctx.figure.skeleton, ctx.figure.rig);
                    if ui
                        .button("◀")
                        .on_hover_text("Previous key (Left)")
                        .clicked()
                    {
                        ctx.editor.step_key(-1);
                    }
                    if ui
                        .button(egui::RichText::new("+ Key").color(KEY_COLOR))
                        .on_hover_text("Add a key here holding the pose shown (K)")
                        .clicked()
                    {
                        ctx.editor.add_key(skeleton, rig);
                    }
                    let key = ctx
                        .editor
                        .active_clip()
                        .and_then(|c| c.key_at(ctx.editor.time));
                    if ui
                        .add_enabled(key.is_some(), egui::Button::new("Delete"))
                        .on_hover_text("Delete the key at the playhead (Del)")
                        .clicked()
                    {
                        if let Some(key) = key {
                            ctx.editor.delete_key(key);
                        }
                    }
                    if ui.button("▶").on_hover_text("Next key (Right)").clicked() {
                        ctx.editor.step_key(1);
                    }
                }
            });
        });
}

/// The timeline track: a ruler, the playhead, and (for a custom clip) its
/// keys as diamonds. Click or drag on the track to scrub; drag a diamond to
/// move that key.
fn draw_track(ui: &mut egui::Ui, ctx: &mut UiContext, width: f32) {
    let (rect, response) = ui.allocate_exact_size(egui::vec2(width, 40.0), Sense::click_and_drag());
    let painter = ui.painter_at(rect.expand(6.0));
    let visuals = ui.visuals();
    painter.rect_filled(rect, 4.0, visuals.extreme_bg_color);

    let custom = ctx.editor.active_clip().cloned();
    let (time, duration) = match &custom {
        Some(clip) => (ctx.editor.time, clip.duration),
        None => (ctx.animation.time, ctx.animation.clip.duration()),
    };
    let duration = duration.max(0.01);
    let inner = rect.shrink2(egui::vec2(8.0, 0.0));
    let x_of = |t: f32| inner.left() + t / duration * inner.width();
    let t_of = |x: f32| ((x - inner.left()) / inner.width() * duration).clamp(0.0, duration);

    // Ruler: a tick every 0.1 s, taller each 0.5 s, labelled each second.
    let ticks = (duration * 10.0).round() as i32;
    for i in 0..=ticks {
        let t = i as f32 / 10.0;
        let x = x_of(t);
        let (height, color) = if i % 10 == 0 {
            (12.0, Color32::from_gray(150))
        } else if i % 5 == 0 {
            (8.0, Color32::from_gray(100))
        } else {
            (4.0, Color32::from_gray(70))
        };
        painter.line_segment(
            [Pos2::new(x, rect.top()), Pos2::new(x, rect.top() + height)],
            Stroke::new(1.0, color),
        );
        if i % 10 == 0 {
            painter.text(
                Pos2::new(x + 3.0, rect.top() + 2.0),
                egui::Align2::LEFT_TOP,
                format!("{}s", i / 10),
                egui::FontId::monospace(10.0),
                Color32::from_gray(140),
            );
        }
    }

    // Keys, with dragging.
    let key_y = rect.center().y + 6.0;
    let mut hovered_key = None;
    if let Some(clip) = &custom {
        let pointer = response.hover_pos();
        for (index, key) in clip.keys.iter().enumerate() {
            let center = Pos2::new(x_of(key.time), key_y);
            let at_playhead = (key.time - time).abs() < crate::keyframe::KEY_EPSILON;
            if pointer.is_some_and(|p| p.distance(center) < 8.0) {
                hovered_key = Some(index);
            }
            let size = if at_playhead || hovered_key == Some(index) {
                7.0
            } else {
                5.5
            };
            let color = if at_playhead {
                KEY_COLOR
            } else {
                Color32::from_rgb(200, 200, 210)
            };
            let diamond = vec![
                center + egui::vec2(0.0, -size),
                center + egui::vec2(size, 0.0),
                center + egui::vec2(0.0, size),
                center + egui::vec2(-size, 0.0),
            ];
            painter.add(egui::Shape::convex_polygon(
                diamond,
                color,
                Stroke::new(1.0, Color32::BLACK),
            ));
        }
    }

    // Interaction: a drag that starts on a key moves it; anything else scrubs.
    let drag_id = ui.id().with("dragged_key");
    if response.drag_started() {
        let key = hovered_key;
        ui.data_mut(|d| d.insert_temp(drag_id, key));
    }
    let dragged_key: Option<usize> = ui.data(|d| d.get_temp(drag_id)).flatten();
    if let Some(pointer) = response.interact_pointer_pos() {
        let snapped = (t_of(pointer.x) * 30.0).round() / 30.0;
        match (dragged_key, response.dragged()) {
            (Some(key), true) => {
                let moved = ctx.editor.move_key(key, snapped);
                ui.data_mut(|d| d.insert_temp(drag_id, moved));
                ctx.editor.time = snapped;
            }
            _ if response.clicked() || response.dragged() => {
                let target = match hovered_key.zip(custom.as_ref()) {
                    Some((key, clip)) if response.clicked() => clip.keys[key].time,
                    _ => t_of(pointer.x),
                };
                if custom.is_some() {
                    ctx.editor.time = target;
                    ctx.editor.playing = false;
                } else {
                    ctx.animation.time = target;
                    ctx.animation.playing = false;
                }
            }
            _ => {}
        }
    }
    if response.drag_stopped() {
        ui.data_mut(|d| d.remove::<Option<usize>>(drag_id));
    }
    if let (Some(key), Some(clip)) = (hovered_key, &custom) {
        response.on_hover_text(format!("Key at {:.2}s — drag to move", clip.keys[key].time));
    }

    // Playhead.
    let x = x_of(time.min(duration));
    painter.line_segment(
        [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
        Stroke::new(2.0, ACCENT_BRIGHT),
    );
    painter.add(egui::Shape::convex_polygon(
        vec![
            Pos2::new(x - 5.0, rect.top()),
            Pos2::new(x + 5.0, rect.top()),
            Pos2::new(x, rect.top() + 6.0),
        ],
        ACCENT_BRIGHT,
        Stroke::NONE,
    ));
}

// --- docks ----------------------------------------------------------------

fn draw_right_dock(ui: &mut egui::Ui, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    egui::Panel::right("right_dock")
        .min_size(340.0)
        .show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut ctx.state.right_tab, RightTab::Ai, "✨ AI");
                ui.selectable_value(
                    &mut ctx.state.right_tab,
                    RightTab::Statistics,
                    "📊 Statistics",
                );
            });
            ui.separator();
            match ctx.state.right_tab {
                RightTab::Ai => outcome.ai_action = ctx.ai.draw(ui),
                RightTab::Statistics => draw_stats(ui, ctx),
            }
        });
}

fn draw_stats(ui: &mut egui::Ui, ctx: &UiContext) {
    egui::Grid::new("stats_grid").num_columns(2).show(ui, |ui| {
        let stats = ctx.stats;
        ui.label("FPS");
        ui.label(format!("{:.0}", stats.fps));
        ui.end_row();
        ui.label("Frame");
        ui.label(format!("{:.2} ms", stats.frame_ms));
        ui.end_row();
        ui.label("Joints");
        ui.label(stats.joints.to_string());
        ui.end_row();
        ui.label("Vertices");
        ui.label(stats.vertices.to_string());
        ui.end_row();
        ui.label("Custom clips");
        ui.label(ctx.editor.clips.len().to_string());
        ui.end_row();
    });
}

fn draw_left_dock(ui: &mut egui::Ui, ctx: &mut UiContext) {
    egui::Panel::left("inspector")
        .min_size(300.0)
        .show(ui, |ui| {
            ui.style_mut().spacing.item_spacing.y = 6.0;
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                for item in HierarchyItem::ALL {
                    ui.selectable_value(&mut ctx.state.selected, item, item.label());
                }
            });
            ui.separator();
            egui::ScrollArea::vertical()
                .id_salt("left_dock_scroll")
                .auto_shrink([false, false])
                .show(ui, |ui| match ctx.state.selected {
                    HierarchyItem::Body => draw_body_inspector(ui, ctx),
                    HierarchyItem::Skeleton => draw_skeleton(ui, ctx),
                    HierarchyItem::Animations => draw_clips(ui, ctx),
                    HierarchyItem::Scene => draw_scene_inspector(ui, ctx),
                });
        });
}

pub(crate) fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(4.0);
    ui.label(egui::RichText::new(title).strong().color(ACCENT_BRIGHT));
}

fn draw_body_inspector(ui: &mut egui::Ui, ctx: &mut UiContext) {
    section(ui, "Character");
    ui.label("Rigged low-poly figure with a 60-joint skeleton.");
    ui.horizontal(|ui| {
        ui.selectable_value(&mut ctx.state.character, Character::Male, "Male");
        ui.selectable_value(&mut ctx.state.character, Character::Female, "Female");
    });
    ui.add(egui::Slider::new(&mut ctx.state.body_height, 0.5..=3.0).text("Height (m)"));
}

fn draw_scene_inspector(ui: &mut egui::Ui, ctx: &mut UiContext) {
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
}

/// The poseable joint tree, parents first. A foot's parent in the tree is
/// its shin (in the file it hangs off an IK helper).
fn joint_children(ctx: &UiContext) -> Vec<Vec<usize>> {
    let skeleton = ctx.figure.skeleton;
    let mut children = vec![Vec::new(); skeleton.joints.len()];
    let feet: Vec<(usize, usize)> = ctx
        .figure
        .rig
        .legs
        .iter()
        .flatten()
        .filter_map(|leg| Some((leg.foot?, leg.shin)))
        .collect();
    for (index, joint) in skeleton.joints.iter().enumerate() {
        if !is_poseable(&joint.name) {
            continue;
        }
        let parent = feet
            .iter()
            .find(|(foot, _)| *foot == index)
            .map(|(_, shin)| *shin)
            .or_else(|| {
                let mut parent = joint.parent;
                while let Some(p) = parent {
                    if is_poseable(&skeleton.joints[p].name) {
                        break;
                    }
                    parent = skeleton.joints[p].parent;
                }
                parent
            });
        if let Some(parent) = parent {
            children[parent].push(index);
        }
    }
    children
}

fn draw_skeleton(ui: &mut egui::Ui, ctx: &mut UiContext) {
    section(ui, "Joints");
    let children = joint_children(ctx);
    let roots: Vec<usize> = ctx
        .figure
        .skeleton
        .joints
        .iter()
        .enumerate()
        .filter(|(i, joint)| is_poseable(&joint.name) && !children.iter().any(|c| c.contains(i)))
        .map(|(i, _)| i)
        .collect();
    egui::Frame::new()
        .fill(ui.visuals().extreme_bg_color)
        .corner_radius(6.0)
        .inner_margin(6.0)
        .show(ui, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("joint_tree")
                .max_height(260.0)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    for root in roots {
                        joint_row(ui, ctx, &children, root);
                    }
                });
        });
    ui.add_space(6.0);
    draw_joint_inspector(ui, ctx);
}

fn joint_row(ui: &mut egui::Ui, ctx: &mut UiContext, children: &[Vec<usize>], joint: usize) {
    let name = &ctx.figure.skeleton.joints[joint].name;
    let label = joint_label(name).to_string();
    let color = Color32::from_rgb(
        (side_color(name)[0] * 255.0) as u8,
        (side_color(name)[1] * 255.0) as u8,
        (side_color(name)[2] * 255.0) as u8,
    );
    let row = |ui: &mut egui::Ui, ctx: &mut UiContext| {
        let selected = ctx.editor.selected_joint == Some(joint);
        let text = egui::RichText::new(format!("• {label}")).color(if selected {
            Color32::WHITE
        } else {
            color
        });
        if ui.selectable_label(selected, text).clicked() {
            ctx.editor.selected_joint = Some(joint);
        }
    };
    if children[joint].is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(18.0);
            row(ui, ctx);
        });
        return;
    }
    // Hands start folded: fifteen finger joints each bury the rest.
    let id = ui.make_persistent_id(("joint_row", label.as_str()));
    egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        id,
        !label.starts_with("Palm"),
    )
    .show_header(ui, |ui| row(ui, ctx))
    .body(|ui| {
        for &child in &children[joint] {
            joint_row(ui, ctx, children, child);
        }
    });
}

fn draw_joint_inspector(ui: &mut egui::Ui, ctx: &mut UiContext) {
    let Some(joint) = ctx.editor.selected_joint else {
        ui.weak("Select a joint here or click one in the viewport.");
        return;
    };
    let (skeleton, rig) = (ctx.figure.skeleton, ctx.figure.rig);
    let name = joint_label(&skeleton.joints[joint].name).to_string();
    section(ui, &format!("Joint · {name}"));

    let position = ctx.positions[joint];
    egui::Grid::new("joint_info")
        .num_columns(2)
        .spacing([12.0, 4.0])
        .show(ui, |ui| {
            let parent = skeleton.joints[joint]
                .parent
                .map(|p| joint_label(&skeleton.joints[p].name).to_string())
                .unwrap_or_else(|| "—".into());
            ui.weak("Parent");
            ui.label(parent);
            ui.end_row();
            ui.weak("Position");
            ui.monospace(format!(
                "{:.2}  {:.2}  {:.2} m",
                position.x, position.y, position.z
            ));
            ui.end_row();
        });

    let editing = ctx.editor.active.is_some();
    let delta = ctx.pose[joint].rotation;
    let (x, y, z) = delta.to_euler(EulerRot::XYZ);
    let mut degrees = [x, y, z].map(f32::to_degrees);
    ui.add_space(4.0);
    ui.label("Rotation from rest (world axes)");
    let mut changed = false;
    ui.add_enabled_ui(editing, |ui| {
        ui.horizontal(|ui| {
            for (value, (axis, color)) in degrees.iter_mut().zip([
                ("X", Color32::from_rgb(235, 80, 80)),
                ("Y", Color32::from_rgb(110, 210, 90)),
                ("Z", Color32::from_rgb(80, 140, 255)),
            ]) {
                ui.label(egui::RichText::new(axis).color(color).strong());
                changed |= ui
                    .add(
                        egui::DragValue::new(value)
                            .speed(0.5)
                            .suffix("°")
                            .range(-180.0..=180.0),
                    )
                    .changed();
            }
        });
    });
    if changed {
        let [x, y, z] = degrees.map(f32::to_radians);
        let target = Quat::from_euler(EulerRot::XYZ, x, y, z);
        ctx.editor
            .turn(skeleton, rig, joint, target * delta.inverse());
    }

    if Some(joint) == rig.pelvis {
        let scale = ctx.figure.scale(ctx.state.body_height);
        let mut offset = ctx.pose[joint].translation * scale;
        ui.label("Offset from rest (m)");
        let mut moved = false;
        ui.add_enabled_ui(editing, |ui| {
            ui.horizontal(|ui| {
                for (value, axis) in [&mut offset.x, &mut offset.y, &mut offset.z]
                    .into_iter()
                    .zip(["X", "Y", "Z"])
                {
                    ui.label(axis);
                    moved |= ui
                        .add(
                            egui::DragValue::new(value)
                                .speed(0.005)
                                .range(-2.0..=2.0)
                                .max_decimals(3),
                        )
                        .changed();
                }
            });
        });
        if moved {
            ctx.editor.set_pelvis_offset(skeleton, rig, offset / scale);
        }
    }

    ui.add_space(4.0);
    if editing {
        ui.horizontal(|ui| {
            if ui
                .button("Reset joint")
                .on_hover_text("Back to rest at this time")
                .clicked()
            {
                ctx.editor.reset_joint(skeleton, rig, joint);
            }
            if ui
                .button("Focus")
                .on_hover_text("Centre the camera on it (F)")
                .clicked()
            {
                ctx.camera.target = position;
            }
        });
        ui.weak("Or drag the coloured rings on the joint in the viewport.");
    } else {
        egui::Frame::new()
            .fill(ACCENT.gamma_multiply(0.35))
            .corner_radius(6.0)
            .inner_margin(8.0)
            .show(ui, |ui| {
                ui.label("Built-in clips are procedural. To pose joints, make a custom clip.");
                if ui.button("New clip from this pose").clicked() {
                    ctx.new_clip(false);
                }
            });
    }
}

fn draw_clips(ui: &mut egui::Ui, ctx: &mut UiContext) {
    section(ui, "Export what's playing");
    ui.horizontal_wrapped(|ui| {
        for (format, _, hint) in EXPORT_FORMATS {
            if ui
                .button(format!(".{}", format.extension()))
                .on_hover_text(hint)
                .clicked()
            {
                ctx.file_action = Some(FileAction::Export(format));
            }
        }
        if ui
            .small_button("Folder")
            .on_hover_text("Open the export folder")
            .clicked()
        {
            ctx.file_action = Some(FileAction::OpenExportFolder);
        }
    });

    section(ui, "Built-in");
    egui::Grid::new("builtin_clips")
        .num_columns(2)
        .spacing([8.0, 8.0])
        .show(ui, |ui| {
            for (i, clip) in AnimationClip::ALL.into_iter().enumerate() {
                let selected = ctx.editor.active.is_none() && ctx.animation.clip == clip;
                let card = egui::Button::new(format!(
                    "{} {}\n{:.1}s · {}",
                    clip.icon(),
                    clip.label(),
                    clip.duration(),
                    if clip.looping() { "loop" } else { "once" }
                ))
                .min_size(egui::vec2(130.0, 42.0))
                .selected(selected);
                if ui.add(card).on_hover_text(clip.description()).clicked() {
                    ctx.play_builtin(clip);
                }
                if i % 2 == 1 {
                    ui.end_row();
                }
            }
        });

    section(ui, "My clips");
    ui.horizontal(|ui| {
        if ui.button("+ From current pose").clicked() {
            ctx.new_clip(false);
        }
        if ui.button("+ From rest").clicked() {
            ctx.new_clip(true);
        }
        if ui
            .button("Import...")
            .on_hover_text("A .fanim, or a glTF animation made for Fascia's skeleton")
            .clicked()
        {
            ctx.file_action = Some(FileAction::Import);
        }
    });
    if ctx.editor.clips.is_empty() {
        ui.weak("No custom clips yet. Start one from the pose on screen, or ask the AI to animate something.");
    }
    let mut delete = None;
    for index in 0..ctx.editor.clips.len() {
        let active = ctx.editor.active == Some(index);
        let clip = &ctx.editor.clips[index];
        let summary = format!(
            "{}   {:.1}s · {} keys",
            clip.name,
            clip.duration,
            clip.keys.len()
        );
        let from_plan = clip.plan.is_some();
        ui.horizontal(|ui| {
            if ui.selectable_label(active, summary).clicked() {
                ctx.editor.activate(index);
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .small_button("Delete")
                    .on_hover_text("Delete this clip")
                    .clicked()
                {
                    delete = Some(index);
                }
                if from_plan {
                    ui.weak("plan");
                }
            });
        });
    }
    if let Some(index) = delete {
        ctx.windows.confirm_delete = Some(index);
    }

    if let Some(index) = ctx.editor.active {
        let clip = ctx.editor.clips[index].clone();
        section(ui, "Clip settings");
        let name_id = ui.make_persistent_id("clip_name_edit");
        let mut name: String = ui
            .data(|d| d.get_temp::<(usize, String)>(name_id))
            .filter(|(i, _)| *i == index)
            .map(|(_, n)| n)
            .unwrap_or_else(|| clip.name.clone());
        let mut duration = clip.duration;
        let mut looping = clip.looping;
        let mut interpolation = clip.interpolation;
        egui::Grid::new("clip_settings")
            .num_columns(2)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label("Name");
                let response = ui.text_edit_singleline(&mut name);
                if response.lost_focus() {
                    ctx.editor.rename_clip(index, &name);
                    ui.data_mut(|d| d.remove::<(usize, String)>(name_id));
                } else if response.changed() {
                    ui.data_mut(|d| d.insert_temp(name_id, (index, name.clone())));
                }
                ui.end_row();
                ui.label("Length");
                ui.add(
                    egui::DragValue::new(&mut duration)
                        .speed(0.05)
                        .range(0.1..=60.0)
                        .suffix(" s"),
                );
                ui.end_row();
                ui.label("Loop");
                ui.checkbox(&mut looping, "");
                ui.end_row();
                ui.label("Easing");
                egui::ComboBox::from_id_salt("interpolation")
                    .selected_text(match interpolation {
                        Interpolation::Smooth => "Smooth",
                        Interpolation::Linear => "Linear",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut interpolation, Interpolation::Smooth, "Smooth");
                        ui.selectable_value(&mut interpolation, Interpolation::Linear, "Linear");
                    });
                ui.end_row();
            });
        if (duration, looping, interpolation) != (clip.duration, clip.looping, clip.interpolation) {
            ctx.editor.change_clip(index, |clip| {
                clip.duration = duration;
                clip.looping = looping;
                clip.interpolation = interpolation;
            });
        }
        ui.horizontal(|ui| {
            if ui.button("Inspect").clicked() {
                ctx.windows.inspect(InspectorTab::Overview);
            }
            if ui.button("Check motion").clicked() {
                ctx.windows.inspect(InspectorTab::Check);
            }
            if clip.plan.is_some() && ui.button("Edit plan...").clicked() {
                ctx.windows.edit_plan_of(&clip);
            }
        });
        ui.weak(
            "Select a joint (Skeleton tab or click it) and turn it; a key is made at the playhead.",
        );
    } else {
        ui.horizontal(|ui| {
            if ui.button("Plan a motion...").clicked() {
                ctx.windows.plan_editor = true;
            }
            if ui.button("Check motion").clicked() {
                ctx.windows.inspect(InspectorTab::Check);
            }
        });
    }
    if let Some(dir) = ctx.editor.clips_dir() {
        ui.add_space(6.0);
        ui.small(format!("Saved to {}", dir.display()));
    }
    if let Some(problem) = &ctx.editor.problem {
        ui.colored_label(ui.visuals().warn_fg_color, problem);
    }
}

/// One line about recent MCP use, for the viewport corner.
fn mcp_activity(mcp: &McpStatus) -> Option<String> {
    let last = mcp.calls.last()?;
    let ago = last.at.elapsed().as_secs();
    if ago > 30 {
        return None;
    }
    let client = mcp.client.as_deref().unwrap_or("MCP client");
    Some(format!(
        "{client} · {} {} · {} calls",
        last.tool,
        if last.ok { "ok" } else { "failed" },
        mcp.calls.len()
    ))
}

fn draw_mcp_menu(ui: &mut egui::Ui, ctx: &mut UiContext, outcome: &mut UiOutcome) {
    ui.menu_button("MCP", |ui| {
        ui.set_min_width(380.0);
        ui.strong("MCP server");
        ui.label("Lets Claude Code (or any MCP client) operate Fascia with the same tools as the built-in assistant.");
        ui.add_space(4.0);
        let mcp = &ctx.mcp;
        match (&mcp.url, mcp.error) {
            (Some(url), _) => {
                ui.colored_label(Color32::from_rgb(78, 186, 101), format!("Listening on {url}"));
            }
            (None, Some(error)) => {
                ui.colored_label(ui.visuals().error_fg_color, error);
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
            let mut port = mcp.port;
            let response = ui.add(egui::DragValue::new(&mut port).range(1024..=65535));
            if (response.drag_stopped() || response.lost_focus()) && port != mcp.port {
                outcome.mcp = Some(McpAction::SetPort(port));
            }
        });

        ui.separator();
        ui.strong("Claude Desktop");
        ui.label("Install Fascia as a Claude Desktop extension, like Blender's MCP add-on: Claude can then use Fascia in any chat, and opens it when needed.");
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
                .on_hover_text("Or add this to claude_desktop_config.json by hand (Claude > Settings > Developer > Edit Config)")
                .clicked()
            {
                if let Ok(exe) = std::env::current_exe() {
                    ui.ctx().copy_text(crate::bundle::desktop_config_entry(&exe));
                }
            }
            if ui.button("Open config folder").clicked() {
                outcome.mcp = Some(McpAction::OpenClaudeConfigFolder);
            }
        });

        ui.separator();
        ui.strong("Claude Code");
        ui.label("Run once in a terminal:");
        let command = format!(
            "claude mcp add --transport http --scope user fascia http://127.0.0.1:{}/mcp",
            mcp.port
        );
        egui::Frame::new()
            .fill(ui.visuals().extreme_bg_color)
            .corner_radius(4.0)
            .inner_margin(6.0)
            .show(ui, |ui| {
                ui.add(egui::Label::new(egui::RichText::new(&command).monospace().small()).wrap());
            });
        ui.horizontal(|ui| {
            if ui.button("Copy command").clicked() {
                ui.ctx().copy_text(command.clone());
            }
            ui.weak("then ask Claude Code to animate in Fascia.");
        });

        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Claude settings...").clicked() {
                ctx.windows.settings = true;
                ctx.windows.settings_tab = SettingsTab::Claude;
                ui.close();
            }
            if ui.button("Activity (Ctrl+M)").clicked() {
                ctx.windows.mcp_log = true;
                ui.close();
            }
        });
        let mcp = &ctx.mcp;
        match &mcp.client {
            Some(client) => ui.label(format!("Last client: {client}")),
            None => ui.weak("No client has connected yet."),
        };
        if !mcp.calls.is_empty() {
            ui.label("Recent calls:");
            for call in mcp.calls.iter().rev().take(8) {
                let ago = call.at.elapsed().as_secs();
                let color = if call.ok {
                    Color32::from_rgb(78, 186, 101)
                } else {
                    ui.visuals().error_fg_color
                };
                ui.horizontal(|ui| {
                    ui.colored_label(color, if call.ok { "ok" } else { "failed" });
                    ui.monospace(call.tool);
                    ui.weak(format!("{ago}s ago"));
                });
            }
        }
    });
}

#[cfg(test)]
mod tests {
    /// egui's bundled fonts cover only some symbols; anything else draws as
    /// an empty box. Checks every non-ASCII character in the string literals
    /// of the UI's source against them, so a stray glyph fails here rather
    /// than on screen.
    /// Where in the font atlas `c` is drawn from.
    fn glyph_image(ctx: &egui::Context, c: char) -> ([u16; 2], [u16; 2]) {
        ctx.fonts_mut(|fonts| {
            let galley = fonts.layout_no_wrap(
                c.to_string(),
                egui::FontId::proportional(14.0),
                egui::Color32::WHITE,
            );
            let uv = galley.rows[0].row.glyphs[0].uv_rect;
            (uv.min, uv.max)
        })
    }

    #[test]
    fn every_symbol_in_the_ui_is_in_the_bundled_fonts() {
        let sources = [
            ("ui.rs", include_str!("ui.rs")),
            ("ai_panel.rs", include_str!("ai_panel.rs")),
            ("viewport.rs", include_str!("viewport.rs")),
            ("animation.rs", include_str!("animation.rs")),
            ("windows.rs", include_str!("windows.rs")),
        ];
        let ctx = egui::Context::default();
        let mut output = ctx.run_ui(egui::RawInput::default(), |_| {});
        output.textures_delta.clear();
        let mut missing = Vec::new();
        for (file, source) in sources {
            for (number, line) in source.lines().enumerate() {
                let code = line.trim_start();
                if code.starts_with("//") {
                    continue;
                }
                // Text between quotes, roughly: odd-numbered pieces.
                for literal in code.split('"').skip(1).step_by(2) {
                    for c in literal.chars().filter(|c| !c.is_ascii()) {
                        // A missing character is drawn as the replacement
                        // glyph, so compare what each one actually renders
                        // as. (`has_glyph` reports false negatives for
                        // anything the emoji font draws.)
                        if glyph_image(&ctx, c) == glyph_image(&ctx, '\u{25FB}') {
                            missing.push(format!(
                                "{file}:{} {c:?} (U+{:04X})",
                                number + 1,
                                c as u32
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            missing.is_empty(),
            "glyphs egui can't draw:\n{}",
            missing.join("\n")
        );
    }
}
