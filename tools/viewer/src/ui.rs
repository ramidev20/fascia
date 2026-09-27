use crate::animation::{AnimationClip, AnimationState};
use std::f32::consts::FRAC_PI_2;

/// Which hierarchy item the inspector is currently showing properties for —
/// the same "select an item, edit it in the inspector" pattern as Unity's
/// Hierarchy/Inspector or Godot's Scene tree/Inspector.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum HierarchyItem {
    Body,
    HairChain,
    Scene,
    Animations,
}

impl HierarchyItem {
    pub const ALL: [HierarchyItem; 4] = [
        HierarchyItem::Body,
        HierarchyItem::HairChain,
        HierarchyItem::Scene,
        HierarchyItem::Animations,
    ];

    pub fn label(self) -> &'static str {
        match self {
            HierarchyItem::Body => "🧍 Body",
            HierarchyItem::HairChain => "🔗 Hair Chain",
            HierarchyItem::Scene => "🌐 Scene",
            HierarchyItem::Animations => "🎬 Animations",
        }
    }
}

/// Which of the two rigged characters bundled in the asset is displayed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Character {
    Male,
    Female,
}

/// Editable mirror of the parameters a real integration (like the Godot
/// binding) would expose. Kept as plain fields (not `fascia_core::Vec3`
/// directly) so egui widgets can bind to them without a glam dependency
/// leaking into the UI layer.
pub struct UiState {
    pub link_count: usize,
    pub link_spacing: f32,
    pub stiffness: f32,
    pub damping: f32,
    pub gravity: [f32; 3],
    pub wind: [f32; 3],
    pub max_angle_degrees: f32,
    pub solver_iterations: usize,
    pub substeps: usize,
    pub collision_radius: f32,
    pub particle_visual_radius: f32,
    pub show_floor_collider: bool,
    pub floor_height: f32,
    pub paused: bool,
    /// Target body height in meters; `main.rs` derives the mesh's uniform
    /// scale from this each frame.
    pub body_height: f32,
    pub show_grid: bool,
    /// Draws the posed bones over the mesh — the animation debugging view.
    pub show_skeleton: bool,
    pub show_stats: bool,
    pub selected: HierarchyItem,
    pub character: Character,
}

/// Live per-frame numbers for the statistics panel.
#[derive(Clone, Copy, Default)]
pub struct Stats {
    pub fps: f32,
    pub frame_ms: f32,
    pub joints: usize,
    pub particles: usize,
    pub solver_iterations: usize,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            link_count: 6,
            link_spacing: 0.15,
            stiffness: 0.3,
            damping: 0.98,
            gravity: [0.0, -9.8, 0.0],
            wind: [0.0, 0.0, 0.0],
            max_angle_degrees: 45.0,
            solver_iterations: 4,
            substeps: 1,
            collision_radius: 0.0,
            particle_visual_radius: 0.035,
            show_floor_collider: false,
            floor_height: -0.9,
            paused: false,
            body_height: 1.8,
            show_grid: true,
            show_skeleton: false,
            show_stats: true,
            selected: HierarchyItem::HairChain,
            character: Character::Male,
        }
    }
}

#[derive(Default)]
pub struct UiOutcome {
    pub rebuild_requested: bool,
    pub reset_camera_requested: bool,
    /// Set when a toolbar view-preset button is clicked: `(yaw, pitch)` in
    /// radians for the camera to snap to.
    pub camera_preset: Option<(f32, f32)>,
}

/// Draws the whole editor chrome — menu bar, toolbar, a bottom animation
/// timeline, and a left hierarchy/inspector dock — around the 3D viewport.
/// The viewport itself isn't egui content at all: it's whatever screen
/// space these panels don't claim, which is where
/// `gpu::draw_body`/`draw_scene` render to.
pub fn draw_editor_ui(
    ui: &mut egui::Ui,
    state: &mut UiState,
    animation: &mut AnimationState,
    stats: Stats,
) -> UiOutcome {
    let mut outcome = UiOutcome::default();

    draw_menu_bar(ui, state, &mut outcome);
    draw_toolbar(ui, state, animation, &mut outcome);
    draw_timeline(ui, animation);
    if state.show_stats {
        draw_stats(ui, stats);
    }
    draw_hierarchy_and_inspector(ui, state, animation, &mut outcome);

    outcome
}

fn draw_stats(ui: &mut egui::Ui, stats: Stats) {
    egui::Panel::right("stats").min_size(190.0).show(ui, |ui| {
        ui.add_space(4.0);
        ui.heading("Statistics");
        ui.separator();
        egui::Grid::new("stats_grid").num_columns(2).show(ui, |ui| {
            ui.label("FPS");
            ui.label(format!("{:.0}", stats.fps));
            ui.end_row();
            ui.label("Frame");
            ui.label(format!("{:.2} ms", stats.frame_ms));
            ui.end_row();
            ui.label("Joints");
            ui.label(stats.joints.to_string());
            ui.end_row();
            ui.label("Chain particles");
            ui.label(stats.particles.to_string());
            ui.end_row();
            ui.label("Solver iters");
            ui.label(stats.solver_iterations.to_string());
            ui.end_row();
        });
    });
}

fn draw_menu_bar(ui: &mut egui::Ui, state: &mut UiState, outcome: &mut UiOutcome) {
    egui::Panel::top("menu_bar")
        .exact_size(24.0)
        .show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.menu_button("File", |ui| {
                    if ui.button("Exit").clicked() {
                        std::process::exit(0);
                    }
                });
                ui.menu_button("View", |ui| {
                    ui.checkbox(&mut state.show_grid, "Show grid");
                    ui.checkbox(&mut state.show_floor_collider, "Show floor collider");
                    ui.checkbox(&mut state.show_skeleton, "Show skeleton");
                    ui.checkbox(&mut state.show_stats, "Show statistics");
                    ui.separator();
                    if ui.button("Reset camera").clicked() {
                        outcome.reset_camera_requested = true;
                    }
                });
                ui.menu_button("Character", |ui| {
                    ui.selectable_value(&mut state.character, Character::Male, "Male");
                    ui.selectable_value(&mut state.character, Character::Female, "Female");
                });
                ui.menu_button("Help", |ui| {
                    ui.label("Fascia Viewer");
                    ui.label("Standalone preview tool for fascia-core chains.");
                    ui.label("No game engine required.");
                });
            });
        });
}

fn draw_toolbar(
    ui: &mut egui::Ui,
    state: &mut UiState,
    animation: &mut AnimationState,
    outcome: &mut UiOutcome,
) {
    egui::Panel::top("toolbar").exact_size(34.0).show(ui, |ui| {
        ui.horizontal_centered(|ui| {
            let toggle_icon = if animation.playing { "⏸" } else { "▶" };
            if ui
                .button(toggle_icon)
                .on_hover_text("Play / Pause animation")
                .clicked()
            {
                animation.playing = !animation.playing;
            }
            if ui.button("⏹").on_hover_text("Stop animation").clicked() {
                animation.stop();
            }

            ui.separator();
            ui.selectable_value(&mut state.character, Character::Male, "Male");
            ui.selectable_value(&mut state.character, Character::Female, "Female");

            ui.separator();
            ui.label("View:");
            if ui.button("Front").clicked() {
                outcome.camera_preset = Some((0.0, 0.0));
            }
            if ui.button("Side").clicked() {
                outcome.camera_preset = Some((FRAC_PI_2, 0.0));
            }
            if ui.button("Top").clicked() {
                outcome.camera_preset = Some((0.0, FRAC_PI_2 - 0.05));
            }
            if ui.button("Persp").clicked() {
                outcome.camera_preset = Some((0.6, 0.35));
            }

            ui.separator();
            ui.toggle_value(&mut state.show_grid, "Grid");
            ui.toggle_value(&mut state.show_floor_collider, "Floor");
            ui.toggle_value(&mut state.show_skeleton, "Bones")
                .on_hover_text("Overlay the posed skeleton");

            ui.separator();
            if ui.button("Reset Camera").clicked() {
                outcome.reset_camera_requested = true;
            }
        });
    });
}

fn draw_timeline(ui: &mut egui::Ui, animation: &mut AnimationState) {
    egui::Panel::bottom("timeline")
        .exact_size(88.0)
        .show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.strong("Animation");
                ui.separator();
                for clip in AnimationClip::ALL {
                    let mut label = ui.selectable_label(animation.clip == clip, clip.label());
                    if !clip.looping() {
                        label = label.on_hover_text("Plays once — click again to replay");
                    }
                    if label.clicked() {
                        animation.set_clip(clip);
                    }
                }

                ui.separator();
                let toggle_icon = if animation.playing { "⏸" } else { "▶" };
                if ui
                    .button(toggle_icon)
                    .on_hover_text("Play / Pause")
                    .clicked()
                {
                    animation.playing = !animation.playing;
                }
                if ui.button("⏹").on_hover_text("Stop").clicked() {
                    animation.stop();
                }

                ui.separator();
                ui.label("Speed");
                ui.add(egui::Slider::new(&mut animation.speed, 0.1..=3.0));
            });

            let duration = animation.clip.duration().max(0.01);
            ui.add_space(4.0);
            ui.add(
                egui::Slider::new(&mut animation.time, 0.0..=duration)
                    .text("Time")
                    .show_value(true),
            );
        });
}

fn draw_hierarchy_and_inspector(
    ui: &mut egui::Ui,
    state: &mut UiState,
    animation: &mut AnimationState,
    outcome: &mut UiOutcome,
) {
    egui::Panel::left("inspector")
        .min_size(300.0)
        .show(ui, |ui| {
            ui.style_mut().spacing.item_spacing.y = 6.0;
            ui.add_space(4.0);

            ui.heading("Hierarchy");
            ui.horizontal(|ui| {
                for item in HierarchyItem::ALL {
                    if ui
                        .selectable_label(state.selected == item, item.label())
                        .clicked()
                    {
                        state.selected = item;
                    }
                }
            });

            ui.separator();
            ui.heading("Inspector");
            ui.add_space(4.0);

            match state.selected {
                HierarchyItem::Body => draw_body_inspector(ui, state),
                HierarchyItem::HairChain => draw_hair_chain_inspector(ui, state, outcome),
                HierarchyItem::Scene => draw_scene_inspector(ui, state),
                HierarchyItem::Animations => draw_animation_inspector(ui, animation),
            }
        });
}

fn draw_body_inspector(ui: &mut egui::Ui, state: &mut UiState) {
    ui.label("Rigged low-poly figure — procedurally animated (no baked clips in the source file).");
    ui.horizontal(|ui| {
        ui.selectable_value(&mut state.character, Character::Male, "Male");
        ui.selectable_value(&mut state.character, Character::Female, "Female");
    });
    ui.add(egui::Slider::new(&mut state.body_height, 0.5..=3.0).text("Height (m)"));
}

fn draw_hair_chain_inspector(ui: &mut egui::Ui, state: &mut UiState, outcome: &mut UiOutcome) {
    egui::CollapsingHeader::new("Shape")
        .default_open(true)
        .show(ui, |ui| {
            let mut link_count = state.link_count as i32;
            if ui
                .add(egui::Slider::new(&mut link_count, 1..=20).text("Link count"))
                .changed()
            {
                state.link_count = link_count.max(1) as usize;
                outcome.rebuild_requested = true;
            }
            if ui
                .add(egui::Slider::new(&mut state.link_spacing, 0.02..=0.5).text("Link spacing"))
                .changed()
            {
                outcome.rebuild_requested = true;
            }
        });

    egui::CollapsingHeader::new("Dynamics")
        .default_open(true)
        .show(ui, |ui| {
            ui.add(egui::Slider::new(&mut state.stiffness, 0.0..=1.0).text("Stiffness"));
            ui.add(egui::Slider::new(&mut state.damping, 0.5..=1.0).text("Damping"));
            ui.add(
                egui::Slider::new(&mut state.max_angle_degrees, 0.0..=180.0)
                    .text("Max angle (deg)"),
            );
            let mut iterations = state.solver_iterations as i32;
            if ui
                .add(egui::Slider::new(&mut iterations, 1..=16).text("Solver iterations"))
                .changed()
            {
                state.solver_iterations = iterations.max(1) as usize;
            }
        });

    egui::CollapsingHeader::new("Forces")
        .default_open(true)
        .show(ui, |ui| {
            ui.add(egui::Slider::new(&mut state.gravity[1], -30.0..=30.0).text("Gravity Y"));
            ui.add(egui::Slider::new(&mut state.wind[0], -30.0..=30.0).text("Wind X"));
            ui.add(egui::Slider::new(&mut state.wind[2], -30.0..=30.0).text("Wind Z"));
        });

    egui::CollapsingHeader::new("Collision")
        .default_open(false)
        .show(ui, |ui| {
            ui.checkbox(&mut state.show_floor_collider, "Floor collider");
            ui.add_enabled(
                state.show_floor_collider,
                egui::Slider::new(&mut state.floor_height, -2.0..=0.5).text("Floor height"),
            );
            ui.add(
                egui::Slider::new(&mut state.collision_radius, 0.0..=0.3)
                    .text("Particle collision radius"),
            );
        });
}

/// A gallery of clip cards to pick from, rather than the compact strip in
/// the bottom timeline — a card per clip with its icon, name, and length.
fn draw_animation_inspector(ui: &mut egui::Ui, animation: &mut AnimationState) {
    ui.label("Select an animation to play. One-shots hold their last pose; click again to replay.");
    ui.add_space(6.0);

    const COLUMNS: usize = 2;
    egui::Grid::new("animation_grid")
        .num_columns(COLUMNS)
        .spacing([10.0, 10.0])
        .show(ui, |ui| {
            for (i, clip) in AnimationClip::ALL.into_iter().enumerate() {
                let selected = animation.clip == clip;
                let card = egui::Button::new(format!(
                    "{}\n{}\n{:.1}s {}",
                    clip.icon(),
                    clip.label(),
                    clip.duration(),
                    if clip.looping() { "loop" } else { "once" }
                ))
                .min_size(egui::vec2(120.0, 70.0))
                .selected(selected);

                if ui.add(card).clicked() {
                    animation.set_clip(clip);
                }
                if (i + 1) % COLUMNS == 0 {
                    ui.end_row();
                }
            }
        });
}

fn draw_scene_inspector(ui: &mut egui::Ui, state: &mut UiState) {
    ui.checkbox(&mut state.paused, "Pause chain physics");
    ui.checkbox(&mut state.show_grid, "Show grid");
}
