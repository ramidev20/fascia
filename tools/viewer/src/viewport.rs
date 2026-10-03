//! The 3D viewport's interaction and overlays. The scene itself is drawn by
//! wgpu into the rect this claims (the space between the docks); egui owns
//! the input over it, so orbiting, picking joints and dragging the rotation
//! gizmo all go through one place, and labels can be painted on top.

use crate::camera::Camera;
use crate::editor::Editor;
use crate::keyframe::{is_poseable, joint_label};
use crate::rig::Rig;
use crate::skeleton::Skeleton;
use egui::{Color32, Pos2, Rect, Sense, Stroke};
use glam::{Mat4, Quat, Vec3, Vec4};

/// Pointer distance, in points, within which a joint or ring is hit.
const PICK_RADIUS: f32 = 9.0;
const RING_RADIUS: f32 = 70.0;
const RING_SEGMENTS: usize = 64;
const AXES: [(Vec3, Color32, &str); 3] = [
    (Vec3::X, Color32::from_rgb(235, 80, 80), "X"),
    (Vec3::Y, Color32::from_rgb(110, 210, 90), "Y"),
    (Vec3::Z, Color32::from_rgb(80, 140, 255), "Z"),
];

/// Interaction state that lasts across frames.
#[derive(Default)]
pub struct ViewportState {
    /// The rect the 3D view occupies, in points.
    pub rect: Option<Rect>,
    pub hovered: Option<usize>,
    /// The ring being dragged and the pointer's last angle around the joint.
    gizmo_drag: Option<(usize, f32)>,
}

/// What the viewport needs to know about this frame.
pub struct ViewportScene<'a> {
    pub skeleton: &'a Skeleton,
    pub rig: &'a Rig,
    /// World position of every joint.
    pub positions: &'a [Vec3],
    pub view_proj: Mat4,
    /// Shown in the top-left corner: what's playing or being edited.
    pub status: String,
    /// The last import/export result, top right.
    pub notice: Option<String>,
    /// Recent MCP activity, bottom right.
    pub activity: Option<String>,
}

fn project(view_proj: Mat4, rect: Rect, point: Vec3) -> Option<Pos2> {
    let clip = view_proj * Vec4::from((point, 1.0));
    if clip.w <= 1e-4 {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    Some(Pos2::new(
        rect.left() + (ndc.x + 1.0) * 0.5 * rect.width(),
        rect.top() + (1.0 - ndc.y) * 0.5 * rect.height(),
    ))
}

fn distance_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// One ring of the gizmo: projected points, and whether each faces the
/// camera (the far half is drawn dimmer).
fn ring(
    view_proj: Mat4,
    rect: Rect,
    center: Vec3,
    axis: Vec3,
    radius: f32,
    eye: Vec3,
) -> Vec<(Pos2, bool)> {
    let u = axis.any_orthonormal_vector();
    let v = axis.cross(u);
    (0..=RING_SEGMENTS)
        .filter_map(|i| {
            let angle = i as f32 / RING_SEGMENTS as f32 * std::f32::consts::TAU;
            let offset = (u * angle.cos() + v * angle.sin()) * radius;
            let front = offset.dot(eye - center) >= 0.0;
            project(view_proj, rect, center + offset).map(|p| (p, front))
        })
        .collect()
}

fn ring_distance(points: &[(Pos2, bool)], pointer: Pos2) -> f32 {
    points
        .windows(2)
        .map(|w| distance_to_segment(pointer, w[0].0, w[1].0))
        .fold(f32::INFINITY, f32::min)
}

/// Draws the viewport and handles its input. Returns the rect the 3D scene
/// should be rendered into, in points.
pub fn show(
    ui: &mut egui::Ui,
    scene: &ViewportScene,
    camera: &mut Camera,
    editor: &mut Editor,
    state: &mut ViewportState,
) -> Rect {
    let rect = ui.available_rect_before_wrap();
    state.rect = Some(rect);
    let response = ui.interact(rect, ui.id().with("viewport"), Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let pointer = response.hover_pos();
    let eye = camera.eye();

    let screen: Vec<Option<Pos2>> = scene
        .positions
        .iter()
        .map(|p| project(scene.view_proj, rect, *p))
        .collect();

    // --- gizmo ---------------------------------------------------------
    // Shown on the selected joint while a custom clip is being edited.
    let gizmo = editor
        .selected_joint
        .filter(|_| editor.active.is_some())
        .and_then(|joint| {
            let center = scene.positions[joint];
            let center_screen = screen[joint]?;
            let distance = (center - eye).length();
            let world_per_point = 2.0 * distance * (camera.fov_y() * 0.5).tan() / rect.height();
            let rings: Vec<_> = AXES
                .iter()
                .map(|(axis, ..)| {
                    ring(
                        scene.view_proj,
                        rect,
                        center,
                        *axis,
                        RING_RADIUS * world_per_point,
                        eye,
                    )
                })
                .collect();
            Some((joint, center, center_screen, rings))
        });
    let ring_under_pointer = gizmo.as_ref().and_then(|(.., rings)| {
        let pointer = pointer?;
        rings
            .iter()
            .enumerate()
            .map(|(i, points)| (i, ring_distance(points, pointer)))
            .filter(|(_, d)| *d < PICK_RADIUS)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    });

    // --- joint under the pointer -----------------------------------------
    state.hovered = if ring_under_pointer.is_some() || state.gizmo_drag.is_some() {
        None
    } else {
        pointer.and_then(|pointer| {
            screen
                .iter()
                .enumerate()
                .filter(|(i, _)| is_poseable(&scene.skeleton.joints[*i].name))
                .filter_map(|(i, p)| Some((i, p.as_ref()?.distance(pointer))))
                .filter(|(_, d)| *d < PICK_RADIUS)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        })
    };

    // --- input ------------------------------------------------------------
    if response.drag_started_by(egui::PointerButton::Primary) {
        if let (Some(axis), Some((_, _, center, _)), Some(pointer)) =
            (ring_under_pointer, &gizmo, pointer)
        {
            let start = (pointer - *center).angle();
            state.gizmo_drag = Some((axis, start));
        }
    }
    if response.dragged_by(egui::PointerButton::Primary) {
        match (state.gizmo_drag, &gizmo, pointer) {
            (Some((axis_index, last)), Some((joint, center, center_screen, _)), Some(pointer)) => {
                let angle = (pointer - *center_screen).angle();
                let mut delta = angle - last;
                if delta > std::f32::consts::PI {
                    delta -= std::f32::consts::TAU;
                } else if delta < -std::f32::consts::PI {
                    delta += std::f32::consts::TAU;
                }
                // Screen angles grow clockwise (y points down); a positive
                // turn looks counter-clockwise from the axis's tip.
                let axis = AXES[axis_index].0;
                let facing = if axis.dot(eye - *center) >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                if delta.abs() > 1e-5 {
                    editor.turn(
                        scene.skeleton,
                        scene.rig,
                        *joint,
                        Quat::from_axis_angle(axis, -delta * facing),
                    );
                }
                state.gizmo_drag = Some((axis_index, angle));
            }
            _ => {
                let delta = response.drag_delta();
                camera.orbit(delta.x * 0.008, -delta.y * 0.008);
            }
        }
    }
    if response.dragged_by(egui::PointerButton::Secondary)
        || response.dragged_by(egui::PointerButton::Middle)
    {
        let delta = response.drag_delta() / rect.height().max(1.0);
        camera.pan(-delta.x, delta.y);
    }
    if response.drag_stopped() {
        state.gizmo_drag = None;
    }
    if response.hovered() {
        let scroll = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll != 0.0 {
            camera.zoom(scroll * 0.004 * camera.distance.max(0.5));
        }
    }
    if response.clicked() {
        editor.selected_joint = state.hovered;
    }
    if response.double_clicked() {
        if let Some(joint) = state.hovered {
            camera.target = scene.positions[joint];
        }
    }

    // --- overlays ---------------------------------------------------------
    if let Some((joint, _, _, rings)) = &gizmo {
        for (i, points) in rings.iter().enumerate() {
            let active =
                state.gizmo_drag.map(|(a, _)| a) == Some(i) || ring_under_pointer == Some(i);
            let color = AXES[i].1;
            for w in points.windows(2) {
                let (alpha, width) = match (active, w[0].1) {
                    (true, _) => (1.0, 3.0),
                    (false, true) => (0.9, 2.0),
                    (false, false) => (0.25, 1.5),
                };
                painter.line_segment(
                    [w[0].0, w[1].0],
                    Stroke::new(width, color.gamma_multiply(alpha)),
                );
            }
        }
        let _ = joint;
    }
    if let Some(joint) = editor.selected_joint.or(state.hovered) {
        if let Some(at) = screen.get(joint).copied().flatten() {
            let name = joint_label(&scene.skeleton.joints[joint].name);
            let galley = painter.layout_no_wrap(
                name.to_string(),
                egui::FontId::proportional(12.0),
                Color32::WHITE,
            );
            let tag = Rect::from_min_size(at + egui::vec2(12.0, -24.0), galley.size())
                .expand2(egui::vec2(6.0, 3.0));
            painter.rect_filled(tag, 4.0, Color32::from_black_alpha(170));
            painter.galley(tag.min + egui::vec2(6.0, 3.0), galley, Color32::WHITE);
        }
    }
    painter.text(
        rect.left_top() + egui::vec2(10.0, 8.0),
        egui::Align2::LEFT_TOP,
        &scene.status,
        egui::FontId::proportional(13.0),
        Color32::from_gray(210),
    );
    let hint = if editor.active.is_some() {
        "Drag: orbit · Right-drag: pan · Scroll: zoom · Click a joint, then drag a ring to turn it"
    } else {
        "Drag: orbit · Right-drag: pan · Scroll: zoom · Click: select joint · Double-click: focus"
    };
    painter.text(
        rect.left_bottom() + egui::vec2(10.0, -8.0),
        egui::Align2::LEFT_BOTTOM,
        hint,
        egui::FontId::proportional(11.0),
        Color32::from_gray(120),
    );
    let corner_tag = |text: &str, anchor: egui::Align2, at: Pos2, tint: Color32| {
        let galley = painter.layout(
            text.to_string(),
            egui::FontId::proportional(12.0),
            Color32::WHITE,
            rect.width() * 0.6,
        );
        let size = galley.size() + egui::vec2(16.0, 10.0);
        let tag = anchor.anchor_size(at, size);
        painter.rect_filled(tag, 6.0, tint);
        painter.galley(tag.min + egui::vec2(8.0, 5.0), galley, Color32::WHITE);
    };
    if let Some(notice) = &scene.notice {
        corner_tag(
            notice,
            egui::Align2::RIGHT_TOP,
            rect.right_top() + egui::vec2(-10.0, 8.0),
            Color32::from_rgba_unmultiplied(0, 92, 128, 230),
        );
    }
    if let Some(activity) = &scene.activity {
        corner_tag(
            activity,
            egui::Align2::RIGHT_BOTTOM,
            rect.right_bottom() + egui::vec2(-10.0, -8.0),
            Color32::from_black_alpha(170),
        );
    }

    if state.hovered.is_some() || ring_under_pointer.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
    }
    rect
}
