//! Turns a posed skeleton into overlay geometry: bones as lines, joints as
//! spheres, and faded "ghost" skeletons for onion skinning.

use crate::keyframe::{is_poseable, joint_label};
use crate::mesh::{LineVertex, SphereInstance};
use crate::rig::Rig;
use crate::skeleton::Skeleton;
use glam::{Mat4, Vec3};

/// Left/right/centre colours, as most animation tools use: the side of a
/// limb reads at a glance in any view.
const LEFT: [f32; 3] = [0.35, 0.62, 1.0];
const RIGHT: [f32; 3] = [1.0, 0.45, 0.40];
const CENTER: [f32; 3] = [0.78, 0.86, 0.82];
const SELECTED: [f32; 3] = [1.0, 0.82, 0.25];
const HOVERED: [f32; 3] = [1.0, 1.0, 1.0];

/// Past ghosts tint blue, future ones green, both fading with distance.
const GHOST_PAST: [f32; 3] = [0.35, 0.55, 1.0];
const GHOST_FUTURE: [f32; 3] = [0.35, 0.95, 0.55];

/// The parts of a loaded character that placing it in the scene needs, and
/// none of its GPU resources, so the renderer, the AI host and tests agree.
#[derive(Clone, Copy)]
pub struct Figure<'a> {
    pub skeleton: &'a Skeleton,
    pub rig: &'a Rig,
    /// Bind-pose bounding box, in the file's units.
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl Figure<'_> {
    fn raw_height(&self) -> f32 {
        (self.bounds_max.y - self.bounds_min.y).max(0.001)
    }

    /// Metres per file unit at `body_height`.
    pub fn scale(&self, body_height: f32) -> f32 {
        body_height / self.raw_height()
    }

    /// Scales the character to `body_height` metres. The pose grounds the
    /// feet itself (see `pose.rs`), so nothing else is needed.
    pub fn model_transform(&self, body_height: f32) -> Mat4 {
        Mat4::from_scale(Vec3::splat(self.scale(body_height)))
    }

    /// Height of the floor the feet stand on, in world space.
    pub fn ground_height(&self, body_height: f32) -> f32 {
        self.bounds_min.y * self.scale(body_height)
    }
}

/// The colour for a joint by side.
pub fn side_color(name: &str) -> [f32; 3] {
    let label = joint_label(name);
    if label.ends_with(".L") {
        LEFT
    } else if label.ends_with(".R") {
        RIGHT
    } else {
        CENTER
    }
}

/// Whether a joint is a finger joint: drawn smaller so the hands stay
/// readable.
fn is_finger(name: &str) -> bool {
    ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        .iter()
        .any(|finger| joint_label(name).starts_with(finger))
}

/// World-space position of every joint.
pub fn joint_positions(worlds: &[Mat4], model: Mat4) -> Vec<Vec3> {
    worlds
        .iter()
        .map(|world| model.transform_point3(world.transform_point3(Vec3::ZERO)))
        .collect()
}

/// Pairs of joints to draw a bone between: each poseable joint to its
/// parent, plus the knee-to-ankle link the source rig leaves out (its feet
/// hang off IK helpers, not the shins).
pub fn bone_pairs(skeleton: &Skeleton, rig: &Rig) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(usize, usize)> = skeleton
        .joints
        .iter()
        .enumerate()
        .filter_map(|(index, joint)| {
            let parent = joint.parent?;
            (is_poseable(&joint.name) && is_poseable(&skeleton.joints[parent].name))
                .then_some((parent, index))
        })
        .collect();
    for leg in rig.legs.iter().flatten() {
        if let Some(foot) = leg.foot {
            pairs.push((leg.shin, foot));
        }
    }
    pairs
}

fn push_line(lines: &mut Vec<LineVertex>, a: Vec3, b: Vec3, color: [f32; 3]) {
    lines.push(LineVertex {
        position: a.into(),
        color,
    });
    lines.push(LineVertex {
        position: b.into(),
        color,
    });
}

/// The skeleton as lines, coloured by side.
pub fn skeleton_lines(
    skeleton: &Skeleton,
    pairs: &[(usize, usize)],
    positions: &[Vec3],
) -> Vec<LineVertex> {
    let mut lines = Vec::with_capacity(pairs.len() * 2);
    for &(parent, child) in pairs {
        let color = side_color(&skeleton.joints[child].name);
        push_line(&mut lines, positions[parent], positions[child], color);
    }
    lines
}

/// A faded copy of the skeleton at another time: `offset` steps before
/// (negative) or after (positive) now, out of `steps` each way.
pub fn ghost_lines(
    pairs: &[(usize, usize)],
    positions: &[Vec3],
    offset: i32,
    steps: i32,
) -> Vec<LineVertex> {
    let tint = if offset < 0 { GHOST_PAST } else { GHOST_FUTURE };
    // Nearer ghosts are brighter; the background is near-black, so scaling
    // the colour down is the fade.
    let fade = 0.65 * (1.0 - (offset.unsigned_abs() as f32 - 1.0) / steps as f32);
    let color = tint.map(|c| c * fade);
    let mut lines = Vec::with_capacity(pairs.len() * 2);
    for &(parent, child) in pairs {
        push_line(&mut lines, positions[parent], positions[child], color);
    }
    lines
}

/// One sphere per poseable joint (or, without `all`, just the selected
/// and hovered ones), sized for `body_height`, with those two highlighted.
pub fn joint_spheres(
    skeleton: &Skeleton,
    positions: &[Vec3],
    body_height: f32,
    selected: Option<usize>,
    hovered: Option<usize>,
    all: bool,
) -> Vec<SphereInstance> {
    skeleton
        .joints
        .iter()
        .enumerate()
        .filter(|(_, joint)| is_poseable(&joint.name))
        .filter(|(index, _)| all || Some(*index) == selected || Some(*index) == hovered)
        .map(|(index, joint)| {
            let base = if is_finger(&joint.name) {
                0.0045
            } else {
                0.0095
            } * body_height;
            let (color, radius) = if Some(index) == selected {
                (SELECTED, base * 1.6)
            } else if Some(index) == hovered {
                (HOVERED, base * 1.35)
            } else {
                (side_color(&joint.name), base)
            };
            SphereInstance {
                position: positions[index].into(),
                radius,
                color,
                _padding: 0.0,
            }
        })
        .collect()
}
