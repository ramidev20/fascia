use crate::mesh::{LineVertex, SphereInstance};
use crate::skeleton::Skeleton;
use fascia_core::Chain;
use glam::{Mat4, Vec3};

const ROOT_COLOR: [f32; 3] = [0.95, 0.35, 0.25];
const LINK_COLOR: [f32; 3] = [0.3, 0.75, 0.95];
const SEGMENT_COLOR: [f32; 3] = [0.85, 0.85, 0.9];
const BONE_COLOR: [f32; 3] = [0.35, 0.95, 0.55];

/// Converts the chain's simulated state (`positions`, which the caller may
/// have interpolated between physics steps) into the per-frame render
/// data the viewer draws: one instance per particle (a small sphere) and
/// one line-list vertex pair per distance constraint (the visible "bone").
pub fn build_render_data(
    chain: &Chain,
    positions: &[Vec3],
    particle_radius: f32,
) -> (Vec<SphereInstance>, Vec<LineVertex>) {
    let instances = positions
        .iter()
        .enumerate()
        .map(|(i, position)| SphereInstance {
            position: (*position).into(),
            radius: particle_radius,
            color: if i == 0 { ROOT_COLOR } else { LINK_COLOR },
            _padding: 0.0,
        })
        .collect();

    let mut segments = Vec::with_capacity(chain.distance_constraints.len() * 2);
    for constraint in &chain.distance_constraints {
        let a = positions[constraint.particle_a];
        let b = positions[constraint.particle_b];
        segments.push(LineVertex {
            position: a.into(),
            color: SEGMENT_COLOR,
        });
        segments.push(LineVertex {
            position: b.into(),
            color: SEGMENT_COLOR,
        });
    }

    (instances, segments)
}

/// Draws the posed skeleton as one line per bone (joint to parent joint),
/// placed into world space by `model_transform`.
///
/// This is the animation equivalent of a debugger: with the mesh on top it's
/// hard to tell whether a limb is bending wrong or the skin weights are, and
/// this separates the two.
pub fn build_skeleton_lines(
    skeleton: &Skeleton,
    worlds: &[Mat4],
    model_transform: Mat4,
) -> Vec<LineVertex> {
    let mut lines = Vec::new();
    for (index, joint) in skeleton.joints.iter().enumerate() {
        let Some(parent) = joint.parent else { continue };
        // Skip the rig's IK pole targets: they're authoring helpers parked
        // well away from the body (this rig's elbow poles sit ~0.9 behind
        // it), they deform nothing, and drawing them buries the actual
        // skeleton under long lines shooting off into space.
        if joint.name.contains("IK") || skeleton.joints[parent].name.contains("IK") {
            continue;
        }
        let (Some(child_world), Some(parent_world)) = (worlds.get(index), worlds.get(parent))
        else {
            continue;
        };
        let child = model_transform.transform_point3(child_world.transform_point3(Vec3::ZERO));
        let parent = model_transform.transform_point3(parent_world.transform_point3(Vec3::ZERO));
        lines.push(LineVertex {
            position: parent.into(),
            color: BONE_COLOR,
        });
        lines.push(LineVertex {
            position: child.into(),
            color: BONE_COLOR,
        });
    }

    // The source rig hangs each foot off an IK target rather than the shin,
    // so the knee-to-ankle link is missing from the parent chain. Draw it
    // anyway — otherwise the legs read as disconnected in the overlay.
    for side in ["L", "R"] {
        let (Some(shin), Some(foot)) = (
            skeleton.find_by_prefix(&format!("Shin.{side}")),
            skeleton.find_by_prefix(&format!("Foot.{side}")),
        ) else {
            continue;
        };
        let (Some(shin_world), Some(foot_world)) = (worlds.get(shin), worlds.get(foot)) else {
            continue;
        };
        lines.push(LineVertex {
            position: model_transform
                .transform_point3(shin_world.transform_point3(Vec3::ZERO))
                .into(),
            color: BONE_COLOR,
        });
        lines.push(LineVertex {
            position: model_transform
                .transform_point3(foot_world.transform_point3(Vec3::ZERO))
                .into(),
            color: BONE_COLOR,
        });
    }

    lines
}
