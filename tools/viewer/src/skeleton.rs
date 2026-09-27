use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;

/// One bone of a skeleton, in the character's own local space. The source
/// glTF wraps each character in a chain of wrapper/armature nodes (axis
/// correction, a per-character world offset); those are deliberately not
/// represented here — `load_skeleton` roots the hierarchy at the skin's own
/// root joint, so a `Skeleton` is self-contained and can be placed anywhere
/// by the caller (see `main.rs`'s root-motion transform), matching how the
/// earlier static body mesh worked.
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub local_translation: Vec3,
    pub local_rotation: Quat,
    pub local_scale: Vec3,
    pub inverse_bind_matrix: Mat4,
}

/// A posed skeleton: the joints in the same order as the glTF skin's
/// `joints` array, which is also the indexing the mesh's `JOINTS_0` vertex
/// attribute uses — so `Skeleton::skinning_matrices()`'s output can be
/// uploaded to the GPU and indexed directly by the vertex shader.
pub struct Skeleton {
    pub joints: Vec<Joint>,
}

/// How one joint deviates from its bind pose, expressed in world space
/// (see `Skeleton::world_transforms`).
///
/// Rotation alone can't express everything this rig needs: the source
/// armature parents the feet to IK target bones hanging off the root
/// rather than FK-chaining them to the shins, so the feet have to be
/// *placed* rather than inherited — hence the translation term.
#[derive(Clone, Copy, Debug)]
pub struct JointPose {
    /// World-space rotation applied about the joint's own posed position.
    pub rotation: Quat,
    /// World-space translation applied after the parent chain.
    pub translation: Vec3,
}

impl Default for JointPose {
    fn default() -> Self {
        Self {
            rotation: Quat::IDENTITY,
            translation: Vec3::ZERO,
        }
    }
}

impl JointPose {
    pub fn is_identity(&self) -> bool {
        self.rotation == Quat::IDENTITY && self.translation == Vec3::ZERO
    }
}

impl Skeleton {
    /// Index of the first joint whose name matches `prefix` once the
    /// source file's `_<nodeId>` suffix is stripped (e.g. `"Chest_40"` and
    /// `"Chest_101"` — the male and female rigs' own copies of the same
    /// bone — both match prefix `"Chest"`). That's what lets `pose.rs`
    /// drive either skeleton with the same bone names.
    pub fn find_by_prefix(&self, prefix: &str) -> Option<usize> {
        self.joints
            .iter()
            .position(|j| j.name.rsplit_once('_').map(|(name, _id)| name) == Some(prefix))
    }

    /// World-space (character-local-space, see module docs) matrix of every
    /// joint, with `pose[i]` applied on top of joint `i`'s inherited bind
    /// transform.
    ///
    /// The pose deltas are *world-space*: "rotate this joint (and everything
    /// below it) this much about a world axis, and shift it this far", rather
    /// than "in the bone's own, arbitrarily-rolled local axes". That's what
    /// lets `rig.rs` aim a limb with `Quat::from_rotation_arc` between two
    /// measured world directions, without needing to reverse-engineer each
    /// bone's individual bind-rotation convention from the source rig.
    pub fn world_transforms(&self, pose: &[JointPose]) -> Vec<Mat4> {
        let mut worlds = vec![Mat4::IDENTITY; self.joints.len()];
        for i in 0..self.joints.len() {
            let joint = &self.joints[i];
            let parent_world = match joint.parent {
                Some(parent) => {
                    debug_assert!(parent < i, "expected joints ordered parent-before-child");
                    worlds[parent]
                }
                None => Mat4::IDENTITY,
            };
            let bind_local = Mat4::from_scale_rotation_translation(
                joint.local_scale,
                joint.local_rotation,
                joint.local_translation,
            );
            let bind_world = parent_world * bind_local;

            worlds[i] = match pose.get(i) {
                Some(delta) if !delta.is_identity() => {
                    let (scale, rotation, translation) = bind_world.to_scale_rotation_translation();
                    Mat4::from_scale_rotation_translation(
                        scale,
                        delta.rotation * rotation,
                        translation + delta.translation,
                    )
                }
                _ => bind_world,
            };
        }
        worlds
    }

    /// Bind-pose world transforms (no pose applied).
    pub fn bind_world_transforms(&self) -> Vec<Mat4> {
        self.world_transforms(&[])
    }

    /// Per-joint skinning matrix (`jointWorld * inverseBindMatrix`) ready to
    /// upload to the GPU for linear blend skinning.
    pub fn skinning_matrices_from_worlds(&self, worlds: &[Mat4]) -> Vec<Mat4> {
        worlds
            .iter()
            .zip(&self.joints)
            .map(|(world, joint)| *world * joint.inverse_bind_matrix)
            .collect()
    }
}

/// Builds a `Skeleton` from one glTF skin. Parent/child relationships are
/// derived from the node graph's `children` arrays, restricted to nodes
/// that are themselves part of this skin (a source rig can include non-deform
/// helper bones like IK targets — they still load as inert joints, they're
/// just never targeted by `pose.rs`).
pub fn load_skeleton(skin: &gltf::Skin, buffers: &[gltf::buffer::Data]) -> Skeleton {
    let joint_nodes: Vec<gltf::Node> = skin.joints().collect();
    let node_index_to_joint_index: HashMap<usize, usize> = joint_nodes
        .iter()
        .enumerate()
        .map(|(i, node)| (node.index(), i))
        .collect();

    let reader = skin.reader(|buffer| Some(&buffers[buffer.index()]));
    let inverse_bind_matrices: Vec<Mat4> = match reader.read_inverse_bind_matrices() {
        Some(iter) => iter.map(|m| Mat4::from_cols_array_2d(&m)).collect(),
        None => vec![Mat4::IDENTITY; joint_nodes.len()],
    };

    let mut parents: Vec<Option<usize>> = vec![None; joint_nodes.len()];
    for (parent_index, node) in joint_nodes.iter().enumerate() {
        for child in node.children() {
            if let Some(&child_index) = node_index_to_joint_index.get(&child.index()) {
                parents[child_index] = Some(parent_index);
            }
        }
    }

    let joints = joint_nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let (translation, rotation, scale) = node.transform().decomposed();
            Joint {
                name: node.name().unwrap_or_default().to_string(),
                parent: parents[i],
                local_translation: Vec3::from(translation),
                local_rotation: Quat::from_array(rotation),
                local_scale: Vec3::from(scale),
                inverse_bind_matrix: inverse_bind_matrices
                    .get(i)
                    .copied()
                    .unwrap_or(Mat4::IDENTITY),
            }
        })
        .collect();

    Skeleton { joints }
}
