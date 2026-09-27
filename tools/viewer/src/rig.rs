use crate::skeleton::{JointPose, Skeleton};
use glam::{Mat4, Quat, Vec2, Vec3};

/// The character's anatomical axes, measured from the skeleton rather than
/// assumed. Guessing "limbs swing about world X" is what made the first
/// version of the walk cycle wrong; every direction here comes from actual
/// bind-pose bone positions, so the same code works for any rig whose bones
/// follow this naming scheme regardless of its export orientation.
#[derive(Clone, Copy, Debug)]
pub struct Basis {
    /// Character's own right-hand direction (hip to hip).
    pub right: Vec3,
    /// Up the spine (pelvis to chest), orthogonalized against `right`.
    pub up: Vec3,
    /// The way the character faces (ankle to toes, flattened).
    pub forward: Vec3,
}

impl Basis {
    fn measure(worlds: &[Mat4], skeleton: &Skeleton) -> Self {
        let at = |name: &str| -> Option<Vec3> {
            skeleton
                .find_by_prefix(name)
                .map(|i| worlds[i].transform_point3(Vec3::ZERO))
        };

        let right = match (at("Hip.R"), at("Hip.L")) {
            (Some(r), Some(l)) => (r - l).normalize_or(Vec3::NEG_X),
            _ => Vec3::NEG_X,
        };
        // Up comes from the standing leg (hip above ankle), not the spine:
        // the spine leans forward a few degrees in the bind pose, and using
        // that as "up" tilts the whole frame — which then disagrees with the
        // ground plane the feet are placed against.
        let mut up = match (at("Hip.L"), at("Foot.L")) {
            (Some(hip), Some(ankle)) => (hip - ankle).normalize_or(Vec3::Y),
            _ => Vec3::Y,
        };
        // Gram-Schmidt: keep `up` perpendicular to `right` so the three axes
        // form a clean orthonormal frame.
        up = (up - right * up.dot(right)).normalize_or(Vec3::Y);

        let forward = match (at("Toes.L"), at("Foot.L")) {
            (Some(t), Some(f)) => {
                let raw = t - f;
                // Toes sit below the ankle as well as in front of it; drop the
                // vertical part so "forward" is purely horizontal.
                (raw - up * raw.dot(up)).normalize_or(Vec3::Z)
            }
            _ => Vec3::Z,
        };

        Self { right, up, forward }
    }

    /// Sign such that `Quat::from_axis_angle(right, sign * angle)` swings a
    /// downward-pointing limb *forward* for a positive angle. Derived by
    /// testing the rotation rather than assumed from handedness.
    fn forward_swing_sign(&self) -> f32 {
        let down = -self.up;
        let rotated = Quat::from_axis_angle(self.right, 0.1) * down;
        if (rotated - down).dot(self.forward) > 0.0 {
            1.0
        } else {
            -1.0
        }
    }
}

/// One leg's joints. The source rig chains `Pelvis -> Hip -> Shin` for the
/// upper leg but parents `Foot -> LegIK -> root`, so the foot is *not*
/// inherited from the shin and has to be placed explicitly — which is
/// exactly why this viewer drives the legs with IK rather than FK.
#[derive(Clone, Copy, Debug)]
pub struct LegRig {
    pub hip: usize,
    pub shin: usize,
    pub foot: Option<usize>,
    /// Bind-pose world positions, the reference the pose is built against.
    pub hip_bind: Vec3,
    pub ankle_bind: Vec3,
    pub thigh_length: f32,
    pub shin_length: f32,
    /// Bind directions, used with `Quat::from_rotation_arc` to aim the limb.
    pub thigh_bind_dir: Vec3,
    pub shin_bind_dir: Vec3,
    /// Toe bone, which stays flat on the floor while the foot rolls over it.
    pub toes: Option<usize>,
    /// Toe joint and heel relative to the bind ankle, as (forward, up): the
    /// points the foot rolls over at push-off and at heel strike.
    pub ball: Vec2,
    pub heel: Vec2,
}

#[derive(Clone, Copy, Debug)]
pub struct ArmRig {
    pub upper: Option<usize>,
    pub fore: Option<usize>,
    pub hand: Option<usize>,
    /// Bind-pose world positions of the shoulder, elbow and wrist joints,
    /// and of the middle fingertip's last joint, which sets which way the
    /// relaxed hand points.
    pub shoulder_bind: Vec3,
    pub elbow_bind: Vec3,
    pub wrist_bind: Vec3,
    pub fingertip_bind: Vec3,
}

/// Everything `pose.rs` needs to animate a character: resolved joint
/// indices, measured limb lengths, and the anatomical frame — all computed
/// once when the character loads.
pub struct Rig {
    pub basis: Basis,
    /// `+1` or `-1`; multiply a flexion angle by this to swing forward.
    pub swing_sign: f32,
    pub pelvis: Option<usize>,
    /// Bind-pose world position of the pelvis, the pivot the hips swing about.
    pub pelvis_bind: Vec3,
    /// Belly joint between pelvis and chest, so a twist can spread along
    /// the spine rather than hinge at the chest.
    pub spine: Option<usize>,
    pub chest: Option<usize>,
    /// Bind-pose world positions of the belly and chest joints, for
    /// working out where the shoulders end up (see `Frame::shoulder`). A
    /// missing joint sits on its parent.
    pub spine_bind: Vec3,
    pub chest_bind: Vec3,
    pub neck: Option<usize>,
    pub head: Option<usize>,
    /// `[left, right]`.
    pub legs: [Option<LegRig>; 2],
    pub arms: [ArmRig; 2],
    pub joint_count: usize,
    /// Where the ground sits in character space (the mesh's lowest point).
    pub ground_y: f32,
    /// Vertical gap between the ankle joint and the sole, so a foot placed
    /// by IK rests *on* the ground instead of sinking to its ankle.
    pub ankle_to_sole: f32,
}

impl Rig {
    /// Binds against a skeleton, measuring everything from its bind pose.
    /// `ground_y` is the character's lowest mesh vertex (its soles).
    pub fn bind(skeleton: &Skeleton, ground_y: f32) -> Self {
        let worlds = skeleton.bind_world_transforms();
        let basis = Basis::measure(&worlds, skeleton);
        let index = |name: &str| skeleton.find_by_prefix(name);
        let at = |i: usize| worlds[i].transform_point3(Vec3::ZERO);

        let leg = |side: &str| -> Option<LegRig> {
            let hip = index(&format!("Hip.{side}"))?;
            let shin = index(&format!("Shin.{side}"))?;
            let foot = index(&format!("Foot.{side}"));
            let hip_bind = at(hip);
            let knee_bind = at(shin);
            let ankle_bind = foot.map(at).unwrap_or(knee_bind);
            let toes = index(&format!("Toes.{side}"));
            // The heel isn't a joint, so place it from typical foot
            // proportions: the ankle sits about 40% of the toe-joint
            // distance in front of the heel, a little above the sole.
            let leg_length = (knee_bind - hip_bind).length() + (ankle_bind - knee_bind).length();
            let ball = toes
                .map(|t| {
                    let d = at(t) - ankle_bind;
                    Vec2::new(d.dot(basis.forward), d.dot(basis.up))
                })
                .unwrap_or(Vec2::new(0.17, -0.08) * leg_length);
            Some(LegRig {
                toes,
                ball,
                heel: Vec2::new(-0.4 * ball.x, 1.3 * ball.y),
                hip,
                shin,
                foot,
                hip_bind,
                ankle_bind,
                thigh_length: (knee_bind - hip_bind).length(),
                shin_length: (ankle_bind - knee_bind).length(),
                thigh_bind_dir: (knee_bind - hip_bind).normalize_or(-basis.up),
                shin_bind_dir: (ankle_bind - knee_bind).normalize_or(-basis.up),
            })
        };

        let pelvis = index("Pelvis");
        let pelvis_bind = pelvis.map(at).unwrap_or(Vec3::ZERO);
        let spine_bind = index("Belly").map(at).unwrap_or(pelvis_bind);
        let chest_bind = index("Chest").map(at).unwrap_or(spine_bind);

        let arm = |side: &str| {
            let upper = index(&format!("UpperArm.{side}"));
            let fore = index(&format!("Forearm.{side}"));
            let hand = index(&format!("Palm.{side}"));
            let shoulder_bind = upper.map(at).unwrap_or(chest_bind);
            let elbow_bind = fore.map(at).unwrap_or(shoulder_bind);
            let wrist_bind = hand.map(at).unwrap_or(elbow_bind);
            ArmRig {
                upper,
                fore,
                hand,
                shoulder_bind,
                elbow_bind,
                wrist_bind,
                fingertip_bind: index(&format!("Middle3.{side}"))
                    .map(at)
                    .unwrap_or(wrist_bind + (wrist_bind - elbow_bind) * 0.4),
            }
        };

        let ankle_to_sole = legs_ankle_height(&worlds, skeleton, basis).unwrap_or(0.1) - ground_y;

        Self {
            basis,
            swing_sign: basis.forward_swing_sign(),
            pelvis,
            pelvis_bind,
            spine: index("Belly"),
            chest: index("Chest"),
            spine_bind,
            chest_bind,
            neck: index("Neck"),
            head: index("Head"),
            legs: [leg("L"), leg("R")],
            arms: [arm("L"), arm("R")],
            joint_count: skeleton.joints.len(),
            ground_y,
            ankle_to_sole,
        }
    }

    pub fn new_pose(&self) -> Vec<JointPose> {
        vec![JointPose::default(); self.joint_count]
    }

    /// Rotation that swings a *downward-hanging* limb (leg, arm) by `angle`
    /// radians in the sagittal plane — positive swings it forward.
    pub fn swing(&self, angle: f32) -> Quat {
        Quat::from_axis_angle(self.basis.right, self.swing_sign * angle)
    }

    /// Rotation that tips an *upward-pointing* part (spine, head) forward by
    /// `angle` radians.
    ///
    /// This is the opposite sense to [`Self::swing`]: the same rotation that
    /// carries a hanging leg forward tips a standing torso backward, so the
    /// two need separate signs rather than one shared helper.
    pub fn lean(&self, angle: f32) -> Quat {
        Quat::from_axis_angle(self.basis.right, -self.swing_sign * angle)
    }

    /// Which way a knee bends for a leg reaching `to_ankle` from its hip.
    ///
    /// Forward, for a leg hanging anywhere near straight down. But forward
    /// is no hint at all once the leg itself points forward — sitting with
    /// the legs out in front — and the knee would fall to whichever side
    /// rounding favours. So past 40° forward of vertical the pole turns up
    /// with the leg, reaching square to it at 75°, where the knee then
    /// bends up toward the sky.
    fn knee_pole(&self, to_ankle: Vec3) -> Vec3 {
        let Basis { up, forward, .. } = self.basis;
        let angle = to_ankle.dot(forward).atan2(-to_ankle.dot(up)).max(0.0);
        let (low, high) = (40f32.to_radians(), 75f32.to_radians());
        let t = ((angle - low) / (high - low)).clamp(0.0, 1.0);
        let turn = angle * t * t * (3.0 - 2.0 * t);
        forward * turn.cos() + up * turn.sin()
    }

    /// Total reach of a leg, hip to ankle.
    pub fn leg_length(&self) -> f32 {
        self.legs[0]
            .map(|l| l.thigh_length + l.shin_length)
            .unwrap_or(1.0)
    }

    /// Poses one leg so its ankle lands exactly on `ankle_target`, given the
    /// hip has been displaced by `root_offset` and the pelvis it hangs from
    /// turned by `pelvis_rotation`.
    ///
    /// Solves the hip and knee analytically (law of cosines) instead of
    /// approximating the motion with a sine wave, so the foot never floats,
    /// sinks, or slides, and the knee always bends the right way.
    pub fn solve_leg(
        &self,
        pose: &mut [JointPose],
        side: usize,
        ankle_target: Vec3,
        root_offset: Vec3,
        pelvis_rotation: Quat,
        foot_rotation: Quat,
    ) {
        let Some(leg) = self.legs[side] else {
            return;
        };

        let hip = leg.hip_bind + root_offset;
        let (thigh_dir, shin_dir) = solve_two_bone(
            hip,
            ankle_target,
            leg.thigh_length,
            leg.shin_length,
            self.knee_pole(ankle_target - hip),
        );

        // Aim the thigh, then aim the shin *after* inheriting that rotation.
        // Both already carry the pelvis's rotation (the hip is its child), so
        // aim from where that leaves them rather than from bind.
        let thigh_now = pelvis_rotation * leg.thigh_bind_dir;
        let hip_rotation = Quat::from_rotation_arc(thigh_now, thigh_dir);
        let inherited_shin_dir = hip_rotation * pelvis_rotation * leg.shin_bind_dir;
        let shin_rotation = Quat::from_rotation_arc(inherited_shin_dir, shin_dir);

        pose[leg.hip].rotation = hip_rotation;
        pose[leg.shin].rotation = shin_rotation;

        // The foot hangs off an IK target bone parented to the root, so it
        // inherits none of the above — place it directly at the ankle.
        if let Some(foot) = leg.foot {
            pose[foot].rotation = foot_rotation;
            pose[foot].translation = ankle_target - leg.ankle_bind;
        }
    }
}

fn legs_ankle_height(worlds: &[Mat4], skeleton: &Skeleton, basis: Basis) -> Option<f32> {
    let foot = skeleton.find_by_prefix("Foot.L")?;
    Some(worlds[foot].transform_point3(Vec3::ZERO).dot(basis.up))
}

/// Analytic two-bone IK (law of cosines). Returns unit directions for the
/// upper and lower bone that place the chain's tip on `target`, with the
/// joint bending toward `pole`.
fn solve_two_bone(root: Vec3, target: Vec3, upper: f32, lower: f32, pole: Vec3) -> (Vec3, Vec3) {
    let to_target = target - root;
    let reach = to_target.length();
    // Clamp into the range the two bones can actually span, leaving a sliver
    // of slack so a fully-extended limb keeps a natural micro-bend rather
    // than snapping to a straight line (and dividing by zero below).
    let clamped = reach.clamp((upper - lower).abs() + 1e-3, upper + lower - 1e-3);
    let direction = to_target.normalize_or(-Vec3::Y);

    // Angle between the root->target line and the upper bone.
    let cos_angle = ((upper * upper + clamped * clamped - lower * lower) / (2.0 * upper * clamped))
        .clamp(-1.0, 1.0);
    let angle = cos_angle.acos();

    // Rotating about `direction x pole` by +angle tips the bone toward
    // `pole`, because (dir x pole) x dir is pole's component perpendicular
    // to dir — so the knee/elbow always bends the intended way.
    let axis = direction.cross(pole);
    let upper_dir = if axis.length_squared() > 1e-8 {
        Quat::from_axis_angle(axis.normalize(), angle) * direction
    } else {
        direction
    };

    let joint = root + upper_dir * upper;
    let lower_dir = (target - joint).normalize_or(upper_dir);
    (upper_dir, lower_dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_bone_ik_reaches_targets_within_range() {
        let root = Vec3::new(0.0, 1.0, 0.0);
        let (upper, lower) = (0.5, 0.45);
        for target in [
            Vec3::new(0.0, 0.1, 0.0),
            Vec3::new(0.0, 0.3, 0.3),
            Vec3::new(0.0, 0.5, -0.2),
        ] {
            let (upper_dir, lower_dir) = solve_two_bone(root, target, upper, lower, Vec3::Z);
            let tip = root + upper_dir * upper + lower_dir * lower;
            assert!(
                (tip - target).length() < 1e-3,
                "IK missed target {target:?}, landed at {tip:?}"
            );
        }
    }

    #[test]
    fn two_bone_ik_clamps_unreachable_targets_without_exploding() {
        let root = Vec3::new(0.0, 1.0, 0.0);
        let far = Vec3::new(0.0, -5.0, 0.0);
        let (upper_dir, lower_dir) = solve_two_bone(root, far, 0.5, 0.45, Vec3::Z);
        assert!(upper_dir.is_finite() && lower_dir.is_finite());
        // Fully extended: both bones point the same way, straight at the target.
        assert!(upper_dir.dot(lower_dir) > 0.99);
    }

    #[test]
    fn two_bone_ik_bends_toward_the_pole() {
        let root = Vec3::new(0.0, 1.0, 0.0);
        let target = Vec3::new(0.0, 0.3, 0.0);
        let pole = Vec3::Z;
        let (upper_dir, _) = solve_two_bone(root, target, 0.5, 0.45, pole);
        let knee = root + upper_dir * 0.5;
        assert!(
            knee.z > 0.0,
            "knee should bend toward +Z pole, got {knee:?}"
        );
    }
}
