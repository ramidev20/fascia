use crate::animation::AnimationClip;
use crate::rig::{LegRig, Rig};
use crate::skeleton::JointPose;
use glam::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_1_SQRT_2, TAU};

/// Values at the seven key poses of one leg's cycle: contact, loading
/// response, heel-off, toe-off, then early, mid and late swing. Keys sit at
/// fixed fractions of stance and of swing (see `key_times`) rather than at
/// fixed phases, so every clip shares one layout and `Gait::lerp` can blend
/// them key by key even when the clips' duty factors differ.
type Keys = [f32; 7];

/// Tunables describing one gait. Lengths are fractions of the character's
/// own leg length, so the same numbers work for either figure and at any
/// display scale.
#[derive(Clone, Copy, Debug)]
pub struct Gait {
    /// Loop length in seconds at `speed = 1.0`.
    pub period: f32,
    /// Distance the body travels over a foot while it's planted.
    stride: f32,
    /// Where in that distance the foot lands: 0.5 lands as far ahead of the
    /// hip as it leaves behind; lower lands closer under the body.
    land: f32,
    /// How much of the floor's speed the foot has matched by touchdown:
    /// 1.0 paws back onto the floor without a scuff; runners land with the
    /// foot still travelling forward a little and the knee bent, rather
    /// than reaching out on a locked leg.
    paw: f32,
    /// Fraction of the cycle a foot spends on the ground. Above 0.5 both
    /// feet overlap on the ground (walking); below it there's a flight
    /// phase (running).
    duty: f32,
    /// Foot angle to the floor, radians, positive toes-up. The foot rolls
    /// over its heel or toe joint to get there (see `roll_offset`).
    pitch: Keys,
    /// Extra ankle height on top of that roll, for swing clearance.
    lift: Keys,
    /// How far the hip sinks while this leg bears weight: the knee bend
    /// that soaks up each landing instead of a locked, stilt-like leg.
    flex: Keys,
    /// How far each foot tracks in toward the midline, as a fraction of
    /// the bind stance width.
    narrow: f32,
    /// Shoulder swing amplitude, radians.
    arm_swing: f32,
    /// Centre of the shoulder swing, radians forward of hanging.
    arm_offset: f32,
    /// Baseline elbow flexion, radians.
    elbow: f32,
    /// Extra elbow flexion as the arm swings forward, radians.
    elbow_drive: f32,
    /// Forward lean of the torso, radians.
    lean: f32,
    /// Torso nod after each landing, radians.
    bob: f32,
    /// How straight the stance leg is allowed to get (1.0 = locked out).
    max_extension: f32,
    /// Constant crouch, as a fraction of leg length.
    crouch: f32,
    /// How far the hips drop from the top of each flight arc toward the
    /// next landing, as a fraction of leg length: a run's hops between
    /// steps, instead of the hips gliding level through the air.
    bounce: f32,
    /// Pelvis transverse rotation amplitude, radians.
    pelvis_yaw: f32,
    /// Pelvis drop toward the unsupported side, radians.
    pelvis_list: f32,
    /// Constant forward pelvic tilt, radians.
    pelvis_tilt: f32,
    /// Sideways weight shift, as a fraction of leg length.
    sway: f32,
    /// Weight of the idle breathing layer (1.0 = fully breathing).
    breathe: f32,
}

impl Gait {
    /// The key tracks follow the shape of gait-lab averages. A walk lands on
    /// the heel with the foot ~20° toes-up, is flat by a fifth of stance,
    /// lifts the heel from mid-stance and leaves the ground rolled ~50° onto
    /// the toes; the knee flexes ~20° taking the landing, ~40° at toe-off
    /// and ~60° early in swing, while the toes barely clear the floor
    /// mid-swing. A run lands nearer the midfoot and closer under the body,
    /// sinks ~45° into the knee at mid-stance, kicks the heel up behind and
    /// folds the swing knee past 90°.
    ///
    /// `None` for the clips that aren't gaits at all (see `action.rs`).
    pub fn for_clip(clip: AnimationClip) -> Option<Self> {
        let period = clip.duration();
        Some(match clip {
            AnimationClip::Idle => Self {
                period,
                stride: 0.0,
                land: 0.5,
                paw: 1.0,
                // Same as Walk so the key layout holds still while a walk
                // blends in; with no stride it has no visible effect.
                duty: 0.62,
                pitch: [0.0; 7],
                lift: [0.0; 7],
                flex: [0.0; 7],
                narrow: 0.0,
                arm_swing: 0.0,
                arm_offset: 0.0,
                // The bind pose already bends the elbow ~30°; relax it.
                elbow: -0.12,
                elbow_drive: 0.0,
                lean: 0.0,
                bob: 0.0,
                // The bind pose stands with the legs exactly straight, so
                // anything much below 1.0 reads as a permanent crouch.
                max_extension: 0.998,
                crouch: 0.0,
                bounce: 0.0,
                pelvis_yaw: 0.0,
                pelvis_list: 0.0,
                pelvis_tilt: 0.0,
                sway: 0.004,
                breathe: 1.0,
            },
            AnimationClip::Walk => Self {
                period,
                stride: 0.85,
                land: 0.46,
                paw: 1.0,
                duty: 0.62,
                // The heel keeps rising through toe-off into early swing.
                pitch: [0.35, 0.0, 0.0, -0.7, -0.8, -0.12, 0.15],
                lift: [0.0, 0.0, 0.0, 0.0, 0.08, 0.025, 0.02],
                // The trailing knee starts folding before the foot leaves
                // the floor, which is what lowers the hips gradually into
                // the next step rather than dropping them at touchdown.
                flex: [0.004, 0.008, 0.0, 0.08, 0.0, 0.0, 0.0],
                narrow: 0.25,
                arm_swing: 0.30,
                arm_offset: 0.03,
                elbow: -0.15,
                elbow_drive: 0.4,
                lean: 0.04,
                bob: 0.02,
                max_extension: 0.997,
                crouch: 0.0,
                bounce: 0.0,
                pelvis_yaw: 0.08,
                pelvis_list: 0.06,
                pelvis_tilt: 0.03,
                sway: 0.025,
                breathe: 0.0,
            },
            AnimationClip::Run => Self {
                period,
                stride: 0.9,
                land: 0.3,
                paw: 0.3,
                duty: 0.36,
                pitch: [0.12, 0.0, 0.0, -1.0, -1.15, -0.45, 0.05],
                lift: [0.0, 0.0, 0.0, 0.0, 0.25, 0.22, 0.08],
                // Light: the hop (`bounce`) sets the stance sink; this only
                // keeps the knee soft through landing.
                flex: [0.0, 0.04, 0.03, 0.0, 0.0, 0.0, 0.0],
                narrow: 0.45,
                arm_swing: 0.55,
                arm_offset: -0.05,
                // Runners hold the elbow near a right angle.
                elbow: 0.75,
                elbow_drive: 0.45,
                lean: 0.12,
                bob: 0.04,
                max_extension: 0.99,
                crouch: 0.03,
                bounce: 0.08,
                pelvis_yaw: 0.10,
                pelvis_list: 0.07,
                pelvis_tilt: 0.10,
                sway: 0.012,
                breathe: 0.0,
            },
            // A chase: quicker steps, shorter ground contact and a longer
            // flight than the run, the heel folding right up under the seat
            // and the knee driven high in front. The arms pump like a
            // sprinter's — elbows held near a right angle, hands from the hip
            // to chin height — and the whole body leans into it.
            AnimationClip::Sprint => Self {
                period,
                stride: 0.95,
                land: 0.3,
                paw: 0.45,
                duty: 0.3,
                // Lands on the forefoot, heel just clear of the floor.
                pitch: [-0.1, 0.0, 0.0, -1.1, -1.3, -0.5, 0.0],
                lift: [0.0, 0.0, 0.0, 0.0, 0.36, 0.36, 0.1],
                flex: [0.0, 0.05, 0.03, 0.0, 0.0, 0.0, 0.0],
                narrow: 0.5,
                arm_swing: 0.95,
                arm_offset: 0.12,
                elbow: 0.9,
                elbow_drive: 0.6,
                lean: 0.2,
                bob: 0.05,
                max_extension: 0.99,
                crouch: 0.05,
                bounce: 0.07,
                pelvis_yaw: 0.12,
                pelvis_list: 0.06,
                pelvis_tilt: 0.14,
                sway: 0.01,
                breathe: 0.0,
            },
            // A sneak: slow, deliberate steps on deeply bent knees, the feet
            // set wider for balance, torso hunched forward over them and the
            // hands held up in front. Hip height still falls out of leg reach
            // like the walk, just capped far lower (`max_extension`), so the
            // hips keep a walk's rise and fall instead of gliding level.
            AnimationClip::CrouchWalk => Self {
                period,
                stride: 0.55,
                land: 0.45,
                paw: 1.0,
                duty: 0.66,
                pitch: [0.2, 0.0, 0.0, -0.45, -0.5, -0.1, 0.12],
                lift: [0.0, 0.0, 0.0, 0.0, 0.09, 0.07, 0.03],
                flex: [0.0, 0.015, 0.0, 0.03, 0.0, 0.0, 0.0],
                narrow: 0.0,
                arm_swing: 0.18,
                arm_offset: 0.3,
                elbow: 0.8,
                elbow_drive: 0.15,
                lean: 0.38,
                bob: 0.015,
                max_extension: 0.8,
                crouch: 0.0,
                bounce: 0.0,
                pelvis_yaw: 0.07,
                pelvis_list: 0.03,
                pelvis_tilt: 0.3,
                sway: 0.035,
                breathe: 0.0,
            },
            AnimationClip::Jump | AnimationClip::Fall | AnimationClip::Pushed => return None,
        })
    }

    /// How fast the floor runs back under a planted foot at normal cadence,
    /// in leg lengths per second: the speed the gait would travel at with
    /// root motion.
    /// Fraction of the cycle a foot spends on the ground.
    pub fn duty(&self) -> f32 {
        self.duty
    }

    pub fn floor_speed(&self) -> f32 {
        self.stride / (self.duty * self.period).max(1e-3)
    }

    /// Field-wise blend between two gaits, used to cross-fade clips. Every
    /// clip is the same procedural gait with different numbers, so blending
    /// the numbers rather than two finished poses keeps the feet IK-planted
    /// on the floor for the whole transition instead of skating through it.
    pub fn lerp(a: &Self, b: &Self, t: f32) -> Self {
        let mix = |x: f32, y: f32| lerp(x, y, t);
        let keys = |x: &Keys, y: &Keys| -> Keys { std::array::from_fn(|i| mix(x[i], y[i])) };
        Self {
            period: mix(a.period, b.period),
            stride: mix(a.stride, b.stride),
            land: mix(a.land, b.land),
            paw: mix(a.paw, b.paw),
            duty: mix(a.duty, b.duty),
            pitch: keys(&a.pitch, &b.pitch),
            lift: keys(&a.lift, &b.lift),
            flex: keys(&a.flex, &b.flex),
            narrow: mix(a.narrow, b.narrow),
            arm_swing: mix(a.arm_swing, b.arm_swing),
            arm_offset: mix(a.arm_offset, b.arm_offset),
            elbow: mix(a.elbow, b.elbow),
            elbow_drive: mix(a.elbow_drive, b.elbow_drive),
            lean: mix(a.lean, b.lean),
            bob: mix(a.bob, b.bob),
            max_extension: mix(a.max_extension, b.max_extension),
            crouch: mix(a.crouch, b.crouch),
            bounce: mix(a.bounce, b.bounce),
            pelvis_yaw: mix(a.pelvis_yaw, b.pelvis_yaw),
            pelvis_list: mix(a.pelvis_list, b.pelvis_list),
            pelvis_tilt: mix(a.pelvis_tilt, b.pelvis_tilt),
            sway: mix(a.sway, b.sway),
            breathe: mix(a.breathe, b.breathe),
        }
    }
}

/// A whole-body pose in the terms an animator works in — where the pelvis
/// and feet go, and how the torso, head and arms are turned — before
/// `resolve` turns it into joint rotations. Gaits and actions (`action.rs`)
/// both produce one, which is what lets a clip of one kind fade into the
/// other. Lengths are in leg lengths, measured from the bind pose, so a
/// frame means the same thing on either character.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pelvis: Vec3,
    pelvis_rotation: Quat,
    /// Ankle targets, from each ankle's bind position.
    ankles: [Vec3; 2],
    /// World-space turn of each foot, and how far its toes bend back from
    /// it to stay flat on the floor.
    feet: [Quat; 2],
    toes: [f32; 2],
    /// World-space turn of the chest and of the head.
    torso: Quat,
    head: Quat,
    arms: [ArmFrame; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct ArmFrame {
    /// World-space turn of the upper arm.
    pub upper: Quat,
    /// Elbow flexion on top of the bind pose's, radians.
    pub elbow: f32,
    /// Turn of the hand against the forearm, in the forearm's bind frame,
    /// so the hand goes wherever the forearm does.
    pub wrist: Quat,
}

impl ArmFrame {
    /// An arm with the hand bent `wrist` radians the way the elbow bends.
    pub fn new(rig: &Rig, upper: Quat, elbow: f32, wrist: f32) -> Self {
        Self {
            upper,
            elbow,
            wrist: rig.swing(wrist),
        }
    }

    /// World-space turn of the forearm.
    fn fore(&self, rig: &Rig) -> Quat {
        self.upper * rig.swing(self.elbow)
    }
}

impl Frame {
    /// Builds a frame from absolute (model-space) pelvis offset and ankle
    /// targets, normalizing them against the rig.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        rig: &Rig,
        root_offset: Vec3,
        pelvis_rotation: Quat,
        ankles: [Vec3; 2],
        feet: [Quat; 2],
        toes: [f32; 2],
        torso: Quat,
        head: Quat,
        arms: [ArmFrame; 2],
    ) -> Self {
        let leg_length = rig.leg_length();
        Self {
            pelvis: root_offset / leg_length,
            pelvis_rotation,
            ankles: std::array::from_fn(|side| match rig.legs[side] {
                Some(leg) => (ankles[side] - leg.ankle_bind) / leg_length,
                None => Vec3::ZERO,
            }),
            feet,
            toes,
            torso,
            head,
            arms,
        }
    }

    /// How far `self` is from `base`, field by field, as a frame of
    /// differences for `with_offset` to carry.
    ///
    /// Each turn is stored signed for the way it should ease out: the
    /// short way round, except that an arm goes whichever way keeps it
    /// lower. Arms can end up nearly opposite (thrown overhead, swung back),
    /// where the short way is as likely to wheel over the head as to drop
    /// down in front, which is the way a person would bring it.
    pub fn offset_from(&self, base: &Self, rig: &Rig) -> Self {
        let turn = |a: Quat, b: Quat| {
            let d = a * b.inverse();
            if d.w < 0.0 {
                -d
            } else {
                d
            }
        };
        let down = -rig.basis.up;
        let arm = |a: &ArmFrame, b: &ArmFrame| {
            let short = turn(a.upper, b.upper);
            // How low the arm hangs halfway along each way round; only a
            // turn of over 90° has a long way worth weighing.
            let low = |d: Quat| (unwind(d, 0.5) * b.upper * down).dot(down);
            let upper = if short.w < FRAC_1_SQRT_2 && low(-short) > low(short) {
                -short
            } else {
                short
            };
            ArmFrame {
                upper,
                elbow: a.elbow - b.elbow,
                wrist: turn(a.wrist, b.wrist),
            }
        };
        Self {
            pelvis: self.pelvis - base.pelvis,
            pelvis_rotation: turn(self.pelvis_rotation, base.pelvis_rotation),
            ankles: std::array::from_fn(|i| self.ankles[i] - base.ankles[i]),
            feet: std::array::from_fn(|i| turn(self.feet[i], base.feet[i])),
            toes: std::array::from_fn(|i| self.toes[i] - base.toes[i]),
            torso: turn(self.torso, base.torso),
            head: turn(self.head, base.head),
            arms: std::array::from_fn(|i| arm(&self.arms[i], &base.arms[i])),
        }
    }

    /// This frame carrying `offset` (from `offset_from`), eased out by
    /// `fade`: all of it at 0, none at 1. Fading a clip in this way keeps
    /// its own motion from the first frame, and each turn eases out along
    /// one fixed path — where blending toward a pose that keeps moving can
    /// find the short way round flip sides partway, and snap.
    pub fn with_offset(&self, offset: &Self, fade: f32) -> Self {
        let keep = 1.0 - fade;
        let turn = |d: Quat, q: Quat| unwind(d, fade) * q;
        let arm = |d: &ArmFrame, a: &ArmFrame| ArmFrame {
            upper: turn(d.upper, a.upper),
            elbow: a.elbow + d.elbow * keep,
            wrist: turn(d.wrist, a.wrist),
        };
        Self {
            pelvis: self.pelvis + offset.pelvis * keep,
            pelvis_rotation: turn(offset.pelvis_rotation, self.pelvis_rotation),
            ankles: std::array::from_fn(|i| self.ankles[i] + offset.ankles[i] * keep),
            feet: std::array::from_fn(|i| turn(offset.feet[i], self.feet[i])),
            toes: std::array::from_fn(|i| self.toes[i] + offset.toes[i] * keep),
            torso: turn(offset.torso, self.torso),
            head: turn(offset.head, self.head),
            arms: std::array::from_fn(|i| arm(&offset.arms[i], &self.arms[i])),
        }
    }

    /// The joint pose that realizes this frame: legs by IK onto the ankle
    /// targets, everything else by forward kinematics.
    pub fn resolve(&self, rig: &Rig) -> Vec<JointPose> {
        let mut pose = rig.new_pose();
        let leg_length = rig.leg_length();
        let root_offset = self.pelvis * leg_length;
        if let Some(pelvis) = rig.pelvis {
            pose[pelvis].translation = root_offset;
            pose[pelvis].rotation = self.pelvis_rotation;
        }

        // --- legs ---------------------------------------------------------
        for side in 0..2 {
            let Some(leg) = rig.legs[side] else { continue };
            let hip_offset = hip_shift(rig, &leg, self.pelvis_rotation) + root_offset;
            // A foot the hip can't quite reach is drawn in to where the shin
            // ends: the foot hangs off its own IK bone, so an unreachable
            // target would otherwise tear it away from the leg.
            let hip = leg.hip_bind + hip_offset;
            let reach = (leg.thigh_length + leg.shin_length) * 0.999;
            let target = leg.ankle_bind + self.ankles[side] * leg_length;
            let ankle = hip + (target - hip).clamp_length_max(reach);
            rig.solve_leg(
                &mut pose,
                side,
                ankle,
                hip_offset,
                self.pelvis_rotation,
                self.feet[side],
            );
            if let Some(toes) = leg.toes {
                pose[toes].rotation = rig.swing(self.toes[side]);
            }
        }

        // --- spine and head -----------------------------------------------
        // Each turn is shared between two joints so the spine and neck bend
        // along their length instead of hinging at one joint.
        spread(
            &mut pose,
            rig.spine,
            rig.chest,
            self.torso * self.pelvis_rotation.inverse(),
        );
        spread(
            &mut pose,
            rig.neck,
            rig.head,
            self.head * self.torso.inverse(),
        );

        // --- arms -----------------------------------------------------------
        for (side, arm) in self.arms.iter().enumerate() {
            let joints = rig.arms[side];
            if let Some(upper) = joints.upper {
                pose[upper].rotation = arm.upper * self.torso.inverse();
            }
            // The elbow hinges about an axis the upper arm has already turned,
            // so each joint takes its world turn less what it inherits.
            if let Some(fore) = joints.fore {
                pose[fore].rotation = arm.fore(rig) * arm.upper.inverse();
            }
            if let Some(hand) = joints.hand {
                let fore = arm.fore(rig);
                pose[hand].rotation = fore * arm.wrist * fore.inverse();
            }
        }

        pose
    }

    /// Pelvis offset from its bind position, in leg lengths.
    pub(crate) fn pelvis_offset(&self) -> Vec3 {
        self.pelvis
    }

    /// Turns the chest and the head by further world-space rotations, on
    /// top of whatever they're doing. The arms are world-space turns too,
    /// so they keep their direction while the shoulders move under them.
    pub(crate) fn turn_upper_body(&mut self, torso: Quat, head: Quat) {
        self.torso = torso * self.torso;
        self.head = head * self.head;
    }

    /// Drops the pelvis `drop` leg lengths and tips it `tilt` radians
    /// further forward, on top of whatever it's doing. The ankle targets
    /// stay where they are, so planted feet stay planted and the knees take
    /// up the difference; the chest, head and arms are world turns and keep
    /// theirs.
    pub(crate) fn sink(&mut self, rig: &Rig, drop: f32, tilt: f32) {
        self.pelvis -= rig.basis.up * drop;
        self.pelvis_rotation = rig.lean(tilt) * self.pelvis_rotation;
    }

    /// The way the chest faces, its up, and its right, in world space.
    pub(crate) fn chest_axes(&self, rig: &Rig) -> [Vec3; 3] {
        let basis = rig.basis;
        [basis.forward, basis.up, basis.right].map(|axis| self.torso * axis)
    }

    /// Where the hip joint on `side` ends up once this frame is resolved.
    pub(crate) fn hip(&self, rig: &Rig, side: usize) -> Option<Vec3> {
        let leg = rig.legs[side]?;
        Some(
            leg.hip_bind
                + hip_shift(rig, &leg, self.pelvis_rotation)
                + self.pelvis * rig.leg_length(),
        )
    }

    /// Eases the arm on `side` toward `arm` by `weight` (0 leaves it, 1
    /// replaces it): how a gesture takes an arm over from a gait and hands
    /// it back.
    pub(crate) fn blend_arm(&mut self, side: usize, arm: &ArmFrame, weight: f32) {
        let weight = weight.clamp(0.0, 1.0);
        let base = &mut self.arms[side];
        base.upper = base.upper.slerp(arm.upper, weight).normalize();
        base.elbow = lerp(base.elbow, arm.elbow, weight);
        base.wrist = base.wrist.slerp(arm.wrist, weight).normalize();
    }

    /// The arm on `side` reaching its wrist to `target` (model space), with
    /// the elbow toward `pole` and the hand bent `wrist` radians: two-bone
    /// IK for the arms, in this frame's world turns.
    ///
    /// The elbow flexion is found first — the shoulder-to-wrist chord
    /// shortens steadily as the elbow folds, so bisect for the one that
    /// spans the reach (clamped to what the arm can span, short of locking
    /// straight). Then the upper arm turns the least that aims that chord
    /// at the target, and finally rolls about the chord until the elbow
    /// faces the pole. The forearm hinges about the upper arm's own axis,
    /// so it can't bend backwards whatever the target.
    pub(crate) fn reaching_arm(
        &self,
        rig: &Rig,
        side: usize,
        target: Vec3,
        pole: Vec3,
        wrist: f32,
    ) -> ArmFrame {
        let bones = rig.arms[side];
        let upper = bones.elbow_bind - bones.shoulder_bind;
        let fore = bones.wrist_bind - bones.elbow_bind;
        let chord = |elbow: f32| upper + rig.swing(elbow) * fore;

        let shoulder = self.shoulder(rig, side);
        let reach = target - shoulder;
        let (mut straight, mut folded) = (-0.45f32, 2.6f32);
        for _ in 0..24 {
            let mid = 0.5 * (straight + folded);
            if chord(mid).length() > reach.length() {
                straight = mid;
            } else {
                folded = mid;
            }
        }
        let elbow = 0.5 * (straight + folded);
        let Some(direction) = reach.try_normalize() else {
            return self.arms[side];
        };
        let aim = Quat::from_rotation_arc(chord(elbow).normalize(), direction);
        // Roll about the chord so the elbow, wherever the aim left it,
        // faces the pole.
        let flat = |v: Vec3| v - direction * v.dot(direction);
        let (elbow_now, toward) = (flat(aim * upper), flat(pole));
        let roll = if elbow_now.length_squared() > 1e-10 && toward.length_squared() > 1e-10 {
            direction
                .dot(elbow_now.cross(toward))
                .atan2(elbow_now.dot(toward))
        } else {
            0.0
        };
        ArmFrame::new(
            rig,
            Quat::from_axis_angle(direction, roll) * aim,
            elbow,
            wrist,
        )
    }

    /// Where the shoulder joint on `side` ends up once this frame is
    /// resolved: the pelvis, then the spine turn split the way `resolve`
    /// splits it, carry it there.
    pub(crate) fn shoulder(&self, rig: &Rig, side: usize) -> Vec3 {
        let turn = self.torso * self.pelvis_rotation.inverse();
        let belly_turn = match rig.spine {
            Some(_) => Quat::IDENTITY.slerp(turn, 0.5),
            None => Quat::IDENTITY,
        };
        let pelvis = rig.pelvis_bind + self.pelvis * rig.leg_length();
        let belly = pelvis + self.pelvis_rotation * (rig.spine_bind - rig.pelvis_bind);
        let chest = belly + belly_turn * self.pelvis_rotation * (rig.chest_bind - rig.spine_bind);
        chest + self.torso * (rig.arms[side].shoulder_bind - rig.chest_bind)
    }

    /// Pins the wrist on `side` at `height` leg lengths above the floor,
    /// by `weight` (0 leaves the arm as it is), and lays the hand flat: a
    /// hand braced on the ground, however this character is proportioned.
    ///
    /// The wrist keeps its place over the floor and only its height moves.
    /// The elbow opens or closes to span the new reach, and the upper arm
    /// turns the least that aims it there, so the arm keeps its keyed shape.
    /// The hand then rests palm down with the fingers pointing on away from
    /// the shoulder, the arm rolling about its own length to face the palm
    /// that way rather than the wrist wringing round.
    pub fn brace(&mut self, rig: &Rig, side: usize, weight: f32, height: f32) {
        if weight <= 0.0 {
            return;
        }
        let bones = rig.arms[side];
        let upper = bones.elbow_bind - bones.shoulder_bind;
        let fore = bones.wrist_bind - bones.elbow_bind;
        // Shoulder to wrist in the bind frame, for a given elbow flexion.
        let chord = |elbow: f32| upper + rig.swing(elbow) * fore;

        let shoulder = self.shoulder(rig, side);
        let arm = &mut self.arms[side];
        let wrist = shoulder + arm.upper * chord(arm.elbow);
        let up = rig.basis.up;
        let floor = rig.ground_y + height * rig.leg_length();
        let reach = wrist + up * (floor - wrist.dot(up)) * weight - shoulder;

        // The chord shortens steadily as the elbow flexes from straight to
        // fully folded, so bisect for the flexion that spans the reach; one
        // out of range settles at the nearest end. That end stops short of
        // locking the elbow, where the reach barely changes with the angle
        // and the slightest move of the target would whip the forearm round
        // — though never short of the keyed angle itself, so a light brace
        // still leaves the arm as keyed.
        let (mut straight, mut folded) = (arm.elbow.min(-0.3), 2.6f32);
        for _ in 0..24 {
            let mid = 0.5 * (straight + folded);
            if chord(mid).length() > reach.length() {
                straight = mid;
            } else {
                folded = mid;
            }
        }
        arm.elbow = 0.5 * (straight + folded);
        let aimed = arm.upper * chord(arm.elbow);
        arm.upper = Quat::from_rotation_arc(aimed.normalize(), reach.normalize()) * arm.upper;

        // The hand's own frame in the bind pose: out to the fingertips, and
        // out of the palm, which faces in toward the thigh. The fingers
        // are relaxed, so it's the tips, not the knuckles, that come level
        // with the wrist: the hand rests on its heel and fingertips.
        let along = (bones.fingertip_bind - bones.wrist_bind).normalize();
        let inward = rig.pelvis_bind - bones.wrist_bind;
        let palm = (inward - along * inward.dot(along)).normalize();
        // Flat on the floor: palm down, fingers pointing away from the
        // shoulder (straight back if the wrist is right under it).
        let away = reach - up * reach.dot(up);
        let away = away.try_normalize().unwrap_or(-rig.basis.forward);
        let flat = frame_turn([along, palm], [away, -up]);

        // Roll the arm about its length by the share of that turn the
        // forearm can take; the wrist then only has to bend back.
        let axis = reach.normalize();
        let roll = twist_about(flat * arm.fore(rig).inverse(), axis);
        arm.upper = Quat::from_axis_angle(axis, roll * weight) * arm.upper;
        let flat_wrist = arm.fore(rig).inverse() * flat;
        arm.wrist = arm.wrist.slerp(flat_wrist, weight);
    }
}

/// `turn` eased toward no turn at all by `t`, going the way its sign
/// says. `q` and `-q` are the same rotation, but unwind opposite ways
/// round, so unlike `Quat::slerp` this doesn't pick the shorter for you.
fn unwind(turn: Quat, t: f32) -> Quat {
    let cos = turn.w.clamp(-1.0, 1.0);
    let angle = cos.acos();
    let sin = angle.sin();
    if sin < 1e-4 {
        // No turn to speak of (the only near-opposite case, a full spin
        // round, is never chosen by `offset_from`).
        return turn.lerp(Quat::IDENTITY, t).normalize();
    }
    let keep = ((1.0 - t) * angle).sin() / sin;
    let reach = (t * angle).sin() / sin;
    (turn * keep + Quat::IDENTITY * reach).normalize()
}

/// The rotation carrying the orthogonal pair of directions `from` onto the
/// pair `to`.
fn frame_turn(from: [Vec3; 2], to: [Vec3; 2]) -> Quat {
    let basis = |[a, b]: [Vec3; 2]| glam::Mat3::from_cols(a, b, a.cross(b));
    Quat::from_mat3(&(basis(to) * basis(from).transpose())).normalize()
}

/// The angle `rotation` turns about the unit `axis`, ignoring any tilt of
/// the axis itself (the twist half of a swing-twist split).
fn twist_about(rotation: Quat, axis: Vec3) -> f32 {
    // `q` and `-q` are the same rotation but would read a full turn apart,
    // which matters once the angle is scaled; take the short way round.
    let rotation = if rotation.w < 0.0 {
        -rotation
    } else {
        rotation
    };
    let along = rotation.xyz().dot(axis);
    2.0 * along.atan2(rotation.w)
}

/// How far a hip joint moves when the pelvis it hangs from turns by
/// `pelvis_rotation` about its own joint.
pub fn hip_shift(rig: &Rig, leg: &LegRig, pelvis_rotation: Quat) -> Vec3 {
    let arm = leg.hip_bind - rig.pelvis_bind;
    pelvis_rotation * arm - arm
}

/// The whole-body frame for `gait` at `normalized_time` (0..1).
///
/// Legs are solved with IK against ground-anchored foot targets (see
/// `rig.rs`), so feet land exactly on the floor and knees bend correctly by
/// construction; the pelvis, spine, head and arms are layered on top, each
/// phased against the same foot events so the whole body moves as one.
pub fn gait_frame(rig: &Rig, gait: &Gait, normalized_time: f32) -> Frame {
    gait_frame_legs(rig, gait, [gait, gait], normalized_time)
}

/// `gait_frame` with each leg's footwork taken from its own gait in `legs`,
/// while the body (pelvis, torso, arms) follows `gait`. Changing gait this
/// way lets a planted foot keep the stride it landed with — blending a
/// planted foot's stride would drag it across the floor — and pick up the
/// new one only as it swings.
pub fn gait_frame_legs(rig: &Rig, gait: &Gait, legs: [&Gait; 2], normalized_time: f32) -> Frame {
    let basis = rig.basis;
    let leg_length = rig.leg_length();
    let phase = normalized_time.rem_euclid(1.0);
    // Cosines peaking at a given phase, once or twice per cycle.
    let wave = |at: f32| (TAU * (phase - at)).cos();
    let twice = |at: f32| (2.0 * TAU * (phase - at)).cos();
    let sole_y = rig.ground_y + rig.ankle_to_sole;
    let mid_stance = gait.duty * 0.5;

    // --- pelvis orientation -----------------------------------------------
    // The pelvis turns to carry each hip forward into its step (peaking at
    // that foot's heel strike), drops on the unsupported side early in
    // single support, and tips forward more the faster the gait. Senses are
    // measured from the rig, like `Rig::swing`: positive `yaw` brings the
    // left hip forward, positive `list` drops the right hip.
    let yaw = sense(basis.up, -basis.right, basis.forward) * gait.pelvis_yaw * wave(0.0);
    let list =
        sense(basis.forward, basis.right, -basis.up) * gait.pelvis_list * wave(mid_stance - 0.1);
    let pelvis_rotation = Quat::from_axis_angle(basis.up, yaw)
        * Quat::from_axis_angle(basis.forward, list)
        * rig.lean(gait.pelvis_tilt);
    // Weight moves over whichever foot is planted, peaking at its
    // mid-stance.
    let lateral = -gait.sway * leg_length * wave(mid_stance);

    // --- foot targets -----------------------------------------------------
    // The two legs run half a cycle apart.
    let center = basis.right * rig.pelvis_bind.dot(basis.right);
    let mut ankles = [Vec3::ZERO; 2];
    let mut pitches = [0.0f32; 2];
    let mut toe_bends = [0.0f32; 2];
    let mut flexes = [0.0f32; 2];
    let mut leg_phases = [0.0f32; 2];
    for side in 0..2 {
        let Some(leg) = rig.legs[side] else { continue };
        let foot = legs[side];
        let times = key_times(foot.duty);
        let p = (phase + 0.5 * side as f32).rem_euclid(1.0);
        let pitch = sample(&foot.pitch, &times, p);
        let roll = roll_offset(&leg, pitch);
        // Each foot keeps its own line, drawn in toward the midline a
        // little (more when running) but never crossing it.
        let track = basis.right * leg.ankle_bind.dot(basis.right);
        let track = center + (track - center) * (1.0 - foot.narrow);
        let forward = leg.hip_bind.dot(basis.forward) + foot_forward(p, foot) * leg_length;
        let up = sole_y + sample(&foot.lift, &times, p) * leg_length;
        ankles[side] = track + basis.forward * (forward + roll.x) + basis.up * (up + roll.y);

        // Toes stay flat on the floor while the foot rolls over them, then
        // ease back in line with the foot early in swing.
        let hold = if p < foot.duty {
            1.0
        } else {
            1.0 - smoothstep((p - foot.duty) / (1.0 - foot.duty) / 0.35)
        };
        toe_bends[side] = -pitch.min(0.0) * hold;
        pitches[side] = pitch;
        flexes[side] = sample(&foot.flex, &times, p);
        leg_phases[side] = p;
    }

    // --- pelvis height ----------------------------------------------------
    // Derived from leg geometry: the hip rides as high as the planted legs
    // can reach, which is what gives a walk its natural rise-and-fall
    // instead of a bolted-on sine wave, less each leg's stance flex so the
    // knee soaks up the landing. Each leg's limit fades in approaching
    // touchdown and out approaching lift-off (see `stance_weight`) rather
    // than switching, which would thump the hip at every footfall.
    //
    // Idle breathing sinks the hips rather than lifting them: the standing
    // legs are already as straight as they go.
    let breath = (phase * TAU).sin() * gait.breathe;
    // Between a run's steps the hips hop, peaking mid-flight.
    let hop = 0.5 * gait.bounce * (1.0 - twice((gait.duty + 0.5) * 0.5));
    let mut rise = -(gait.crouch + hop + 0.002 * (gait.breathe + breath)) * leg_length;
    // Limits hand over through a smooth minimum, so the hips don't jolt
    // where one leg's limit takes over from the other's.
    let handover = 0.02 * leg_length;
    for side in 0..2 {
        let Some(leg) = rig.legs[side] else { continue };
        let weight = stance_weight(leg_phases[side], legs[side]);
        if weight <= 0.0 {
            continue;
        }
        // Hips ride the pelvis, including its rotation.
        let hip = leg.hip_bind + hip_shift(rig, &leg, pelvis_rotation) + basis.right * lateral;
        let highest = highest_hip(&leg, ankles[side] - hip, gait.max_extension, basis.up);
        let limited = smin(rise, highest - flexes[side] * leg_length, handover);
        rise = lerp(rise, limited, weight);
    }
    let root_offset = basis.up * rise + basis.right * lateral;

    // --- spine and head ---------------------------------------------------
    // The shoulders counter-rotate against the hips and level out most of
    // the pelvic list; the torso leans into the gait and nods a touch after
    // each landing.
    let torso_pitch = gait.lean + gait.bob * twice(0.08) - breath * 0.012;
    let torso = Quat::from_axis_angle(basis.up, -0.9 * yaw)
        * Quat::from_axis_angle(basis.forward, -0.6 * list)
        * rig.lean(torso_pitch);
    // The head holds a level gaze down the direction of travel, nodding
    // slightly behind the torso as follow-through.
    let head = rig.lean(0.5 * gait.bob * twice(0.14));

    // --- arms -------------------------------------------------------------
    let arms = std::array::from_fn(|side| {
        // Each arm swings with the opposite leg, peaking just after that
        // leg's heel strike. Adding the torso pitch back measures the swing
        // from vertical, so a forward lean doesn't drag the arms backward.
        let at = (if side == 0 { 0.5 } else { 0.0 }) + 0.04;
        let angle = |lag: f32| gait.arm_offset + gait.arm_swing * wave(at + lag);
        // The elbow closes as the arm drives forward, and the hand trails
        // the forearm (follow-through).
        ArmFrame::new(
            rig,
            rig.swing(angle(0.0) + torso_pitch) * torso,
            gait.elbow + gait.elbow_drive * (0.5 + 0.5 * wave(at + 0.06)),
            0.5 * (angle(0.07) - angle(0.0)),
        )
    });

    Frame::new(
        rig,
        root_offset,
        pelvis_rotation,
        ankles,
        pitches.map(|pitch| rig.swing(pitch)),
        toe_bends,
        torso,
        head,
        arms,
    )
}

/// The highest a hip can ride above its own position while its ankle,
/// `to_ankle` away, stays planted with the leg at `extension` of full reach.
pub fn highest_hip(leg: &LegRig, to_ankle: Vec3, extension: f32, up: Vec3) -> f32 {
    let horizontal = (to_ankle - up * to_ankle.dot(up)).length();
    let reach = (leg.thigh_length + leg.shin_length) * extension;
    to_ankle.dot(up) + (reach * reach - horizontal * horizontal).max(0.0).sqrt()
}

/// Phase within a leg's own cycle of each entry in `Keys`: contact, then
/// 20% and 60% of stance, toe-off, then 20%, 55% and 85% of swing.
fn key_times(duty: f32) -> [f32; 7] {
    let swing = |u: f32| duty + u * (1.0 - duty);
    [
        0.0,
        0.2 * duty,
        0.6 * duty,
        duty,
        swing(0.2),
        swing(0.55),
        swing(0.85),
    ]
}

/// Samples a gait's looping key track at phase `p` (see `sample_keys`).
fn sample(keys: &Keys, times: &[f32; 7], p: f32) -> f32 {
    let keys: [(f32, f32); 7] = std::array::from_fn(|i| (times[i], keys[i]));
    sample_keys(&keys, p, Some(1.0))
}

/// Samples `(time, value)` keys, in time order, at `t` with a
/// shape-preserving cubic (PCHIP): smooth through every key, but it never
/// overshoots between them and holds exactly still between equal keys, so a
/// flat foot stays flat and a lift of zero never dips below the floor.
///
/// With a `period` the keys loop, the last flowing into the first again one
/// period later. Without one the track eases into its first key and out of
/// its last, and holds their values beyond them.
pub(crate) fn sample_keys(keys: &[(f32, f32)], t: f32, period: Option<f32>) -> f32 {
    let n = keys.len() as isize;
    match n {
        0 => return 0.0,
        1 => return keys[0].1,
        _ => {}
    }
    // Keys can be indexed past either end: a loop continues into the
    // neighbouring laps, so the first and last keys have neighbours on
    // both sides.
    let key = |i: isize| match period {
        Some(period) => {
            let (time, value) = keys[i.rem_euclid(n) as usize];
            (time + i.div_euclid(n) as f32 * period, value)
        }
        None => keys[i.clamp(0, n - 1) as usize],
    };
    let slope = |i: isize| {
        let ((t0, v0), (t1, v1)) = (key(i), key(i + 1));
        (v1 - v0) / (t1 - t0)
    };
    let tangent = |i: isize| {
        if period.is_none() && (i == 0 || i == n - 1) {
            return 0.0;
        }
        let (d0, d1) = (slope(i - 1), slope(i));
        if d0 * d1 <= 0.0 {
            return 0.0;
        }
        let (h0, h1) = (key(i).0 - key(i - 1).0, key(i + 1).0 - key(i).0);
        let (w0, w1) = (2.0 * h1 + h0, h1 + 2.0 * h0);
        (w0 + w1) / (w0 / d0 + w1 / d1)
    };
    let (first, last) = (keys[0].0, keys[n as usize - 1].0);
    let t = match period {
        Some(period) => first + (t - first).rem_euclid(period),
        None if t <= first => return keys[0].1,
        None if t >= last => return keys[n as usize - 1].1,
        None => t,
    };
    let i = (0..n).rev().find(|&i| key(i).0 <= t).unwrap_or(0);
    let ((t0, v0), (t1, v1)) = (key(i), key(i + 1));
    let h = t1 - t0;
    let s = (t - t0) / h;
    let (s2, s3) = (s * s, s * s * s);
    (2.0 * s3 - 3.0 * s2 + 1.0) * v0
        + (s3 - 2.0 * s2 + s) * h * tangent(i)
        + (3.0 * s2 - 2.0 * s3) * v1
        + (s3 - s2) * h * tangent(i + 1)
}

/// Forward position of the flat-footed ankle relative to the hip at leg
/// phase `p`, in leg lengths.
///
/// Stance sweeps it back at a constant rate — the foot stays still in the
/// world while the body passes over it, which is what makes an in-place
/// animation read as walking rather than skating. Swing carries it forward
/// on a cubic that leaves at that same sweep, so the foot peels off the
/// floor instead of being snatched up (it trails back a touch after
/// toe-off), and arrives matching `paw` of it: a walking foot reaches past
/// its landing spot and paws back onto it rather than slamming down.
fn foot_forward(p: f32, gait: &Gait) -> f32 {
    let (stride, duty) = (gait.stride, gait.duty);
    if p < duty {
        return stride * (gait.land - p / duty);
    }
    let u = (p - duty) / (1.0 - duty);
    let (from, to) = (stride * (gait.land - 1.0), stride * gait.land);
    let lift_off = -stride * (1.0 - duty) / duty;
    let touch_down = lift_off * gait.paw;
    let (u2, u3) = (u * u, u * u * u);
    (2.0 * u3 - 3.0 * u2 + 1.0) * from
        + (u3 - 2.0 * u2 + u) * lift_off
        + (3.0 * u2 - 2.0 * u3) * to
        + (u3 - u2) * touch_down
}

/// Offset of the ankle from its flat-foot position, as (forward, up) in
/// model units, when the foot is pitched to `pitch`.
///
/// The foot rolls over whatever touches the floor — the heel when toes-up,
/// the toe joint when toes-down — instead of spinning about the ankle, so
/// the heel rises through push-off rather than the toes sinking into the
/// floor. The pivot blends across a narrow band around level so the offset
/// stays smooth as the foot rotates through flat in mid-swing.
pub(crate) fn roll_offset(leg: &LegRig, pitch: f32) -> Vec2 {
    let pivot = leg.heel.lerp(leg.ball, smoothstep(0.5 - pitch * 10.0));
    let (sin, cos) = pitch.sin_cos();
    pivot - Vec2::new(pivot.x * cos - pivot.y * sin, pivot.x * sin + pivot.y * cos)
}

/// +1.0 if turning `v` a little about `axis` moves it along `toward`, else
/// -1.0; derived by testing rather than from the rig's handedness.
pub(crate) fn sense(axis: Vec3, v: Vec3, toward: Vec3) -> f32 {
    if (Quat::from_axis_angle(axis, 0.1) * v - v).dot(toward) >= 0.0 {
        1.0
    } else {
        -1.0
    }
}

/// Splits the world-space rotation `turn` evenly across two chained joints,
/// or gives all of it to `last` when the rig lacks `first`.
fn spread(pose: &mut [JointPose], first: Option<usize>, last: Option<usize>, turn: Quat) {
    let half = match first {
        Some(first) => {
            let half = Quat::IDENTITY.slerp(turn, 0.5);
            pose[first].rotation = half;
            half
        }
        None => Quat::IDENTITY,
    };
    if let Some(last) = last {
        pose[last].rotation = turn * half.inverse();
    }
}

/// How strongly a leg's ground-reach should limit hip height at cycle phase
/// `p` (0..1, that leg's own phase): 1.0 through the interior of stance, 0.0
/// through the interior of swing, with a smoothstep ramp on either side of
/// the stance window so the transition matches a real double-support
/// overlap instead of switching instantly at touchdown/lift-off.
///
/// With no stride there's no stepping, so both feet count as planted. That
/// fades in with stride rather than switching the moment the stride leaves
/// zero, or a walk blending in from idle would jolt the hips on its first
/// frame.
fn stance_weight(p: f32, gait: &Gait) -> f32 {
    let ramp = (gait.duty * 0.15).min((1.0 - gait.duty) * 0.5).max(1e-3);
    let stepping = if p < gait.duty {
        smoothstep(((gait.duty - p) / ramp).min(1.0))
    } else {
        smoothstep((((p - 1.0) + ramp) / ramp).max(0.0))
    };
    lerp(1.0, stepping, (gait.stride / 0.1).min(1.0))
}

pub(crate) fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Smooth minimum over a width of `k`: equal to `a.min(b)` once the two
/// differ by more than `k` and never above it, but without the corner a
/// hard `min` leaves where the lower of the two changes over.
pub(crate) fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

pub(crate) fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod continuity_tests {
    use super::*;
    use crate::skeleton::{load_skeleton, Skeleton};
    use glam::Mat4;

    const RIGGED_FIGURES_BYTES: &[u8] = include_bytes!("../assets/rigged_figures.glb");

    /// Sweeps the blend weight between every pair of clips, at a spread of
    /// phases, and flags any joint that jumps within one tiny increment:
    /// a pose that isn't continuous in the blend weight, which would pop on
    /// screen as a fade starts or ends. Clip switches keep the phase, so
    /// this covers the whole fade.
    #[test]
    fn clip_blends_are_continuous() {
        use crate::animation::AnimationState;
        const STEPS: usize = 1000;

        let (document, buffers, _images) =
            gltf::import_slice(RIGGED_FIGURES_BYTES).expect("failed to parse rigged figures glTF");
        for skin in document.skins() {
            let skeleton = load_skeleton(&skin, &buffers);
            let rig = Rig::bind(&skeleton, -1.0);
            // No joint travels more than ~2 leg lengths over a whole fade,
            // so a smooth increment is ~leg/500; five times that is suspect.
            let threshold = rig.leg_length() * 0.01;
            let max_jump = |a: &[Vec3], b: &[Vec3]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| a.distance(*b))
                    .fold(0.0, f32::max)
            };

            let clips: Vec<(AnimationClip, Gait)> = gaits().collect();
            for (i, (a, from)) in clips.iter().enumerate() {
                for (b, to) in &clips[i + 1..] {
                    for k in 0..16 {
                        let phase = k as f32 / 16.0;
                        let joints = |w: f32| -> Vec<Vec3> {
                            skeleton
                                .world_transforms(&compute_pose(
                                    &rig,
                                    &Gait::lerp(from, to, w),
                                    phase,
                                ))
                                .iter()
                                .map(|m| m.transform_point3(Vec3::ZERO))
                                .collect()
                        };
                        let mut prev = joints(0.0);
                        for step in 1..=STEPS {
                            let now = joints(step as f32 / STEPS as f32);
                            let jump = max_jump(&prev, &now);
                            if jump >= threshold {
                                // Steep isn't broken (a knee near full
                                // extension moves fast): resample this
                                // increment ten times finer. A continuous
                                // pose moves proportionally less per finer
                                // step; a real pop survives in one of them.
                                let w0 = (step - 1) as f32 / STEPS as f32;
                                let mut last = prev.clone();
                                let mut finer = 0.0f32;
                                for j in 1..=10 {
                                    let next = joints(w0 + j as f32 / (10 * STEPS) as f32);
                                    finer = finer.max(max_jump(&last, &next));
                                    last = next;
                                }
                                assert!(
                                    finer < jump * 0.5,
                                    "{a:?}->{b:?} at phase {phase}: pose pops by {finer:.5} \
                                     at blend weight {w0:.4}"
                                );
                            }
                            prev = now;
                        }
                    }
                }
            }
        }

        let mut anim = AnimationState::default();
        anim.advance(1.1);
        let phase = anim.normalized_time();
        anim.set_clip(AnimationClip::Run);
        assert!(
            (anim.normalized_time() - phase).abs() < 1e-5,
            "clip switch lost the phase"
        );
    }

    fn compute_pose(rig: &Rig, gait: &Gait, phase: f32) -> Vec<JointPose> {
        gait_frame(rig, gait, phase).resolve(rig)
    }

    /// Every clip that's a gait, with its parameters.
    fn gaits() -> impl Iterator<Item = (AnimationClip, Gait)> {
        AnimationClip::ALL
            .into_iter()
            .filter_map(|clip| Some((clip, Gait::for_clip(clip)?)))
    }

    fn load_rigs() -> Vec<(Skeleton, Rig)> {
        let (document, buffers, _images) =
            gltf::import_slice(RIGGED_FIGURES_BYTES).expect("failed to parse rigged figures glTF");
        document
            .skins()
            .map(|skin| {
                let skeleton = load_skeleton(&skin, &buffers);
                let rig = Rig::bind(&skeleton, -1.0);
                (skeleton, rig)
            })
            .collect()
    }

    /// One frame's measurements, for comparing clips against human gait
    /// data. Lengths are in leg lengths and angles in degrees; the leg
    /// measured is the left, whose cycle phase is the clip's own, and the
    /// arm the right, which swings with it.
    struct Sample {
        pelvis_up: f32,
        pelvis_right: f32,
        knee: f32,
        ankle_up: f32,
        ankle_fwd: f32,
        pitch: f32,
        /// Toe joint height above where it rests on the floor.
        toe_up: f32,
        arm: f32,
        elbow: f32,
        /// Distance between the end of the shin and the foot, which hangs
        /// off its own IK bone: anything visible is the foot tearing away.
        gap: f32,
    }

    fn measure(rig: &Rig, skeleton: &Skeleton, gait: &Gait, phase: f32) -> Sample {
        let b = rig.basis;
        let l = rig.leg_length();
        let leg = rig.legs[0].unwrap();
        let foot = leg.foot.unwrap();
        let bind = skeleton.bind_world_transforms();
        let w = skeleton.world_transforms(&compute_pose(rig, gait, phase));
        let at = |w: &[Mat4], i: usize| w[i].transform_point3(Vec3::ZERO);
        let (hip, knee, ankle) = (at(&w, leg.hip), at(&w, leg.shin), at(&w, foot));
        let shin_end = w[leg.shin]
            .transform_point3(bind[leg.shin].inverse().transform_point3(at(&bind, foot)));
        let toe_dir = w[foot].transform_vector3(bind[foot].inverse().transform_vector3(b.forward));
        let arm = rig.arms[1];
        let (shoulder, elbow) = (at(&w, arm.upper.unwrap()), at(&w, arm.fore.unwrap()));
        let wrist = at(&w, arm.hand.unwrap());
        let upper = (elbow - shoulder).normalize();
        let pelvis = at(&w, rig.pelvis.unwrap()) - rig.pelvis_bind;
        Sample {
            pelvis_up: pelvis.dot(b.up) / l,
            pelvis_right: pelvis.dot(b.right) / l,
            knee: (knee - hip).angle_between(shin_end - knee).to_degrees(),
            ankle_up: (ankle.dot(b.up) - rig.ground_y - rig.ankle_to_sole) / l,
            ankle_fwd: (ankle - hip).dot(b.forward) / l,
            pitch: toe_dir.dot(b.up).atan2(toe_dir.dot(b.forward)).to_degrees(),
            toe_up: leg
                .toes
                .map_or(0.0, |t| (at(&w, t) - at(&bind, t)).dot(b.up) / l),
            arm: upper.dot(b.forward).atan2(-upper.dot(b.up)).to_degrees(),
            elbow: (elbow - shoulder).angle_between(wrist - elbow).to_degrees(),
            gap: (shin_end - ankle).length() / l,
        }
    }

    /// Prints `measure` through each clip's cycle, for tuning the key
    /// tracks against gait data:
    /// `cargo test -p fascia-viewer gait_report -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gait_report() {
        let rigs = load_rigs();
        let (skeleton, rig) = &rigs[0];
        for (clip, gait) in gaits() {
            eprintln!("\n{clip:?}: phase pelvisUp pelvisR knee ankleUp ankleFwd pitch toeUp arm elbow gap");
            for k in 0..20 {
                let phase = k as f32 / 20.0;
                let s = measure(rig, skeleton, &gait, phase);
                eprintln!(
                    "{phase:.2} {:+.3} {:+.3} {:5.1} {:+.3} {:+.3} {:+5.1} {:+.3} {:+5.1} {:5.1} {:.4}",
                    s.pelvis_up, s.pelvis_right, s.knee, s.ankle_up, s.ankle_fwd, s.pitch,
                    s.toe_up, s.arm, s.elbow, s.gap
                );
            }
        }
    }

    /// Holds each clip to the broad shape of measured human gait, so
    /// retuning the keys can't quietly bring back the stilt-legged look:
    /// knees that give on landing and fold in swing, toes that never sink
    /// into the floor, weight over the planted foot, arms swinging with the
    /// opposite leg, and feet that stay attached to the shins.
    #[test]
    fn gaits_follow_human_reference() {
        for (skeleton, rig) in load_rigs() {
            for (clip, gait) in gaits() {
                let samples: Vec<Sample> = (0..100)
                    .map(|k| measure(&rig, &skeleton, &gait, k as f32 / 100.0))
                    .collect();
                for (k, s) in samples.iter().enumerate() {
                    assert!(
                        s.gap < 1e-3,
                        "{clip:?} at {k}%: foot {:.4} off the shin",
                        s.gap
                    );
                    assert!(
                        s.toe_up > -2e-3,
                        "{clip:?} at {k}%: toes {:.4} into the floor",
                        s.toe_up
                    );
                }
                if clip == AnimationClip::Idle {
                    continue;
                }
                // Peak knee flexion through early stance and over the whole
                // cycle. A sprint folds the swing knee right up and a crouch
                // walk never straightens, so each has its own range.
                let (landing_range, swing_range) = match clip {
                    AnimationClip::Walk => (12.0..30.0, 50.0..75.0),
                    AnimationClip::Run => (35.0..55.0, 85.0..130.0),
                    AnimationClip::Sprint => (40.0..60.0, 110.0..140.0),
                    AnimationClip::CrouchWalk => (65.0..90.0, 90.0..115.0),
                    other => panic!("no reference knee ranges for {other:?}"),
                };
                let mid_stance = (gait.duty * 50.0) as usize;
                let peak = |range: std::ops::Range<usize>| {
                    samples[range].iter().map(|s| s.knee).fold(0.0, f32::max)
                };
                let landing = peak(0..mid_stance + 1);
                assert!(
                    landing_range.contains(&landing),
                    "{clip:?}: stance knee peaks at {landing:.0}°"
                );
                let swing = peak(0..100);
                assert!(
                    swing_range.contains(&swing),
                    "{clip:?}: swing knee peaks at {swing:.0}°"
                );
                assert!(
                    samples[mid_stance].pelvis_right < 0.0,
                    "{clip:?}: weight shifts away from the planted foot"
                );
                // The right arm should be furthest forward around left heel
                // strike (phase 0), when the left leg is furthest forward.
                let arm_peak = (0..100)
                    .max_by(|&a, &b| samples[a].arm.total_cmp(&samples[b].arm))
                    .unwrap();
                let off = (arm_peak as f32 / 100.0 + 0.5).rem_euclid(1.0) - 0.5;
                assert!(
                    off.abs() < 0.12,
                    "{clip:?}: right arm peaks at {arm_peak}% of the cycle"
                );
            }
        }
    }

    /// Samples every clip densely over a couple of loops and flags any
    /// frame-to-frame jump in a joint's world position/rotation far bigger
    /// than neighbouring steps — i.e. a discontinuity in the pose function
    /// itself, which would read as jitter/popping no matter how smoothly
    /// time is advanced.
    #[test]
    fn pose_has_no_discontinuities() {
        let (document, buffers, _images) =
            gltf::import_slice(RIGGED_FIGURES_BYTES).expect("failed to parse rigged figures glTF");

        for skin_index in 0..document.skins().count() {
            let skin = document.skins().nth(skin_index).unwrap();
            let skeleton = load_skeleton(&skin, &buffers);
            let ground_y = -1.0; // arbitrary; only relative heights matter here.
            let rig = Rig::bind(&skeleton, ground_y);

            for (clip, gait) in gaits() {
                const STEPS: usize = 2000;
                let mut prev_worlds: Option<Vec<Vec3>> = None;
                let mut max_step = 0.0f32;
                let mut worst_at = 0usize;
                for i in 0..=STEPS {
                    let t = (i as f32 / STEPS as f32) * 2.0; // two full loops
                    let pose = compute_pose(&rig, &gait, t.rem_euclid(1.0));
                    let worlds = skeleton.world_transforms(&pose);
                    let positions: Vec<Vec3> = worlds
                        .iter()
                        .map(|m| m.transform_point3(Vec3::ZERO))
                        .collect();

                    if let Some(prev) = &prev_worlds {
                        for (a, b) in prev.iter().zip(&positions) {
                            let step = (*a - *b).length();
                            if step > max_step {
                                max_step = step;
                                worst_at = i;
                            }
                        }
                    }
                    prev_worlds = Some(positions);
                }

                // Expected per-step displacement at this sampling density
                // for the fastest clip (Run, 0.6s loop) moving a stride
                // (~1x leg length) per half-cycle is on the order of
                // leg_length / (STEPS/2) — a few mm. Anything two orders of
                // magnitude above that is a pop, not motion.
                let leg_length = rig.leg_length();
                let expected = leg_length / (STEPS as f32 / 4.0);
                let threshold = expected * 20.0;
                assert!(
                    max_step < threshold,
                    "skin {skin_index} clip {:?}: discontinuous jump of {max_step:.5} \
                     (threshold {threshold:.5}) at sample {worst_at}",
                    clip.label()
                );
            }
        }
    }
}
