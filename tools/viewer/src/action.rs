use crate::animation::AnimationClip;
use crate::pose::{
    highest_hip, hip_shift, lerp, roll_offset, sample_keys, sense, smin, smoothstep, ArmFrame,
    Frame,
};
use crate::rig::Rig;
use glam::{Quat, Vec3};

/// Keyframes as `(seconds, value)` in time order, sampled by `sample_keys`.
type Track<'a> = &'a [(f32, f32)];

/// A movement that isn't a gait — a jump, a fall — so it can't be generated
/// from a stride. It's keyed by hand against the clock instead, one track
/// per control; an empty track holds that control at rest.
///
/// The controls are the ones a gait drives (pelvis, foot targets, torso,
/// head, arms), and they resolve through the same IK, so a planted foot
/// stays put on the floor while the body moves over it and a foot in the
/// air hangs from its own leg.
pub struct Action<'a> {
    /// Pelvis height, and shift forward and to the right, in leg lengths.
    /// A planted foot caps the height at what its leg can reach, so keys
    /// can't pull a foot off the floor by accident.
    pub(crate) rise: Track<'a>,
    pub(crate) shift: Track<'a>,
    pub(crate) sway: Track<'a>,
    /// Pelvis tip forward, turn (left hip forward), and list (right hip
    /// down), radians.
    pub(crate) tilt: Track<'a>,
    pub(crate) turn: Track<'a>,
    pub(crate) list: Track<'a>,
    /// Chest lean forward of vertical, twist (left shoulder forward) and
    /// side bend (right shoulder down), radians.
    pub(crate) lean: Track<'a>,
    pub(crate) twist: Track<'a>,
    pub(crate) bend: Track<'a>,
    /// Head pitch forward of a level gaze, radians.
    pub(crate) nod: Track<'a>,
    /// Per leg, `[left, right]`: where the foot sets down, forward of
    /// standing and above the floor, in leg lengths...
    pub(crate) step: [Track<'a>; 2],
    pub(crate) lift: [Track<'a>; 2],
    /// ...its angle to the floor, positive toes-up (see `Gait::pitch`)...
    pub(crate) pitch: [Track<'a>; 2],
    /// ...whether it's planted (1, the default) or free (0)...
    pub(crate) plant: [Track<'a>; 2],
    /// ...and how far a free leg folds, as a fraction of its reach.
    pub(crate) tuck: [Track<'a>; 2],
    /// Per arm, `[left, right]`: swing forward of hanging, and raise out to
    /// the side, radians. Both are measured in the world rather than
    /// against the chest, so a hanging arm keeps hanging however the body
    /// tips.
    pub(crate) swing: [Track<'a>; 2],
    pub(crate) raise: [Track<'a>; 2],
    /// Elbow flexion on top of the bind pose's ~30°, and wrist flexion.
    pub(crate) elbow: [Track<'a>; 2],
    pub(crate) wrist: [Track<'a>; 2],
    /// How firmly the hand braces on the floor, 0 (the default) to 1: at 1
    /// the wrist is pinned at palm height right below where the arm keys
    /// put it, whatever this character's proportions (see `Frame::brace`).
    pub(crate) brace: [Track<'a>; 2],
}

impl Action<'static> {
    pub fn for_clip(clip: AnimationClip) -> Option<&'static Action<'static>> {
        match clip {
            AnimationClip::Jump => Some(&JUMP),
            AnimationClip::Fall => Some(&FALL),
            AnimationClip::Pushed => Some(&PUSHED),
            _ => None,
        }
    }
}

/// The whole-body frame for `action` at `time` seconds in. With a `period`
/// the action loops; without one it holds its first and last keys.
pub fn action_frame(rig: &Rig, action: &Action, time: f32, period: Option<f32>) -> Frame {
    let basis = rig.basis;
    let leg_length = rig.leg_length();
    let at = |track: Track| sample_keys(track, time, period);
    let each = |tracks: &[Track; 2]| tracks.map(at);
    let plant = action
        .plant
        .map(|track| if track.is_empty() { 1.0 } else { at(track) });

    // --- pelvis -----------------------------------------------------------
    // Same senses as the gaits' (see `gait_frame`).
    let turn = sense(basis.up, -basis.right, basis.forward) * at(action.turn);
    let list = sense(basis.forward, basis.right, -basis.up) * at(action.list);
    let pelvis_rotation = Quat::from_axis_angle(basis.up, turn)
        * Quat::from_axis_angle(basis.forward, list)
        * rig.lean(at(action.tilt));
    let shift = (basis.forward * at(action.shift) + basis.right * at(action.sway)) * leg_length;

    // --- foot targets -----------------------------------------------------
    // Standing is each foot under its hip, rolled over its heel or toes
    // like a gait's (see `roll_offset`).
    let pitch = each(&action.pitch);
    let sole_y = rig.ground_y + rig.ankle_to_sole;
    let mut targets = [Vec3::ZERO; 2];
    for side in 0..2 {
        let Some(leg) = rig.legs[side] else { continue };
        let roll = roll_offset(&leg, pitch[side]);
        let track = basis.right * leg.ankle_bind.dot(basis.right);
        let forward = leg.hip_bind.dot(basis.forward) + at(action.step[side]) * leg_length;
        let up = sole_y + at(action.lift[side]) * leg_length;
        targets[side] = track + basis.forward * (forward + roll.x) + basis.up * (up + roll.y);
    }

    // --- pelvis height ----------------------------------------------------
    // As keyed, but no higher than a planted leg reaches (just short of
    // locked, like standing idle). Feet then leave the floor only where the
    // keys free them, instead of whenever the hips happen to ride high.
    let mut rise = at(action.rise) * leg_length;
    for side in 0..2 {
        let Some(leg) = rig.legs[side] else { continue };
        if plant[side] <= 0.0 {
            continue;
        }
        let hip = leg.hip_bind + hip_shift(rig, &leg, pelvis_rotation) + shift;
        let highest = highest_hip(&leg, targets[side] - hip, 0.998, basis.up);
        rise = lerp(rise, smin(rise, highest, 0.02 * leg_length), plant[side]);
    }
    let root_offset = basis.up * rise + shift;

    // --- feet off the floor -----------------------------------------------
    // A foot the hips have outrun hangs from its hip, reaching toward where
    // it would set down, with the leg folded by `tuck`.
    let tuck = each(&action.tuck);
    let mut ankles = targets;
    for side in 0..2 {
        let Some(leg) = rig.legs[side] else { continue };
        let hip = leg.hip_bind + hip_shift(rig, &leg, pelvis_rotation) + root_offset;
        let reach = (leg.thigh_length + leg.shin_length) * (1.0 - tuck[side]);
        ankles[side] = hip + (targets[side] - hip).clamp_length_max(reach);
    }
    // Toes stay flat on the floor while the foot rolls onto them, and ease
    // back in line with it only as it rises clear: straightened any sooner,
    // pointed toes would dig into the floor at take-off.
    let toes = std::array::from_fn(|side| {
        let dragged = (ankles[side] - targets[side]).dot(basis.up).max(0.0) / leg_length;
        let clear = dragged + at(action.lift[side]);
        -pitch[side].min(0.0) * (1.0 - smoothstep(clear / 0.06))
    });

    // --- torso and head ---------------------------------------------------
    let twist = sense(basis.up, -basis.right, basis.forward) * at(action.twist);
    let bend = sense(basis.forward, basis.right, -basis.up) * at(action.bend);
    let torso = Quat::from_axis_angle(basis.up, twist)
        * Quat::from_axis_angle(basis.forward, bend)
        * rig.lean(at(action.lean));
    // The head turns partway with the shoulders.
    let head = Quat::from_axis_angle(basis.up, 0.5 * twist) * rig.lean(at(action.nod));

    // --- arms ---------------------------------------------------------------
    // Swing first, then raise: raising about the forward axis carries a
    // forward- or back-swung arm out to the side without undoing the swing,
    // so arms held out wide can still wave forward and back.
    let arms = std::array::from_fn(|side| {
        let outward = if side == 0 { -basis.right } else { basis.right };
        let raise = sense(basis.forward, -basis.up, outward) * at(action.raise[side]);
        ArmFrame::new(
            rig,
            Quat::from_axis_angle(basis.forward, raise) * rig.swing(at(action.swing[side])),
            at(action.elbow[side]),
            at(action.wrist[side]),
        )
    });

    let mut frame = Frame::new(
        rig,
        root_offset,
        pelvis_rotation,
        ankles,
        pitch.map(|pitch| rig.swing(pitch)),
        toes,
        torso,
        head,
        arms,
    );
    for (side, weight) in each(&action.brace).into_iter().enumerate() {
        frame.brace(rig, side, weight, PALM_HEIGHT);
    }
    frame
}

/// Wrist joint height above the floor with the hand flat on it, in leg
/// lengths: how far the joint sits above the heel of the palm and the
/// fingertips, which the relaxed hand rests on.
pub(crate) const PALM_HEIGHT: f32 = 0.037;

const fn both(track: Track<'_>) -> [Track<'_>; 2] {
    [track, track]
}

/// Every control at rest: standing, arms hanging.
pub(crate) const REST: Action<'static> = Action {
    rise: &[],
    shift: &[],
    sway: &[],
    tilt: &[],
    turn: &[],
    list: &[],
    lean: &[],
    twist: &[],
    bend: &[],
    nod: &[],
    step: both(&[]),
    lift: both(&[]),
    pitch: both(&[]),
    plant: both(&[]),
    tuck: both(&[]),
    swing: both(&[]),
    raise: both(&[]),
    elbow: both(&[]),
    wrist: both(&[]),
    brace: both(&[]),
};

/// A standing vertical jump, looped: dip and swing the arms back, drive up
/// onto the toes throwing the arms overhead, tuck a little through the air,
/// land toes-first and sink to soak it up, then stand tall again.
///
/// The flight keys follow a ballistic arc — 0.35 leg lengths of rise over
/// 0.5 s, about 1 g at human scale — so the hang time reads as real weight
/// rather than a float.
pub(crate) const JUMP: Action<'static> = Action {
    rise: &[
        (0.0, -0.01),
        (0.1, -0.03),
        (0.4, -0.3),
        (0.48, -0.32),
        (0.6, -0.12),
        (0.7, 0.12),
        (0.825, 0.38),
        (0.95, 0.47),
        (1.075, 0.38),
        (1.2, 0.12),
        (1.3, -0.12),
        (1.4, -0.27),
        (1.52, -0.22),
        (1.75, -0.05),
        (1.9, -0.01),
    ],
    tilt: &[
        (0.0, 0.0),
        (0.42, 0.38),
        (0.5, 0.4),
        (0.62, 0.2),
        (0.72, 0.0),
        (0.95, -0.05),
        (1.15, 0.0),
        (1.38, 0.32),
        (1.55, 0.25),
        (1.85, 0.0),
    ],
    lean: &[
        (0.0, 0.0),
        (0.42, 0.5),
        (0.5, 0.52),
        (0.62, 0.3),
        (0.72, 0.02),
        (0.95, -0.05),
        (1.15, 0.05),
        (1.38, 0.42),
        (1.55, 0.3),
        (1.85, 0.0),
    ],
    nod: &[
        (0.0, 0.0),
        (0.45, 0.15),
        (0.72, -0.05),
        (0.95, -0.12),
        (1.18, 0.15),
        (1.4, 0.2),
        (1.85, 0.0),
    ],
    pitch: both(&[
        (0.0, 0.0),
        (0.55, 0.0),
        (0.64, -0.5),
        (0.72, -0.9),
        (0.85, -0.7),
        (1.05, -0.5),
        (1.18, -0.45),
        (1.26, -0.05),
        (1.32, 0.0),
    ]),
    plant: both(&[
        (0.0, 1.0),
        (0.64, 1.0),
        (0.72, 0.0),
        (1.14, 0.0),
        (1.21, 1.0),
    ]),
    tuck: both(&[
        (0.0, 0.0),
        (0.7, 0.0),
        (0.8, 0.12),
        (0.95, 0.2),
        (1.08, 0.1),
        (1.18, 0.0),
    ]),
    swing: both(&[
        (0.0, 0.0),
        (0.15, -0.1),
        (0.46, -0.95),
        (0.56, -0.6),
        (0.66, 0.8),
        (0.74, 2.1),
        (0.82, 2.5),
        (0.95, 2.2),
        (1.12, 1.2),
        (1.24, 0.6),
        (1.4, 0.45),
        (1.65, 0.15),
        (1.9, 0.0),
    ]),
    raise: both(&[
        (0.0, 0.0),
        (0.46, 0.05),
        (0.82, 0.3),
        (1.12, 0.35),
        (1.4, 0.2),
        (1.9, 0.0),
    ]),
    elbow: both(&[
        (0.0, -0.12),
        (0.46, 0.15),
        (0.74, 0.1),
        (0.82, 0.05),
        (1.24, 0.3),
        (1.4, 0.45),
        (1.9, -0.12),
    ]),
    ..REST
};

/// Falling through the air, looped: the in-air state a jump or a drop
/// passes through. Hips held off the floor, legs pedalling for footing,
/// arms up and out wheeling for balance, chest open and the head down
/// looking for the ground.
pub(crate) const FALL: Action<'static> = Action {
    rise: &[(0.0, 0.3), (0.5, 0.33)],
    tilt: &[(0.0, -0.08)],
    lean: &[(0.0, -0.12), (0.5, -0.05)],
    twist: &[(0.25, 0.12), (0.75, -0.12)],
    nod: &[(0.0, 0.3), (0.5, 0.22)],
    step: [&[(0.1, -0.35), (0.6, 0.35)], &[(0.1, 0.35), (0.6, -0.35)]],
    pitch: [&[(0.0, -0.5), (0.5, -0.2)], &[(0.0, -0.2), (0.5, -0.5)]],
    plant: both(&[(0.0, 0.0)]),
    tuck: [&[(0.0, 0.08), (0.5, 0.35)], &[(0.0, 0.35), (0.5, 0.08)]],
    swing: [&[(0.0, 0.65), (0.5, -0.5)], &[(0.0, -0.5), (0.5, 0.65)]],
    raise: [&[(0.0, 1.95), (0.5, 2.3)], &[(0.0, 2.3), (0.5, 1.95)]],
    elbow: [&[(0.0, 0.3), (0.5, 0.65)], &[(0.0, 0.65), (0.5, 0.3)]],
    wrist: [&[(0.2, 0.3), (0.7, -0.2)], &[(0.2, -0.2), (0.7, 0.3)]],
    ..REST
};

/// Shoved hard in the chest, once: the upper body snaps back and the arms
/// fly up, two stumbling steps backward can't catch up with the hips, the
/// knees give, and the body sits down hard — then settles propped on its
/// hands behind it.
pub(crate) const PUSHED: Action<'static> = Action {
    rise: &[
        (0.0, -0.01),
        (0.1, -0.02),
        (0.35, -0.07),
        (0.62, -0.18),
        (0.85, -0.42),
        (1.02, -0.78),
        (1.12, -1.015),
        (1.2, -0.975),
        (1.32, -1.015),
    ],
    shift: &[
        (0.0, 0.0),
        (0.1, -0.06),
        (0.35, -0.2),
        (0.62, -0.38),
        (0.9, -0.55),
        (1.12, -0.68),
        (1.3, -0.72),
    ],
    tilt: &[
        (0.0, 0.0),
        (0.1, -0.08),
        (0.62, -0.12),
        (0.9, -0.2),
        (1.12, -0.4),
        (1.3, -0.42),
    ],
    turn: &[
        (0.0, 0.0),
        (0.35, 0.1),
        (0.62, 0.02),
        (0.9, -0.05),
        (1.3, 0.0),
    ],
    lean: &[
        (0.0, 0.0),
        (0.08, -0.32),
        (0.2, -0.28),
        (0.45, -0.12),
        (0.7, -0.2),
        (0.95, -0.4),
        (1.12, -0.62),
        (1.24, -0.5),
        (1.45, -0.55),
    ],
    twist: &[(0.0, 0.0), (0.3, 0.1), (0.7, -0.08), (1.2, 0.0)],
    nod: &[
        (0.0, 0.0),
        (0.08, 0.25),
        (0.22, -0.18),
        (0.45, 0.05),
        (0.9, -0.1),
        (1.12, 0.15),
        (1.28, -0.15),
        (1.6, 0.05),
    ],
    // The right foot catches first with a long step back, the left follows
    // with a short one; then both slide out in front as the seat drops.
    step: [
        &[
            (0.0, 0.0),
            (0.4, 0.0),
            (0.64, -0.12),
            (0.92, -0.12),
            (1.1, 0.0),
            (1.25, 0.1),
        ],
        &[
            (0.0, 0.0),
            (0.12, 0.0),
            (0.38, -0.3),
            (0.95, -0.28),
            (1.1, -0.1),
            (1.25, 0.0),
        ],
    ],
    lift: [
        &[
            (0.4, 0.0),
            (0.52, 0.08),
            (0.64, 0.0),
            (0.95, 0.0),
            (1.05, 0.1),
            (1.18, 0.0),
        ],
        &[
            (0.12, 0.0),
            (0.25, 0.1),
            (0.36, 0.0),
            (0.95, 0.0),
            (1.05, 0.08),
            (1.15, 0.0),
        ],
    ],
    pitch: [
        &[
            (0.0, 0.0),
            (0.4, 0.0),
            (0.46, -0.2),
            (0.62, -0.1),
            (0.7, 0.0),
            (0.95, 0.0),
            (1.05, 0.4),
            (1.2, 0.35),
        ],
        &[
            (0.0, 0.0),
            (0.25, 0.1),
            (0.37, -0.25),
            (0.46, 0.0),
            (0.9, 0.0),
            (1.05, 0.35),
            (1.2, 0.3),
        ],
    ],
    plant: [
        &[
            (0.0, 1.0),
            (0.4, 1.0),
            (0.44, 0.0),
            (0.6, 0.0),
            (0.66, 1.0),
            (0.92, 1.0),
            (0.98, 0.0),
            (1.14, 0.0),
            (1.2, 1.0),
        ],
        &[
            (0.0, 1.0),
            (0.12, 1.0),
            (0.16, 0.0),
            (0.34, 0.0),
            (0.4, 1.0),
            (0.9, 1.0),
            (0.98, 0.0),
            (1.14, 0.0),
            (1.2, 1.0),
        ],
    ],
    swing: [
        &[
            (0.0, 0.0),
            (0.1, 0.7),
            (0.3, 1.2),
            (0.5, 0.9),
            (0.7, 0.3),
            (0.95, -0.4),
            (1.1, -0.45),
            (1.2, -0.38),
            (1.4, -0.4),
        ],
        &[
            (0.0, 0.0),
            (0.12, 0.8),
            (0.34, 1.3),
            (0.55, 0.8),
            (0.75, 0.2),
            (0.98, -0.42),
            (1.12, -0.45),
            (1.22, -0.38),
            (1.4, -0.4),
        ],
    ],
    raise: both(&[
        (0.0, 0.0),
        (0.3, 0.45),
        (0.55, 0.6),
        (0.8, 0.35),
        (1.1, 0.25),
    ]),
    elbow: both(&[
        (0.0, -0.1),
        (0.1, 0.35),
        (0.3, 0.6),
        (0.6, 0.4),
        (0.95, 0.0),
        (1.1, -0.2),
        (1.2, -0.05),
        (1.35, -0.2),
    ]),
    // The hands bend back to land flat, fingers pointing behind, and take
    // the weight as the seat hits the floor.
    wrist: both(&[(0.0, 0.0), (0.85, 0.0), (1.1, -1.2), (1.4, -1.3)]),
    brace: both(&[(0.0, 0.0), (0.98, 0.0), (1.12, 1.0)]),
    ..REST
};

/// Where `TRIP` is down on its hands, in seconds: a longer trip holds this
/// pose for the extra time before getting up.
pub(crate) const TRIP_DOWN: f32 = 0.95;

/// Tripping in full flight, once, and running on: the right foot catches
/// behind while the left is swinging through, the left plants long to save
/// it and can't, the body pitches over it with the arms thrown out, and the
/// hands slap down with the rear knee nearly on the floor. Then it shoves
/// off the hands, the rear leg drives through, and two quick running steps
/// carry it back up to speed, arms pumping — so a gait can take over
/// without stopping first.
///
/// It's animated in place like the gaits: a planted foot either stays put
/// or runs back with the floor, never against it.
pub(crate) const TRIP: Action<'static> = Action {
    rise: &[
        (0.0, -0.06),
        (0.15, -0.1),
        (0.3, -0.18),
        (0.5, -0.34),
        (0.7, -0.52),
        (0.8, -0.67),
        (0.95, -0.65),
        (1.15, -0.5),
        (1.35, -0.3),
        (1.6, -0.14),
        (2.0, -0.07),
    ],
    shift: &[
        (0.0, 0.0),
        (0.3, 0.1),
        (0.7, 0.2),
        (0.95, 0.22),
        (1.35, 0.24),
        (1.7, 0.14),
        (2.0, 0.06),
    ],
    tilt: &[
        (0.0, 0.15),
        (0.3, 0.35),
        (0.7, 1.15),
        (0.95, 1.15),
        (1.35, 0.55),
        (1.7, 0.18),
        (2.0, 0.14),
    ],
    lean: &[
        (0.0, 0.3),
        (0.3, 0.7),
        (0.5, 0.95),
        (0.72, 1.6),
        (0.95, 1.55),
        (1.2, 1.25),
        (1.45, 0.65),
        (1.7, 0.45),
        (2.0, 0.35),
    ],
    twist: &[
        (0.0, 0.0),
        (0.3, 0.1),
        (0.7, -0.05),
        (1.3, 0.1),
        (1.7, -0.08),
        (2.0, 0.0),
    ],
    bend: &[(0.0, 0.0), (0.35, 0.1), (0.75, 0.0)],
    // The head comes up to see where it's falling, and stays up.
    nod: &[
        (0.0, 0.0),
        (0.25, -0.25),
        (0.7, -0.2),
        (0.95, -0.05),
        (1.4, -0.15),
        (2.0, 0.05),
    ],
    step: [
        &[
            (0.0, 0.0),
            (0.12, 0.1),
            (0.28, 0.4),
            (1.3, 0.4),
            (1.5, -0.25),
            (1.82, 0.32),
            (2.0, 0.2),
        ],
        &[
            (0.0, -0.25),
            (0.14, -0.42),
            (0.55, -0.6),
            (0.7, -0.75),
            (1.05, -0.75),
            (1.35, 0.3),
            (1.7, -0.05),
            (1.85, -0.3),
            (2.0, -0.2),
        ],
    ],
    lift: [
        &[
            (0.0, 0.12),
            (0.12, 0.2),
            (0.26, 0.02),
            (0.3, 0.0),
            (1.3, 0.0),
            (1.42, 0.18),
            (1.55, 0.3),
            (1.75, 0.1),
            (1.85, 0.0),
        ],
        &[
            (0.0, 0.04),
            (0.2, 0.07),
            (0.6, 0.04),
            (0.7, 0.0),
            (1.05, 0.0),
            (1.18, 0.25),
            (1.3, 0.08),
            (1.36, 0.0),
            (1.7, 0.0),
            (1.82, 0.25),
            (2.0, 0.3),
        ],
    ],
    pitch: [
        &[
            (0.0, -0.3),
            (0.2, 0.1),
            (0.3, 0.0),
            (1.2, 0.0),
            (1.32, -0.8),
            (1.5, -1.1),
            (1.75, -0.2),
            (1.86, -0.05),
        ],
        // Caught, the right foot is dragged up onto its toes, and stays
        // there while that knee is down.
        &[
            (0.0, -0.4),
            (0.25, -0.7),
            (0.5, -0.9),
            (0.7, -1.2),
            (1.0, -1.2),
            (1.12, -0.6),
            (1.3, 0.0),
            (1.6, 0.0),
            (1.7, -0.9),
            (1.85, -1.2),
            (2.0, -0.6),
        ],
    ],
    plant: [
        &[
            (0.0, 0.0),
            (0.27, 0.0),
            (0.31, 1.0),
            (1.3, 1.0),
            (1.34, 0.0),
            (1.84, 0.0),
            (1.88, 1.0),
        ],
        &[
            (0.0, 0.0),
            (0.66, 0.0),
            (0.7, 1.0),
            (1.02, 1.0),
            (1.06, 0.0),
            (1.34, 0.0),
            (1.38, 1.0),
            (1.66, 1.0),
            (1.7, 0.0),
        ],
    ],
    tuck: [
        &[
            (0.0, 0.15),
            (0.25, 0.0),
            (1.35, 0.0),
            (1.5, 0.4),
            (1.75, 0.1),
            (1.85, 0.0),
        ],
        &[
            (0.0, 0.0),
            (0.35, 0.2),
            (0.65, 0.1),
            (0.7, 0.0),
            (1.05, 0.0),
            (1.2, 0.35),
            (1.35, 0.0),
            (1.7, 0.0),
            (1.85, 0.45),
            (2.0, 0.4),
        ],
    ],
    // Both arms fly out in front to break the fall, then pump opposite the
    // legs again as it runs off.
    swing: [
        &[
            (0.0, 0.6),
            (0.15, 1.0),
            (0.35, 1.3),
            (0.55, 0.8),
            (0.7, 0.12),
            (0.95, 0.12),
            (1.12, 0.35),
            (1.38, 0.9),
            (1.85, -0.6),
            (2.0, -0.2),
        ],
        &[
            (0.0, -0.5),
            (0.15, 0.6),
            (0.35, 1.3),
            (0.55, 0.8),
            (0.7, 0.12),
            (0.95, 0.12),
            (1.12, 0.25),
            (1.38, -0.6),
            (1.85, 0.9),
            (2.0, 0.5),
        ],
    ],
    raise: both(&[
        (0.0, 0.05),
        (0.35, 0.35),
        (0.7, 0.2),
        (1.1, 0.2),
        (1.4, 0.08),
    ]),
    elbow: both(&[
        (0.0, 0.9),
        (0.2, 0.4),
        (0.4, 0.2),
        (0.65, 0.1),
        (0.75, 0.4),
        (0.95, 0.35),
        (1.15, 0.6),
        (1.4, 0.95),
        (2.0, 0.95),
    ]),
    // The hands bend back to land flat and take the weight, then let go.
    wrist: both(&[
        (0.0, 0.0),
        (0.5, 0.0),
        (0.68, -1.0),
        (0.75, -1.2),
        (1.05, -1.2),
        (1.25, 0.0),
    ]),
    brace: both(&[
        (0.0, 0.0),
        (0.6, 0.0),
        (0.72, 1.0),
        (1.05, 1.0),
        (1.22, 0.0),
    ]),
    ..REST
};

/// Seconds into `TRIP`'s keys `local` seconds into a trip lasting `hold`
/// seconds longer than the keys: the extra is spent down on the hands.
pub(crate) fn trip_time(local: f32, hold: f32) -> f32 {
    if local < TRIP_DOWN {
        local
    } else if local < TRIP_DOWN + hold {
        TRIP_DOWN
    } else {
        local - hold
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skinned_mesh::test_characters;

    /// Every keyed action: the built-in clips' and the plan-only ones,
    /// named, with how long it runs and whether it loops.
    fn actions() -> impl Iterator<Item = (String, &'static Action<'static>, f32, bool)> {
        AnimationClip::ALL
            .into_iter()
            .filter_map(|clip| {
                Some((
                    format!("{clip:?}"),
                    Action::for_clip(clip)?,
                    clip.duration(),
                    clip.looping(),
                ))
            })
            .chain([(
                "Trip".to_string(),
                &TRIP,
                fascia_ai::plan::TRIP_SECONDS,
                false,
            )])
    }

    /// Every track of `action`, named, with the range its values must stay
    /// in.
    fn tracks<'a>(action: &Action<'a>) -> Vec<(String, Track<'a>, std::ops::RangeInclusive<f32>)> {
        let any = f32::MIN..=f32::MAX;
        let mut all = vec![
            ("rise".to_string(), action.rise, any.clone()),
            ("shift".to_string(), action.shift, any.clone()),
            ("sway".to_string(), action.sway, any.clone()),
            ("tilt".to_string(), action.tilt, any.clone()),
            ("turn".to_string(), action.turn, any.clone()),
            ("list".to_string(), action.list, any.clone()),
            ("lean".to_string(), action.lean, any.clone()),
            ("twist".to_string(), action.twist, any.clone()),
            ("bend".to_string(), action.bend, any.clone()),
            ("nod".to_string(), action.nod, any.clone()),
        ];
        for side in 0..2 {
            let limb = |name: &str| format!("{name}[{side}]");
            all.extend([
                (limb("step"), action.step[side], any.clone()),
                (limb("lift"), action.lift[side], any.clone()),
                (limb("pitch"), action.pitch[side], any.clone()),
                (limb("plant"), action.plant[side], 0.0..=1.0),
                (limb("tuck"), action.tuck[side], 0.0..=0.9),
                (limb("swing"), action.swing[side], any.clone()),
                (limb("raise"), action.raise[side], any.clone()),
                (limb("elbow"), action.elbow[side], any.clone()),
                (limb("wrist"), action.wrist[side], any.clone()),
                (limb("brace"), action.brace[side], 0.0..=1.0),
            ]);
        }
        all
    }

    /// Keys must run forward in time within the clip — a loop's last key
    /// strictly before the seam, where its first key comes round again —
    /// and weights must stay weights.
    #[test]
    fn keys_are_ordered_and_in_range() {
        for (clip, action, duration, looping) in actions() {
            for (name, keys, range) in tracks(action) {
                for pair in keys.windows(2) {
                    assert!(
                        pair[0].0 < pair[1].0,
                        "{clip:?} {name}: key at {}s isn't after {}s",
                        pair[1].0,
                        pair[0].0
                    );
                }
                for &(time, value) in keys {
                    let in_clip = if looping {
                        (0.0..duration).contains(&time)
                    } else {
                        (0.0..=duration).contains(&time)
                    };
                    assert!(
                        in_clip,
                        "{clip:?} {name}: key at {time}s is outside the clip"
                    );
                    assert!(
                        range.contains(&value),
                        "{clip:?} {name}: {value} at {time}s is outside {range:?}"
                    );
                }
            }
        }
    }

    /// Samples every action densely — twice round for a loop, so the seam
    /// is covered — and flags any step in a joint's position that doesn't
    /// shrink when resampled ten times finer: a jump in the pose itself,
    /// rather than just fast motion. The rigs stand on their real floor,
    /// since braced hands reach for it.
    #[test]
    fn actions_are_continuous() {
        const STEPS: usize = 2000;
        for (character, rig) in test_characters() {
            let skeleton = &character.skeleton;
            let threshold = rig.leg_length() * 0.01;
            for (clip, action, duration, looping) in actions() {
                let period = looping.then_some(duration);
                let span = duration * if looping { 2.0 } else { 1.0 };
                let joints = |time: f32| -> Vec<Vec3> {
                    let pose = action_frame(&rig, action, time, period).resolve(&rig);
                    skeleton
                        .world_transforms(&pose)
                        .iter()
                        .map(|m| m.transform_point3(Vec3::ZERO))
                        .collect()
                };
                let max_jump = |a: &[Vec3], b: &[Vec3]| {
                    a.iter()
                        .zip(b)
                        .map(|(a, b)| a.distance(*b))
                        .fold(0.0, f32::max)
                };
                let mut prev = joints(0.0);
                for step in 1..=STEPS {
                    let time = span * step as f32 / STEPS as f32;
                    let now = joints(time);
                    let jump = max_jump(&prev, &now);
                    if jump >= threshold {
                        let start = span * (step - 1) as f32 / STEPS as f32;
                        let mut last = prev.clone();
                        let mut finer = 0.0f32;
                        for j in 1..=10 {
                            let next = joints(start + span * j as f32 / (10 * STEPS) as f32);
                            finer = finer.max(max_jump(&last, &next));
                            last = next;
                        }
                        assert!(
                            finer < jump * 0.5,
                            "{clip:?}: pose pops by {finer:.5} at {start:.4}s"
                        );
                    }
                    prev = now;
                }
            }
        }
    }
}
