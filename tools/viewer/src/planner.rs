//! Compiles animation plans (`fascia_ai::plan`) into motion.
//!
//! A plan says *what* happens and when — walk, then jump, waving while
//! walking. This module decides *how*, out of the parts the built-in clips
//! are made of, so a planned motion is held to the same standard:
//!
//! - **The body** (pelvis and legs) is a sequence of segments, one per
//!   gait, crouch, jump, fall, push or trip, with idle standing filling the
//!   gaps.
//!   Gaits come from `gait_frame` and the rest from `action_frame`, so feet
//!   are IK-planted throughout. Changes blend the way `animation.rs` blends
//!   clips: gait to gait by their parameters, keeping the feet in step;
//!   anything else by easing out the offset from the pose being left
//!   (inertial blending), over longer for a bigger change of height. A
//!   moving gait stops with steps before anything else — except a trip,
//!   which it runs straight into.
//! - **Gestures** layer on top for the part of the body they drive. A lean
//!   turns the chest, a look turns the head, and a reach or wave takes an
//!   arm over by giving its wrist a target that the arm IK in `pose.rs`
//!   reaches (targets are relative to the chest, so they follow a lean).
//!   Each eases in and out, handing the arm back to whatever the body is
//!   doing. A stumble is the one gesture that reaches below the waist: it
//!   dips and tips the pelvis while the gait under it keeps the feet going.
//!
//! The result is sampled at `exchange::FPS` and reduced to keys, so what a
//! plan makes is an ordinary custom clip the user can keep editing.

use crate::action::{action_frame, trip_time, Action, FALL, JUMP, PUSHED, REST, TRIP};
use crate::animation::AnimationClip;
use crate::exchange::{self, Baked, FPS};
use crate::keyframe::CustomClip;
use crate::pose::{gait_frame_legs, sample_keys, sense, smoothstep, Frame, Gait};
use crate::rig::Rig;
use crate::skeleton::Skeleton;
use fascia_ai::plan::{
    ActionKind, AnimationPlan, GaitKind, LookDirection, PlannedAction, ReachDirection, TRIP_SECONDS,
};
use glam::{Quat, Vec3};

/// What drives the pelvis and legs over one stretch of the plan.
enum Body {
    /// A gait, stepping `rate` cycles per second.
    Gait {
        gait: Gait,
        rate: f32,
    },
    Crouch {
        depth: f32,
    },
    /// The built-in jump `count` times, its flight scaled by `rise`.
    Jump {
        count: u32,
        rise: Vec<(f32, f32)>,
    },
    Fall,
    Pushed,
    /// The keyed trip, spending `hold` seconds longer than its keys down on
    /// its hands.
    Trip {
        hold: f32,
    },
}

/// How a gait segment takes over from the gait before it: the gait's
/// parameters and its cadence both blend, so the planted foot neither
/// skates nor changes speed abruptly.
#[derive(Clone, Copy)]
struct GaitBlend {
    from: Gait,
    from_rate: f32,
    seconds: f32,
}

struct Segment {
    start: f32,
    end: f32,
    body: Body,
    /// Gait phase, in cycles, at `start`: carried across consecutive gaits
    /// so their steps line up.
    phase: f32,
    /// A gait's blend in from the one before (from standing, after
    /// something that isn't a gait).
    blend_in: Option<GaitBlend>,
    /// Seconds at the end of a gait spent coming to a stop, when what
    /// follows isn't a gait, so the next action starts with the feet under
    /// the hips instead of gliding them there. A stop takes steps, as a
    /// person's does: the stride shrinks to nothing over the first `shrink`
    /// seconds at the gait's own cadence, then each foot takes one last
    /// step of no length.
    settle: f32,
    shrink: f32,
    /// The gait each leg last landed with in the segment before, for a
    /// foot still planted (or still swinging) as this one begins.
    landed_before: Option<[Gait; 2]>,
}

/// Integral of `smoothstep` from 0 to `u`.
fn smoothstep_integral(u: f32) -> f32 {
    let u = u.clamp(0.0, 1.0);
    u * u * u - 0.5 * u * u * u * u
}

impl Segment {
    /// For a gait segment, the body's gait `local` seconds in and the phase
    /// it's at: its own gait and cadence, blended in from the previous gait
    /// and settled out toward standing.
    fn gait_at(&self, local: f32) -> Option<(Gait, f32)> {
        let Body::Gait { gait, rate } = &self.body else {
            return None;
        };
        let duration = self.end - self.start;
        let mut current = *gait;
        let mut phase = self.phase;
        let mut blended = 0.0;
        if let Some(blend) = self.blend_in {
            let into = local.min(blend.seconds);
            phase += blend.from_rate * into
                + (rate - blend.from_rate)
                    * blend.seconds
                    * smoothstep_integral(into / blend.seconds);
            if local < blend.seconds {
                current = Gait::lerp(&blend.from, gait, smoothstep(local / blend.seconds));
            }
            blended = blend.seconds;
        }
        phase += rate * (local - blended).max(0.0);
        let settle_from = duration - self.settle;
        if self.settle > 0.0 && local > settle_from {
            let stopped = smoothstep((local - settle_from) / self.shrink.max(1e-3));
            current = Gait::lerp(&current, &standing().0, stopped);
        }
        Some((current, phase))
    }

    /// For a gait segment, each leg's gait `local` seconds in. While a
    /// foot is planted it keeps the gait it landed with; through its swing
    /// it eases over to the body's current gait, landing with that. So
    /// changes of stride only ever happen in the air.
    fn legs_at(&self, local: f32) -> Option<[Gait; 2]> {
        let (current, phase) = self.gait_at(local)?;
        if self.blend_in.is_none() && self.settle <= 0.0 && self.landed_before.is_none() {
            return Some([current; 2]);
        }
        Some(std::array::from_fn(|side| {
            let landed = self.landed(side, local);
            let leg_phase = phase + 0.5 * side as f32;
            let into = leg_phase - leg_phase.floor();
            let duty = landed.duty();
            if into < duty {
                landed
            } else {
                Gait::lerp(&landed, &current, smoothstep((into - duty) / (1.0 - duty)))
            }
        }))
    }

    /// The gait the leg on `side` last landed with, `local` seconds in.
    fn landed(&self, side: usize, local: f32) -> Gait {
        let (_, phase) = self.gait_at(local).expect("a gait segment");
        // The legs run half a cycle apart (see `gait_frame_legs`).
        let offset = 0.5 * side as f32;
        self.gait_at_phase(side, (phase + offset).floor() - offset)
    }

    /// The body's gait when the phase reached `target` — or, if that was
    /// before this segment began, what the leg on `side` landed with then.
    /// Phase only ever advances, so bisect for the moment.
    fn gait_at_phase(&self, side: usize, target: f32) -> Gait {
        let at = |local: f32| self.gait_at(local).expect("a gait segment");
        let duration = self.end - self.start;
        if target <= self.phase {
            return self.landed_before.map_or(at(0.0).0, |landed| landed[side]);
        }
        if at(duration).1 <= target {
            return at(duration).0;
        }
        let (mut early, mut late) = (0.0, duration);
        for _ in 0..30 {
            let mid = 0.5 * (early + late);
            if at(mid).1 < target {
                early = mid;
            } else {
                late = mid;
            }
        }
        at(late).0
    }
}

/// A plan ready to be sampled at any time.
pub struct Compiled<'a> {
    plan: &'a AnimationPlan,
    segments: Vec<Segment>,
}

fn gait_clip(gait: GaitKind) -> AnimationClip {
    match gait {
        GaitKind::Idle => AnimationClip::Idle,
        GaitKind::Walk => AnimationClip::Walk,
        GaitKind::Run => AnimationClip::Run,
        GaitKind::Sprint => AnimationClip::Sprint,
        GaitKind::CrouchWalk => AnimationClip::CrouchWalk,
    }
}

/// The idle gait and its cadence.
fn standing() -> (Gait, f32) {
    let gait = Gait::for_clip(AnimationClip::Idle).expect("idle is a gait");
    (gait, 1.0 / gait.period)
}

fn idle() -> Body {
    let (gait, rate) = standing();
    Body::Gait { gait, rate }
}

/// The body motion an action lasting `duration` seconds drives, if it
/// drives the body.
fn body_of(kind: &ActionKind, duration: f32) -> Option<Body> {
    Some(match kind {
        ActionKind::Gait { gait, speed } => {
            let gait = Gait::for_clip(gait_clip(*gait)).expect("every gait kind is a gait clip");
            Body::Gait {
                rate: speed / gait.period,
                gait,
            }
        }
        ActionKind::Crouch { depth } => Body::Crouch { depth: *depth },
        ActionKind::Jump { count, height } => Body::Jump {
            count: *count,
            // Only the flight scales; the dip and the landing stay as deep.
            rise: JUMP
                .rise
                .iter()
                .map(|&(t, v)| (t, if v > 0.0 { v * height } else { v }))
                .collect(),
        },
        ActionKind::Fall => Body::Fall,
        ActionKind::Pushed => Body::Pushed,
        ActionKind::Trip => Body::Trip {
            hold: (duration - TRIP_SECONDS).max(0.0),
        },
        _ => return None,
    })
}

/// Seconds the built-in jump takes, from its keys.
pub fn jump_seconds() -> f32 {
    let tracks = [JUMP.rise, JUMP.tilt, JUMP.lean, JUMP.nod]
        .into_iter()
        .chain(JUMP.pitch)
        .chain(JUMP.plant)
        .chain(JUMP.tuck)
        .chain(JUMP.swing)
        .chain(JUMP.raise)
        .chain(JUMP.elbow);
    tracks
        .filter_map(|track| track.last())
        .map(|&(t, _)| t)
        .fold(0.0, f32::max)
}

/// How long a gesture takes to ease in and out.
fn fade_seconds(action: &PlannedAction) -> f32 {
    (action.duration / 3.0).min(0.35)
}

/// How quickly a gait may change speed, in leg lengths per second per
/// second (about 1.8 m/s²): a sprint doesn't become a walk in half a
/// second without the planted foot skating.
const GAIT_ACCELERATION: f32 = 2.0;

/// How long the change into a trip takes. A trip is sudden, and its first
/// keys already carry a runner's lean, so the running pose only has a
/// moment to hand over.
const TRIP_BLEND_SECONDS: f32 = 0.2;

/// How long a change of gait takes: long enough to change floor speed at
/// `GAIT_ACCELERATION`, within limits.
fn gait_change_seconds(from: (Gait, f32), to: (Gait, f32)) -> f32 {
    let speed = |(gait, rate): (Gait, f32)| gait.floor_speed() * rate * gait.period;
    ((speed(from) - speed(to)).abs() / GAIT_ACCELERATION).clamp(0.5, 1.5)
}

impl<'a> Compiled<'a> {
    pub fn new(plan: &'a AnimationPlan) -> Self {
        let mut body: Vec<(f32, f32, Body)> = plan
            .actions
            .iter()
            .filter_map(|a| Some((a.start, a.end(), body_of(&a.kind, a.duration)?)))
            .collect();
        body.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Fill the gaps with standing — except after being knocked down,
        // which holds where it ended, as the built-in clip does: there's no
        // getting-up motion to stand back up with.
        let mut spans: Vec<(f32, f32, Body)> = Vec::new();
        let mut time = 0.0;
        let fill = |spans: &mut Vec<(f32, f32, Body)>, from: f32, to: f32| match spans.last_mut() {
            Some(last) if matches!(last.2, Body::Pushed) => last.1 = to,
            _ => spans.push((from, to, idle())),
        };
        for (start, end, motion) in body {
            if start > time + 1e-4 {
                fill(&mut spans, time, start);
            }
            spans.push((start, end, motion));
            time = end;
        }
        if spans.is_empty() || time < plan.duration - 1e-4 {
            fill(&mut spans, time, plan.duration.max(time + 0.1));
        }

        // How fast each stretch's floor runs, if it's a gait.
        let speeds: Vec<Option<f32>> = spans
            .iter()
            .map(|(_, _, body)| match body {
                Body::Gait { gait, rate } => Some(gait.floor_speed() * rate * gait.period),
                _ => None,
            })
            .collect();
        let trips: Vec<bool> = spans
            .iter()
            .map(|(_, _, body)| matches!(body, Body::Trip { .. }))
            .collect();
        let mut segments: Vec<Segment> = Vec::with_capacity(spans.len());
        let mut phase = 0.0;
        for (index, (start, end, body)) in spans.into_iter().enumerate() {
            let duration = end - start;
            let own = match &body {
                Body::Gait { gait, rate } => Some((*gait, *rate)),
                _ => None,
            };
            // A gait that's moving stops, with steps, before standing or
            // whatever isn't a gait — except a trip, which is what happens
            // when it doesn't stop.
            let trips_next = trips.get(index + 1).copied().unwrap_or(false);
            let stops_next = match speeds.get(index + 1) {
                _ if trips_next => false,
                Some(Some(next)) => *next < 1e-3,
                Some(None) => true,
                None => false,
            };
            let (settle, shrink) = match own {
                Some((gait, rate)) if gait.floor_speed() > 1e-3 && stops_next => {
                    let shrink = gait_change_seconds((gait, rate), standing());
                    let settle = (shrink + 1.0 / rate).min(duration * 0.6);
                    (settle, shrink.min(settle))
                }
                _ => (0.0, 0.0),
            };
            let blend_in = match (own, segments.last()) {
                (Some(own), Some(previous)) => {
                    let (from, from_rate) = match previous.body {
                        // A gait that stopped hands over standing, at its
                        // own cadence.
                        Body::Gait { rate, .. } if previous.settle > 0.0 => (standing().0, rate),
                        Body::Gait { gait, rate } => (gait, rate),
                        _ => standing(),
                    };
                    Some(GaitBlend {
                        from,
                        from_rate,
                        seconds: gait_change_seconds((from, from_rate), own)
                            .min(duration - settle)
                            .max(1e-3),
                    })
                }
                _ => None,
            };
            let landed_before = match (own, segments.last()) {
                (Some(_), Some(previous)) if matches!(previous.body, Body::Gait { .. }) => {
                    let end = previous.end - previous.start;
                    Some(std::array::from_fn(|side| previous.landed(side, end)))
                }
                _ => None,
            };
            let segment = Segment {
                start,
                end,
                body,
                phase,
                blend_in,
                settle,
                shrink,
                landed_before,
            };
            if let Some((_, end_phase)) = segment.gait_at(duration) {
                phase = end_phase;
            }
            segments.push(segment);
        }
        Self { plan, segments }
    }

    /// Segment `index`'s own frame at `time`. A gait includes its own
    /// blending; anything else is unblended.
    fn segment_frame(&self, rig: &Rig, index: usize, time: f32) -> Frame {
        let segment = &self.segments[index];
        let local = (time - segment.start).max(0.0);
        match &segment.body {
            Body::Gait { .. } => {
                let (gait, phase) = segment.gait_at(local).expect("a gait segment");
                let [left, right] = segment.legs_at(local).expect("a gait segment");
                gait_frame_legs(rig, &gait, [&left, &right], phase)
            }
            Body::Crouch { depth } => {
                // Hips down and back, chest forward over the knees to stay
                // balanced over the feet, head up to keep looking ahead.
                let rise = [(0.0, -0.42 * depth)];
                let shift = [(0.0, -0.05 * depth)];
                let tilt = [(0.0, 0.35 * depth)];
                let lean = [(0.0, 0.45 * depth)];
                let nod = [(0.0, -0.3 * depth)];
                let swing = [(0.0, 0.25 * depth)];
                let elbow = [(0.0, 0.1 + 0.3 * depth)];
                let action = Action {
                    rise: &rise,
                    shift: &shift,
                    tilt: &tilt,
                    lean: &lean,
                    nod: &nod,
                    swing: [&swing, &swing],
                    elbow: [&elbow, &elbow],
                    ..REST
                };
                action_frame(rig, &action, 0.0, None)
            }
            Body::Jump { count, rise } => {
                let length = jump_seconds();
                let into = if local < *count as f32 * length {
                    local % length
                } else {
                    length
                };
                action_frame(rig, &Action { rise, ..JUMP }, into, None)
            }
            Body::Fall => action_frame(rig, &FALL, local, Some(AnimationClip::Fall.duration())),
            Body::Pushed => action_frame(rig, &PUSHED, local, None),
            Body::Trip { hold } => action_frame(rig, &TRIP, trip_time(local, *hold), None),
        }
    }

    /// How long the change into segment `index` takes: longer for a bigger
    /// change of height (getting up off the floor), never longer than the
    /// segment itself.
    fn blend_seconds(&self, rig: &Rig, index: usize) -> f32 {
        let segment = &self.segments[index];
        if matches!(segment.body, Body::Trip { .. }) {
            return TRIP_BLEND_SECONDS.min(segment.end - segment.start);
        }
        let from = self.segment_frame(rig, index - 1, segment.start);
        let to = self.segment_frame(rig, index, segment.start);
        let distance = (from.pelvis_offset() - to.pelvis_offset()).length();
        (0.4 + distance)
            .min(1.2)
            .min(segment.end - segment.start)
            .max(1e-3)
    }

    /// The body's frame at `time`, blended in from the segment before.
    fn body_frame(&self, rig: &Rig, time: f32) -> Frame {
        let index = self
            .segments
            .iter()
            .rposition(|s| s.start <= time)
            .unwrap_or(0);
        let frame = self.segment_frame(rig, index, time);
        if index == 0 {
            return frame;
        }
        let (previous, segment) = (&self.segments[index - 1], &self.segments[index]);
        // Gait to gait is continuous by construction (see `GaitBlend`).
        if matches!(
            (&previous.body, &segment.body),
            (Body::Gait { .. }, Body::Gait { .. })
        ) {
            return frame;
        }
        // Anything else eases out the offset from the pose being left.
        let blend = (time - segment.start) / self.blend_seconds(rig, index);
        if blend >= 1.0 {
            return frame;
        }
        let from = self.segment_frame(rig, index - 1, segment.start);
        let to = self.segment_frame(rig, index, segment.start);
        frame.with_offset(&from.offset_from(&to, rig), smoothstep(blend))
    }

    /// The whole frame at `time` before any loop seam: the body, then each
    /// gesture running then, torso first since the arms reach from it.
    fn raw_frame(&self, rig: &Rig, time: f32) -> Frame {
        let mut frame = self.body_frame(rig, time);
        let running: Vec<&PlannedAction> = self
            .plan
            .actions
            .iter()
            .filter(|a| a.start <= time && time <= a.end())
            .collect();
        let order = |kind: &ActionKind| match kind {
            ActionKind::Lean { .. } | ActionKind::Stumble { .. } => 0,
            ActionKind::Look { .. } | ActionKind::Nod { .. } | ActionKind::ShakeHead { .. } => 1,
            _ => 2,
        };
        let mut gestures: Vec<&PlannedAction> = running
            .into_iter()
            .filter(|a| body_of(&a.kind, a.duration).is_none())
            .collect();
        gestures.sort_by_key(|a| order(&a.kind));
        for action in gestures {
            apply_gesture(rig, &mut frame, action, time);
        }
        frame
    }

    /// The frame at `time`. A looping plan eases its last moments into its
    /// first frame, so the loop has no seam.
    pub fn frame(&self, rig: &Rig, time: f32) -> Frame {
        let duration = self.plan.duration;
        let frame = self.raw_frame(rig, time);
        if !self.plan.looping {
            return frame;
        }
        let seam = (duration / 4.0).min(0.5);
        let into = (time - (duration - seam)) / seam;
        if into <= 0.0 {
            return frame;
        }
        let first = self.raw_frame(rig, 0.0);
        let last = self.raw_frame(rig, duration);
        frame.with_offset(&first.offset_from(&last, rig), 1.0 - smoothstep(into))
    }

    /// What a model should know about how this plan was realised, beyond
    /// what the evaluation measures: limits of the runtime that no change
    /// to the plan can fix.
    pub fn notes(&self) -> Vec<String> {
        let changes_speed = self.segments.iter().any(|segment| {
            segment.settle > 0.0
                || segment.blend_in.is_some_and(|blend| match segment.body {
                    Body::Gait { gait, rate } => {
                        let speed = |gait: Gait, rate: f32| gait.floor_speed() * rate * gait.period;
                        (speed(blend.from, blend.from_rate) - speed(gait, rate)).abs() > 0.3
                    }
                    _ => false,
                })
        });
        let mut notes = Vec::new();
        if changes_speed {
            notes.push(
                "Gaits are generated in place, so starting, stopping or changing gait changes the \
                 stride over a step or two, and planted feet can slip briefly while it does; the \
                 evaluation reports it. That's a current limit of the runtime, not of this plan: \
                 longer gait actions give it more time, but don't try to correct it otherwise."
                    .to_string(),
            );
        }
        notes
    }

    /// The plan sampled at `FPS`, first frame to last.
    pub fn bake(&self, rig: &Rig) -> Baked {
        let duration = self.plan.duration;
        let count = (duration * FPS).round().max(1.0) as usize;
        let frames = (0..=count)
            .map(|frame| {
                let time = (frame as f32 / FPS).min(duration);
                self.frame(rig, time).resolve(rig)
            })
            .collect();
        Baked {
            name: self.plan.name.clone(),
            duration,
            looping: self.plan.looping,
            frames,
        }
    }
}

/// The plan as an editable custom clip, with notes on how it was realised
/// (see `Compiled::notes`).
pub fn compile(plan: &AnimationPlan, skeleton: &Skeleton, rig: &Rig) -> (CustomClip, Vec<String>) {
    let compiled = Compiled::new(plan);
    let clip = exchange::to_custom_clip(&compiled.bake(rig), skeleton, rig);
    (clip, compiled.notes())
}

/// Rotation about `axis` turning `from` toward `toward` by `angle`.
fn turn_toward(axis: Vec3, from: Vec3, toward: Vec3, angle: f32) -> Quat {
    Quat::from_axis_angle(axis, sense(axis, from, toward) * angle)
}

/// Layers one gesture onto `frame` at `time`.
fn apply_gesture(rig: &Rig, frame: &mut Frame, action: &PlannedAction, time: f32) {
    let basis = rig.basis;
    let local = time - action.start;
    let fade = fade_seconds(action);
    let weight = smoothstep(local / fade) * smoothstep((action.end() - time) / fade);
    // How far through the part between easing in and out, 0..1.
    let held = ((local - fade) / (action.duration - 2.0 * fade).max(1e-3)).clamp(0.0, 1.0);
    let (left_turn, up_turn) = (
        |angle: f32| turn_toward(basis.up, basis.forward, -basis.right, angle),
        |angle: f32| rig.lean(-angle),
    );

    match &action.kind {
        ActionKind::Lean {
            forward_deg,
            side_deg,
            twist_deg,
        } => {
            let turn = left_turn(twist_deg.to_radians())
                * turn_toward(basis.forward, basis.right, -basis.up, side_deg.to_radians())
                * rig.lean(forward_deg.to_radians());
            let turn = Quat::IDENTITY.slerp(turn, weight);
            // The head goes most of the way with the chest.
            frame.turn_upper_body(turn, Quat::IDENTITY.slerp(turn, 0.7));
        }
        ActionKind::Look { direction, degrees } => {
            let angle = degrees.to_radians();
            let turn = match direction {
                LookDirection::Left => left_turn(angle),
                LookDirection::Right => left_turn(-angle),
                LookDirection::Up => up_turn(angle),
                LookDirection::Down => up_turn(-angle),
            };
            frame.turn_upper_body(Quat::IDENTITY, Quat::IDENTITY.slerp(turn, weight));
        }
        ActionKind::Nod { cycles } => {
            let dip = (std::f32::consts::PI * cycles * held).sin().powi(2);
            frame.turn_upper_body(Quat::IDENTITY, up_turn(-0.3 * dip * weight));
        }
        ActionKind::ShakeHead { cycles } => {
            let swing = (std::f32::consts::TAU * cycles * held).sin();
            frame.turn_upper_body(Quat::IDENTITY, left_turn(0.45 * swing * weight));
        }
        ActionKind::Reach {
            hand,
            direction,
            extension,
        } => {
            let [forward, up, right] = frame.chest_axes(rig);
            for &side in hand.sides() {
                let out = if side == 0 { -right } else { right };
                let (aim, pole) = match direction {
                    ReachDirection::Forward => (forward, -up + out * 0.6),
                    ReachDirection::ForwardUp => (forward + up, -up + out),
                    ReachDirection::Up => (up + out * 0.15, out - forward * 0.3),
                    ReachDirection::Side => (out, -forward - up * 0.3),
                    ReachDirection::ForwardDown => (forward - up, -up + out * 0.6),
                    ReachDirection::Down => (-up + out * 0.2 + forward * 0.1, -forward),
                    ReachDirection::Across => (forward - out * 0.75, -up + out * 0.4),
                    ReachDirection::Back => (-forward - up, out - up * 0.5),
                };
                let length = arm_length(rig, side);
                let target = frame.shoulder(rig, side) + aim.normalize() * extension * length;
                let arm = frame.reaching_arm(rig, side, target, pole, 0.0);
                frame.blend_arm(side, &arm, weight);
            }
        }
        ActionKind::Wave { hand, cycles } => {
            let [forward, up, right] = frame.chest_axes(rig);
            let swing = (std::f32::consts::TAU * cycles * held).sin();
            for &side in hand.sides() {
                let out = if side == 0 { -right } else { right };
                let length = arm_length(rig, side);
                // The hand up beside the head, the forearm upright, rocking
                // side to side about the elbow.
                let target = frame.shoulder(rig, side)
                    + (up * 0.78 + out * (0.38 + 0.16 * swing) + forward * 0.12) * length;
                let arm = frame.reaching_arm(rig, side, target, out - up * 0.4, 0.0);
                frame.blend_arm(side, &arm, weight);
            }
        }
        ActionKind::HandsOnHips => {
            let [forward, up, right] = frame.chest_axes(rig);
            let leg = rig.leg_length();
            for side in 0..2 {
                let out = if side == 0 { -right } else { right };
                let Some(hip) = frame.hip(rig, side) else {
                    continue;
                };
                // The wrist on the top of the hip bone, elbow out and back.
                let target = hip + (out * 0.1 + up * 0.08 - forward * 0.02) * leg;
                let arm = frame.reaching_arm(rig, side, target, out - forward * 0.8, 0.0);
                frame.blend_arm(side, &arm, weight);
            }
        }
        ActionKind::Stumble { severity } => {
            stumble(rig, frame, *severity, local / action.duration);
        }
        ActionKind::Gait { .. }
        | ActionKind::Crouch { .. }
        | ActionKind::Jump { .. }
        | ActionKind::Fall
        | ActionKind::Pushed
        | ActionKind::Trip => {}
    }
}

/// A stumble's shape over its length (`u` 0..1), at full severity. The
/// lurch comes fast and the recovery overshoots upright before settling,
/// the way a body throws itself back to get its feet under it again.
mod stumbling {
    /// How far the pelvis drops, in leg lengths.
    pub const DROP: &[(f32, f32)] = &[
        (0.0, 0.0),
        (0.22, 0.1),
        (0.4, 0.14),
        (0.7, 0.03),
        (1.0, 0.0),
    ];
    /// How far the pelvis and, further, the chest pitch forward, radians.
    pub const TILT: &[(f32, f32)] = &[(0.0, 0.0), (0.3, 0.25), (0.6, -0.05), (1.0, 0.0)];
    pub const LEAN: &[(f32, f32)] = &[
        (0.0, 0.0),
        (0.28, 0.6),
        (0.42, 0.55),
        (0.62, -0.14),
        (0.8, 0.04),
        (1.0, 0.0),
    ];
    /// Side bend toward the right shoulder, radians: a stumble is rarely
    /// square.
    pub const BEND: &[(f32, f32)] = &[(0.0, 0.0), (0.3, 0.12), (0.6, -0.08), (1.0, 0.0)];
    /// How much of the arms the stumble takes from the gait...
    pub const ARMS: &[(f32, f32)] = &[(0.0, 0.0), (0.14, 1.0), (0.72, 1.0), (1.0, 0.0)];
    /// ...and how far they've gone from flung forward to held out wide.
    pub const WIDE: &[(f32, f32)] = &[(0.0, 0.0), (0.3, 0.0), (0.5, 1.0), (1.0, 1.0)];
}

/// Layers a stumble `u` (0..1) of the way through onto `frame`, scaled by
/// `severity`: the pelvis dips and tips with the planted feet left where
/// they are, the chest pitches over and comes back, the head stays up
/// looking where it's going, and the arms fling forward then out wide.
fn stumble(rig: &Rig, frame: &mut Frame, severity: f32, u: f32) {
    use stumbling::*;
    let basis = rig.basis;
    let at = |track: &[(f32, f32)]| sample_keys(track, u.clamp(0.0, 1.0), None);
    frame.sink(rig, at(DROP) * severity, at(TILT) * severity);
    let turn = turn_toward(basis.forward, basis.right, -basis.up, at(BEND) * severity)
        * rig.lean(at(LEAN) * severity);
    // The head goes only partway with the chest, so the eyes stay ahead.
    frame.turn_upper_body(turn, Quat::IDENTITY.slerp(turn, 0.35));
    let weight = at(ARMS) * severity.sqrt();
    if weight <= 0.0 {
        return;
    }
    let wide = at(WIDE);
    let [forward, up, right] = frame.chest_axes(rig);
    for side in 0..2 {
        let out = if side == 0 { -right } else { right };
        let flung = (forward * 0.9 - up * 0.25 + out * 0.35).normalize();
        let balance = (out + up * 0.25 + forward * 0.2).normalize();
        let aim = flung.lerp(balance, wide).normalize();
        let pole = (-up + out * 0.5).lerp(-forward - up * 0.3, wide);
        let target = frame.shoulder(rig, side) + aim * 0.9 * arm_length(rig, side);
        let arm = frame.reaching_arm(rig, side, target, pole, 0.0);
        frame.blend_arm(side, &arm, weight);
    }
}

/// Shoulder to wrist, along the bones, in the bind pose.
fn arm_length(rig: &Rig, side: usize) -> f32 {
    let arm = rig.arms[side];
    (arm.elbow_bind - arm.shoulder_bind).length() + (arm.wrist_bind - arm.elbow_bind).length()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skinned_mesh::test_characters;
    use fascia_ai::plan::parse_plan;
    use serde_json::json;

    fn plan(actions: serde_json::Value) -> AnimationPlan {
        parse_plan("Test", false, None, &actions).unwrap().0
    }

    fn joint_positions(skeleton: &Skeleton, pose: &[crate::skeleton::JointPose]) -> Vec<Vec3> {
        skeleton
            .world_transforms(pose)
            .iter()
            .map(|m| m.transform_point3(Vec3::ZERO))
            .collect()
    }

    #[test]
    fn the_plan_language_knows_how_long_a_jump_takes() {
        assert!((jump_seconds() - fascia_ai::plan::JUMP_SECONDS).abs() < 1e-4);
        let pushed_end = [PUSHED.rise, PUSHED.shift, PUSHED.lean, PUSHED.nod]
            .into_iter()
            .chain(PUSHED.wrist)
            .chain(PUSHED.brace)
            .filter_map(|t| t.last())
            .map(|&(t, _)| t)
            .fold(0.0, f32::max);
        assert!((pushed_end - fascia_ai::plan::PUSHED_SECONDS).abs() < 1e-4);
    }

    /// A reach lands the wrist where it was aimed, for every direction and
    /// either arm, on both characters — and the elbow faces the pole.
    #[test]
    fn reaching_arms_land_on_their_targets() {
        for (character, rig) in test_characters() {
            let frame =
                Compiled::new(&plan(json!([{ "type": "idle", "duration": 1 }]))).frame(&rig, 0.0);
            let [forward, up, right] = frame.chest_axes(&rig);
            for side in 0..2 {
                let length = arm_length(&rig, side);
                let out = if side == 0 { -right } else { right };
                for aim in [forward, up, out, forward - up, forward - out * 0.75] {
                    let target = frame.shoulder(&rig, side) + aim.normalize() * 0.8 * length;
                    let pole = -up + out * 0.5;
                    let mut posed = frame;
                    let arm = posed.reaching_arm(&rig, side, target, pole, 0.0);
                    posed.blend_arm(side, &arm, 1.0);
                    let joints = joint_positions(&character.skeleton, &posed.resolve(&rig));
                    let bones = rig.arms[side];
                    let wrist = joints[bones.hand.unwrap()];
                    assert!(
                        wrist.distance(target) < 0.01 * length,
                        "side {side} aim {aim:?}: wrist {wrist:?} missed {target:?}"
                    );
                    let elbow = joints[bones.fore.unwrap()];
                    let shoulder = joints[bones.upper.unwrap()];
                    let axis = (wrist - shoulder).normalize();
                    let bend = elbow - shoulder;
                    let bend = bend - axis * bend.dot(axis);
                    assert!(
                        bend.dot(pole - axis * pole.dot(axis)) > 0.0,
                        "side {side} aim {aim:?}: elbow bends away from the pole"
                    );
                }
            }
        }
    }

    /// Whatever the plan, the motion never pops: any step between frames
    /// shrinks when resampled ten times finer (fast motion does; a jump in
    /// the pose itself doesn't), across body changes and gestures easing in
    /// and out.
    #[test]
    fn plans_are_continuous() {
        let plan = plan(json!([
            { "type": "walk", "duration": 2 },
            { "type": "wave", "hand": "right", "start": 0.5, "duration": 2.5 },
            { "type": "run", "duration": 1 },
            { "type": "crouch", "depth": 0.8, "duration": 1 },
            { "type": "look", "direction": "left", "start": 3, "duration": 1 },
            { "type": "jump", "height": 1.2 },
            { "type": "pushed" },
            { "type": "idle", "duration": 1.5 },
            { "type": "lean", "forward_deg": 30, "twist_deg": 20, "start": 9.6, "duration": 1 },
            { "type": "reach", "hand": "both", "direction": "up", "start": 9.7, "duration": 1 },
        ]));
        const STEPS_PER_SECOND: f32 = 60.0;
        for (character, rig) in test_characters() {
            let compiled = Compiled::new(&plan);
            let joints = |time: f32| {
                joint_positions(
                    &character.skeleton,
                    &compiled.frame(&rig, time).resolve(&rig),
                )
            };
            let max_jump = |a: &[Vec3], b: &[Vec3]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| a.distance(*b))
                    .fold(0.0, f32::max)
            };
            let threshold = rig.leg_length() * 0.01;
            let steps = (plan.duration * STEPS_PER_SECOND) as usize;
            let step = plan.duration / steps as f32;
            let mut previous = joints(0.0);
            for index in 1..=steps {
                let now = joints(index as f32 * step);
                let jump = max_jump(&previous, &now);
                if jump >= threshold {
                    let start = (index - 1) as f32 * step;
                    let mut last = previous.clone();
                    let mut finer = 0.0f32;
                    for j in 1..=10 {
                        let next = joints(start + step * j as f32 / 10.0);
                        finer = finer.max(max_jump(&last, &next));
                        last = next;
                    }
                    assert!(finer < jump * 0.5, "pose pops by {finer:.4} at {start:.3}s");
                }
                previous = now;
            }
        }
    }

    #[test]
    fn a_looping_plan_ends_where_it_starts() {
        let (plan, _) = parse_plan(
            "Loop",
            true,
            None,
            &json!([
                { "type": "walk", "duration": 1.5 },
                { "type": "reach", "hand": "left", "direction": "side", "start": 0.3, "duration": 1.5 },
            ]),
        )
        .unwrap();
        for (character, rig) in test_characters() {
            let compiled = Compiled::new(&plan);
            let first = joint_positions(
                &character.skeleton,
                &compiled.frame(&rig, 0.0).resolve(&rig),
            );
            let last = joint_positions(
                &character.skeleton,
                &compiled.frame(&rig, plan.duration).resolve(&rig),
            );
            let gap = first
                .iter()
                .zip(&last)
                .map(|(a, b)| a.distance(*b))
                .fold(0.0, f32::max);
            assert!(gap < rig.leg_length() * 0.01, "seam gap {gap}");
        }
    }

    /// A wave puts the hand above the head; hands on hips put the wrists
    /// beside the hips; a crouch lowers the pelvis with the feet still on
    /// the floor.
    #[test]
    fn gestures_and_body_actions_do_what_they_say() {
        let plan = plan(json!([
            { "type": "wave", "hand": "left", "duration": 2 },
            { "type": "hands_on_hips", "duration": 1 },
            { "type": "crouch", "depth": 1, "duration": 1 },
        ]));
        for (character, rig) in test_characters() {
            let compiled = Compiled::new(&plan);
            let up = rig.basis.up;
            let at = |time: f32| {
                joint_positions(
                    &character.skeleton,
                    &compiled.frame(&rig, time).resolve(&rig),
                )
            };
            let rest = at(0.0);
            let head = rig.head.unwrap();
            let hand = |side: usize| rig.arms[side].hand.unwrap();

            let waving = at(1.0);
            assert!(
                waving[hand(0)].dot(up) > rest[head].dot(up),
                "wave hand below head"
            );
            assert!(
                (waving[hand(1)] - rest[hand(1)]).length() < rig.leg_length() * 0.05,
                "the other hand should stay put"
            );

            let akimbo = at(2.5);
            for side in 0..2 {
                let hip = rig.legs[side].unwrap().hip;
                let gap = akimbo[hand(side)] - akimbo[hip];
                assert!(
                    gap.length() < rig.leg_length() * 0.3,
                    "side {side}: wrist {:.3} from the hip",
                    gap.length()
                );
            }

            // Once the crouch has blended in.
            let crouched = at(3.95);
            let pelvis = rig.pelvis.unwrap();
            assert!(
                (rest[pelvis] - crouched[pelvis]).dot(up) > rig.leg_length() * 0.3,
                "crouch should lower the pelvis"
            );
            for leg in rig.legs.iter().flatten() {
                let foot = leg.foot.unwrap();
                assert!(
                    (crouched[foot] - rest[foot]).length() < rig.leg_length() * 0.02,
                    "a crouching foot should stay planted"
                );
            }
        }
    }

    fn evaluate_plan(
        plan: &AnimationPlan,
        character: &crate::skinned_mesh::SkinnedCharacter,
        rig: &Rig,
    ) -> crate::evaluate::Report {
        let skeleton = &character.skeleton;
        let (clip, _) = compile(plan, skeleton, rig);
        let baked = crate::exchange::bake(&crate::exchange::Source::Custom(&clip), skeleton, rig);
        crate::evaluate::evaluate(&baked, skeleton, rig, 1.75 / (rig.leg_length() * 1.9))
    }

    /// Gestures over standing touch nothing below the waist: the clip they
    /// make, keys and all, evaluates spotless.
    #[test]
    fn gestures_over_standing_evaluate_clean() {
        let plan = plan(json!([
            { "type": "hands_on_hips", "duration": 2 },
            { "type": "shake_head", "start": 0.3 },
            { "type": "lean", "forward_deg": 25, "side_deg": -10, "duration": 1.5 },
            { "type": "reach", "hand": "both", "direction": "forward", "extension": 1, "start": 2, "duration": 1.5 },
            { "type": "wave", "hand": "left", "cycles": 2 },
            { "type": "look", "direction": "up", "start": 3.5, "duration": 1.5 },
            { "type": "reach", "hand": "right", "direction": "across", "start": 3.6, "duration": 1 },
        ]));
        for (character, rig) in test_characters() {
            let report = evaluate_plan(&plan, &character, &rig);
            assert!(report.findings.is_empty(), "{:#?}", report.findings);
        }
    }

    /// Plans that move the whole body never sink into the floor, bend a
    /// joint backwards, or pop, and say when a gait change may slip.
    #[test]
    fn body_plans_have_no_errors() {
        let plans = [
            json!([
                { "type": "walk", "duration": 3 },
                { "type": "wave", "hand": "right", "start": 0.5, "duration": 2.5 },
                { "type": "jump", "height": 1.2 },
                { "type": "crouch", "depth": 0.7, "duration": 1.5 },
                { "type": "look", "direction": "left", "start": 5.2, "duration": 1 },
            ]),
            json!([
                { "type": "run", "duration": 2, "speed": 1.2 },
                { "type": "sprint", "duration": 1.5 },
                { "type": "walk", "duration": 1.5 },
                { "type": "reach", "hand": "left", "direction": "up", "start": 3.5, "duration": 1.5 },
            ]),
            json!([
                { "type": "crouch_walk", "duration": 2 },
                { "type": "fall", "duration": 1 },
                { "type": "pushed" },
            ]),
        ];
        for actions in plans {
            let plan = plan(actions);
            assert!(
                !Compiled::new(&plan).notes().is_empty(),
                "these plans change gait"
            );
            for (character, rig) in test_characters() {
                let report = evaluate_plan(&plan, &character, &rig);
                assert!(report.valid(), "{:#?}", report.findings);
            }
        }
        let still = plan(json!([{ "type": "idle", "duration": 1 }, { "type": "nod" }]));
        assert!(Compiled::new(&still).notes().is_empty());
    }

    /// Tripping mid-sprint and running on, and stumbling without going
    /// down, never sink into the floor, bend a joint backwards or pop.
    #[test]
    fn trips_and_stumbles_have_no_errors() {
        let plans = [
            json!([
                { "type": "sprint", "duration": 3 },
                { "type": "look", "direction": "left", "degrees": 70, "start": 1.4, "duration": 0.8 },
                { "type": "trip", "duration": 2.6 },
                { "type": "look", "direction": "left", "degrees": 75, "start": 3.6, "duration": 1 },
                { "type": "sprint", "duration": 3 },
            ]),
            json!([
                { "type": "run", "duration": 2 },
                { "type": "trip" },
                { "type": "run", "duration": 2 },
            ]),
            json!([
                { "type": "sprint", "duration": 4 },
                { "type": "stumble", "severity": 1, "start": 1 },
                { "type": "look", "direction": "right", "start": 1.5, "duration": 1 },
                { "type": "stumble", "severity": 0.3, "start": 2.6 },
            ]),
        ];
        for actions in plans {
            let plan = plan(actions);
            for (character, rig) in test_characters() {
                let report = evaluate_plan(&plan, &character, &rig);
                assert!(report.valid(), "{:#?}", report.findings);
            }
        }
    }

    /// A gait runs straight into a trip instead of stopping first.
    #[test]
    fn a_trip_keeps_running() {
        let plan = plan(json!([
            { "type": "sprint", "duration": 2 },
            { "type": "trip" },
            { "type": "sprint", "duration": 2 },
        ]));
        let compiled = Compiled::new(&plan);
        let gaits: Vec<&Segment> = compiled
            .segments
            .iter()
            .filter(|s| matches!(s.body, Body::Gait { .. }))
            .collect();
        assert_eq!(gaits.len(), 2);
        assert_eq!(
            gaits[0].settle, 0.0,
            "the sprint shouldn't stop before the trip"
        );
    }

    /// A stumble lowers the pelvis and pitches the chest without touching
    /// where the feet are.
    #[test]
    fn a_stumble_dips_without_moving_the_feet() {
        let plain = plan(json!([{ "type": "run", "duration": 2 }]));
        let stumbling = plan(json!([
            { "type": "run", "duration": 2 },
            { "type": "stumble", "severity": 1, "start": 0.5, "duration": 1 },
        ]));
        for (character, rig) in test_characters() {
            let at = |plan: &AnimationPlan, time: f32| {
                joint_positions(
                    &character.skeleton,
                    &Compiled::new(plan).frame(&rig, time).resolve(&rig),
                )
            };
            // 40% of the way through, near the bottom of the dip.
            let (a, b) = (at(&plain, 0.9), at(&stumbling, 0.9));
            let up = rig.basis.up;
            let pelvis = rig.pelvis.unwrap();
            assert!(
                (a[pelvis] - b[pelvis]).dot(up) > rig.leg_length() * 0.1,
                "the pelvis should dip"
            );
            for leg in rig.legs.iter().flatten() {
                let ankle = leg.foot.unwrap();
                assert!(
                    a[ankle].distance(b[ankle]) < rig.leg_length() * 0.02,
                    "feet should stay where the run puts them"
                );
            }
        }
    }

    /// Once knocked down the character stays down, rather than blending
    /// back up with nothing to get up with.
    #[test]
    fn pushed_holds_its_last_pose() {
        let (plan, _) = parse_plan("P", false, Some(4.5), &json!([{ "type": "pushed" }])).unwrap();
        for (character, rig) in test_characters() {
            let compiled = Compiled::new(&plan);
            let at = |time: f32| {
                joint_positions(
                    &character.skeleton,
                    &compiled.frame(&rig, time).resolve(&rig),
                )
            };
            let (end, later) = (at(fascia_ai::plan::PUSHED_SECONDS + 0.2), at(4.5));
            let moved = end
                .iter()
                .zip(&later)
                .map(|(a, b)| a.distance(*b))
                .fold(0.0, f32::max);
            assert!(
                moved < rig.leg_length() * 0.01,
                "moved {moved} after the push"
            );
        }
    }
}
