use crate::action::{action_frame, Action};
use crate::pose::{gait_frame, smoothstep, Frame, Gait};
use crate::rig::Rig;
use crate::skeleton::JointPose;

/// Which canned clip is active. The source rig ships with no baked
/// animations at all, so every clip is generated procedurally rather than
/// replayed from authored or mocap curves: the gaits by `pose.rs` (IK-driven
/// legs plus layered torso/arm motion), and the one-off movements that
/// aren't gaits by `action.rs`, keyed by hand onto the same controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimationClip {
    Idle,
    Walk,
    Run,
    Sprint,
    CrouchWalk,
    Jump,
    Fall,
    Pushed,
}

impl AnimationClip {
    pub const ALL: [AnimationClip; 8] = [
        AnimationClip::Idle,
        AnimationClip::Walk,
        AnimationClip::Run,
        AnimationClip::Sprint,
        AnimationClip::CrouchWalk,
        AnimationClip::Jump,
        AnimationClip::Fall,
        AnimationClip::Pushed,
    ];

    pub fn label(self) -> &'static str {
        match self {
            AnimationClip::Idle => "Idle",
            AnimationClip::Walk => "Walk",
            AnimationClip::Run => "Run",
            AnimationClip::Sprint => "Sprint",
            AnimationClip::CrouchWalk => "Crouch Walk",
            AnimationClip::Jump => "Jump",
            AnimationClip::Fall => "Fall",
            AnimationClip::Pushed => "Pushed",
        }
    }

    pub fn icon(self) -> &'static str {
        match self {
            AnimationClip::Idle => "•",
            AnimationClip::Walk => "🚶",
            AnimationClip::Run => "🏃",
            AnimationClip::Sprint => "💨",
            AnimationClip::CrouchWalk => "🐾",
            AnimationClip::Jump => "⬆",
            AnimationClip::Fall => "⬇",
            AnimationClip::Pushed => "💥",
        }
    }

    /// What the clip looks like, for the AI assistant's `list_animations`.
    pub fn description(self) -> &'static str {
        match self {
            AnimationClip::Idle => "Standing in place, breathing.",
            AnimationClip::Walk => "Heel-to-toe walk.",
            AnimationClip::Run => "Jog with a flight phase between steps.",
            AnimationClip::Sprint => {
                "Chase-speed run: quick steps, high knees, heels kicked up, pumping arms."
            }
            AnimationClip::CrouchWalk => "Sneaking on deeply bent knees, hunched, hands up in front.",
            AnimationClip::Jump => {
                "Jump in place: dip and arm swing back, drive up, flight, toes-first landing that sinks to absorb it."
            }
            AnimationClip::Fall => "Falling through the air: legs pedalling, arms wheeling, looking down.",
            AnimationClip::Pushed => {
                "Shoved in the chest: stumbles back two steps, sits down hard, ends propped on its hands."
            }
        }
    }

    /// Whether the clip is a generated gait (a cycle with a stride) rather
    /// than a hand-keyed action.
    pub fn is_gait(self) -> bool {
        Gait::for_clip(self).is_some()
    }

    /// Clip length in seconds at `speed = 1.0`: one loop, or the whole of a
    /// one-shot.
    pub fn duration(self) -> f32 {
        match self {
            AnimationClip::Idle => 3.0,
            AnimationClip::Walk => 1.0,
            AnimationClip::Run => 0.66,
            AnimationClip::Sprint => 0.54,
            AnimationClip::CrouchWalk => 1.4,
            AnimationClip::Jump => 2.0,
            AnimationClip::Fall => 1.0,
            AnimationClip::Pushed => 2.6,
        }
    }

    /// Whether the clip repeats. A one-shot plays through once and holds
    /// its last pose: being knocked down doesn't loop back to standing.
    pub fn looping(self) -> bool {
        self != AnimationClip::Pushed
    }

    /// The clip's pose at `time` seconds in.
    fn frame(self, rig: &Rig, time: f32) -> Frame {
        match (Gait::for_clip(self), Action::for_clip(self)) {
            (Some(gait), _) => gait_frame(rig, &gait, time / self.duration()),
            (None, Some(action)) => {
                action_frame(rig, action, time, self.looping().then(|| self.duration()))
            }
            (None, None) => unreachable!("{self:?} is neither a gait nor an action"),
        }
    }

    /// The clip's resolved joint pose at `time` seconds in, with no fade:
    /// for ghosts and for copying a built-in pose into a custom clip.
    pub fn sample(self, rig: &Rig, time: f32) -> Vec<JointPose> {
        self.frame(rig, time).resolve(rig)
    }
}

/// How long a clip change takes to blend in, in seconds.
const BLEND_SECONDS: f32 = 0.4;

/// What a clip change fades out from.
enum Fade {
    /// The gait on screen at the switch, blended parameter by parameter
    /// into the new one, so the feet stay IK-planted through the change.
    Gait(Gait),
    /// The pose on screen at the switch, for a change to or from an action,
    /// which has no gait parameters to blend. The next `pose` turns it into
    /// an `Offset`, once it has the rig to pose the new clip with.
    Pose(Frame),
    /// How far that pose was from the new clip's first frame: carried on
    /// top of the new clip and eased away (see `Frame::with_offset`).
    Offset(Frame),
}

/// Playback state for the active clip: current time, whether it's
/// advancing, and playback speed. Kept separate from `AnimationClip` itself
/// so the UI can scrub `time` directly while paused.
///
/// Switching clips fades rather than cutting. Between two gaits it also
/// keeps the cycle phase, so the feet stay in step through the change.
pub struct AnimationState {
    pub clip: AnimationClip,
    pub playing: bool,
    pub speed: f32,
    pub time: f32,
    /// What's being faded out, captured at the last clip switch.
    from: Fade,
    /// Progress of the fade toward `clip`, 0..1.
    blend: f32,
    /// The last frame posed, for the next fade to start from.
    shown: Option<Frame>,
}

impl Default for AnimationState {
    fn default() -> Self {
        let idle = AnimationClip::Idle;
        Self {
            clip: idle,
            playing: true,
            speed: 1.0,
            time: 0.0,
            from: Fade::Gait(Gait::for_clip(idle).expect("idle is a gait")),
            blend: 1.0,
            shown: None,
        }
    }
}

impl AnimationState {
    /// Poses `rig` for this frame: the active clip, faded in from whatever
    /// was on screen when it was selected.
    pub fn pose(&mut self, rig: &Rig) -> Vec<JointPose> {
        let frame = match self.gait() {
            Some(gait) => gait_frame(rig, &gait, self.normalized_time()),
            None => {
                let frame = self.clip.frame(rig, self.time);
                if let Fade::Pose(shown) = &self.from {
                    self.from = Fade::Offset(shown.offset_from(&frame, rig));
                }
                match &self.from {
                    Fade::Offset(offset) => frame.with_offset(offset, smoothstep(self.blend)),
                    _ => frame,
                }
            }
        };
        self.shown = Some(frame);
        frame.resolve(rig)
    }

    /// The gait on screen, if it's purely a gait: the active one, blending
    /// in from the last if that was a gait too.
    fn gait(&self) -> Option<Gait> {
        let to = Gait::for_clip(self.clip)?;
        match &self.from {
            Fade::Gait(from) => Some(Gait::lerp(from, &to, smoothstep(self.blend))),
            Fade::Pose(_) | Fade::Offset(_) if self.blend >= 1.0 => Some(to),
            Fade::Pose(_) | Fade::Offset(_) => None,
        }
    }

    pub fn advance(&mut self, dt: f32) {
        // The fade runs on wall-clock time, so switching clips while paused
        // still eases into the new pose instead of snapping.
        self.blend = (self.blend + dt / BLEND_SECONDS).min(1.0);
        if !self.playing {
            return;
        }
        // Step the phase at the *blended* cadence, expressed in the active
        // clip's seconds. Stepping at the target clip's own rate would
        // change the step frequency instantly while the stride still blends.
        let duration = self.clip.duration();
        let period = self.gait().map_or(duration, |gait| gait.period).max(0.01);
        let time = self.time + dt * self.speed * duration / period;
        self.time = if self.clip.looping() {
            time.rem_euclid(duration)
        } else {
            time.min(duration)
        };
    }

    pub fn set_clip(&mut self, clip: AnimationClip) {
        if self.clip == clip {
            // Picking a one-shot again replays it.
            if !clip.looping() {
                self.rewind();
                self.playing = true;
            }
            return;
        }
        if let (Some(gait), Some(_)) = (self.gait(), Gait::for_clip(clip)) {
            // Fade from what's showing now (possibly mid-fade itself) and
            // carry the phase across, so neither the feet nor cadence jump.
            self.from = Fade::Gait(gait);
            self.blend = 0.0;
            self.time = self.normalized_time() * clip.duration();
        } else {
            // An action has no phase to carry: start it from the top.
            self.rewind();
        }
        self.clip = clip;
    }

    pub fn stop(&mut self) {
        self.playing = false;
        self.rewind();
    }

    /// Back to the start of the clip, fading over from what's on screen
    /// rather than jumping — the pose at the end of a one-shot can be a long
    /// way from its start.
    fn rewind(&mut self) {
        if let Some(frame) = self.shown {
            self.from = Fade::Pose(frame);
            self.blend = 0.0;
        }
        self.time = 0.0;
    }

    pub fn normalized_time(&self) -> f32 {
        self.time / self.clip.duration().max(0.01)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skinned_mesh::test_characters;
    use glam::Vec3;

    /// Skins every clip on the CPU through its whole length and checks the
    /// mesh never sinks into the floor by more than a sliver (a heel
    /// rolling over its approximate pivot dips about that far), and that
    /// each foot stays on the end of its shin — it hangs off its own IK
    /// bone, so nothing else holds it there.
    #[test]
    fn clips_keep_the_body_above_the_floor() {
        for (character, rig) in test_characters() {
            let skeleton = &character.skeleton;
            let (up, leg_length) = (rig.basis.up, rig.leg_length());
            let bind = skeleton.bind_world_transforms();
            for clip in AnimationClip::ALL {
                for k in 0..120 {
                    let time = clip.duration() * k as f32 / 119.0;
                    let worlds = skeleton.world_transforms(&clip.frame(&rig, time).resolve(&rig));
                    let lowest = character
                        .skin(&worlds)
                        .iter()
                        .map(|v| v.dot(up))
                        .fold(f32::INFINITY, f32::min);
                    let depth = (rig.ground_y - lowest) / leg_length;
                    assert!(
                        depth < 0.015,
                        "{clip:?} at {time:.2}s: skin {depth:.3} leg lengths into the floor"
                    );
                    for leg in rig.legs.iter().flatten() {
                        let foot = leg.foot.expect("rig has feet");
                        let foot_bind = bind[foot].transform_point3(Vec3::ZERO);
                        let shin_end = worlds[leg.shin]
                            .transform_point3(bind[leg.shin].inverse().transform_point3(foot_bind));
                        let gap = shin_end.distance(worlds[foot].transform_point3(Vec3::ZERO));
                        assert!(
                            gap < 1e-3 * leg_length,
                            "{clip:?} at {time:.2}s: foot {gap:.4} off the shin"
                        );
                    }
                }
            }
        }
    }

    /// Switching from any clip to any other, replaying a one-shot or
    /// stopping a clip fades rather than cuts: posed at a steady 240 Hz
    /// through the change, no joint moves further in a frame than fast
    /// motion carries it. The first frame after the change must match the
    /// last one before it, which catches a hard cut outright.
    #[test]
    fn clip_changes_never_pop() {
        const DT: f32 = 1.0 / 240.0;
        for (character, rig) in test_characters() {
            let limit = 0.08 * rig.leg_length();
            let joints = |anim: &mut AnimationState| -> Vec<Vec3> {
                character
                    .skeleton
                    .world_transforms(&anim.pose(&rig))
                    .iter()
                    .map(|m| m.transform_point3(Vec3::ZERO))
                    .collect()
            };
            for from in AnimationClip::ALL {
                for to in AnimationClip::ALL {
                    let mut anim = AnimationState::default();
                    anim.set_clip(from);
                    // Well into the clip, and past its own fade in.
                    for _ in 0..(0.9 / DT) as usize {
                        anim.advance(DT);
                        joints(&mut anim);
                    }
                    let mut prev = joints(&mut anim);
                    if from != to || !to.looping() {
                        anim.set_clip(to);
                    } else {
                        anim.stop();
                        anim.playing = true;
                    }
                    for frame in 0..(0.6 / DT) as usize {
                        let now = joints(&mut anim);
                        let jump = prev
                            .iter()
                            .zip(&now)
                            .map(|(a, b)| a.distance(*b))
                            .fold(0.0, f32::max);
                        assert!(
                            jump < limit,
                            "{from:?} -> {to:?}: pose jumps {:.3} leg lengths {frame} frames in",
                            jump / rig.leg_length()
                        );
                        prev = now;
                        anim.advance(DT);
                    }
                }
            }
        }
    }

    #[test]
    fn one_shots_hold_their_last_pose_and_replay() {
        let pushed = AnimationClip::Pushed;
        let mut anim = AnimationState::default();
        anim.set_clip(pushed);
        for _ in 0..10 {
            anim.advance(1.0);
        }
        assert_eq!(
            anim.time,
            pushed.duration(),
            "a one-shot should hold at its end"
        );
        assert!(anim.playing, "holding the last pose isn't pausing");

        anim.set_clip(pushed);
        assert_eq!(anim.time, 0.0, "picking a one-shot again should replay it");

        let mut anim = AnimationState::default();
        anim.set_clip(AnimationClip::Jump);
        anim.advance(AnimationClip::Jump.duration() + 0.25);
        assert!(
            (anim.time - 0.25).abs() < 1e-4,
            "a looping action should wrap, not hold"
        );
    }
}
