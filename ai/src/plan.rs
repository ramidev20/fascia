//! Animation plans: what a model writes when it wants a whole motion rather
//! than individual keys.
//!
//! A plan is a short timeline of *semantic* actions — walk for three
//! seconds, wave with the right hand while doing it, then jump — not a pose
//! per frame. The model supplies intent, timing and a few parameters; the
//! host's runtime turns each action into motion with its own IK, so feet
//! stay planted and elbows bend the right way without the model knowing
//! anything about the skeleton. A four-second plan is a handful of actions;
//! the host samples them into as many frames as it needs.
//!
//! This module is the contract between the two. It knows nothing about
//! rendering: it parses a plan, clamps every number into the range the
//! runtime supports (with a warning, as the tool parser does), places the
//! actions on the timeline, and rejects what can't be run — unknown action
//! types, missing durations, two actions driving the same body part at
//! once — with every problem listed, so a model can fix them all in one go.
//! Only actions the runtime actually implements are offered; there's no
//! approximating an unsupported one.

use crate::tools::{names_match, Args};
use serde_json::{json, Map, Value};
use std::ops::RangeInclusive;

/// The `format` tag a stored plan carries.
pub const FORMAT: &str = "fascia-plan/1";

/// Most actions one plan may have.
pub const MAX_ACTIONS: usize = 32;
/// Longest a plan (and so the clip made from it) may run, in seconds.
pub const PLAN_SECONDS: RangeInclusive<f32> = 0.2..=60.0;
pub const ACTION_SECONDS: RangeInclusive<f32> = 0.2..=60.0;
pub const START_SECONDS: RangeInclusive<f32> = 0.0..=60.0;
pub const GAIT_SPEED: RangeInclusive<f32> = 0.5..=2.0;
pub const CROUCH_DEPTH: RangeInclusive<f32> = 0.1..=1.0;
pub const JUMP_COUNT: RangeInclusive<f32> = 1.0..=5.0;
pub const JUMP_HEIGHT: RangeInclusive<f32> = 0.5..=1.5;
pub const CYCLES: RangeInclusive<f32> = 1.0..=10.0;
pub const REACH_EXTENSION: RangeInclusive<f32> = 0.4..=1.0;
pub const LOOK_DEGREES: RangeInclusive<f32> = 5.0..=80.0;
pub const LEAN_FORWARD_DEGREES: RangeInclusive<f32> = -30.0..=60.0;
pub const LEAN_SIDE_DEGREES: RangeInclusive<f32> = -40.0..=40.0;
pub const LEAN_TWIST_DEGREES: RangeInclusive<f32> = -70.0..=70.0;
pub const STUMBLE_SEVERITY: RangeInclusive<f32> = 0.2..=1.0;

/// How long one jump takes, in seconds. The viewer's runtime jump runs this
/// long (a test there checks it), so a plan can't squeeze one shorter.
pub const JUMP_SECONDS: f32 = 1.9;
/// How long being pushed over takes, from the shove to sitting propped on
/// the hands.
pub const PUSHED_SECONDS: f32 = 1.6;
/// How long tripping takes, from the foot catching to driving off it again;
/// a longer trip stays down on the hands for the difference.
pub const TRIP_SECONDS: f32 = 2.0;
/// How long a stumble takes when the plan doesn't say.
pub const STUMBLE_SECONDS: f32 = 1.2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GaitKind {
    Idle,
    Walk,
    Run,
    Sprint,
    CrouchWalk,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hand {
    Left,
    Right,
    Both,
}

impl Hand {
    /// The arms this hand covers, `0` left and `1` right.
    pub fn sides(self) -> &'static [usize] {
        match self {
            Hand::Left => &[0],
            Hand::Right => &[1],
            Hand::Both => &[0, 1],
        }
    }
}

/// Where a reaching hand goes, relative to its own shoulder and the way the
/// chest faces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachDirection {
    Forward,
    ForwardUp,
    Up,
    /// Straight out to the hand's own side.
    Side,
    ForwardDown,
    Down,
    /// In front of the body toward the other side.
    Across,
    Back,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookDirection {
    Left,
    Right,
    Up,
    Down,
}

/// What an action does, with its parameters already in range.
#[derive(Debug, Clone, PartialEq)]
pub enum ActionKind {
    /// A cyclic gait, in place, at `speed` times its normal cadence.
    Gait {
        gait: GaitKind,
        speed: f32,
    },
    /// Sink and hold, `depth` 0..1 of the deepest crouch.
    Crouch {
        depth: f32,
    },
    /// `count` standing vertical jumps, `height` times the normal one.
    Jump {
        count: u32,
        height: f32,
    },
    /// Falling through the air, legs and arms flailing.
    Fall,
    /// Shoved in the chest: stumbles back and sits down hard.
    Pushed,
    /// Trips mid-stride, pitches forward onto both hands, and scrambles back
    /// up driving forward, ready to run on.
    Trip,
    /// Catches a foot mid-stride and recovers without going down: the body
    /// lurches forward and dips, the arms fly out, and whatever the legs
    /// are doing carries on underneath. `severity` 0..1.
    Stumble {
        severity: f32,
    },
    Wave {
        hand: Hand,
        cycles: f32,
    },
    Reach {
        hand: Hand,
        direction: ReachDirection,
        extension: f32,
    },
    HandsOnHips,
    Look {
        direction: LookDirection,
        degrees: f32,
    },
    Nod {
        cycles: f32,
    },
    ShakeHead {
        cycles: f32,
    },
    Lean {
        forward_deg: f32,
        side_deg: f32,
        twist_deg: f32,
    },
}

/// The parts of the body an action drives. Two actions may run at once
/// only if they share none: a wave over a walk is fine, two waves with the
/// same hand are not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// Pelvis and legs: gaits, crouching, jumping. Any time nothing drives
    /// it, the character stands idle.
    Body,
    Torso,
    Head,
    LeftArm,
    RightArm,
}

impl Channel {
    pub fn label(self) -> &'static str {
        match self {
            Channel::Body => "body",
            Channel::Torso => "torso",
            Channel::Head => "head",
            Channel::LeftArm => "left arm",
            Channel::RightArm => "right arm",
        }
    }
}

fn arms(hand: Hand) -> Vec<Channel> {
    hand.sides()
        .iter()
        .map(|&side| {
            if side == 0 {
                Channel::LeftArm
            } else {
                Channel::RightArm
            }
        })
        .collect()
}

impl ActionKind {
    /// The `type` this action is written as.
    pub fn type_name(&self) -> &'static str {
        match self {
            ActionKind::Gait { gait, .. } => match gait {
                GaitKind::Idle => "idle",
                GaitKind::Walk => "walk",
                GaitKind::Run => "run",
                GaitKind::Sprint => "sprint",
                GaitKind::CrouchWalk => "crouch_walk",
            },
            ActionKind::Crouch { .. } => "crouch",
            ActionKind::Jump { .. } => "jump",
            ActionKind::Fall => "fall",
            ActionKind::Pushed => "pushed",
            ActionKind::Trip => "trip",
            ActionKind::Stumble { .. } => "stumble",
            ActionKind::Wave { .. } => "wave",
            ActionKind::Reach { .. } => "reach",
            ActionKind::HandsOnHips => "hands_on_hips",
            ActionKind::Look { .. } => "look",
            ActionKind::Nod { .. } => "nod",
            ActionKind::ShakeHead { .. } => "shake_head",
            ActionKind::Lean { .. } => "lean",
        }
    }

    pub fn channels(&self) -> Vec<Channel> {
        match self {
            ActionKind::Gait { .. }
            | ActionKind::Crouch { .. }
            | ActionKind::Jump { .. }
            | ActionKind::Fall => vec![Channel::Body],
            // Being knocked over takes everything: the arms fly up and
            // then catch the fall.
            ActionKind::Pushed => vec![
                Channel::Body,
                Channel::Torso,
                Channel::Head,
                Channel::LeftArm,
                Channel::RightArm,
            ],
            // Going down and getting up takes the legs, the chest and both
            // arms, but leaves the head free to look back at what tripped
            // it, or what's chasing it.
            ActionKind::Trip => vec![
                Channel::Body,
                Channel::Torso,
                Channel::LeftArm,
                Channel::RightArm,
            ],
            // Rides on top of whatever the body is doing, typically a run.
            ActionKind::Stumble { .. } => {
                vec![Channel::Torso, Channel::LeftArm, Channel::RightArm]
            }
            ActionKind::Wave { hand, .. } | ActionKind::Reach { hand, .. } => arms(*hand),
            ActionKind::HandsOnHips => vec![Channel::LeftArm, Channel::RightArm],
            ActionKind::Look { .. } | ActionKind::Nod { .. } | ActionKind::ShakeHead { .. } => {
                vec![Channel::Head]
            }
            ActionKind::Lean { .. } => vec![Channel::Torso],
        }
    }

    /// The length an action has when the plan doesn't give one, if it has
    /// a natural one.
    fn default_seconds(&self) -> Option<f32> {
        match self {
            ActionKind::Jump { count, .. } => Some(*count as f32 * JUMP_SECONDS),
            ActionKind::Pushed => Some(PUSHED_SECONDS + 1.0),
            ActionKind::Trip => Some(TRIP_SECONDS),
            ActionKind::Stumble { .. } => Some(STUMBLE_SECONDS),
            ActionKind::Wave { cycles, .. } => Some(0.7 + 0.6 * cycles),
            ActionKind::Nod { cycles } => Some(0.6 * cycles),
            ActionKind::ShakeHead { cycles } => Some(0.7 * cycles),
            _ => None,
        }
    }

    /// The shortest an action can run and still read as itself.
    fn min_seconds(&self) -> f32 {
        match self {
            ActionKind::Jump { count, .. } => *count as f32 * JUMP_SECONDS,
            ActionKind::Trip => TRIP_SECONDS,
            ActionKind::Stumble { .. } => 0.8,
            ActionKind::Wave { cycles, .. } => 0.6 + 0.3 * cycles,
            ActionKind::Nod { cycles } | ActionKind::ShakeHead { cycles } => 0.35 * cycles,
            ActionKind::Crouch { .. }
            | ActionKind::Reach { .. }
            | ActionKind::HandsOnHips
            | ActionKind::Look { .. }
            | ActionKind::Lean { .. } => 0.6,
            _ => *ACTION_SECONDS.start(),
        }
    }

    /// The parameters, as written in a plan.
    fn parameters(&self) -> Map<String, Value> {
        let value = match self {
            ActionKind::Gait {
                gait: GaitKind::Idle,
                ..
            } => json!({}),
            ActionKind::Gait { speed, .. } => json!({ "speed": speed }),
            ActionKind::Crouch { depth } => json!({ "depth": depth }),
            ActionKind::Jump { count, height } => json!({ "count": count, "height": height }),
            ActionKind::Fall | ActionKind::Pushed | ActionKind::Trip | ActionKind::HandsOnHips => {
                json!({})
            }
            ActionKind::Stumble { severity } => json!({ "severity": severity }),
            ActionKind::Wave { hand, cycles } => {
                json!({ "hand": name_of(HANDS, *hand), "cycles": cycles })
            }
            ActionKind::Reach {
                hand,
                direction,
                extension,
            } => json!({
                "hand": name_of(HANDS, *hand),
                "direction": name_of(REACH_DIRECTIONS, *direction),
                "extension": extension,
            }),
            ActionKind::Look { direction, degrees } => {
                json!({ "direction": name_of(LOOK_DIRECTIONS, *direction), "degrees": degrees })
            }
            ActionKind::Nod { cycles } | ActionKind::ShakeHead { cycles } => {
                json!({ "cycles": cycles })
            }
            ActionKind::Lean {
                forward_deg,
                side_deg,
                twist_deg,
            } => {
                json!({ "forward_deg": forward_deg, "side_deg": side_deg, "twist_deg": twist_deg })
            }
        };
        match value {
            Value::Object(map) => map,
            _ => unreachable!("parameters are always an object"),
        }
    }
}

/// One action placed on the timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedAction {
    pub kind: ActionKind,
    /// Seconds from the start of the plan.
    pub start: f32,
    pub duration: f32,
}

impl PlannedAction {
    pub fn end(&self) -> f32 {
        self.start + self.duration
    }
}

/// A validated plan: every action placed, in range, and free of clashes.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationPlan {
    pub name: String,
    pub looping: bool,
    /// Seconds; at least as long as the last action's end.
    pub duration: f32,
    /// In the order they were written.
    pub actions: Vec<PlannedAction>,
}

const GAITS: &[(&str, GaitKind)] = &[
    ("idle", GaitKind::Idle),
    ("walk", GaitKind::Walk),
    ("run", GaitKind::Run),
    ("sprint", GaitKind::Sprint),
    ("crouch_walk", GaitKind::CrouchWalk),
];

const HANDS: &[(&str, Hand)] = &[
    ("left", Hand::Left),
    ("right", Hand::Right),
    ("both", Hand::Both),
];

const REACH_DIRECTIONS: &[(&str, ReachDirection)] = &[
    ("forward", ReachDirection::Forward),
    ("forward_up", ReachDirection::ForwardUp),
    ("up", ReachDirection::Up),
    ("side", ReachDirection::Side),
    ("forward_down", ReachDirection::ForwardDown),
    ("down", ReachDirection::Down),
    ("across", ReachDirection::Across),
    ("back", ReachDirection::Back),
];

const LOOK_DIRECTIONS: &[(&str, LookDirection)] = &[
    ("left", LookDirection::Left),
    ("right", LookDirection::Right),
    ("up", LookDirection::Up),
    ("down", LookDirection::Down),
];

/// Every action type a plan may use, with what it does — for the tool
/// description and for the error a model gets when it names another.
pub const ACTION_TYPES: &[(&str, &str)] = &[
    ("idle", "stand, breathing"),
    ("walk", "walk in place (speed)"),
    ("run", "run in place (speed)"),
    ("sprint", "sprint in place (speed)"),
    ("crouch_walk", "sneak in place on bent knees (speed)"),
    ("crouch", "sink and hold a crouch (depth)"),
    (
        "jump",
        "standing vertical jumps, 1.9 s each (count, height)",
    ),
    ("fall", "falling through the air, flailing"),
    (
        "pushed",
        "shoved in the chest, stumbles back and sits down hard; drives the whole body",
    ),
    (
        "trip",
        "trip mid-stride, fall forward onto both hands and scramble back up driving forward, 2 s          (a longer duration stays down longer); runs straight on from a gait and into the next          one without stopping, so put it between two runs or sprints; the head stays free for a look",
    ),
    (
        "stumble",
        "catch a foot and recover without falling: lurch and dip forward, arms flung out, while          the gait keeps going underneath; layer it over a run or sprint with `start` (severity)",
    ),
    ("wave", "wave a hand overhead (hand, cycles)"),
    (
        "reach",
        "reach or point a hand somewhere and hold it (hand, direction, extension)",
    ),
    ("hands_on_hips", "both hands on the hips"),
    ("look", "turn the head and hold (direction, degrees)"),
    ("nod", "nod yes (cycles)"),
    ("shake_head", "shake the head no (cycles)"),
    (
        "lean",
        "bend the torso and hold (forward_deg, side_deg, twist_deg)",
    ),
];

fn name_of<T: PartialEq + Copy>(options: &[(&'static str, T)], value: T) -> &'static str {
    options
        .iter()
        .find(|(_, v)| *v == value)
        .map(|(name, _)| *name)
        .expect("every value has a name")
}

fn names<T>(options: &[(&'static str, T)]) -> Vec<&'static str> {
    options.iter().map(|(name, _)| *name).collect()
}

/// The JSON Schema of one action, for the `plan_animation` tool. It's one
/// flat object rather than a `oneOf` per type, which several providers
/// reject; each parameter says which types use it, and parameters a type
/// doesn't use are ignored with a warning.
pub fn action_schema() -> Value {
    let number = |description: &str, range: &RangeInclusive<f32>| {
        json!({
            "type": "number",
            "description": description,
            "minimum": range.start(),
            "maximum": range.end(),
        })
    };
    let types: Vec<String> = ACTION_TYPES
        .iter()
        .map(|(name, what)| format!("{name}: {what}"))
        .collect();
    json!({
        "type": "object",
        "properties": {
            "type": {
                "type": "string",
                "enum": names(ACTION_TYPES),
                "description": types.join("; "),
            },
            "start": number(
                "Seconds from the start of the plan. Default: once every earlier action in the list has ended. Give it to run an action alongside another (e.g. wave while walking).",
                &START_SECONDS,
            ),
            "duration": number(
                "Seconds. Required except for jump, pushed, trip, stumble, wave, nod and shake_head, which have natural lengths.",
                &ACTION_SECONDS,
            ),
            "speed": number("walk/run/sprint/crouch_walk: cadence multiplier, 1 = normal.", &GAIT_SPEED),
            "depth": number("crouch: 0.1 slight to 1 deepest. Default 0.6.", &CROUCH_DEPTH),
            "count": number("jump: how many jumps. Default 1.", &JUMP_COUNT),
            "height": number("jump: times the normal jump height. Default 1.", &JUMP_HEIGHT),
            "hand": {
                "type": "string",
                "enum": names(HANDS),
                "description": "wave/reach: which hand. Default right.",
            },
            "cycles": number("wave/nod/shake_head: how many back-and-forths. Default 3 for wave, 2 otherwise.", &CYCLES),
            "direction": {
                "type": "string",
                "enum": names(REACH_DIRECTIONS).into_iter().chain(["left", "right"]).collect::<Vec<_>>(),
                "description": "reach: forward, forward_up, up, side, forward_down, down, across, back (relative to the chest; default forward). look: left, right, up or down (required).",
            },
            "extension": number("reach: how straight the arm is, 1 = fully extended (pointing). Default 0.95.", &REACH_EXTENSION),
            "degrees": number("look: how far the head turns. Default 50 for left/right, 25 for up/down.", &LOOK_DEGREES),
            "forward_deg": number("lean: bend forward (+) or back (-).", &LEAN_FORWARD_DEGREES),
            "side_deg": number("lean: bend toward the character's right (+) or left (-).", &LEAN_SIDE_DEGREES),
            "twist_deg": number("lean: turn the shoulders to the character's left (+) or right (-).", &LEAN_TWIST_DEGREES),
            "severity": number("stumble: 0.2 a slight catch to 1 nearly going down. Default 0.7.", &STUMBLE_SEVERITY),
        },
        "required": ["type"],
        "additionalProperties": false,
    })
}

/// Parameters every action takes.
const COMMON: [&str; 3] = ["type", "start", "duration"];

/// Parses one action's type and parameters; its place on the timeline is
/// worked out by the caller.
fn parse_kind(args: &mut Args, type_name: &str) -> Result<ActionKind, String> {
    if let Some((_, gait)) = GAITS.iter().find(|(name, _)| names_match(name, type_name)) {
        let speed = match gait {
            GaitKind::Idle => 1.0,
            _ => args.f32("speed", &GAIT_SPEED)?.unwrap_or(1.0),
        };
        return Ok(ActionKind::Gait { gait: *gait, speed });
    }
    let hand = |args: &Args| -> Result<Hand, String> {
        Ok(args.choice("hand", HANDS)?.unwrap_or(Hand::Right))
    };
    let cycles = |args: &mut Args, default: f32| -> Result<f32, String> {
        Ok(args.f32("cycles", &CYCLES)?.unwrap_or(default))
    };
    let kind = match type_name {
        "crouch" => ActionKind::Crouch {
            depth: args.f32("depth", &CROUCH_DEPTH)?.unwrap_or(0.6),
        },
        "jump" => ActionKind::Jump {
            count: args.f32("count", &JUMP_COUNT)?.unwrap_or(1.0).round() as u32,
            height: args.f32("height", &JUMP_HEIGHT)?.unwrap_or(1.0),
        },
        "fall" => ActionKind::Fall,
        "pushed" => ActionKind::Pushed,
        "trip" => ActionKind::Trip,
        "stumble" => ActionKind::Stumble {
            severity: args.f32("severity", &STUMBLE_SEVERITY)?.unwrap_or(0.7),
        },
        "wave" => ActionKind::Wave {
            hand: hand(args)?,
            cycles: cycles(args, 3.0)?,
        },
        "reach" => ActionKind::Reach {
            hand: hand(args)?,
            direction: args
                .choice("direction", REACH_DIRECTIONS)?
                .unwrap_or(ReachDirection::Forward),
            extension: args.f32("extension", &REACH_EXTENSION)?.unwrap_or(0.95),
        },
        "hands_on_hips" => ActionKind::HandsOnHips,
        "look" => {
            let direction = args
                .choice("direction", LOOK_DIRECTIONS)?
                .ok_or("`direction` is required: left, right, up or down")?;
            let default = match direction {
                LookDirection::Left | LookDirection::Right => 50.0,
                LookDirection::Up | LookDirection::Down => 25.0,
            };
            ActionKind::Look {
                direction,
                degrees: args.f32("degrees", &LOOK_DEGREES)?.unwrap_or(default),
            }
        }
        "nod" => ActionKind::Nod {
            cycles: cycles(args, 2.0)?,
        },
        "shake_head" => ActionKind::ShakeHead {
            cycles: cycles(args, 2.0)?,
        },
        "lean" => {
            let forward_deg = args.f32("forward_deg", &LEAN_FORWARD_DEGREES)?;
            let side_deg = args.f32("side_deg", &LEAN_SIDE_DEGREES)?;
            let twist_deg = args.f32("twist_deg", &LEAN_TWIST_DEGREES)?;
            if forward_deg.is_none() && side_deg.is_none() && twist_deg.is_none() {
                return Err("give at least one of `forward_deg`, `side_deg`, `twist_deg`".into());
            }
            ActionKind::Lean {
                forward_deg: forward_deg.unwrap_or(0.0),
                side_deg: side_deg.unwrap_or(0.0),
                twist_deg: twist_deg.unwrap_or(0.0),
            }
        }
        _ => unreachable!("type names are checked before parsing"),
    };
    Ok(kind)
}

/// The parameters type `type_name` reads, besides the common ones.
fn parameters_of(type_name: &str) -> &'static [&'static str] {
    match type_name {
        "walk" | "run" | "sprint" | "crouch_walk" => &["speed"],
        "crouch" => &["depth"],
        "jump" => &["count", "height"],
        "wave" => &["hand", "cycles"],
        "reach" => &["hand", "direction", "extension"],
        "look" => &["direction", "degrees"],
        "nod" | "shake_head" => &["cycles"],
        "lean" => &["forward_deg", "side_deg", "twist_deg"],
        "stumble" => &["severity"],
        _ => &[],
    }
}

/// Parses and validates a plan's actions. `duration` is the total length
/// asked for, if any (the plan is never shorter than its last action).
///
/// `Ok` carries the plan and any adjustments made (numbers clamped,
/// unknown parameters ignored). `Err` lists every problem found, one per
/// line, each naming the action it's about.
pub fn parse_plan(
    name: &str,
    looping: bool,
    duration: Option<f32>,
    actions: &Value,
) -> Result<(AnimationPlan, Vec<String>), String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("`name` is required".into());
    }
    let items = actions
        .as_array()
        .ok_or_else(|| format!("`actions` must be an array of actions, got {actions}"))?;
    if items.is_empty() {
        return Err("`actions` is empty; a plan needs at least one action".into());
    }
    if items.len() > MAX_ACTIONS {
        return Err(format!(
            "a plan may have at most {MAX_ACTIONS} actions, got {}",
            items.len()
        ));
    }

    let mut warnings = Vec::new();
    let mut errors = Vec::new();
    let mut planned = Vec::with_capacity(items.len());
    let mut previous_end = 0.0f32;
    for (index, item) in items.iter().enumerate() {
        let type_name = item
            .get("type")
            .and_then(Value::as_str)
            .map(str::trim)
            .and_then(|t| {
                ACTION_TYPES
                    .iter()
                    .find(|(name, _)| names_match(name, t))
                    .map(|(name, _)| *name)
            });
        let Some(type_name) = type_name else {
            let given = item.get("type").cloned().unwrap_or(Value::Null);
            errors.push(format!(
                "actions[{index}]: unknown type {given}. Supported types: {:?}. Fascia animates \
                 in place: there's no turning, travelling, sitting on objects or picking things up yet.",
                names(ACTION_TYPES)
            ));
            continue;
        };
        let label = format!("actions[{index}] ({type_name})");
        let known: Vec<&str> = COMMON
            .iter()
            .chain(parameters_of(type_name))
            .copied()
            .collect();
        let parsed = (|| -> Result<PlannedAction, String> {
            let mut args = Args::new(item, &known)?;
            let kind = parse_kind(&mut args, type_name)?;
            let start = args.f32("start", &START_SECONDS)?.unwrap_or(previous_end);
            let duration = match args.f32("duration", &ACTION_SECONDS)? {
                Some(duration) => duration,
                None => kind.default_seconds().ok_or("`duration` is required")?,
            };
            let min = kind.min_seconds();
            if duration + 1e-4 < min {
                return Err(match &kind {
                    ActionKind::Jump { count, .. } => format!(
                        "{count} jump(s) take {min:.1} s; give a duration of at least that, or fewer jumps"
                    ),
                    _ => format!("needs at least {min:.2} s to read clearly, got {duration} s"),
                });
            }
            warnings.extend(args.warnings.drain(..).map(|w| format!("{label}: {w}")));
            Ok(PlannedAction {
                kind,
                start,
                duration,
            })
        })();
        match parsed {
            Ok(action) => {
                previous_end = previous_end.max(action.end());
                planned.push((index, action));
            }
            Err(error) => errors.push(format!("{label}: {error}")),
        }
    }

    // Two actions may overlap in time only if they drive different parts
    // of the body.
    for (i, (index_a, a)) in planned.iter().enumerate() {
        for (index_b, b) in &planned[i + 1..] {
            let overlap = a.end().min(b.end()) - a.start.max(b.start);
            if overlap <= 1e-3 {
                continue;
            }
            let (channels_a, channels_b) = (a.kind.channels(), b.kind.channels());
            if let Some(shared) = channels_a.iter().find(|c| channels_b.contains(c)) {
                errors.push(format!(
                    "actions[{index_b}] ({}, {:.2}-{:.2} s) and actions[{index_a}] ({}, {:.2}-{:.2} s) \
                     both drive the {} at once; move one with `start`, shorten it, or use the other hand",
                    b.kind.type_name(),
                    b.start,
                    b.end(),
                    a.kind.type_name(),
                    a.start,
                    a.end(),
                    shared.label(),
                ));
            }
        }
    }

    let end = planned
        .iter()
        .map(|(_, action)| action.end())
        .fold(0.0f32, f32::max);
    if end > *PLAN_SECONDS.end() + 1e-3 {
        errors.push(format!(
            "the actions run to {end:.2} s; a plan may last at most {} s",
            PLAN_SECONDS.end()
        ));
    }
    if !errors.is_empty() {
        return Err(format!(
            "The plan wasn't accepted. Fix every problem below and call plan_animation again:\n- {}",
            errors.join("\n- ")
        ));
    }

    // Being knocked down ends on the floor, and there's no getting up yet.
    for (index, pushed) in planned
        .iter()
        .filter(|(_, a)| matches!(a.kind, ActionKind::Pushed))
    {
        let after = planned.iter().find(|(_, other)| {
            other.start >= pushed.end() - 1e-3 && other.kind.channels().contains(&Channel::Body)
        });
        if let Some((next, other)) = after {
            warnings.push(format!(
                "actions[{index}] (pushed) ends sitting on the floor and Fascia has no getting-up \
                 motion yet, so actions[{next}] ({}) blends from sitting straight to standing; the \
                 evaluation will flag it. For a clean result, end the body's part of the plan on pushed.",
                other.kind.type_name()
            ));
        }
    }

    let mut total = end;
    if let Some(asked) = duration {
        let asked = asked.clamp(*PLAN_SECONDS.start(), *PLAN_SECONDS.end());
        if asked + 1e-3 < end {
            warnings.push(format!(
                "`duration` {asked} s is shorter than the actions ({end:.2} s); using {end:.2} s"
            ));
        } else {
            total = asked;
        }
    }
    Ok((
        AnimationPlan {
            name: name.to_string(),
            looping,
            duration: total.max(*PLAN_SECONDS.start()),
            actions: planned.into_iter().map(|(_, action)| action).collect(),
        },
        warnings,
    ))
}

/// Rounds for storage and display: float noise says nothing.
fn r(value: f32) -> f64 {
    (value as f64 * 1000.0).round() / 1000.0
}

impl AnimationPlan {
    /// The plan as JSON, every action with its resolved `start` and
    /// `duration`: what's stored with the clip, and what a model edits and
    /// sends back to revise it.
    pub fn to_json(&self) -> Value {
        let actions: Vec<Value> = self
            .actions
            .iter()
            .map(|action| {
                let mut entry = Map::new();
                entry.insert("type".into(), json!(action.kind.type_name()));
                entry.insert("start".into(), json!(r(action.start)));
                entry.insert("duration".into(), json!(r(action.duration)));
                for (key, value) in action.kind.parameters() {
                    let value = match value.as_f64() {
                        Some(number) if !value.is_u64() => json!(r(number as f32)),
                        _ => value,
                    };
                    entry.insert(key, value);
                }
                Value::Object(entry)
            })
            .collect();
        json!({
            "format": FORMAT,
            "name": self.name,
            "looping": self.looping,
            "duration": r(self.duration),
            "actions": actions,
        })
    }

    /// Reads a plan written by `to_json`, validating it as if it were new.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        match value["format"].as_str() {
            Some(FORMAT) | None => {}
            Some(other) => return Err(format!("not a Fascia plan (format {other:?})")),
        }
        let name = value["name"].as_str().unwrap_or("Plan");
        let looping = value["looping"].as_bool().unwrap_or(false);
        let duration = value["duration"].as_f64().map(|d| d as f32);
        parse_plan(name, looping, duration, &value["actions"]).map(|(plan, _)| plan)
    }

    /// The actions running at `time`, by index.
    pub fn actions_at(&self, time: f32) -> impl Iterator<Item = usize> + '_ {
        self.actions
            .iter()
            .enumerate()
            .filter(move |(_, a)| a.start <= time && time <= a.end())
            .map(|(index, _)| index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(actions: Value) -> Result<(AnimationPlan, Vec<String>), String> {
        parse_plan("Test", false, None, &actions)
    }

    #[test]
    fn actions_run_in_sequence_unless_given_a_start() {
        let (plan, warnings) = plan(json!([
            { "type": "walk", "duration": 3, "speed": 1.2 },
            { "type": "wave", "hand": "left", "start": 0.5, "duration": 2 },
            { "type": "jump" },
        ]))
        .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(plan.actions[0].start, 0.0);
        assert_eq!(plan.actions[1].start, 0.5);
        // Once everything before it has ended: the walk, at 3 s, not the
        // wave layered over it, which ends at 2.5 s.
        assert_eq!(plan.actions[2].start, 3.0);
        assert_eq!(plan.actions[2].duration, JUMP_SECONDS);
        assert!((plan.duration - (3.0 + JUMP_SECONDS)).abs() < 1e-5);
        assert_eq!(
            plan.actions[0].kind,
            ActionKind::Gait {
                gait: GaitKind::Walk,
                speed: 1.2
            }
        );
    }

    #[test]
    fn clashing_actions_are_rejected_with_every_problem_listed() {
        let error = plan(json!([
            { "type": "walk", "duration": 3 },
            { "type": "crouch", "start": 1, "duration": 1 },
            { "type": "wave", "hand": "both", "start": 0, "duration": 2 },
            { "type": "reach", "hand": "right", "start": 1, "duration": 1 },
            { "type": "moonwalk", "duration": 1 },
            { "type": "lean", "duration": 1 },
        ]))
        .unwrap_err();
        assert!(error.contains("both drive the body"), "{error}");
        assert!(error.contains("both drive the right arm"), "{error}");
        assert!(error.contains("unknown type \"moonwalk\""), "{error}");
        assert!(error.contains("actions[5] (lean)"), "{error}");
        assert_eq!(error.matches("\n- ").count(), 4, "{error}");
    }

    #[test]
    fn parallel_actions_on_different_channels_are_fine() {
        let (plan, _) = plan(json!([
            { "type": "run", "duration": 4 },
            { "type": "wave", "hand": "left", "start": 0, "duration": 2 },
            { "type": "reach", "hand": "right", "direction": "up", "start": 0, "duration": 2 },
            { "type": "look", "direction": "left", "start": 1, "duration": 2 },
        ]))
        .unwrap();
        assert_eq!(plan.actions.len(), 4);
        assert_eq!(plan.duration, 4.0);
    }

    #[test]
    fn numbers_are_clamped_with_warnings_and_durations_checked() {
        let (plan, warnings) = plan(json!([
            { "type": "crouch", "depth": 3, "duration": 1, "speed": 2 },
        ]))
        .unwrap();
        assert_eq!(plan.actions[0].kind, ActionKind::Crouch { depth: 1.0 });
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert!(warnings
            .iter()
            .any(|w| w.contains("ignored unknown argument `speed`")));

        let error = super::parse_plan(
            "T",
            false,
            None,
            &json!([{ "type": "jump", "count": 2, "duration": 2 }]),
        )
        .unwrap_err();
        assert!(error.contains("take 3.8 s"), "{error}");
        let error = super::parse_plan("T", false, None, &json!([{ "type": "walk" }])).unwrap_err();
        assert!(error.contains("`duration` is required"), "{error}");
        let error = super::parse_plan(
            "T",
            false,
            None,
            &json!([{ "type": "idle", "start": 59, "duration": 5 }]),
        )
        .unwrap_err();
        assert!(error.contains("at most 60 s"), "{error}");
    }

    #[test]
    fn a_longer_total_holds_at_the_end_and_a_shorter_one_is_ignored() {
        let actions = json!([{ "type": "nod" }]);
        let (plan, _) = parse_plan("T", true, Some(3.0), &actions).unwrap();
        assert_eq!(plan.duration, 3.0);
        assert!(plan.looping);
        let (plan, warnings) = parse_plan("T", false, Some(0.5), &actions).unwrap();
        assert!((plan.duration - 1.2).abs() < 1e-5);
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn plans_round_trip_through_json() {
        let (plan, _) = parse_plan(
            "Greeting",
            true,
            Some(6.0),
            &json!([
                { "type": "walk", "duration": 2, "speed": 0.8 },
                { "type": "wave", "hand": "both", "cycles": 4, "start": 0.2 },
                { "type": "reach", "direction": "forward_up", "extension": 1.0, "duration": 1 },
                { "type": "look", "direction": "down" , "duration": 1, "start": 2 },
                { "type": "lean", "forward_deg": 20, "duration": 1 },
                { "type": "jump", "count": 2, "height": 1.2 },
                { "type": "hands_on_hips", "duration": 1, "start": 0 },
            ])
            .as_array()
            .map(|a| {
                // hands_on_hips at 0 would clash with the wave; move it.
                let mut a = a.clone();
                a[6]["start"] = json!(5.0);
                Value::Array(a)
            })
            .unwrap(),
        )
        .unwrap();
        let back = AnimationPlan::from_json(&plan.to_json()).unwrap();
        assert_eq!(back.to_json(), plan.to_json());
        assert_eq!(back.actions.len(), 7);
        assert_eq!(plan.to_json()["actions"][5]["count"], json!(2));
    }

    #[test]
    fn look_needs_a_direction_and_names_match_loosely() {
        assert!(plan(json!([{ "type": "look", "duration": 1 }]))
            .unwrap_err()
            .contains("`direction` is required"));
        let (plan, _) = plan(json!([{ "type": "Hands On Hips", "duration": 1 }])).unwrap();
        assert_eq!(plan.actions[0].kind, ActionKind::HandsOnHips);
    }

    #[test]
    fn actions_at_finds_what_runs_when() {
        let (plan, _) = plan(json!([
            { "type": "walk", "duration": 2 },
            { "type": "nod", "start": 1, "duration": 0.8 },
        ]))
        .unwrap();
        assert_eq!(plan.actions_at(1.5).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(plan.actions_at(1.9).collect::<Vec<_>>(), vec![0]);
    }

    /// A stumble rides on a run, leaving the legs and head to it; a trip
    /// takes the body but not the head, and holds its natural length unless
    /// told to stay down longer.
    #[test]
    fn stumbles_layer_over_gaits_and_trips_take_the_body() {
        let (plan, warnings) = plan(json!([
            { "type": "sprint", "duration": 3 },
            { "type": "stumble", "severity": 0.9, "start": 1 },
            { "type": "look", "direction": "left", "start": 1, "duration": 1 },
            { "type": "trip" },
            { "type": "look", "direction": "right", "start": 3.5, "duration": 1 },
            { "type": "trip", "duration": 3 },
        ]))
        .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(plan.actions[1].kind, ActionKind::Stumble { severity: 0.9 });
        assert_eq!(plan.actions[1].duration, STUMBLE_SECONDS);
        assert_eq!(plan.actions[3].start, 3.0);
        assert_eq!(plan.actions[3].duration, TRIP_SECONDS);
        assert_eq!(plan.actions[5].duration, 3.0);

        let error = super::parse_plan(
            "T",
            false,
            None,
            &json!([
                { "type": "trip" },
                { "type": "lean", "forward_deg": 10, "start": 0.5, "duration": 1 },
                { "type": "trip", "duration": 1 },
            ]),
        )
        .unwrap_err();
        assert!(error.contains("both drive the torso"), "{error}");
        assert!(error.contains("needs at least 2.00 s"), "{error}");
    }

    #[test]
    fn the_schema_lists_every_type() {
        let schema = action_schema();
        let types = schema["properties"]["type"]["enum"].as_array().unwrap();
        assert_eq!(types.len(), ACTION_TYPES.len());
    }
}
