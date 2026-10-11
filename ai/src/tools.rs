use crate::plan::{self, AnimationPlan};
use serde_json::{json, Map, Value};
use std::ops::RangeInclusive;

/// A tool as offered to a model: a name, what it does, and a JSON Schema for
/// its arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CharacterKind {
    Male,
    Female,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewPreset {
    Front,
    Side,
    Top,
    Perspective,
}

/// How the character's mesh is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisplayMode {
    Shaded,
    Wireframe,
    XRay,
    /// Mesh hidden: skeleton and joints only.
    Bones,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ViewEdit {
    pub preset: Option<ViewPreset>,
    pub mode: Option<DisplayMode>,
    pub show_joints: Option<bool>,
    pub show_skeleton: Option<bool>,
    pub ghosts: Option<bool>,
    pub show_grid: Option<bool>,
}

/// One joint turn in a keyframe: degrees about the world X (right), Y (up)
/// and Z (toward the viewer in the front view) axes, added on top of the
/// joint's current pose at that key.
#[derive(Debug, Clone, PartialEq)]
pub struct JointTurn {
    pub joint: String,
    pub degrees: [f32; 3],
}

/// Builds or edits the key at `time` in the clip being edited.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KeyframeEdit {
    pub time: f32,
    /// Start the key from another clip's pose at `copy_from_time` (default:
    /// the same time) instead of whatever the clip shows there now.
    pub copy_from_clip: Option<String>,
    pub copy_from_time: Option<f32>,
    pub rotate: Vec<JointTurn>,
    /// Absolute pelvis offset from its rest position, metres (+Y up).
    pub pelvis_offset_m: Option<[f32; 3]>,
}

/// A plan to turn into a custom clip (see [`plan`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PlanRequest {
    pub plan: AnimationPlan,
    /// Compile and evaluate it, but leave the scene alone: a preview of
    /// what the plan would make.
    pub validate_only: bool,
    /// Allow overwriting a clip of the same name that wasn't made by a plan
    /// or has been edited by hand since.
    pub replace: bool,
    /// The revision the model believes the clip it's replacing is at, so a
    /// revision based on a stale read is refused rather than applied.
    pub revision: Option<u32>,
}

/// A validated tool call: everything a model can ask the engine to do.
/// Ranges are already enforced, so a host can apply these directly. Clip
/// and joint names are passed through as written; the host knows which
/// exist (clips can be created mid-conversation) and matches them with
/// [`names_match`].
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    InspectScene,
    ListAnimations,
    ListJoints,
    PlayAnimation {
        clip: String,
        speed: Option<f32>,
    },
    SetPlayback {
        playing: Option<bool>,
        speed: Option<f32>,
        time: Option<f32>,
    },
    SetCharacter {
        character: Option<CharacterKind>,
        height_m: Option<f32>,
    },
    SetView(ViewEdit),
    SelectJoint {
        joint: String,
    },
    CreateClip {
        name: String,
        duration: f32,
        looping: bool,
        /// "rest", "current", or a clip name to copy the first key from.
        start_from: String,
    },
    SetKeyframe(KeyframeEdit),
    DeleteKeyframe {
        time: f32,
    },
    InspectClip {
        clip: Option<String>,
    },
    /// Writes a clip (default: the one playing) to the export folder.
    ExportClip {
        clip: Option<String>,
        format: ExportFormat,
        /// File name without folders; defaults to the clip's name.
        file_name: Option<String>,
    },
    /// Reads a `.fanim` or glTF file (a path, or a file name in the export
    /// folder) into new custom clips.
    ImportAnimation {
        path: String,
    },
    /// Makes (or revises) a custom clip from a plan of semantic actions.
    PlanAnimation(PlanRequest),
    /// Measures a clip's motion for problems: feet sliding or sinking,
    /// joints bent the wrong way, balance, pops.
    EvaluateAnimation {
        clip: Option<String>,
    },
}

/// File formats a clip can be exported as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    /// Fascia's own `.fanim`: keys and easing intact.
    Fanim,
    /// Binary glTF 2.0 (`.glb`): character + baked animation, for Unity
    /// (glTFast), Unreal, Godot, Blender, the web.
    Glb,
    /// BVH motion capture: skeleton + baked motion.
    Bvh,
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Fanim => "fanim",
            ExportFormat::Glb => "glb",
            ExportFormat::Bvh => "bvh",
        }
    }
}

impl Command {
    /// The tool this command came from.
    pub fn tool_name(&self) -> &'static str {
        match self {
            Command::InspectScene => "inspect_scene",
            Command::ListAnimations => "list_animations",
            Command::ListJoints => "list_joints",
            Command::PlayAnimation { .. } => "play_animation",
            Command::SetPlayback { .. } => "set_playback",
            Command::SetCharacter { .. } => "set_character",
            Command::SetView(_) => "set_view",
            Command::SelectJoint { .. } => "select_joint",
            Command::CreateClip { .. } => "create_clip",
            Command::SetKeyframe(_) => "set_keyframe",
            Command::DeleteKeyframe { .. } => "delete_keyframe",
            Command::InspectClip { .. } => "inspect_clip",
            Command::ExportClip { .. } => "export_clip",
            Command::ImportAnimation { .. } => "import_animation",
            Command::PlanAnimation(_) => "plan_animation",
            Command::EvaluateAnimation { .. } => "evaluate_animation",
        }
    }
}

/// A parsed command plus anything the parser had to adjust on the way
/// (an out-of-range value clamped, an unknown argument ignored). Warnings
/// go back to the model alongside the result so it learns the limits.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    pub command: Command,
    pub warnings: Vec<String>,
}

// The same limits the viewer's own controls have.
pub const BODY_HEIGHT: RangeInclusive<f32> = 0.5..=3.0;
pub const PLAYBACK_SPEED: RangeInclusive<f32> = 0.1..=3.0;
pub const CLIP_DURATION: RangeInclusive<f32> = 0.1..=60.0;
pub const KEY_TIME: RangeInclusive<f32> = 0.0..=60.0;
pub const TURN_DEGREES: RangeInclusive<f32> = -180.0..=180.0;
pub const PELVIS_OFFSET: RangeInclusive<f32> = -2.0..=2.0;

/// Whether two clip or joint names refer to the same thing, ignoring case,
/// spaces and punctuation: "crouch_walk" is "Crouch Walk", "upperarm l" is
/// "UpperArm.L".
pub fn names_match(a: &str, b: &str) -> bool {
    let normalize = |s: &str| -> String {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    };
    normalize(a) == normalize(b)
}

fn object(properties: Value, required: &[&str]) -> Value {
    json!({
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": false,
    })
}

fn number(description: &str, range: &RangeInclusive<f32>) -> Value {
    json!({
        "type": "number",
        "description": description,
        "minimum": range.start(),
        "maximum": range.end(),
    })
}

fn vec3(description: &str, range: &RangeInclusive<f32>) -> Value {
    json!({
        "type": "array",
        "description": description,
        "items": { "type": "number", "minimum": range.start(), "maximum": range.end() },
        "minItems": 3,
        "maxItems": 3,
    })
}

/// The tools offered to the model. `clips` are the clip names at the start
/// of the turn, listed in descriptions as a hint (not an enum: clips the
/// model creates during the turn are valid too).
pub fn tool_specs(clips: &[&str]) -> Vec<ToolSpec> {
    let clip_hint = format!("Clip name. Currently: {}.", clips.join(", "));
    let clip =
        |extra: &str| json!({ "type": "string", "description": format!("{clip_hint} {extra}") });
    vec![
        ToolSpec {
            name: "inspect_scene",
            description: "Read the current state: character, what's playing, the clip being \
                edited and its keys, the selected joint, and display settings. Call this first \
                when you don't know the current state.",
            parameters: object(json!({}), &[]),
        },
        ToolSpec {
            name: "list_animations",
            description: "List every clip: built-in procedural ones (gaits and actions) and \
                custom keyframed ones, with length, looping and key count.",
            parameters: object(json!({}), &[]),
        },
        ToolSpec {
            name: "list_joints",
            description: "List the poseable joints (name, parent, side) and where they are now. \
                Use these names in set_keyframe.",
            parameters: object(json!({}), &[]),
        },
        ToolSpec {
            name: "play_animation",
            description: "Switch to a clip (built-in or custom) and play it. Switching fades \
                from the current pose; picking an active one-shot again replays it.",
            parameters: object(
                json!({
                    "clip": clip(""),
                    "speed": number("Playback speed multiplier (1 = normal).", &PLAYBACK_SPEED),
                }),
                &["clip"],
            ),
        },
        ToolSpec {
            name: "set_playback",
            description: "Pause or resume, change speed, or scrub to a time (seconds) in the \
                active clip.",
            parameters: object(
                json!({
                    "playing": { "type": "boolean" },
                    "speed": number("Playback speed multiplier.", &PLAYBACK_SPEED),
                    "time": { "type": "number", "minimum": 0.0, "description": "Seconds into the active clip." },
                }),
                &[],
            ),
        },
        ToolSpec {
            name: "set_character",
            description: "Choose the rigged character and/or its height in metres.",
            parameters: object(
                json!({
                    "character": { "type": "string", "enum": ["male", "female"] },
                    "height_m": number("Body height in metres.", &BODY_HEIGHT),
                }),
                &[],
            ),
        },
        ToolSpec {
            name: "set_view",
            description: "Camera angle and how the character is drawn: shaded, wireframe, \
                x-ray (see-through mesh), or bones (mesh hidden). Joints shows the joint points; \
                skeleton draws the bones; ghosts shows faded poses before and after the current \
                time (onion skinning).",
            parameters: object(
                json!({
                    "preset": { "type": "string", "enum": ["front", "side", "top", "perspective"] },
                    "mode": { "type": "string", "enum": ["shaded", "wireframe", "xray", "bones"] },
                    "show_joints": { "type": "boolean" },
                    "show_skeleton": { "type": "boolean" },
                    "ghosts": { "type": "boolean" },
                    "show_grid": { "type": "boolean" },
                }),
                &[],
            ),
        },
        ToolSpec {
            name: "select_joint",
            description: "Select a joint so the user sees it highlighted and in the inspector.",
            parameters: object(
                json!({ "joint": { "type": "string", "description": "Joint name from list_joints." } }),
                &["joint"],
            ),
        },
        ToolSpec {
            name: "plan_animation",
            description: "The main way to make a motion. Describe it as a short timeline of \
                semantic actions (walk, crouch, jump, wave, reach, look, nod, lean...) and Fascia \
                generates it with its own IK, so feet stay planted and limbs bend the right way, \
                then saves it as an editable custom clip and plays it. Actions run one after \
                another; give `start` to run one alongside another on a different body part \
                (wave while walking). The result reports the timeline and a motion evaluation; \
                fix what it flags. To revise a clip made this way, read its plan with \
                inspect_clip, change only the actions the user asked about, and send the whole \
                plan back under the same name. validate_only previews without changing anything.",
            parameters: object(
                json!({
                    "name": { "type": "string", "description": "Clip name. Reusing a plan clip's name revises it." },
                    "actions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": plan::MAX_ACTIONS,
                        "items": plan::action_schema(),
                    },
                    "looping": { "type": "boolean", "description": "Default false. A looping clip blends its end back into its start." },
                    "duration": number("Total seconds; default: when the last action ends. Longer holds the end.", &plan::PLAN_SECONDS),
                    "validate_only": { "type": "boolean", "description": "Check and evaluate the plan without creating or changing the clip." },
                    "replace": { "type": "boolean", "description": "Allow overwriting a same-named clip that has hand-made or hand-edited keys." },
                    "revision": { "type": "integer", "minimum": 0, "description": "When revising, the revision inspect_clip reported; refused if the clip has changed since." },
                }),
                &["name", "actions"],
            ),
        },
        ToolSpec {
            name: "create_clip",
            description: "Create a custom keyframed clip and make it the one being edited and \
                played. Its first key (at 0 s) starts from the rest pose, the pose on screen now, \
                or a clip's first pose.",
            parameters: object(
                json!({
                    "name": { "type": "string" },
                    "duration": number("Length in seconds.", &CLIP_DURATION),
                    "looping": { "type": "boolean", "description": "Default true." },
                    "start_from": { "type": "string", "description": "\"rest\", \"current\" (default), or a clip name." },
                }),
                &["name", "duration"],
            ),
        },
        ToolSpec {
            name: "set_keyframe",
            description: "Create or change the key at `time` in the custom clip being edited. The \
                key starts from the pose the clip shows at that time (or from copy_from_clip), \
                then each `rotate` entry turns a joint by degrees about the world X (character's \
                right-left), Y (up) and Z (front-back) axes; children follow. Feet stay attached \
                to the legs. Keys are interpolated smoothly. Example: raise the left arm \
                sideways: rotate UpperArm.L by z = 70 (check the result with inspect_clip or the \
                user's feedback; signs depend on side).",
            parameters: object(
                json!({
                    "time": number("Key time in seconds.", &KEY_TIME),
                    "copy_from_clip": clip("Optional source pose."),
                    "copy_from_time": number("Time in the source clip (default: `time`).", &KEY_TIME),
                    "rotate": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "joint": { "type": "string" },
                                "x": number("Degrees about world X.", &TURN_DEGREES),
                                "y": number("Degrees about world Y.", &TURN_DEGREES),
                                "z": number("Degrees about world Z.", &TURN_DEGREES),
                            },
                            "required": ["joint"],
                        },
                    },
                    "pelvis_offset_m": vec3("Absolute pelvis offset from rest, metres; [0, -0.2, 0] crouches.", &PELVIS_OFFSET),
                }),
                &["time"],
            ),
        },
        ToolSpec {
            name: "delete_keyframe",
            description: "Delete the key at `time` from the custom clip being edited.",
            parameters: object(
                json!({ "time": number("Key time in seconds.", &KEY_TIME) }),
                &["time"],
            ),
        },
        ToolSpec {
            name: "inspect_clip",
            description: "Describe a custom clip: length, looping, and for each key its time and \
                which joints are turned from rest and by how much.",
            parameters: object(
                json!({ "clip": clip("Defaults to the clip being edited.") }),
                &[],
            ),
        },
        ToolSpec {
            name: "evaluate_animation",
            description: "Measure a clip's motion (built-in or custom; default: the one playing) \
                for problems a viewer would notice: feet sliding while planted, feet or hands \
                sinking into the floor, knees or elbows bent backwards, the body leaning outside \
                its support, sudden pops, and time in the air. Returns numbers plus findings with \
                the time ranges (and, for plan clips, the actions) they happen in.",
            parameters: object(
                json!({ "clip": clip("Defaults to the clip playing.") }),
                &[],
            ),
        },
        ToolSpec {
            name: "export_clip",
            description:
                "Export a clip (built-in or custom; default: the one playing) to the user's \
                Fascia export folder (Documents/Fascia). Formats: fanim (Fascia's own, keys \
                intact), glb (glTF 2.0 with the character: imports into Unity via the glTFast \
                package, Unreal, Godot, Blender, three.js), bvh (motion capture for Blender, \
                MotionBuilder, Maya). Returns the file's full path.",
            parameters: object(
                json!({
                    "clip": clip("Defaults to the clip playing."),
                    "format": { "type": "string", "enum": ["fanim", "glb", "bvh"] },
                    "file_name": { "type": "string", "description": "Name without folders; defaults to the clip's name." },
                }),
                &["format"],
            ),
        },
        ToolSpec {
            name: "import_animation",
            description:
                "Import animation from a .fanim file or a glTF (.glb/.gltf) file made for \
                Fascia's skeleton (such as one Fascia exported) as new custom clips. Takes a full \
                path, or a file name in the export folder.",
            parameters: object(json!({ "path": { "type": "string" } }), &["path"]),
        },
    ]
}

/// Reads arguments out of a tool call's JSON object, clamping numbers into
/// range and recording what it had to change.
pub(crate) struct Args<'a> {
    map: &'a Map<String, Value>,
    pub(crate) warnings: Vec<String>,
}

static EMPTY: std::sync::OnceLock<Map<String, Value>> = std::sync::OnceLock::new();

impl<'a> Args<'a> {
    pub(crate) fn new(arguments: &'a Value, known: &[&str]) -> Result<Self, String> {
        // `null` stands in for "no arguments" from some models.
        let map = match arguments {
            Value::Object(map) => map,
            Value::Null => EMPTY.get_or_init(Map::new),
            other => return Err(format!("arguments must be a JSON object, got {other}")),
        };
        let warnings = map
            .keys()
            .filter(|key| !known.contains(&key.as_str()))
            .map(|key| format!("ignored unknown argument `{key}`"))
            .collect();
        Ok(Self { map, warnings })
    }

    /// The value for `key`, treating an explicit `null` as absent.
    fn get(&self, key: &str) -> Option<&'a Value> {
        self.map.get(key).filter(|value| !value.is_null())
    }

    pub(crate) fn f32(
        &mut self,
        key: &str,
        range: &RangeInclusive<f32>,
    ) -> Result<Option<f32>, String> {
        let Some(value) = self.get(key) else {
            return Ok(None);
        };
        let number = value
            .as_f64()
            // Small models sometimes quote numbers.
            .or_else(|| value.as_str().and_then(|s| s.trim().parse().ok()))
            .filter(|n| n.is_finite())
            .ok_or_else(|| format!("`{key}` must be a number, got {value}"))?
            as f32;
        let clamped = number.clamp(*range.start(), *range.end());
        if clamped != number {
            self.warnings.push(format!(
                "`{key}` = {number} is outside {}..={}; clamped to {clamped}",
                range.start(),
                range.end()
            ));
        }
        Ok(Some(clamped))
    }

    fn bool(&self, key: &str) -> Result<Option<bool>, String> {
        let Some(value) = self.get(key) else {
            return Ok(None);
        };
        value
            .as_bool()
            .or_else(|| match value.as_str() {
                Some("true") => Some(true),
                Some("false") => Some(false),
                _ => None,
            })
            .map(Some)
            .ok_or_else(|| format!("`{key}` must be true or false, got {value}"))
    }

    fn str(&self, key: &str) -> Result<Option<&'a str>, String> {
        let Some(value) = self.get(key) else {
            return Ok(None);
        };
        value
            .as_str()
            .map(|s| Some(s.trim()))
            .ok_or_else(|| format!("`{key}` must be a string, got {value}"))
    }

    fn required_str(&self, key: &str) -> Result<String, String> {
        self.str(key)?
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .ok_or_else(|| format!("`{key}` is required"))
    }

    fn vec3(&mut self, key: &str, range: &RangeInclusive<f32>) -> Result<Option<[f32; 3]>, String> {
        let Some(value) = self.get(key) else {
            return Ok(None);
        };
        let items = value
            .as_array()
            .filter(|items| items.len() == 3)
            .ok_or_else(|| format!("`{key}` must be an array of 3 numbers, got {value}"))?;
        let mut out = [0.0; 3];
        let mut clamped = false;
        for (axis, item) in out.iter_mut().zip(items) {
            let number = item
                .as_f64()
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("`{key}` must be an array of 3 numbers, got {value}"))?
                as f32;
            *axis = number.clamp(*range.start(), *range.end());
            clamped |= *axis != number;
        }
        if clamped {
            self.warnings.push(format!(
                "`{key}` components are limited to {}..={}; clamped to {out:?}",
                range.start(),
                range.end()
            ));
        }
        Ok(Some(out))
    }

    pub(crate) fn choice<T: Copy>(
        &self,
        key: &str,
        options: &[(&str, T)],
    ) -> Result<Option<T>, String> {
        let Some(text) = self.str(key)? else {
            return Ok(None);
        };
        options
            .iter()
            .find(|(name, _)| names_match(name, text))
            .map(|(_, value)| Some(*value))
            .ok_or_else(|| {
                let names: Vec<_> = options.iter().map(|(name, _)| *name).collect();
                format!("`{key}` must be one of {names:?}, got {text:?}")
            })
    }

    fn turns(&mut self, key: &str) -> Result<Vec<JointTurn>, String> {
        let Some(value) = self.get(key) else {
            return Ok(Vec::new());
        };
        let items = value.as_array().ok_or_else(|| {
            format!("`{key}` must be an array of {{joint, x, y, z}}, got {value}")
        })?;
        let mut turns = Vec::with_capacity(items.len());
        for item in items {
            let mut entry = Args::new(item, &["joint", "x", "y", "z"])?;
            let joint = entry.required_str("joint")?;
            let mut degrees = [0.0; 3];
            for (axis, name) in degrees.iter_mut().zip(["x", "y", "z"]) {
                *axis = entry.f32(name, &TURN_DEGREES)?.unwrap_or(0.0);
            }
            self.warnings.extend(
                entry
                    .warnings
                    .into_iter()
                    .map(|warning| format!("{key} {joint}: {warning}")),
            );
            turns.push(JointTurn { joint, degrees });
        }
        Ok(turns)
    }
}

/// Parses and validates one tool call into a [`Command`]. An `Err` is a
/// message for the model explaining what was wrong with the call.
pub fn parse_call(name: &str, arguments: &Value) -> Result<Parsed, String> {
    let known: &[&str] = match name {
        "inspect_scene" | "list_animations" | "list_joints" => &[],
        "play_animation" => &["clip", "speed"],
        "set_playback" => &["playing", "speed", "time"],
        "set_character" => &["character", "height_m"],
        "set_view" => &[
            "preset",
            "mode",
            "show_joints",
            "show_skeleton",
            "ghosts",
            "show_grid",
        ],
        "select_joint" => &["joint"],
        "create_clip" => &["name", "duration", "looping", "start_from"],
        "set_keyframe" => &[
            "time",
            "copy_from_clip",
            "copy_from_time",
            "rotate",
            "pelvis_offset_m",
        ],
        "delete_keyframe" => &["time"],
        "inspect_clip" => &["clip"],
        "export_clip" => &["clip", "format", "file_name"],
        "import_animation" => &["path"],
        "plan_animation" => &[
            "name",
            "actions",
            "looping",
            "duration",
            "validate_only",
            "replace",
            "revision",
        ],
        "evaluate_animation" => &["clip"],
        _ => {
            let names: Vec<_> = tool_specs(&[]).iter().map(|spec| spec.name).collect();
            return Err(format!(
                "unknown tool `{name}`; available tools are {names:?}"
            ));
        }
    };
    let mut args = Args::new(arguments, known)?;

    let command = match name {
        "inspect_scene" => Command::InspectScene,
        "list_animations" => Command::ListAnimations,
        "list_joints" => Command::ListJoints,
        "play_animation" => Command::PlayAnimation {
            clip: args.required_str("clip")?,
            speed: args.f32("speed", &PLAYBACK_SPEED)?,
        },
        "set_playback" => Command::SetPlayback {
            playing: args.bool("playing")?,
            speed: args.f32("speed", &PLAYBACK_SPEED)?,
            time: args.f32("time", &(0.0..=f32::MAX))?,
        },
        "set_character" => Command::SetCharacter {
            character: args.choice(
                "character",
                &[
                    ("male", CharacterKind::Male),
                    ("female", CharacterKind::Female),
                ],
            )?,
            height_m: args.f32("height_m", &BODY_HEIGHT)?,
        },
        "set_view" => Command::SetView(ViewEdit {
            preset: args.choice(
                "preset",
                &[
                    ("front", ViewPreset::Front),
                    ("side", ViewPreset::Side),
                    ("top", ViewPreset::Top),
                    ("perspective", ViewPreset::Perspective),
                ],
            )?,
            mode: args.choice(
                "mode",
                &[
                    ("shaded", DisplayMode::Shaded),
                    ("wireframe", DisplayMode::Wireframe),
                    ("xray", DisplayMode::XRay),
                    ("bones", DisplayMode::Bones),
                ],
            )?,
            show_joints: args.bool("show_joints")?,
            show_skeleton: args.bool("show_skeleton")?,
            ghosts: args.bool("ghosts")?,
            show_grid: args.bool("show_grid")?,
        }),
        "select_joint" => Command::SelectJoint {
            joint: args.required_str("joint")?,
        },
        "create_clip" => Command::CreateClip {
            name: args.required_str("name")?,
            duration: args
                .f32("duration", &CLIP_DURATION)?
                .ok_or("`duration` is required")?,
            looping: args.bool("looping")?.unwrap_or(true),
            start_from: args.str("start_from")?.unwrap_or("current").to_string(),
        },
        "set_keyframe" => Command::SetKeyframe(KeyframeEdit {
            time: args.f32("time", &KEY_TIME)?.ok_or("`time` is required")?,
            copy_from_clip: args.str("copy_from_clip")?.map(str::to_string),
            copy_from_time: args.f32("copy_from_time", &KEY_TIME)?,
            rotate: args.turns("rotate")?,
            pelvis_offset_m: args.vec3("pelvis_offset_m", &PELVIS_OFFSET)?,
        }),
        "delete_keyframe" => Command::DeleteKeyframe {
            time: args.f32("time", &KEY_TIME)?.ok_or("`time` is required")?,
        },
        "inspect_clip" => Command::InspectClip {
            clip: args.str("clip")?.map(str::to_string),
        },
        "export_clip" => Command::ExportClip {
            clip: args.str("clip")?.map(str::to_string),
            format: args
                .choice(
                    "format",
                    &[
                        ("fanim", ExportFormat::Fanim),
                        ("glb", ExportFormat::Glb),
                        ("gltf", ExportFormat::Glb),
                        ("bvh", ExportFormat::Bvh),
                    ],
                )?
                .ok_or("`format` is required")?,
            file_name: args.str("file_name")?.map(str::to_string),
        },
        "import_animation" => Command::ImportAnimation {
            path: args.required_str("path")?,
        },
        "plan_animation" => {
            let name = args.required_str("name")?;
            let looping = args.bool("looping")?.unwrap_or(false);
            let duration = args.f32("duration", &plan::PLAN_SECONDS)?;
            let actions = args.get("actions").ok_or("`actions` is required")?;
            let (plan, warnings) = plan::parse_plan(&name, looping, duration, actions)?;
            args.warnings.extend(warnings);
            Command::PlanAnimation(PlanRequest {
                plan,
                validate_only: args.bool("validate_only")?.unwrap_or(false),
                replace: args.bool("replace")?.unwrap_or(false),
                revision: args
                    .f32("revision", &(0.0..=u32::MAX as f32))?
                    .map(|r| r.round() as u32),
            })
        }
        "evaluate_animation" => Command::EvaluateAnimation {
            clip: args.str("clip")?.map(str::to_string),
        },
        _ => unreachable!("tool names are matched above"),
    };

    Ok(Parsed {
        command,
        warnings: args.warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tool_spec_parses_with_its_required_arguments() {
        for spec in tool_specs(&["Walk"]) {
            let required = spec.parameters["required"].as_array().unwrap();
            let mut args = Map::new();
            for key in required {
                let key = key.as_str().unwrap();
                let value = match key {
                    "clip" | "joint" | "name" | "path" => json!("Walk"),
                    "format" => json!("glb"),
                    "time" | "duration" => json!(1.0),
                    "actions" => json!([{ "type": "nod" }]),
                    other => panic!("no sample value for required `{other}`"),
                };
                args.insert(key.to_string(), value);
            }
            parse_call(spec.name, &Value::Object(args))
                .unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        }
    }

    #[test]
    fn every_tool_maps_back_to_its_name() {
        for spec in tool_specs(&[]) {
            let required = spec.parameters["required"].as_array().unwrap();
            let args: Map<String, Value> = required
                .iter()
                .map(|key| {
                    let key = key.as_str().unwrap();
                    let value = match key {
                        "time" | "duration" => json!(1.0),
                        "format" => json!("bvh"),
                        "actions" => json!([{ "type": "wave", "hand": "left" }]),
                        _ => json!("Walk"),
                    };
                    (key.to_string(), value)
                })
                .collect();
            let parsed = parse_call(spec.name, &Value::Object(args)).unwrap();
            assert_eq!(parsed.command.tool_name(), spec.name);
        }
    }

    #[test]
    fn names_match_loosely() {
        assert!(names_match("crouch_walk", "Crouch Walk"));
        assert!(names_match("upperarm l", "UpperArm.L"));
        assert!(!names_match("UpperArm.L", "UpperArm.R"));
    }

    #[test]
    fn keyframe_turns_are_parsed_and_clamped() {
        let parsed = parse_call(
            "set_keyframe",
            &json!({
                "time": 0.5,
                "rotate": [{ "joint": "UpperArm.L", "z": 300 }, { "joint": "Head", "y": "-20" }],
                "pelvis_offset_m": [0, -0.2, 0],
            }),
        )
        .unwrap();
        let Command::SetKeyframe(edit) = parsed.command else {
            panic!("expected SetKeyframe");
        };
        assert_eq!(edit.rotate[0].degrees, [0.0, 0.0, 180.0]);
        assert_eq!(edit.rotate[1].degrees, [0.0, -20.0, 0.0]);
        assert_eq!(edit.pelvis_offset_m, Some([0.0, -0.2, 0.0]));
        assert_eq!(parsed.warnings.len(), 1, "{:?}", parsed.warnings);
        assert!(parsed.warnings[0].contains("UpperArm.L"));

        assert!(parse_call(
            "set_keyframe",
            &json!({ "time": 0, "rotate": [{ "z": 5 }] })
        )
        .is_err());
    }

    #[test]
    fn view_modes_and_clip_defaults_parse() {
        let parsed = parse_call("set_view", &json!({ "mode": "X-Ray", "ghosts": true })).unwrap();
        assert_eq!(
            parsed.command,
            Command::SetView(ViewEdit {
                mode: Some(DisplayMode::XRay),
                ghosts: Some(true),
                ..ViewEdit::default()
            })
        );
        let parsed = parse_call("create_clip", &json!({ "name": "Wave", "duration": 2 })).unwrap();
        assert_eq!(
            parsed.command,
            Command::CreateClip {
                name: "Wave".into(),
                duration: 2.0,
                looping: true,
                start_from: "current".into(),
            }
        );
    }

    #[test]
    fn unknown_tools_and_arguments_are_reported() {
        let error = parse_call("set_chain", &json!({})).unwrap_err();
        assert!(error.contains("inspect_scene"), "{error}");

        let parsed = parse_call("inspect_scene", &json!({ "verbose": true })).unwrap();
        assert_eq!(parsed.warnings, vec!["ignored unknown argument `verbose`"]);
    }

    #[test]
    fn plans_parse_into_a_request_and_bad_plans_explain_themselves() {
        let parsed = parse_call(
            "plan_animation",
            &json!({
                "name": "Hello",
                "actions": [
                    { "type": "walk", "duration": 2 },
                    { "type": "wave", "start": 0, "speed": 3 },
                ],
                "revision": 2,
            }),
        )
        .unwrap();
        let Command::PlanAnimation(request) = parsed.command else {
            panic!("expected PlanAnimation");
        };
        assert_eq!(request.plan.name, "Hello");
        assert_eq!(request.plan.actions.len(), 2);
        assert_eq!(request.revision, Some(2));
        assert!(!request.validate_only && !request.replace);
        assert!(
            parsed
                .warnings
                .iter()
                .any(|w| w.contains("actions[1] (wave)")),
            "{:?}",
            parsed.warnings
        );

        let error = parse_call(
            "plan_animation",
            &json!({ "name": "x", "actions": [{ "type": "backflip" }] }),
        )
        .unwrap_err();
        assert!(error.contains("Supported types"), "{error}");
    }

    #[test]
    fn null_arguments_mean_none() {
        let parsed = parse_call("set_view", &Value::Null).unwrap();
        assert_eq!(parsed.command, Command::SetView(ViewEdit::default()));
    }
}
