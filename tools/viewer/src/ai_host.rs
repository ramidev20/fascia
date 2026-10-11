//! The viewer's side of the AI tool API: applies the commands a model makes
//! (already parsed and range-checked by `fascia-ai`) to the live scene, and
//! answers with JSON describing the result.

use crate::animation::AnimationClip;
use crate::editor::{find_joint, EditorSnapshot};
use crate::exchange::{self, Source};
use crate::keyframe::{is_poseable, joint_label, ClipPlan, CustomClip, EXTENSION};
use crate::scene::{self, Figure};
use crate::skeleton::JointPose;
use crate::ui::{self, Character, UiState};
use crate::AppState;
use fascia_ai::tools::{
    names_match, CharacterKind, DisplayMode, ExportFormat, KeyframeEdit, PlanRequest, ViewEdit,
    ViewPreset,
};
use fascia_ai::{AnimationPlan, Command};
use glam::{EulerRot, Quat, Vec3};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Clip names as offered to the model at the start of a turn.
pub fn clip_names(app: &AppState) -> Vec<String> {
    AnimationClip::ALL
        .iter()
        .map(|clip| clip.label().to_string())
        .chain(app.editor.clips.iter().map(|clip| clip.name.clone()))
        .collect()
}

/// The system prompt: `fascia-ai`'s general one plus what's specific to this
/// scene.
pub fn system_prompt() -> String {
    format!(
        "{}\n\nIn this viewer +Y is up and the character faces +Z (toward the front camera), \
         so its left side is at +X. The character stands on the ground at about y = 0.",
        fascia_ai::SYSTEM_PROMPT
    )
}

/// What a turn might change, captured before it starts so the user can
/// undo everything the assistant did in one go.
pub struct Snapshot {
    ui: UiState,
    clip: AnimationClip,
    speed: f32,
    playing: bool,
    editor: EditorSnapshot,
}

impl Snapshot {
    pub fn capture(app: &AppState) -> Self {
        Self {
            ui: app.ui_state.clone(),
            clip: app.animation.clip,
            speed: app.animation.speed,
            playing: app.animation.playing,
            editor: app.editor.snapshot(),
        }
    }

    pub fn restore(self, app: &mut AppState) {
        let mut ui = self.ui;
        // Leave the panel layout as the user has it now.
        ui.selected = app.ui_state.selected;
        ui.right_tab = app.ui_state.right_tab;
        ui.show_right_dock = app.ui_state.show_right_dock;
        app.ui_state = ui;
        app.animation.set_clip(self.clip);
        app.animation.speed = self.speed;
        app.animation.playing = self.playing;
        app.editor.restore(self.editor);
    }
}

/// Whether a successful call to tool `name` can have changed the scene.
pub fn mutates(name: &str) -> bool {
    !matches!(
        name,
        "inspect_scene"
            | "list_animations"
            | "list_joints"
            | "inspect_clip"
            | "export_clip"
            | "evaluate_animation"
    )
}

/// Rounds for the model's benefit: six significant figures of float noise
/// cost tokens and say nothing.
fn r(value: f32) -> f64 {
    (value as f64 * 1000.0).round() / 1000.0
}

fn degrees(rotation: Quat) -> [f64; 3] {
    let (x, y, z) = rotation.to_euler(EulerRot::XYZ);
    [x, y, z].map(|a| (a.to_degrees() as f64 * 10.0).round() / 10.0)
}

/// Borrowed views of the active character, for commands that pose it.
fn figure(app: &AppState) -> Figure<'_> {
    app.active_character().figure()
}

fn builtin(name: &str) -> Option<AnimationClip> {
    AnimationClip::ALL
        .into_iter()
        .find(|clip| names_match(clip.label(), name))
}

fn unknown_clip(app: &AppState, name: &str) -> String {
    format!("no clip named {name:?}; clips are {:?}", clip_names(app))
}

/// A clip's pose at `time`, built-in or custom.
fn clip_pose(app: &AppState, name: &str, time: f32) -> Result<Vec<JointPose>, String> {
    let character = app.active_character();
    if let Some(clip) = builtin(name) {
        return Ok(clip.sample(&character.rig, time.min(clip.duration())));
    }
    let index = app
        .editor
        .find_clip(name)
        .ok_or_else(|| unknown_clip(app, name))?;
    Ok(app
        .editor
        .pose_of(index, time, &character.skeleton, &character.rig))
}

pub fn execute(app: &mut AppState, command: &Command) -> Result<Value, String> {
    match command {
        Command::InspectScene => Ok(inspect_scene(app)),
        Command::ListAnimations => Ok(list_animations(app)),
        Command::ListJoints => Ok(list_joints(app)),
        Command::PlayAnimation { clip, speed } => {
            if let Some(builtin) = builtin(clip) {
                app.editor.active = None;
                app.animation.set_clip(builtin);
                app.animation.playing = true;
                if let Some(speed) = speed {
                    app.animation.speed = *speed;
                }
            } else {
                let index = app
                    .editor
                    .find_clip(clip)
                    .ok_or_else(|| unknown_clip(app, clip))?;
                app.editor.activate(index);
                if let Some(speed) = speed {
                    app.editor.speed = *speed;
                }
            }
            Ok(json!({ "playing": playback_state(app) }))
        }
        Command::SetPlayback {
            playing,
            speed,
            time,
        } => {
            let duration = match app.editor.active_clip() {
                Some(clip) => clip.duration,
                None => app.animation.clip.duration(),
            };
            let (play, rate, now) = if app.editor.active.is_some() {
                (
                    &mut app.editor.playing,
                    &mut app.editor.speed,
                    &mut app.editor.time,
                )
            } else {
                (
                    &mut app.animation.playing,
                    &mut app.animation.speed,
                    &mut app.animation.time,
                )
            };
            if let Some(playing) = playing {
                *play = *playing;
            }
            if let Some(speed) = speed {
                *rate = *speed;
            }
            if let Some(time) = time {
                *now = time.min(duration);
            }
            Ok(json!({ "playing": playback_state(app) }))
        }
        Command::SetCharacter {
            character,
            height_m,
        } => {
            if let Some(character) = character {
                app.ui_state.character = match character {
                    CharacterKind::Male => Character::Male,
                    CharacterKind::Female => Character::Female,
                };
            }
            if let Some(height) = height_m {
                app.ui_state.body_height = *height;
            }
            Ok(json!({ "character": character_state(app) }))
        }
        Command::SetView(edit) => {
            apply_view(app, edit);
            Ok(json!({ "view": view_state(&app.ui_state) }))
        }
        Command::SelectJoint { joint } => {
            let index =
                find_joint(figure(app).skeleton, joint).ok_or_else(|| unknown_joint(app, joint))?;
            app.editor.selected_joint = Some(index);
            Ok(json!({ "selected": joint_label(&figure(app).skeleton.joints[index].name) }))
        }
        Command::CreateClip {
            name,
            duration,
            looping,
            start_from,
        } => {
            let pose = match start_from.trim().to_lowercase().as_str() {
                "rest" => figure(app).rig.new_pose(),
                "current" | "" => app.shown_pose.clone(),
                other => clip_pose(app, other, 0.0)?,
            };
            let character = match app.ui_state.character {
                Character::Male => &app.gpu.male,
                Character::Female => &app.gpu.female,
            };
            let index = app.editor.new_clip(
                name,
                *duration,
                *looping,
                &pose,
                &character.skeleton,
                &character.rig,
            );
            Ok(json!({ "created": clip_summary(app, index) }))
        }
        Command::SetKeyframe(edit) => set_keyframe(app, edit),
        Command::DeleteKeyframe { time } => {
            let clip = app.editor.active_clip().ok_or(NO_CLIP)?;
            let key = clip.key_at(*time).ok_or_else(|| {
                let times: Vec<f64> = clip.keys.iter().map(|k| r(k.time)).collect();
                format!("no key at {time}s; keys are at {times:?}")
            })?;
            if clip.keys.len() == 1 {
                return Err("a clip needs at least one key; this is the last one".into());
            }
            app.editor.delete_key(key);
            let index = app.editor.active.expect("checked above");
            Ok(json!({ "clip": clip_summary(app, index) }))
        }
        Command::InspectClip { clip } => {
            let index = match clip {
                Some(name) => app.editor.find_clip(name).ok_or_else(|| {
                    if builtin(name).is_some() {
                        format!("{name} is a built-in procedural clip; it has no keys to inspect")
                    } else {
                        unknown_clip(app, name)
                    }
                })?,
                None => app.editor.active.ok_or(NO_CLIP)?,
            };
            Ok(inspect_clip(app, index))
        }
        Command::ExportClip {
            clip,
            format,
            file_name,
        } => {
            let dir =
                crate::settings::exports_dir().ok_or("there's no Documents folder to export to")?;
            let (name, bytes) = export_bytes(app, clip.as_deref(), *format)?;
            let path = dir.join(export_file_name(
                file_name.as_deref().unwrap_or(&name),
                *format,
            ));
            write_file(&path, &bytes)?;
            Ok(json!({
                "path": path.display().to_string(),
                "clip": name,
                "format": format.extension(),
                "bytes": bytes.len(),
                "use_it": match format {
                    ExportFormat::Glb => "Unity: install the glTFast package (com.unity.cloud.gltfast), drop the .glb into Assets, set Animation Method to Mecanim in its import settings. Also opens in Unreal, Godot, Blender and three.js.",
                    ExportFormat::Bvh => "Import into Blender (File > Import > Motion Capture), MotionBuilder, Maya or Cascadeur.",
                    ExportFormat::Fanim => "Fascia's own format: File > Import animation in Fascia.",
                },
            }))
        }
        Command::ImportAnimation { path } => {
            let path = resolve_import_path(path)?;
            let names = import_path(app, &path)?;
            Ok(
                json!({ "imported": names, "editing": app.editor.active.map(|i| clip_summary(app, i)) }),
            )
        }
        Command::PlanAnimation(request) => plan_animation(app, request),
        Command::EvaluateAnimation { clip } => evaluate_clip(app, clip.as_deref()),
    }
}

/// Compiles a plan into a clip, evaluates it, and — unless only asked to
/// validate — adds it, or revises the plan clip of the same name.
fn plan_animation(app: &mut AppState, request: &PlanRequest) -> Result<Value, String> {
    let plan = &request.plan;
    let (mut clip, notes, report) = {
        let character = app.active_character();
        let (skeleton, rig) = (&character.skeleton, &character.rig);
        let (clip, notes) = crate::planner::compile(plan, skeleton, rig);
        let metres = character.figure().scale(app.ui_state.body_height);
        let baked = exchange::bake(&Source::Custom(&clip), skeleton, rig);
        let report = crate::evaluate::evaluate(&baked, skeleton, rig, metres);
        (clip, notes, report)
    };
    let timeline: Vec<Value> = plan
        .actions
        .iter()
        .enumerate()
        .map(|(index, action)| {
            json!({
                "index": index,
                "type": action.kind.type_name(),
                "start_s": r(action.start),
                "end_s": r(action.end()),
                "drives": action.kind.channels().iter().map(|c| c.label()).collect::<Vec<_>>(),
            })
        })
        .collect();
    let mut result = json!({
        "timeline": timeline,
        "duration_s": r(plan.duration),
        "looping": plan.looping,
        "keys": clip.keys.len(),
        "evaluation": report.to_json(Some(plan)),
    });
    if !notes.is_empty() {
        result["notes"] = json!(notes);
    }
    if request.validate_only {
        result["validated_only"] = json!(
            "Nothing was created or changed. Call again without validate_only to make the clip."
        );
        return Ok(result);
    }

    let existing = app.editor.find_clip(&plan.name);
    let revision = match existing.map(|index| &app.editor.clips[index]) {
        None => 1,
        Some(old) => match &old.plan {
            Some(old_plan) if !old_plan.keys_edited || request.replace => match request.revision {
                Some(expected) if expected != old_plan.revision => {
                    return Err(format!(
                        "clip {:?} is at revision {}, not {expected}: it has changed since you \
                         read it. Call inspect_clip and revise its current plan.",
                        old.name, old_plan.revision
                    ))
                }
                _ => old_plan.revision + 1,
            },
            Some(_) => {
                return Err(format!(
                    "clip {:?} has keys edited by hand since its plan made them; revising the \
                     plan would overwrite that work. Pass replace=true to overwrite it, or use a \
                     new name.",
                    old.name
                ))
            }
            None if request.replace => 1,
            None => {
                return Err(format!(
                    "a clip named {:?} already exists and wasn't made from a plan; pass \
                     replace=true to overwrite it, or use a new name.",
                    old.name
                ))
            }
        },
    };
    clip.plan = Some(ClipPlan {
        spec: plan.to_json(),
        revision,
        keys_edited: false,
    });
    let index = match existing {
        Some(index) => {
            app.editor.replace_clip(index, clip);
            index
        }
        None => app.editor.add_clip(clip),
    };
    result["clip"] = clip_summary(app, index);
    result["revision"] = json!(revision);
    Ok(result)
}

/// The clip a tool call names: a built-in by name, a custom clip by name,
/// or (with no name) whatever is playing.
fn resolve_source<'a>(app: &'a AppState, clip: Option<&str>) -> Result<Source<'a>, String> {
    let custom_index = match clip {
        Some(name) if builtin(name).is_some() => None,
        Some(name) => Some(
            app.editor
                .find_clip(name)
                .ok_or_else(|| unknown_clip(app, name))?,
        ),
        None => app.editor.active,
    };
    Ok(match custom_index {
        Some(index) => Source::Custom(&app.editor.clips[index]),
        None => Source::Builtin(clip.and_then(builtin).unwrap_or(app.animation.clip)),
    })
}

/// The plan a custom clip was made from, if it has one that still reads.
fn clip_plan(clip: &CustomClip) -> Option<AnimationPlan> {
    AnimationPlan::from_json(&clip.plan.as_ref()?.spec).ok()
}

fn evaluate_clip(app: &AppState, clip: Option<&str>) -> Result<Value, String> {
    let source = resolve_source(app, clip)?;
    let character = app.active_character();
    let (skeleton, rig) = (&character.skeleton, &character.rig);
    let metres = character.figure().scale(app.ui_state.body_height);
    let baked = exchange::bake(&source, skeleton, rig);
    let report = crate::evaluate::evaluate(&baked, skeleton, rig, metres);
    let (name, plan) = match &source {
        Source::Custom(clip) => (clip.name.clone(), clip_plan(clip)),
        Source::Builtin(clip) => (clip.label().to_string(), None),
    };
    let mut result = report.to_json(plan.as_ref());
    result["clip"] = json!(name);
    Ok(result)
}

/// A file name for an export: the folders stripped (exports only go in the
/// export folder), awkward characters replaced, and the right extension.
pub fn export_file_name(name: &str, format: ExportFormat) -> String {
    let base = Path::new(name.trim())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("clip");
    let base = Path::new(base)
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or("clip");
    let safe: String = base
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || " -_".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    let safe = safe.trim();
    let safe = if safe.is_empty() { "clip" } else { safe };
    format!("{safe}.{}", format.extension())
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("couldn't create {}: {e}", dir.display()))?;
    }
    std::fs::write(path, bytes).map_err(|e| format!("couldn't write {}: {e}", path.display()))
}

/// `clip` (or what's playing) in `format`: its name and the file's bytes.
/// Built-in clips are baked; for `.fanim` the bake is reduced back to keys
/// so the result is an editable custom clip.
pub fn export_bytes(
    app: &AppState,
    clip: Option<&str>,
    format: ExportFormat,
) -> Result<(String, Vec<u8>), String> {
    let character = app.active_character();
    let (skeleton, rig) = (&character.skeleton, &character.rig);
    let source = resolve_source(app, clip)?;
    let name = match &source {
        Source::Custom(clip) => clip.name.clone(),
        Source::Builtin(clip) => clip.label().to_string(),
    };
    let scale = character.figure().scale(app.ui_state.body_height);
    let bytes = match format {
        ExportFormat::Fanim => {
            let custom = match &source {
                Source::Custom(clip) => (*clip).clone(),
                Source::Builtin(_) => {
                    exchange::to_custom_clip(&exchange::bake(&source, skeleton, rig), skeleton, rig)
                }
            };
            serde_json::to_string_pretty(&custom.to_json())
                .unwrap_or_default()
                .into_bytes()
        }
        ExportFormat::Glb => {
            let model = exchange::ExportModel {
                skeleton,
                vertices: &character.vertices,
                indices: &character.indices,
                scale,
            };
            exchange::to_glb(&model, &exchange::bake(&source, skeleton, rig))
        }
        ExportFormat::Bvh => exchange::to_bvh(
            skeleton,
            rig,
            &exchange::bake(&source, skeleton, rig),
            scale,
        )
        .into_bytes(),
    };
    Ok((name, bytes))
}

/// Writes `clip` (or what's playing) as `format` to `path`.
pub fn export_to(
    app: &AppState,
    clip: Option<&str>,
    format: ExportFormat,
    path: &Path,
) -> Result<String, String> {
    let (name, bytes) = export_bytes(app, clip, format)?;
    write_file(path, &bytes)?;
    Ok(name)
}

/// File types `import_path` reads.
pub const IMPORTABLE: [&str; 4] = [EXTENSION, "json", "glb", "gltf"];

/// A path from a tool call: absolute, or a file name in the export folder.
fn resolve_import_path(path: &str) -> Result<PathBuf, String> {
    let given = PathBuf::from(path.trim());
    let dir = crate::settings::exports_dir();
    let path = if given.is_absolute() {
        given
    } else {
        dir.clone()
            .ok_or("there's no export folder to look in")?
            .join(given)
    };
    if !path.exists() {
        let available: Vec<String> = dir
            .and_then(|dir| std::fs::read_dir(dir).ok())
            .map(|entries| {
                entries
                    .flatten()
                    .filter_map(|e| e.file_name().into_string().ok())
                    .filter(|name| {
                        IMPORTABLE
                            .iter()
                            .any(|ext| name.ends_with(&format!(".{ext}")))
                    })
                    .collect()
            })
            .unwrap_or_default();
        return Err(format!(
            "{} doesn't exist; files in the export folder: {available:?}",
            path.display()
        ));
    }
    Ok(path)
}

/// Reads a `.fanim` or glTF file into new custom clips; returns their names.
pub fn import_path(app: &mut AppState, path: &Path) -> Result<Vec<String>, String> {
    let extension = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported")
        .to_string();
    let clips: Vec<CustomClip> = match extension.as_str() {
        "fanim" | "json" => {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("couldn't read {}: {e}", path.display()))?;
            let value = serde_json::from_str(&text)
                .map_err(|e| format!("{} isn't valid JSON: {e}", path.display()))?;
            vec![CustomClip::from_json(&value)?]
        }
        "glb" | "gltf" => {
            let file = exchange::GltfFile::from_path(path)?;
            let character = app.active_character();
            exchange::import_gltf(&file, &character.skeleton, &character.rig, &stem)?
        }
        other => {
            return Err(format!(
                "can't import .{other} files; Fascia imports {}",
                IMPORTABLE.map(|e| format!(".{e}")).join(", ")
            ))
        }
    };
    let mut names = Vec::new();
    for clip in clips {
        let index = app.editor.add_clip(clip);
        names.push(app.editor.clips[index].name.clone());
    }
    Ok(names)
}

const NO_CLIP: &str =
    "no custom clip is being edited: call create_clip, or play_animation with a custom clip";

fn unknown_joint(app: &AppState, name: &str) -> String {
    let names: Vec<&str> = figure(app)
        .skeleton
        .joints
        .iter()
        .filter(|j| is_poseable(&j.name))
        .map(|j| joint_label(&j.name))
        .collect();
    format!("no joint named {name:?}; joints are {names:?}")
}

fn set_keyframe(app: &mut AppState, edit: &KeyframeEdit) -> Result<Value, String> {
    let index = app.editor.active.ok_or(NO_CLIP)?;
    let fig = figure(app);
    // Check every joint first, so a typo doesn't leave a half-applied key.
    let mut turns = Vec::with_capacity(edit.rotate.len());
    for turn in &edit.rotate {
        let joint =
            find_joint(fig.skeleton, &turn.joint).ok_or_else(|| unknown_joint(app, &turn.joint))?;
        let [x, y, z] = turn.degrees.map(f32::to_radians);
        // X, then Y, then Z, all about world axes.
        let rotation =
            Quat::from_rotation_z(z) * Quat::from_rotation_y(y) * Quat::from_rotation_x(x);
        turns.push((joint, rotation));
    }
    let base = match &edit.copy_from_clip {
        Some(name) => Some(clip_pose(
            app,
            name,
            edit.copy_from_time.unwrap_or(edit.time),
        )?),
        None => None,
    };
    let offset = edit
        .pelvis_offset_m
        .map(|m| Vec3::from(m) / fig.scale(app.ui_state.body_height));

    let character = match app.ui_state.character {
        Character::Male => &app.gpu.male,
        Character::Female => &app.gpu.female,
    };
    let (skeleton, rig) = (&character.skeleton, &character.rig);
    app.editor.edit_key_at(edit.time, skeleton, rig, |pose| {
        if let Some(base) = base {
            *pose = base;
        }
        if let (Some(offset), Some(pelvis)) = (offset, rig.pelvis) {
            pose[pelvis].translation = offset;
        }
        for (joint, rotation) in turns {
            crate::editor::turn_joint(skeleton, rig, pose, joint, rotation);
        }
    });
    // Show the user the key just made.
    app.editor.time = app.editor.clips[index].wrap_time(edit.time);
    app.editor.playing = false;
    Ok(json!({ "clip": clip_summary(app, index) }))
}

fn apply_view(app: &mut AppState, edit: &ViewEdit) {
    if let Some(preset) = edit.preset {
        let name = match preset {
            ViewPreset::Front => "Front",
            ViewPreset::Side => "Side",
            ViewPreset::Top => "Top",
            ViewPreset::Perspective => "Persp",
        };
        let (_, yaw, pitch) = ui::VIEW_PRESETS
            .into_iter()
            .find(|(label, ..)| *label == name)
            .expect("every preset has a camera angle");
        app.camera.yaw = yaw;
        app.camera.pitch = pitch;
    }
    let ui = &mut app.ui_state;
    if let Some(mode) = edit.mode {
        ui.display = mode;
    }
    for (value, field) in [
        (edit.show_joints, &mut ui.show_joints),
        (edit.show_skeleton, &mut ui.show_skeleton),
        (edit.ghosts, &mut ui.ghosts),
        (edit.show_grid, &mut ui.show_grid),
    ] {
        if let Some(value) = value {
            *field = value;
        }
    }
}

fn inspect_scene(app: &AppState) -> Value {
    json!({
        "character": character_state(app),
        "playing": playback_state(app),
        "editing": app.editor.active.map(|index| clip_summary(app, index)),
        "selected_joint": app.editor.selected_joint
            .map(|j| joint_label(&figure(app).skeleton.joints[j].name)),
        "view": view_state(&app.ui_state),
        "not_supported_yet": [
            "physics simulation",
            "scene props or objects to pick up or interact with",
            "turning or travelling: everything is animated in place, facing the front",
            "importing animation made for other skeletons (retargeting)",
        ],
    })
}

fn list_animations(app: &AppState) -> Value {
    let builtins: Vec<Value> = AnimationClip::ALL
        .iter()
        .map(|clip| {
            json!({
                "name": clip.label(),
                "kind": if clip.is_gait() { "built-in gait" } else { "built-in action" },
                "duration_s": r(clip.duration()),
                "looping": clip.looping(),
                "description": clip.description(),
            })
        })
        .collect();
    let custom: Vec<Value> = (0..app.editor.clips.len())
        .map(|index| clip_summary(app, index))
        .collect();
    json!({ "built_in": builtins, "custom": custom })
}

fn list_joints(app: &AppState) -> Value {
    let fig = figure(app);
    let scale = fig.scale(app.ui_state.body_height);
    let worlds = fig.skeleton.world_transforms(&app.shown_pose);
    let positions = scene::joint_positions(&worlds, fig.model_transform(app.ui_state.body_height));
    let joints: Vec<Value> = fig
        .skeleton
        .joints
        .iter()
        .enumerate()
        .filter(|(_, joint)| is_poseable(&joint.name))
        .map(|(i, joint)| {
            let label = joint_label(&joint.name);
            let mut parent = joint.parent;
            while let Some(p) = parent.filter(|&p| !is_poseable(&fig.skeleton.joints[p].name)) {
                parent = fig.skeleton.joints[p].parent;
            }
            let side = if label.ends_with(".L") {
                "left"
            } else if label.ends_with(".R") {
                "right"
            } else {
                "center"
            };
            let mut entry = json!({
                "name": label,
                "parent": parent.map(|p| joint_label(&fig.skeleton.joints[p].name)),
                "side": side,
                "position_m": positions[i].to_array().map(r),
            });
            if let Some(delta) = app.shown_pose.get(i).filter(|d| !d.is_identity()) {
                entry["rotation_from_rest_deg"] = json!(degrees(delta.rotation));
                if delta.translation != Vec3::ZERO && Some(i) == fig.rig.pelvis {
                    entry["offset_m"] = json!((delta.translation * scale).to_array().map(r));
                }
            }
            entry
        })
        .collect();
    json!({ "joints": joints, "note": "Fingers (Thumb/Index/Middle/Ring/Pinky 1-3) bend about the hand's own axes; turning Palm moves the whole hand." })
}

fn character_state(app: &AppState) -> Value {
    let fig = figure(app);
    json!({
        "model": match app.ui_state.character {
            Character::Male => "male",
            Character::Female => "female",
        },
        "height_m": r(app.ui_state.body_height),
        "joints": fig.skeleton.joints.len(),
        "ground_height_m": r(fig.ground_height(app.ui_state.body_height)),
    })
}

fn playback_state(app: &AppState) -> Value {
    match app.editor.active_clip() {
        Some(clip) => json!({
            "clip": clip.name,
            "kind": "custom",
            "playing": app.editor.playing,
            "speed": r(app.editor.speed),
            "time_s": r(app.editor.time),
            "duration_s": r(clip.duration),
            "looping": clip.looping,
        }),
        None => {
            let animation = &app.animation;
            json!({
                "clip": animation.clip.label(),
                "kind": if animation.clip.is_gait() { "built-in gait" } else { "built-in action" },
                "playing": animation.playing,
                "speed": r(animation.speed),
                "time_s": r(animation.time),
                "duration_s": r(animation.clip.duration()),
                "looping": animation.clip.looping(),
            })
        }
    }
}

fn view_state(ui: &UiState) -> Value {
    json!({
        "mode": match ui.display {
            DisplayMode::Shaded => "shaded",
            DisplayMode::Wireframe => "wireframe",
            DisplayMode::XRay => "xray",
            DisplayMode::Bones => "bones",
        },
        "show_joints": ui.show_joints,
        "show_skeleton": ui.show_skeleton,
        "ghosts": ui.ghosts,
        "show_grid": ui.show_grid,
    })
}

fn clip_summary(app: &AppState, index: usize) -> Value {
    let clip = &app.editor.clips[index];
    json!({
        "name": clip.name,
        "duration_s": r(clip.duration),
        "looping": clip.looping,
        "key_times_s": clip.keys.iter().map(|k| r(k.time)).collect::<Vec<_>>(),
        "editing": app.editor.active == Some(index),
        "plan_revision": clip.plan.as_ref().map(|plan| plan.revision),
    })
}

fn inspect_clip(app: &AppState, index: usize) -> Value {
    let clip = &app.editor.clips[index];
    let fig = figure(app);
    let scale = fig.scale(app.ui_state.body_height) * fig.rig.leg_length();
    let keys: Vec<Value> = clip
        .keys
        .iter()
        .map(|key| {
            let joints: serde_json::Map<String, Value> = key
                .joints
                .iter()
                // Feet are re-placed by the solver; their deltas are noise.
                .filter(|(name, pose)| {
                    !name.starts_with("Foot") && pose.rotation.angle_between(Quat::IDENTITY) > 0.01
                })
                .map(|(name, pose)| (name.clone(), json!(degrees(pose.rotation))))
                .collect();
            let pelvis = key
                .joints
                .get("Pelvis")
                .filter(|p| p.translation != Vec3::ZERO)
                .map(|p| (p.translation * scale).to_array().map(r));
            json!({ "time_s": r(key.time), "rotation_from_rest_deg": joints, "pelvis_offset_m": pelvis })
        })
        .collect();
    let mut result = json!({
        "name": clip.name,
        "duration_s": r(clip.duration),
        "looping": clip.looping,
        "keys": keys,
    });
    if let Some(plan) = &clip.plan {
        result["plan"] = plan.spec.clone();
        result["plan_revision"] = json!(plan.revision);
        result["keys_edited_since_plan"] = json!(plan.keys_edited);
        result["to_revise"] = json!(
            "Edit this plan (change only what was asked) and send it back with plan_animation \
             under the same name and this revision."
        );
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutating_tools_are_recognised() {
        assert!(mutates("set_keyframe"));
        assert!(mutates("create_clip"));
        assert!(mutates("plan_animation"));
        assert!(!mutates("evaluate_animation"));
        assert!(!mutates("list_joints"));
        assert!(!mutates("inspect_clip"));
    }

    #[test]
    fn builtin_names_match_loosely() {
        assert_eq!(builtin("crouch_walk"), Some(AnimationClip::CrouchWalk));
        assert_eq!(builtin("Wave"), None);
    }
}
