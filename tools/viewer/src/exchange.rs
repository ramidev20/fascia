//! Getting animation in and out of Fascia.
//!
//! - **`.fanim`** — Fascia's own format (see `keyframe.rs`): the clip as
//!   authored, keys and easing intact, for moving clips between Fascia
//!   installs. Loads back exactly.
//! - **glTF 2.0 (`.glb`)** — the open, engine-neutral standard. Exports the
//!   character (mesh, skin, skeleton) with the clip baked to 30 fps joint
//!   curves; Unity (via the official glTFast package), Unreal, Godot,
//!   Blender and three.js all read it. Imports glTF animations whose
//!   skeleton uses Fascia's joint names (anything exported from Fascia),
//!   reducing the baked frames back to editable keys.
//! - **BVH** — the classic motion-capture text format (Blender,
//!   MotionBuilder, Maya, Cascadeur…), skeleton and motion only.

use crate::animation::AnimationClip;
use crate::editor::attach_feet;
use crate::keyframe::{blend_poses, is_poseable, joint_label, CustomClip, Interpolation, Keyframe};
use crate::rig::Rig;
use crate::skeleton::{JointPose, Skeleton};
use crate::skinned_mesh::SkinnedVertex;
use glam::{EulerRot, Mat4, Quat, Vec3};
use serde_json::{json, Value};

/// Frames per second clips are baked at for glTF and BVH.
pub const FPS: f32 = 30.0;

/// What to bake: a built-in procedural clip, or a custom keyframed one.
pub enum Source<'a> {
    Builtin(AnimationClip),
    Custom(&'a CustomClip),
}

/// A clip sampled at `FPS`, first frame to last inclusive.
pub struct Baked {
    pub name: String,
    pub duration: f32,
    pub looping: bool,
    pub frames: Vec<Vec<JointPose>>,
}

impl Baked {
    pub fn time(&self, frame: usize) -> f32 {
        (frame as f32 / FPS).min(self.duration)
    }
}

pub fn bake(source: &Source, skeleton: &Skeleton, rig: &Rig) -> Baked {
    let (name, duration, looping) = match source {
        Source::Builtin(clip) => (clip.label().to_string(), clip.duration(), clip.looping()),
        Source::Custom(clip) => (clip.name.clone(), clip.duration, clip.looping),
    };
    let count = (duration * FPS).round().max(1.0) as usize;
    let frames = (0..=count)
        .map(|frame| {
            let time = (frame as f32 / FPS).min(duration);
            match source {
                Source::Builtin(clip) => clip.sample(rig, time),
                Source::Custom(clip) => {
                    // The last frame of a loop is its first again.
                    let time = if clip.looping && frame == count {
                        0.0
                    } else {
                        time
                    };
                    let mut pose = clip.sample(time, skeleton, rig.leg_length());
                    attach_feet(skeleton, rig, &mut pose);
                    pose
                }
            }
        })
        .collect();
    Baked {
        name,
        duration,
        looping,
        frames,
    }
}

// --- key reduction -----------------------------------------------------------

/// How far two poses are apart: the largest joint turn between them, in
/// radians, with translations counted at one radian per `translation_unit`.
/// Translations of `derived` joints are skipped: the feet are re-attached
/// to the shins after every sample, so theirs never need keying.
fn pose_error(a: &[JointPose], b: &[JointPose], translation_unit: f32, derived: &[usize]) -> f32 {
    a.iter()
        .zip(b)
        .enumerate()
        .map(|(i, (a, b))| {
            let turn = a.rotation.angle_between(b.rotation);
            if derived.contains(&i) {
                turn
            } else {
                turn.max(a.translation.distance(b.translation) / translation_unit)
            }
        })
        .fold(0.0, f32::max)
}

/// Longest stretch of frames one pair of keys may span, so reducing a long
/// import stays quick.
const MAX_SPAN: usize = 240;

/// Picks the frames to keep as keys so `interpolation` between them stays
/// within `tolerance` of every frame.
pub fn reduce_keys(
    frames: &[Vec<JointPose>],
    interpolation: Interpolation,
    tolerance: f32,
    translation_unit: f32,
    derived: &[usize],
) -> Vec<usize> {
    let error = |a: usize, b: usize, k: usize| {
        let u = (k - a) as f32 / (b - a) as f32;
        let u = match interpolation {
            Interpolation::Linear => u,
            Interpolation::Smooth => u * u * (3.0 - 2.0 * u),
        };
        let between = blend_poses(&frames[a], &frames[b], u);
        pose_error(&between, &frames[k], translation_unit, derived)
    };
    if frames.len() <= 1 {
        return (0..frames.len()).collect();
    }
    let last = frames.len() - 1;
    let fits = |a: usize, b: usize| (a + 1..b).all(|k| error(a, b, k) <= tolerance);

    // Where a key may go. Smooth easing comes to rest at every key, so its
    // keys sit where the whole pose momentarily stops: local minima of the
    // frame-to-frame motion. Without that restriction a greedy fit slides
    // past each key (motion near it is nearly still), and every later
    // segment starts off its key and never fits. Linear keys can be anywhere.
    let allowed: Vec<bool> = match interpolation {
        Interpolation::Linear => vec![true; frames.len()],
        Interpolation::Smooth => {
            let speed = |k: usize| {
                let (a, b) = (k.saturating_sub(1), (k + 1).min(last));
                pose_error(&frames[a], &frames[b], translation_unit, derived)
            };
            let speeds: Vec<f32> = (0..=last).map(speed).collect();
            // A sampled stop isn't exactly still (frames either side of a
            // key still differ), so judge against the clip's own pace.
            let fastest = speeds.iter().copied().fold(0.0, f32::max);
            (0..=last)
                .map(|k| {
                    k == 0
                        || k == last
                        || (speeds[k] <= speeds[k - 1]
                            && speeds[k] <= speeds[k + 1]
                            && speeds[k] <= fastest * 0.5)
                })
                .collect()
        }
    };

    // Greedy: from each key, jump to the farthest allowed frame that still
    // fits; failing that, the farthest frame that does.
    let mut keep = vec![0];
    let mut a = 0;
    while a < last {
        let reach = (a + MAX_SPAN).min(last);
        let next = (a + 1..=reach)
            .rev()
            .find(|&b| allowed[b] && fits(a, b))
            .unwrap_or_else(|| {
                let mut b = a + 1;
                while b < reach && fits(a, b + 1) {
                    b += 1;
                }
                b
            });
        keep.push(next);
        a = next;
    }
    keep
}

/// Turns baked frames into an editable custom clip, keeping only the
/// frames needed to stay within half a degree of the original — under
/// smooth or linear easing, whichever needs fewer keys. (A clip Fascia
/// made with smooth keys comes back as those keys.)
pub fn to_custom_clip(baked: &Baked, skeleton: &Skeleton, rig: &Rig) -> CustomClip {
    let leg_length = rig.leg_length();
    let feet: Vec<usize> = rig
        .legs
        .iter()
        .flatten()
        .filter_map(|leg| leg.foot)
        .collect();
    let reduce = |interpolation| {
        let keep = reduce_keys(
            &baked.frames,
            interpolation,
            0.5_f32.to_radians(),
            leg_length * 0.004,
            &feet,
        );
        (interpolation, keep)
    };
    let (smooth, linear) = (reduce(Interpolation::Smooth), reduce(Interpolation::Linear));
    let (interpolation, keep) = if linear.1.len() < smooth.1.len() {
        linear
    } else {
        smooth
    };
    let mut keys = keep.into_iter().map(|frame| {
        Keyframe::from_pose(
            baked.time(frame),
            &baked.frames[frame],
            skeleton,
            leg_length,
        )
    });
    let mut clip = CustomClip::new(
        baked.name.clone(),
        baked.duration,
        baked.looping,
        keys.next().expect("a bake has at least one frame"),
    );
    clip.interpolation = interpolation;
    for key in keys {
        clip.insert_key(key);
    }
    // A loop's closing key duplicates its first.
    if clip.looping && clip.keys.len() > 1 {
        let last = clip.keys.len() - 1;
        if (clip.keys[last].time - clip.duration).abs() < 1e-4 {
            clip.keys.pop();
        }
    }
    clip
}

// --- glTF export ---------------------------------------------------------------

/// The character to export with the animation.
pub struct ExportModel<'a> {
    pub skeleton: &'a Skeleton,
    pub vertices: &'a [SkinnedVertex],
    pub indices: &'a [u32],
    /// Metres per file unit, applied on the export's root node.
    pub scale: f32,
}

/// Exported joint names: the label, with the file's root wrapper renamed.
fn export_name(name: &str) -> String {
    let label = joint_label(name);
    if label.starts_with("GLTF_created") {
        "Root".to_string()
    } else {
        label.to_string()
    }
}

/// Accumulates the binary chunk and the accessors that describe it.
#[derive(Default)]
struct BinaryBuilder {
    data: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl BinaryBuilder {
    /// Adds `bytes` as a buffer view and an accessor over it; returns the
    /// accessor's index.
    fn add(
        &mut self,
        bytes: &[u8],
        component_type: u32,
        count: usize,
        kind: &str,
        bounds: Option<(Vec<f32>, Vec<f32>)>,
        target: Option<u32>,
    ) -> usize {
        while !self.data.len().is_multiple_of(4) {
            self.data.push(0);
        }
        let mut view =
            json!({ "buffer": 0, "byteOffset": self.data.len(), "byteLength": bytes.len() });
        if let Some(target) = target {
            view["target"] = json!(target);
        }
        self.data.extend_from_slice(bytes);
        self.views.push(view);
        let mut accessor = json!({
            "bufferView": self.views.len() - 1,
            "componentType": component_type,
            "count": count,
            "type": kind,
        });
        if let Some((min, max)) = bounds {
            accessor["min"] = json!(min);
            accessor["max"] = json!(max);
        }
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }

    fn floats(
        &mut self,
        values: &[f32],
        kind: &str,
        width: usize,
        bounded: bool,
        target: Option<u32>,
    ) -> usize {
        let bounds = bounded.then(|| {
            let mut min = vec![f32::INFINITY; width];
            let mut max = vec![f32::NEG_INFINITY; width];
            for chunk in values.chunks(width) {
                for (i, v) in chunk.iter().enumerate() {
                    min[i] = min[i].min(*v);
                    max[i] = max[i].max(*v);
                }
            }
            (min, max)
        });
        self.add(
            bytemuck::cast_slice(values),
            5126,
            values.len() / width,
            kind,
            bounds,
            target,
        )
    }
}

/// Each joint's local transform (relative to its parent) under `pose`.
fn local_transforms(skeleton: &Skeleton, pose: &[JointPose]) -> Vec<(Vec3, Quat, Vec3)> {
    let worlds = skeleton.world_transforms(pose);
    skeleton
        .joints
        .iter()
        .enumerate()
        .map(|(i, joint)| {
            let local = match joint.parent {
                Some(parent) => worlds[parent].inverse() * worlds[i],
                None => worlds[i],
            };
            local.to_scale_rotation_translation()
        })
        .collect()
}

/// The character and `baked` as a binary glTF 2.0 file.
pub fn to_glb(model: &ExportModel, baked: &Baked) -> Vec<u8> {
    let skeleton = model.skeleton;
    let mut bin = BinaryBuilder::default();

    // Mesh.
    let positions: Vec<f32> = model.vertices.iter().flat_map(|v| v.position).collect();
    let normals: Vec<f32> = model.vertices.iter().flat_map(|v| v.normal).collect();
    let joints: Vec<u16> = model
        .vertices
        .iter()
        .flat_map(|v| v.joint_indices.map(|j| j as u16))
        .collect();
    // Normalized, as glTF validators expect.
    let weights: Vec<f32> = model
        .vertices
        .iter()
        .flat_map(|v| {
            let sum: f32 = v.joint_weights.iter().sum();
            v.joint_weights
                .map(|w| if sum > 0.0 { w / sum } else { 0.0 })
        })
        .collect();
    const ARRAY: Option<u32> = Some(34962);
    const ELEMENTS: Option<u32> = Some(34963);
    let position = bin.floats(&positions, "VEC3", 3, true, ARRAY);
    let normal = bin.floats(&normals, "VEC3", 3, false, ARRAY);
    let joint_accessor = bin.add(
        bytemuck::cast_slice(&joints),
        5123,
        model.vertices.len(),
        "VEC4",
        None,
        ARRAY,
    );
    let weight = bin.floats(&weights, "VEC4", 4, false, ARRAY);
    let indices = bin.add(
        bytemuck::cast_slice(model.indices),
        5125,
        model.indices.len(),
        "SCALAR",
        None,
        ELEMENTS,
    );
    let inverse_binds: Vec<f32> = skeleton
        .joints
        .iter()
        .flat_map(|j| j.inverse_bind_matrix.to_cols_array())
        .collect();
    let inverse_bind = bin.floats(&inverse_binds, "MAT4", 16, false, None);

    // Nodes: 0 the scaled root, 1 the skinned mesh, then one per joint.
    const FIRST_JOINT: usize = 2;
    let mut nodes = vec![
        json!({ "name": "Fascia", "scale": [model.scale, model.scale, model.scale], "children": [1] }),
        json!({ "name": "Body", "mesh": 0, "skin": 0 }),
    ];
    let mut roots = Vec::new();
    for (i, joint) in skeleton.joints.iter().enumerate() {
        let children: Vec<usize> = skeleton
            .joints
            .iter()
            .enumerate()
            .filter(|(_, child)| child.parent == Some(i))
            .map(|(c, _)| FIRST_JOINT + c)
            .collect();
        let mut node = json!({
            "name": export_name(&joint.name),
            "translation": joint.local_translation.to_array(),
            "rotation": joint.local_rotation.to_array(),
            "scale": joint.local_scale.to_array(),
        });
        if !children.is_empty() {
            node["children"] = json!(children);
        }
        nodes.push(node);
        if joint.parent.is_none() {
            roots.push(FIRST_JOINT + i);
        }
    }
    nodes[0]["children"] = json!([vec![1], roots.clone()].concat());

    // Animation: every joint's rotation; translation where it moves.
    let locals: Vec<_> = baked
        .frames
        .iter()
        .map(|pose| local_transforms(skeleton, pose))
        .collect();
    let times: Vec<f32> = (0..baked.frames.len()).map(|f| baked.time(f)).collect();
    let input = bin.floats(&times, "SCALAR", 1, true, None);
    let mut samplers = Vec::new();
    let mut channels = Vec::new();
    for (i, joint) in skeleton.joints.iter().enumerate() {
        let mut rotations = Vec::with_capacity(locals.len() * 4);
        let mut previous = Quat::IDENTITY;
        for frame in &locals {
            // Keep neighbours in one hemisphere so interpolation takes the
            // short way round.
            let mut q = frame[i].1;
            if q.dot(previous) < 0.0 {
                q = -q;
            }
            previous = q;
            rotations.extend(q.to_array());
        }
        let output = bin.floats(&rotations, "VEC4", 4, false, None);
        samplers.push(json!({ "input": input, "output": output, "interpolation": "LINEAR" }));
        channels.push(json!({
            "sampler": samplers.len() - 1,
            "target": { "node": FIRST_JOINT + i, "path": "rotation" },
        }));

        let moves = locals
            .iter()
            .any(|frame| frame[i].2.distance(joint.local_translation) > 1e-5);
        if moves {
            let translations: Vec<f32> = locals
                .iter()
                .flat_map(|frame| frame[i].2.to_array())
                .collect();
            let output = bin.floats(&translations, "VEC3", 3, false, None);
            samplers.push(json!({ "input": input, "output": output, "interpolation": "LINEAR" }));
            channels.push(json!({
                "sampler": samplers.len() - 1,
                "target": { "node": FIRST_JOINT + i, "path": "translation" },
            }));
        }
    }

    while !bin.data.len().is_multiple_of(4) {
        bin.data.push(0);
    }
    let document = json!({
        "asset": { "version": "2.0", "generator": "Fascia" },
        "scene": 0,
        "scenes": [{ "name": baked.name, "nodes": [0] }],
        "nodes": nodes,
        "meshes": [{
            "name": "Body",
            "primitives": [{
                "attributes": {
                    "POSITION": position,
                    "NORMAL": normal,
                    "JOINTS_0": joint_accessor,
                    "WEIGHTS_0": weight,
                },
                "indices": indices,
                "material": 0,
            }],
        }],
        "materials": [{
            "name": "Body",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.75, 0.7, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8,
            },
        }],
        "skins": [{
            "name": "Skeleton",
            "joints": (0..skeleton.joints.len()).map(|i| FIRST_JOINT + i).collect::<Vec<_>>(),
            "inverseBindMatrices": inverse_bind,
            "skeleton": roots[0],
        }],
        "animations": [{ "name": baked.name, "samplers": samplers, "channels": channels }],
        "buffers": [{ "byteLength": bin.data.len() }],
        "bufferViews": bin.views,
        "accessors": bin.accessors,
    });

    let mut json_chunk = document.to_string().into_bytes();
    while !json_chunk.len().is_multiple_of(4) {
        json_chunk.push(b' ');
    }
    let total = 12 + 8 + json_chunk.len() + 8 + bin.data.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_chunk.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_chunk);
    out.extend_from_slice(&(bin.data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin.data);
    out
}

// --- glTF import ---------------------------------------------------------------

/// A loaded glTF document.
pub struct GltfFile {
    document: gltf::Document,
    buffers: Vec<gltf::buffer::Data>,
}

impl GltfFile {
    #[cfg(test)]
    pub fn from_slice(bytes: &[u8]) -> Result<Self, String> {
        let (document, buffers, _) =
            gltf::import_slice(bytes).map_err(|e| format!("not a readable glTF file: {e}"))?;
        Ok(Self { document, buffers })
    }

    pub fn from_path(path: &std::path::Path) -> Result<Self, String> {
        let (document, buffers, _) =
            gltf::import(path).map_err(|e| format!("not a readable glTF file: {e}"))?;
        Ok(Self { document, buffers })
    }
}

/// One animated property of one node, ready to sample.
struct Track {
    times: Vec<f32>,
    values: Vec<[f32; 4]>,
    step: bool,
}

impl Track {
    fn sample(&self, time: f32, rotation: bool) -> [f32; 4] {
        let next = self.times.partition_point(|t| *t <= time);
        if next == 0 {
            return self.values[0];
        }
        if next >= self.times.len() || self.step {
            return self.values[next.min(self.times.len()) - 1];
        }
        let (a, b) = (next - 1, next);
        let span = (self.times[b] - self.times[a]).max(1e-6);
        let u = ((time - self.times[a]) / span).clamp(0.0, 1.0);
        if rotation {
            let qa = Quat::from_array(self.values[a]);
            let qb = Quat::from_array(self.values[b]);
            qa.slerp(qb, u).normalize().to_array()
        } else {
            let mut out = [0.0; 4];
            for (o, (x, y)) in out
                .iter_mut()
                .zip(self.values[a].iter().zip(&self.values[b]))
            {
                *o = x + (y - x) * u;
            }
            out
        }
    }
}

/// Imports every animation in `file` whose skeleton uses Fascia's joint
/// names, as editable custom clips for `skeleton`.
pub fn import_gltf(
    file: &GltfFile,
    skeleton: &Skeleton,
    rig: &Rig,
    fallback_name: &str,
) -> Result<Vec<CustomClip>, String> {
    let document = &file.document;
    // Our joint i ← the file's node with the same name.
    let node_for: Vec<Option<gltf::Node>> = skeleton
        .joints
        .iter()
        .map(|joint| {
            let wanted = export_name(&joint.name);
            document
                .nodes()
                .find(|node| node.name().is_some_and(|n| export_name(n) == wanted))
        })
        .collect();
    let poseable = skeleton
        .joints
        .iter()
        .filter(|j| is_poseable(&j.name))
        .count();
    let matched = skeleton
        .joints
        .iter()
        .zip(&node_for)
        .filter(|(j, n)| is_poseable(&j.name) && n.is_some())
        .count();
    if matched * 2 < poseable {
        return Err(format!(
            "this file's skeleton doesn't match Fascia's character (only {matched} of {poseable} joint names found). \
             Fascia can import animation made for its own rig, such as glTF files it exported; retargeting other rigs is planned."
        ));
    }
    if document.animations().len() == 0 {
        return Err("this glTF file has no animations".into());
    }

    let mut clips = Vec::new();
    for (index, animation) in document.animations().enumerate() {
        // Tracks for our joints: [translation, rotation, scale].
        let mut tracks: Vec<[Option<Track>; 3]> = (0..skeleton.joints.len())
            .map(|_| [None, None, None])
            .collect();
        let mut duration: f32 = 0.0;
        for channel in animation.channels() {
            let node = channel.target().node().index();
            let Some(joint) = node_for
                .iter()
                .position(|n| n.as_ref().map(|n| n.index()) == Some(node))
            else {
                continue;
            };
            let reader = channel.reader(|buffer| Some(&file.buffers[buffer.index()]));
            let Some(times) = reader.read_inputs().map(|t| t.collect::<Vec<f32>>()) else {
                continue;
            };
            let (slot, mut values): (usize, Vec<[f32; 4]>) = match reader.read_outputs() {
                Some(gltf::animation::util::ReadOutputs::Translations(t)) => {
                    (0, t.map(|v| [v[0], v[1], v[2], 0.0]).collect())
                }
                Some(gltf::animation::util::ReadOutputs::Rotations(r)) => {
                    (1, r.into_f32().collect())
                }
                Some(gltf::animation::util::ReadOutputs::Scales(s)) => {
                    (2, s.map(|v| [v[0], v[1], v[2], 0.0]).collect())
                }
                _ => continue,
            };
            let interpolation = channel.sampler().interpolation();
            if interpolation == gltf::animation::Interpolation::CubicSpline {
                // (in-tangent, value, out-tangent) per key: keep the values.
                values = values.chunks(3).filter_map(|c| c.get(1).copied()).collect();
            }
            if times.is_empty() || values.len() != times.len() {
                continue;
            }
            duration = duration.max(*times.last().unwrap_or(&0.0));
            tracks[joint][slot] = Some(Track {
                times,
                values,
                step: interpolation == gltf::animation::Interpolation::Step,
            });
        }
        if duration <= 0.0 {
            continue;
        }

        let count = (duration * FPS).round().max(1.0) as usize;
        let mut frames = Vec::with_capacity(count + 1);
        for frame in 0..=count {
            let time = (frame as f32 / FPS).min(duration);
            frames.push(pose_from_locals(skeleton, rig, |i| {
                let joint = &skeleton.joints[i];
                let (mut t, mut r, mut s) = match &node_for[i] {
                    Some(node) => {
                        let (t, r, s) = node.transform().decomposed();
                        (Vec3::from(t), Quat::from_array(r), Vec3::from(s))
                    }
                    None => (
                        joint.local_translation,
                        joint.local_rotation,
                        joint.local_scale,
                    ),
                };
                if let Some(track) = &tracks[i][0] {
                    let v = track.sample(time, false);
                    t = Vec3::new(v[0], v[1], v[2]);
                }
                if let Some(track) = &tracks[i][1] {
                    r = Quat::from_array(track.sample(time, true)).normalize();
                }
                if let Some(track) = &tracks[i][2] {
                    let v = track.sample(time, false);
                    s = Vec3::new(v[0], v[1], v[2]);
                }
                Mat4::from_scale_rotation_translation(s, r, t)
            }));
        }
        let name = animation
            .name()
            .filter(|n| !n.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                if index == 0 {
                    fallback_name.to_string()
                } else {
                    format!("{fallback_name} {}", index + 1)
                }
            });
        // A loop if it ends where it started.
        let looping = frames.len() > 1
            && pose_error(
                &frames[0],
                &frames[frames.len() - 1],
                rig.leg_length() * 0.01,
                &[],
            ) < 0.02;
        let baked = Baked {
            name,
            duration,
            looping,
            frames,
        };
        clips.push(to_custom_clip(&baked, skeleton, rig));
    }
    if clips.is_empty() {
        return Err("none of this file's animations move Fascia's joints".into());
    }
    Ok(clips)
}

/// The world-space delta pose (see `skeleton.rs`) that puts every joint at
/// the local transform `local(i)` relative to its parent.
fn pose_from_locals(
    skeleton: &Skeleton,
    rig: &Rig,
    local: impl Fn(usize) -> Mat4,
) -> Vec<JointPose> {
    let mut worlds = vec![Mat4::IDENTITY; skeleton.joints.len()];
    let mut pose = vec![JointPose::default(); skeleton.joints.len()];
    for (i, joint) in skeleton.joints.iter().enumerate() {
        let parent = joint.parent.map_or(Mat4::IDENTITY, |p| worlds[p]);
        let bind_local = Mat4::from_scale_rotation_translation(
            joint.local_scale,
            joint.local_rotation,
            joint.local_translation,
        );
        let (_, inherited_rotation, inherited_position) =
            (parent * bind_local).to_scale_rotation_translation();
        let world = parent * local(i);
        let (scale, rotation, position) = world.to_scale_rotation_translation();
        pose[i] = JointPose {
            rotation: (rotation * inherited_rotation.inverse()).normalize(),
            translation: position - inherited_position,
        };
        // Rebuilt the way `world_transforms` will, so children inherit
        // exactly what they'll see at playback.
        worlds[i] = Mat4::from_scale_rotation_translation(scale, rotation, position);
    }
    attach_feet(skeleton, rig, &mut pose);
    pose
}

// --- BVH export ----------------------------------------------------------------

/// Writes a BVH `HIERARCHY` section.
struct BvhWriter {
    text: String,
    /// Joints in the order their channels appear in each MOTION line.
    order: Vec<usize>,
    names: Vec<String>,
    children: Vec<Vec<usize>>,
    /// Bind-pose joint positions, in output units.
    rest: Vec<Vec3>,
}

impl BvhWriter {
    fn write(&mut self, joint: usize, depth: usize, offset: Vec3, is_root: bool) {
        let pad = "  ".repeat(depth);
        let keyword = if is_root { "ROOT" } else { "JOINT" };
        let channels = if is_root {
            "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
        } else {
            "CHANNELS 3 Zrotation Xrotation Yrotation"
        };
        self.text.push_str(&format!(
            "{pad}{keyword} {}\n{pad}{{\n{pad}  OFFSET {:.4} {:.4} {:.4}\n{pad}  {channels}\n",
            self.names[joint], offset.x, offset.y, offset.z
        ));
        self.order.push(joint);
        let kids = self.children[joint].clone();
        if kids.is_empty() {
            self.text.push_str(&format!(
                "{pad}  End Site\n{pad}  {{\n{pad}    OFFSET 0.0000 2.0000 0.0000\n{pad}  }}\n"
            ));
        }
        for kid in kids {
            let offset = self.rest[kid] - self.rest[joint];
            self.write(kid, depth + 1, offset, false);
        }
        self.text.push_str(&format!("{pad}}}\n"));
    }
}

/// The skeleton and `baked` motion as BVH text, in centimetres, Y up. The
/// hierarchy is the poseable joints, with each foot under its shin (where
/// an animator expects it, rather than under the source rig's IK helper).
pub fn to_bvh(skeleton: &Skeleton, rig: &Rig, baked: &Baked, scale: f32) -> String {
    let units = scale * 100.0;
    let feet: Vec<(usize, usize)> = rig
        .legs
        .iter()
        .flatten()
        .filter_map(|leg| Some((leg.foot?, leg.shin)))
        .collect();
    let parent_of = |i: usize| -> Option<usize> {
        if let Some((_, shin)) = feet.iter().find(|(foot, _)| *foot == i) {
            return Some(*shin);
        }
        let mut parent = skeleton.joints[i].parent;
        while let Some(p) = parent {
            if is_poseable(&skeleton.joints[p].name) {
                return Some(p);
            }
            parent = skeleton.joints[p].parent;
        }
        None
    };
    let joints: Vec<usize> = (0..skeleton.joints.len())
        .filter(|&i| is_poseable(&skeleton.joints[i].name))
        .collect();
    let children = |i: usize| -> Vec<usize> {
        joints
            .iter()
            .copied()
            .filter(|&c| parent_of(c) == Some(i))
            .collect()
    };
    let root = *joints
        .iter()
        .find(|&&i| parent_of(i).is_none())
        .expect("a skeleton has a root");

    let bind = skeleton.bind_world_transforms();
    let at = |i: usize| bind[i].transform_point3(Vec3::ZERO);

    // HIERARCHY, depth first; `order` is the channel order for MOTION.
    let mut writer = BvhWriter {
        text: String::from("HIERARCHY\n"),
        order: Vec::new(),
        names: (0..skeleton.joints.len())
            .map(|i| export_name(&skeleton.joints[i].name))
            .collect(),
        children: (0..skeleton.joints.len()).map(children).collect(),
        rest: (0..skeleton.joints.len()).map(|i| at(i) * units).collect(),
    };
    writer.write(root, 0, Vec3::ZERO, true);
    let BvhWriter {
        mut text, order, ..
    } = writer;

    // MOTION.
    text.push_str(&format!(
        "MOTION\nFrames: {}\nFrame Time: {:.6}\n",
        baked.frames.len(),
        1.0 / FPS
    ));
    for pose in &baked.frames {
        let worlds = skeleton.world_transforms(pose);
        // Each joint's turn from its bind orientation, in world space: BVH's
        // rest frames are world-aligned.
        let turn = |i: usize| {
            let (_, now, _) = worlds[i].to_scale_rotation_translation();
            let (_, rest, _) = bind[i].to_scale_rotation_translation();
            now * rest.inverse()
        };
        let mut values = Vec::new();
        for &joint in &order {
            if joint == root {
                let position = worlds[joint].transform_point3(Vec3::ZERO) * units;
                values.extend([position.x, position.y, position.z]);
            }
            let local = match parent_of(joint) {
                Some(parent) => turn(parent).inverse() * turn(joint),
                None => turn(joint),
            };
            let (z, x, y) = local.to_euler(EulerRot::ZXY);
            values.extend([z, x, y].map(f32::to_degrees));
        }
        let line: Vec<String> = values.iter().map(|v| format!("{v:.4}")).collect();
        text.push_str(&line.join(" "));
        text.push('\n');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::{find_joint, turn_joint};
    use crate::skinned_mesh::test_characters;

    fn joint_positions(skeleton: &Skeleton, pose: &[JointPose]) -> Vec<Vec3> {
        skeleton
            .world_transforms(pose)
            .iter()
            .map(|m| m.transform_point3(Vec3::ZERO))
            .collect()
    }

    fn max_gap(skeleton: &Skeleton, a: &[JointPose], b: &[JointPose]) -> f32 {
        joint_positions(skeleton, a)
            .iter()
            .zip(joint_positions(skeleton, b))
            .enumerate()
            .filter(|(i, _)| is_poseable(&skeleton.joints[*i].name))
            .map(|(_, (p, q))| p.distance(q))
            .fold(0.0, f32::max)
    }

    /// A two-key clip that raises the right arm and bends the knee.
    fn wave(skeleton: &Skeleton, rig: &Rig) -> CustomClip {
        let leg_length = rig.leg_length();
        let rest = rig.new_pose();
        let mut raised = rest.clone();
        turn_joint(
            skeleton,
            rig,
            &mut raised,
            find_joint(skeleton, "UpperArm.R").unwrap(),
            Quat::from_rotation_z(-2.2),
        );
        turn_joint(
            skeleton,
            rig,
            &mut raised,
            find_joint(skeleton, "Shin.L").unwrap(),
            Quat::from_rotation_x(0.8),
        );
        let mut clip = CustomClip::new(
            "Wave".into(),
            1.0,
            false,
            Keyframe::from_pose(0.0, &rest, skeleton, leg_length),
        );
        clip.insert_key(Keyframe::from_pose(1.0, &raised, skeleton, leg_length));
        clip
    }

    /// A smooth, looping clip made in Fascia comes back from glTF as the
    /// keys it was made with, on either character: the baked 30 fps curves
    /// are reduced at the moments the pose comes to rest.
    #[test]
    fn smooth_clips_come_back_from_gltf_as_their_own_keys() {
        for (character, rig) in test_characters() {
            let skeleton = &character.skeleton;
            let leg_length = rig.leg_length();
            let idle = AnimationClip::Idle.sample(&rig, 0.0);
            let upper = find_joint(skeleton, "UpperArm.R").unwrap();
            let fore = find_joint(skeleton, "Forearm.R").unwrap();
            let mut raised = idle.clone();
            turn_joint(
                skeleton,
                &rig,
                &mut raised,
                upper,
                Quat::from_rotation_z(-2.6),
            );
            turn_joint(
                skeleton,
                &rig,
                &mut raised,
                fore,
                Quat::from_rotation_z(-0.35),
            );
            let mut swung = raised.clone();
            turn_joint(skeleton, &rig, &mut swung, fore, Quat::from_rotation_z(0.8));
            let mut clip = CustomClip::new(
                "Wave".into(),
                2.0,
                true,
                Keyframe::from_pose(0.0, &idle, skeleton, leg_length),
            );
            clip.insert_key(Keyframe::from_pose(0.6, &raised, skeleton, leg_length));
            clip.insert_key(Keyframe::from_pose(1.2, &swung, skeleton, leg_length));

            let baked = bake(&Source::Custom(&clip), skeleton, &rig);
            let model = ExportModel {
                skeleton,
                vertices: &character.vertices,
                indices: &character.indices,
                scale: 0.01,
            };
            let file = GltfFile::from_slice(&to_glb(&model, &baked)).unwrap();
            let back = import_gltf(&file, skeleton, &rig, "x").unwrap().remove(0);
            assert!(back.looping);
            assert_eq!(back.interpolation, Interpolation::Smooth);
            let times: Vec<f32> = back
                .keys
                .iter()
                .map(|k| (k.time * 100.0).round() / 100.0)
                .collect();
            assert_eq!(times, vec![0.0, 0.6, 1.2]);
        }
    }

    #[test]
    fn key_reduction_keeps_what_linear_interpolation_cant_rebuild() {
        let (character, rig) = test_characters().remove(0);
        let skeleton = &character.skeleton;
        let mut clip = wave(skeleton, &rig);
        clip.interpolation = Interpolation::Linear;
        let baked = bake(&Source::Custom(&clip), skeleton, &rig);
        let reduced = to_custom_clip(&baked, skeleton, &rig);
        assert_eq!(reduced.keys.len(), 2, "a linear clip needs only its ends");

        // Smooth keys come back as themselves.
        let mut smooth = wave(skeleton, &rig);
        smooth.interpolation = Interpolation::Smooth;
        let reduced = to_custom_clip(
            &bake(&Source::Custom(&smooth), skeleton, &rig),
            skeleton,
            &rig,
        );
        assert_eq!(reduced.interpolation, Interpolation::Smooth);
        assert_eq!(reduced.keys.len(), 2);

        let walk = bake(&Source::Builtin(AnimationClip::Walk), skeleton, &rig);
        let reduced = to_custom_clip(&walk, skeleton, &rig);
        assert!(reduced.keys.len() > 4 && reduced.keys.len() < walk.frames.len());
        for (frame, pose) in walk.frames.iter().enumerate() {
            let mut sampled = reduced.sample(walk.time(frame), skeleton, rig.leg_length());
            attach_feet(skeleton, &rig, &mut sampled);
            let gap = max_gap(skeleton, pose, &sampled);
            assert!(gap < 0.02 * rig.leg_length(), "frame {frame}: {gap}");
        }
    }

    #[test]
    fn glb_export_is_valid_gltf_and_imports_back_to_the_same_motion() {
        let (character, rig) = test_characters().remove(0);
        let skeleton = &character.skeleton;
        let clip = wave(skeleton, &rig);
        let baked = bake(&Source::Custom(&clip), skeleton, &rig);
        let model = ExportModel {
            skeleton,
            vertices: &character.vertices,
            indices: &character.indices,
            scale: 0.01,
        };
        let bytes = to_glb(&model, &baked);

        // The gltf crate validates the document while loading it.
        let file = GltfFile::from_slice(&bytes).expect("exported glb should load");
        let document = &file.document;
        assert_eq!(document.skins().count(), 1);
        assert_eq!(document.animations().count(), 1);
        assert!(document.nodes().any(|n| n.name() == Some("UpperArm.R")));

        let imported = import_gltf(&file, skeleton, &rig, "x").unwrap();
        assert_eq!(imported.len(), 1);
        let clip_back = &imported[0];
        assert_eq!(clip_back.name, "Wave");
        assert!((clip_back.duration - 1.0).abs() < 1e-4);
        for frame in [0, 10, 20, 30] {
            let time = baked.time(frame);
            let mut pose = clip_back.sample(time, skeleton, rig.leg_length());
            attach_feet(skeleton, &rig, &mut pose);
            let gap = max_gap(skeleton, &baked.frames[frame], &pose);
            assert!(
                gap < 0.01 * rig.leg_length(),
                "frame {frame}: joints {gap} apart"
            );
        }
    }

    /// Rewrites a glb's JSON chunk with `edit`, keeping its binary chunk.
    fn edit_glb(bytes: &[u8], edit: impl Fn(&mut Value)) -> Vec<u8> {
        let json_length = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let mut document: Value = serde_json::from_slice(&bytes[20..20 + json_length]).unwrap();
        edit(&mut document);
        let mut json_chunk = document.to_string().into_bytes();
        while !json_chunk.len().is_multiple_of(4) {
            json_chunk.push(b' ');
        }
        let binary = &bytes[20 + json_length..];
        let total = 12 + 8 + json_chunk.len() + binary.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&(json_chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(&json_chunk);
        out.extend_from_slice(binary);
        out
    }

    #[test]
    fn foreign_skeletons_are_refused_with_an_explanation() {
        let (character, rig) = test_characters().remove(0);
        let skeleton = &character.skeleton;
        let baked = bake(&Source::Builtin(AnimationClip::Idle), skeleton, &rig);
        let model = ExportModel {
            skeleton,
            vertices: &character.vertices,
            indices: &character.indices,
            scale: 1.0,
        };
        // Rename every node, as another tool's rig would be named.
        let renamed = edit_glb(&to_glb(&model, &baked), |document| {
            for node in document["nodes"].as_array_mut().unwrap() {
                let name = node["name"].as_str().unwrap().to_string();
                node["name"] = json!(format!("mixamorig:{name}"));
            }
        });
        let file = GltfFile::from_slice(&renamed).unwrap();
        let error = import_gltf(&file, skeleton, &rig, "x").unwrap_err();
        assert!(error.contains("doesn't match"), "{error}");
    }

    /// Rebuilds joint positions from the BVH text by forward kinematics and
    /// checks they land where Fascia had them.
    #[test]
    fn bvh_motion_reproduces_joint_positions() {
        let (character, rig) = test_characters().remove(0);
        let skeleton = &character.skeleton;
        let baked = bake(&Source::Builtin(AnimationClip::Run), skeleton, &rig);
        let scale = 0.01;
        let bvh = to_bvh(skeleton, &rig, &baked, scale);

        // Parse the hierarchy: name, parent, offset; channel count per joint.
        let mut names = Vec::new();
        let mut parents: Vec<Option<usize>> = Vec::new();
        let mut offsets = Vec::new();
        let mut stack: Vec<Option<usize>> = Vec::new();
        let mut lines = bvh.lines();
        for line in lines.by_ref() {
            let line = line.trim();
            if line == "MOTION" {
                break;
            }
            if let Some(name) = line
                .strip_prefix("ROOT ")
                .or_else(|| line.strip_prefix("JOINT "))
            {
                names.push(name.to_string());
                parents.push(stack.iter().rev().flatten().next().copied());
            } else if line == "End Site" {
                names.push(String::new());
                parents.push(None);
            } else if line == "{" {
                stack.push(Some(names.len() - 1));
            } else if line == "}" {
                stack.pop();
            } else if let Some(offset) = line.strip_prefix("OFFSET ") {
                let v: Vec<f32> = offset
                    .split_whitespace()
                    .map(|x| x.parse().unwrap())
                    .collect();
                offsets.push(Vec3::new(v[0], v[1], v[2]));
            }
        }
        let frames_line = lines.next().unwrap();
        assert!(frames_line.starts_with("Frames:"));
        lines.next();
        let frame0: Vec<f32> = lines
            .next()
            .unwrap()
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();

        let mut rotations = Vec::new();
        let mut positions = Vec::new();
        let mut cursor = 3;
        for i in 0..names.len() {
            if names[i].is_empty() {
                rotations.push(Quat::IDENTITY);
                positions.push(Vec3::ZERO);
                continue;
            }
            let [z, x, y] =
                [frame0[cursor], frame0[cursor + 1], frame0[cursor + 2]].map(f32::to_radians);
            cursor += 3;
            let local = Quat::from_euler(EulerRot::ZXY, z, x, y);
            let (rotation, position) = match parents[i] {
                Some(p) => (
                    rotations[p] * local,
                    positions[p] + rotations[p] * offsets[i],
                ),
                None => (local, Vec3::new(frame0[0], frame0[1], frame0[2])),
            };
            rotations.push(rotation);
            positions.push(position);
        }
        assert_eq!(cursor, frame0.len(), "every channel was read");

        let expected = joint_positions(skeleton, &baked.frames[0]);
        for (i, name) in names.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
            let joint = skeleton
                .joints
                .iter()
                .position(|j| export_name(&j.name) == *name)
                .unwrap();
            let want = expected[joint] * scale * 100.0;
            assert!(
                positions[i].distance(want) < 0.5,
                "{name}: BVH puts it at {:?}, Fascia at {want:?}",
                positions[i]
            );
        }
    }
}
