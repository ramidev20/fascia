//! Custom keyframed clips: the data, how it's sampled, and how it's saved
//! (as `.fanim`, Fascia's own animation format: JSON tagged
//! `"format": "fascia-anim/1"`).
//!
//! A key stores, per joint, the same world-space delta `JointPose` the
//! procedural clips produce (see `skeleton.rs`), keyed by joint *name*
//! rather than index so a clip made on one character plays on the other.
//! Translations are stored in leg lengths for the same reason. Joints a key
//! doesn't mention are at rest.

use crate::skeleton::{JointPose, Skeleton};
use glam::{Quat, Vec3};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// The `format` tag `.fanim` files carry.
pub const FORMAT: &str = "fascia-anim/1";

/// File extension of Fascia's own animation format.
pub const EXTENSION: &str = "fanim";

/// Two keys closer than this are the same key.
pub const KEY_EPSILON: f32 = 1.0 / 240.0;

/// A joint's name without the source file's `_<nodeId>` suffix
/// (`"Chest_40"` → `"Chest"`).
pub fn joint_label(name: &str) -> &str {
    name.rsplit_once('_').map_or(name, |(label, _)| label)
}

/// Whether a joint is one a user poses: not an IK helper (they deform
/// nothing) and not the file's root wrapper.
pub fn is_poseable(name: &str) -> bool {
    let label = joint_label(name);
    !label.contains("IK") && !label.starts_with("GLTF_created")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Linear,
    /// Eases in and out of every key.
    Smooth,
}

/// One joint in one key. `translation` is in leg lengths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyPose {
    pub rotation: Quat,
    pub translation: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Keyframe {
    pub time: f32,
    pub joints: BTreeMap<String, KeyPose>,
}

impl Keyframe {
    /// Captures `pose` (indexed like `skeleton`'s joints) as a key.
    pub fn from_pose(time: f32, pose: &[JointPose], skeleton: &Skeleton, leg_length: f32) -> Self {
        let joints = skeleton
            .joints
            .iter()
            .zip(pose)
            .filter(|(_, delta)| !delta.is_identity())
            .map(|(joint, delta)| {
                (
                    joint_label(&joint.name).to_string(),
                    KeyPose {
                        rotation: delta.rotation,
                        translation: delta.translation / leg_length,
                    },
                )
            })
            .collect();
        Self { time, joints }
    }

    /// This key as a pose for `skeleton`.
    pub fn to_pose(&self, skeleton: &Skeleton, leg_length: f32) -> Vec<JointPose> {
        skeleton
            .joints
            .iter()
            .map(|joint| {
                self.joints
                    .get(joint_label(&joint.name))
                    .map_or(JointPose::default(), |key| JointPose {
                        rotation: key.rotation,
                        translation: key.translation * leg_length,
                    })
            })
            .collect()
    }
}

/// Blends two poses joint by joint: rotations along the shortest arc.
pub fn blend_poses(a: &[JointPose], b: &[JointPose], t: f32) -> Vec<JointPose> {
    a.iter()
        .zip(b)
        .map(|(a, b)| JointPose {
            rotation: a.rotation.slerp(b.rotation, t).normalize(),
            translation: a.translation.lerp(b.translation, t),
        })
        .collect()
}

/// The plan a clip was made from (see `planner.rs`), kept with it so the
/// clip can be revised by changing the plan — slow down one action, keep
/// the rest — instead of reverse-engineering its keys.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipPlan {
    /// The plan as `AnimationPlan::to_json` writes it.
    pub spec: Value,
    /// 1 when first made, bumped by every revision, so a revision based on
    /// a stale read can be refused.
    pub revision: u32,
    /// Whether the keys have been edited by hand since the plan made them:
    /// revising the plan would throw that work away.
    pub keys_edited: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CustomClip {
    pub name: String,
    /// Seconds. A looping clip wraps from here back to 0.
    pub duration: f32,
    pub looping: bool,
    pub interpolation: Interpolation,
    /// Sorted by time; never empty.
    pub keys: Vec<Keyframe>,
    pub plan: Option<ClipPlan>,
}

impl CustomClip {
    pub fn new(name: String, duration: f32, looping: bool, first: Keyframe) -> Self {
        Self {
            name,
            duration: duration.max(0.1),
            looping,
            interpolation: Interpolation::Smooth,
            keys: vec![Keyframe { time: 0.0, ..first }],
            plan: None,
        }
    }

    /// `time` brought into the clip: wrapped if it loops, else clamped.
    pub fn wrap_time(&self, time: f32) -> f32 {
        if self.looping {
            time.rem_euclid(self.duration)
        } else {
            time.clamp(0.0, self.duration)
        }
    }

    /// The key at `time`, if there is one.
    pub fn key_at(&self, time: f32) -> Option<usize> {
        self.keys
            .iter()
            .position(|key| (key.time - time).abs() < KEY_EPSILON)
    }

    /// Adds `key`, replacing any key already at its time, and returns its
    /// index.
    pub fn insert_key(&mut self, key: Keyframe) -> usize {
        if let Some(index) = self.key_at(key.time) {
            self.keys[index] = key;
            return index;
        }
        let index = self.keys.partition_point(|k| k.time < key.time);
        self.keys.insert(index, key);
        index
    }

    /// Removes a key, unless it's the last one (a clip always has a pose).
    pub fn remove_key(&mut self, index: usize) -> bool {
        if self.keys.len() <= 1 || index >= self.keys.len() {
            return false;
        }
        self.keys.remove(index);
        true
    }

    /// Moves a key to `time` (clamped into the clip), replacing any key
    /// already there, and returns its new index.
    pub fn move_key(&mut self, index: usize, time: f32) -> usize {
        let mut key = self.keys.remove(index);
        key.time = time.clamp(0.0, self.duration);
        self.insert_key(key)
    }

    /// The two keys around `time` and how far between them it is (0..1,
    /// eased per `interpolation`).
    fn bracket(&self, time: f32) -> (usize, usize, f32) {
        let time = self.wrap_time(time);
        let last = self.keys.len() - 1;
        let next = self.keys.partition_point(|key| key.time <= time);
        let (a, b, span, into) = if next == 0 || next > last {
            // Before the first key or after the last.
            if !self.looping || last == 0 {
                let held = if next == 0 { 0 } else { last };
                return (held, held, 0.0);
            }
            let span = self.duration - self.keys[last].time + self.keys[0].time;
            let into = (time - self.keys[last].time).rem_euclid(self.duration);
            (last, 0, span, into)
        } else {
            let (a, b) = (next - 1, next);
            (
                a,
                b,
                self.keys[b].time - self.keys[a].time,
                time - self.keys[a].time,
            )
        };
        if span <= KEY_EPSILON {
            return (a, a, 0.0);
        }
        let u = (into / span).clamp(0.0, 1.0);
        let u = match self.interpolation {
            Interpolation::Linear => u,
            Interpolation::Smooth => u * u * (3.0 - 2.0 * u),
        };
        (a, b, u)
    }

    /// The pose at `time` for `skeleton`. Feet aren't re-attached here; see
    /// `editor::attach_feet`.
    pub fn sample(&self, time: f32, skeleton: &Skeleton, leg_length: f32) -> Vec<JointPose> {
        let (a, b, u) = self.bracket(time);
        let pose_a = self.keys[a].to_pose(skeleton, leg_length);
        if a == b || u <= 0.0 {
            return pose_a;
        }
        blend_poses(&pose_a, &self.keys[b].to_pose(skeleton, leg_length), u)
    }

    pub fn to_json(&self) -> Value {
        let keys: Vec<Value> = self
            .keys
            .iter()
            .map(|key| {
                let joints: serde_json::Map<String, Value> = key
                    .joints
                    .iter()
                    .map(|(name, pose)| {
                        let mut entry = json!({ "r": pose.rotation.to_array() });
                        if pose.translation != Vec3::ZERO {
                            entry["t"] = json!(pose.translation.to_array());
                        }
                        (name.clone(), entry)
                    })
                    .collect();
                json!({ "time": key.time, "joints": joints })
            })
            .collect();
        let mut value = json!({
            "format": FORMAT,
            "app": "Fascia",
            "name": self.name,
            "duration": self.duration,
            "looping": self.looping,
            "interpolation": match self.interpolation {
                Interpolation::Linear => "linear",
                Interpolation::Smooth => "smooth",
            },
            "keys": keys,
        });
        if let Some(plan) = &self.plan {
            value["plan"] = json!({
                "spec": plan.spec,
                "revision": plan.revision,
                "keys_edited": plan.keys_edited,
            });
        }
        value
    }

    pub fn from_json(value: &Value) -> Result<Self, String> {
        match value["format"].as_str() {
            // Clips saved before the format had a name are the same shape.
            Some(FORMAT) | Some("fascia-clip/1") | None => {}
            Some(other) => return Err(format!("not a Fascia animation (format {other:?})")),
        }
        let floats = |value: &Value, n: usize| -> Option<Vec<f32>> {
            let items = value.as_array()?;
            (items.len() == n)
                .then(|| items.iter().map(|v| v.as_f64().map(|f| f as f32)).collect())
                .flatten()
        };
        let name = value["name"]
            .as_str()
            .ok_or("clip has no name")?
            .to_string();
        let duration = value["duration"].as_f64().ok_or("clip has no duration")? as f32;
        let mut keys = Vec::new();
        for key in value["keys"].as_array().ok_or("clip has no keys")? {
            let time = key["time"].as_f64().ok_or("key has no time")? as f32;
            let mut joints = BTreeMap::new();
            for (joint, entry) in key["joints"].as_object().ok_or("key has no joints")? {
                let r =
                    floats(&entry["r"], 4).ok_or_else(|| format!("bad rotation for {joint}"))?;
                let t = match &entry["t"] {
                    Value::Null => vec![0.0; 3],
                    t => floats(t, 3).ok_or_else(|| format!("bad translation for {joint}"))?,
                };
                joints.insert(
                    joint.clone(),
                    KeyPose {
                        rotation: Quat::from_xyzw(r[0], r[1], r[2], r[3]).normalize(),
                        translation: Vec3::new(t[0], t[1], t[2]),
                    },
                );
            }
            keys.push(Keyframe { time, joints });
        }
        if keys.is_empty() {
            return Err("clip has no keys".into());
        }
        keys.sort_by(|a, b| a.time.total_cmp(&b.time));
        Ok(Self {
            name,
            duration: duration.max(0.1),
            looping: value["looping"].as_bool().unwrap_or(true),
            interpolation: match value["interpolation"].as_str() {
                Some("linear") => Interpolation::Linear,
                _ => Interpolation::Smooth,
            },
            keys,
            plan: value["plan"]["spec"].is_object().then(|| ClipPlan {
                spec: value["plan"]["spec"].clone(),
                revision: value["plan"]["revision"].as_u64().unwrap_or(1) as u32,
                keys_edited: value["plan"]["keys_edited"].as_bool().unwrap_or(false),
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(time: f32, angle: f32) -> Keyframe {
        let mut joints = BTreeMap::new();
        joints.insert(
            "Chest".to_string(),
            KeyPose {
                rotation: Quat::from_rotation_z(angle),
                translation: Vec3::new(0.0, angle, 0.0),
            },
        );
        Keyframe { time, joints }
    }

    fn chest_angle(clip: &CustomClip, time: f32) -> f32 {
        let (a, b, u) = clip.bracket(time);
        let ra = clip.keys[a].joints["Chest"].rotation;
        let rb = clip.keys[b].joints["Chest"].rotation;
        ra.slerp(rb, u).to_euler(glam::EulerRot::XYZ).2
    }

    #[test]
    fn labels_strip_node_ids_and_hide_helpers() {
        assert_eq!(joint_label("UpperArm.L_57"), "UpperArm.L");
        assert!(is_poseable("Chest_40"));
        assert!(!is_poseable("LegIK.L_80"));
        assert!(!is_poseable("GLTF_created_0"));
    }

    #[test]
    fn keys_stay_sorted_and_replace_at_the_same_time() {
        let mut clip = CustomClip::new("t".into(), 2.0, true, key(0.0, 0.0));
        assert_eq!(clip.insert_key(key(1.0, 1.0)), 1);
        assert_eq!(clip.insert_key(key(0.5, 0.5)), 1);
        assert_eq!(clip.insert_key(key(0.5 + KEY_EPSILON / 2.0, 0.6)), 1);
        assert_eq!(clip.keys.len(), 3);
        assert_eq!(clip.move_key(1, 1.5), 2);
        assert!(clip.remove_key(0) && clip.remove_key(0));
        assert!(!clip.remove_key(0), "the last key stays");
    }

    #[test]
    fn sampling_interpolates_holds_and_wraps() {
        let mut clip = CustomClip::new("t".into(), 2.0, false, key(0.0, 0.0));
        clip.interpolation = Interpolation::Linear;
        clip.insert_key(key(1.0, 1.0));
        assert!((chest_angle(&clip, 0.5) - 0.5).abs() < 1e-4);
        assert!(
            (chest_angle(&clip, 1.7) - 1.0).abs() < 1e-4,
            "holds after the last key"
        );

        // Looping: from the last key (1.0 at 1 s) back to the first (0.0
        // at 2 s ≡ 0 s), so 1.5 s is halfway.
        clip.looping = true;
        assert!((chest_angle(&clip, 1.5) - 0.5).abs() < 1e-4);
        assert!(
            (chest_angle(&clip, 2.25) - 0.25).abs() < 1e-4,
            "wraps past the end"
        );

        clip.interpolation = Interpolation::Smooth;
        assert!(chest_angle(&clip, 0.25) < 0.25, "smooth eases out of a key");
    }

    #[test]
    fn json_round_trips() {
        let mut clip = CustomClip::new("Wave".into(), 1.5, false, key(0.0, 0.3));
        clip.insert_key(key(0.75, -0.4));
        clip.interpolation = Interpolation::Linear;
        let back = CustomClip::from_json(&clip.to_json()).unwrap();
        assert_eq!(back.name, "Wave");
        assert_eq!(back.keys.len(), 2);
        assert!(!back.looping);
        assert_eq!(back.interpolation, Interpolation::Linear);
        let (a, b) = (&clip.keys[1].joints["Chest"], &back.keys[1].joints["Chest"]);
        assert!(a.rotation.angle_between(b.rotation) < 1e-5);
        assert!((a.translation - b.translation).length() < 1e-6);

        assert!(CustomClip::from_json(&json!({ "name": "x" })).is_err());

        clip.plan = Some(ClipPlan {
            spec: json!({ "format": "fascia-plan/1", "actions": [] }),
            revision: 3,
            keys_edited: true,
        });
        assert_eq!(
            CustomClip::from_json(&clip.to_json()).unwrap().plan,
            clip.plan
        );
    }
}
