//! The pose/keyframe editor: which custom clip is being edited and played,
//! the selected joint, and the posing operations, plus saving clips to disk.
//!
//! Posing is forward kinematics on the world-space deltas `skeleton.rs`
//! uses, with two corrections that make it behave like a rig rather than a
//! pile of bones:
//!
//! - Turning a joint turns its whole subtree *rigidly*. A child's own delta
//!   is pre-multiplied after it inherits its parent, so leaving it alone
//!   would rotate the child's bend about the wrong axis; it's conjugated
//!   by the turn instead.
//! - The source rig hangs each foot off an IK helper bone rather than the
//!   shin, so a foot wouldn't follow a turned leg. Feet are treated as the
//!   shin's children for turning, and re-attached to the end of the shin
//!   after every edit and every sample (see `attach_feet`).

use crate::keyframe::{is_poseable, joint_label, CustomClip, Keyframe, EXTENSION};
use crate::rig::Rig;
use crate::skeleton::{JointPose, Skeleton};
use glam::{Quat, Vec3};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Moves each foot (and its toes) so it sits on the end of its shin again,
/// keeping its orientation.
pub fn attach_feet(skeleton: &Skeleton, rig: &Rig, pose: &mut [JointPose]) {
    let bind = skeleton.bind_world_transforms();
    let worlds = skeleton.world_transforms(pose);
    for leg in rig.legs.iter().flatten() {
        let Some(foot) = leg.foot else { continue };
        let foot_bind = bind[foot].transform_point3(Vec3::ZERO);
        let shin_end =
            worlds[leg.shin].transform_point3(bind[leg.shin].inverse().transform_point3(foot_bind));
        let foot_now = worlds[foot].transform_point3(Vec3::ZERO);
        pose[foot].translation += shin_end - foot_now;
    }
}

/// Joints below `joint` in the hierarchy (not including it).
fn descendants(skeleton: &Skeleton, joint: usize) -> Vec<usize> {
    let mut below = vec![false; skeleton.joints.len()];
    let mut out = Vec::new();
    // Parents come before children, so one forward pass finds them all.
    for (i, j) in skeleton.joints.iter().enumerate() {
        if let Some(parent) = j.parent {
            if parent == joint || below[parent] {
                below[i] = true;
                out.push(i);
            }
        }
    }
    out
}

/// Whether `ancestor` is `joint` or above it in the hierarchy.
fn is_ancestor_or_self(skeleton: &Skeleton, ancestor: usize, mut joint: usize) -> bool {
    loop {
        if joint == ancestor {
            return true;
        }
        match skeleton.joints[joint].parent {
            Some(parent) => joint = parent,
            None => return false,
        }
    }
}

/// Turns `joint` by the world-space rotation `turn` about its own position,
/// carrying everything below it (feet included) along rigidly.
pub fn turn_joint(
    skeleton: &Skeleton,
    rig: &Rig,
    pose: &mut [JointPose],
    joint: usize,
    turn: Quat,
) {
    let conjugate = |delta: &mut JointPose| {
        delta.rotation = (turn * delta.rotation * turn.inverse()).normalize();
        delta.translation = turn * delta.translation;
    };
    pose[joint].rotation = (turn * pose[joint].rotation).normalize();
    for child in descendants(skeleton, joint) {
        conjugate(&mut pose[child]);
    }
    // Feet hang off IK helpers, outside the leg's hierarchy: their chain
    // doesn't include this turn, so they take it directly (their toes,
    // which do inherit the foot, are conjugated as usual).
    for leg in rig.legs.iter().flatten() {
        let Some(foot) = leg.foot else { continue };
        if is_ancestor_or_self(skeleton, joint, leg.shin) {
            pose[foot].rotation = (turn * pose[foot].rotation).normalize();
            for toe in descendants(skeleton, foot) {
                conjugate(&mut pose[toe]);
            }
        }
    }
    attach_feet(skeleton, rig, pose);
}

/// Index of the poseable joint called `name` (matched loosely).
pub fn find_joint(skeleton: &Skeleton, name: &str) -> Option<usize> {
    skeleton.joints.iter().position(|joint| {
        is_poseable(&joint.name) && fascia_ai::tools::names_match(joint_label(&joint.name), name)
    })
}

/// The editor's state at one moment, for undoing an AI turn.
pub struct EditorSnapshot {
    clips: Vec<CustomClip>,
    active: Option<usize>,
    time: f32,
    playing: bool,
    selected_joint: Option<usize>,
}

/// How long after the last edit a clip is written to disk.
const SAVE_DELAY: Duration = Duration::from_millis(600);

pub struct Editor {
    pub clips: Vec<CustomClip>,
    /// The custom clip driving the character, if one is (otherwise a
    /// built-in clip is playing).
    pub active: Option<usize>,
    pub time: f32,
    pub playing: bool,
    pub speed: f32,
    pub selected_joint: Option<usize>,
    /// Where clips are saved; `None` keeps them in memory only (tests).
    dir: Option<PathBuf>,
    /// Clip names with unsaved changes, and files to remove.
    dirty: Vec<String>,
    removed: Vec<String>,
    last_edit: Instant,
    /// The last save or load problem, for the UI to show.
    pub problem: Option<String>,
}

impl Editor {
    /// An editor saving to `dir`, loading any clips already there.
    pub fn new(dir: Option<PathBuf>) -> Self {
        let mut editor = Self {
            clips: Vec::new(),
            active: None,
            time: 0.0,
            playing: true,
            speed: 1.0,
            selected_joint: None,
            dir,
            dirty: Vec::new(),
            removed: Vec::new(),
            last_edit: Instant::now(),
            problem: None,
        };
        editor.load();
        editor
    }

    fn file_for(&self, name: &str) -> Option<PathBuf> {
        let safe: String = name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        Some(self.dir.as_ref()?.join(format!("{safe}.{EXTENSION}")))
    }

    fn load(&mut self) {
        let Some(dir) = &self.dir else { return };
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<_> = entries
            .flatten()
            .map(|entry| entry.path())
            // `.json` is what clips were saved as before `.fanim`.
            .filter(|path| {
                path.extension()
                    .is_some_and(|ext| ext == EXTENSION || ext == "json")
            })
            .collect();
        paths.sort();
        for path in paths {
            let parsed = std::fs::read_to_string(&path)
                .map_err(|e| e.to_string())
                .and_then(|text| serde_json::from_str(&text).map_err(|e| e.to_string()))
                .and_then(|value| CustomClip::from_json(&value));
            match parsed {
                // A clip saved in both forms loads once.
                Ok(clip) if self.clips.iter().any(|c| c.name == clip.name) => {}
                Ok(clip) => self.clips.push(clip),
                Err(e) => self.problem = Some(format!("Skipped {}: {e}", path.display())),
            }
        }
    }

    /// Writes changed clips once editing has paused for a moment. Call
    /// every frame.
    pub fn autosave(&mut self) {
        if (self.dirty.is_empty() && self.removed.is_empty())
            || self.last_edit.elapsed() < SAVE_DELAY
        {
            return;
        }
        self.save_now();
    }

    pub fn save_now(&mut self) {
        let Some(dir) = self.dir.clone() else {
            self.dirty.clear();
            self.removed.clear();
            return;
        };
        for name in std::mem::take(&mut self.removed) {
            if let Some(path) = self.file_for(&name) {
                let _ = std::fs::remove_file(path.with_extension("json"));
                let _ = std::fs::remove_file(path);
            }
        }
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.problem = Some(format!("Couldn't create {}: {e}", dir.display()));
            return;
        }
        for name in std::mem::take(&mut self.dirty) {
            let Some(clip) = self.clips.iter().find(|clip| clip.name == name) else {
                continue;
            };
            let Some(path) = self.file_for(&name) else {
                continue;
            };
            let text = serde_json::to_string_pretty(&clip.to_json()).unwrap_or_default();
            match std::fs::write(&path, text) {
                // Superseded by the `.fanim` just written.
                Ok(()) => {
                    let _ = std::fs::remove_file(path.with_extension("json"));
                }
                Err(e) => self.problem = Some(format!("Couldn't save {}: {e}", path.display())),
            }
        }
    }

    /// Everything an undo needs to put back.
    pub fn snapshot(&self) -> EditorSnapshot {
        EditorSnapshot {
            clips: self.clips.clone(),
            active: self.active,
            time: self.time,
            playing: self.playing,
            selected_joint: self.selected_joint,
        }
    }

    /// Puts the editor back as `snapshot` had it, on disk too: clips made
    /// since are deleted, and every restored clip is rewritten.
    pub fn restore(&mut self, snapshot: EditorSnapshot) {
        for clip in &self.clips {
            if !snapshot.clips.iter().any(|c| c.name == clip.name) {
                self.removed.push(clip.name.clone());
            }
        }
        self.dirty = snapshot
            .clips
            .iter()
            .map(|clip| clip.name.clone())
            .collect();
        self.removed.retain(|name| !self.dirty.contains(name));
        self.clips = snapshot.clips;
        self.active = snapshot.active.filter(|&i| i < self.clips.len());
        self.time = snapshot.time;
        self.playing = snapshot.playing;
        self.selected_joint = snapshot.selected_joint;
        self.last_edit = Instant::now();
    }

    pub fn clips_dir(&self) -> Option<&PathBuf> {
        self.dir.as_ref()
    }

    /// Records a change to a clip's keys or timing, which a plan it was
    /// made from no longer describes.
    fn edited(&mut self, index: usize) {
        if let Some(plan) = &mut self.clips[index].plan {
            plan.keys_edited = true;
        }
        self.touch(index);
    }

    fn touch(&mut self, index: usize) {
        let name = self.clips[index].name.clone();
        if !self.dirty.contains(&name) {
            self.dirty.push(name);
        }
        self.last_edit = Instant::now();
    }

    pub fn active_clip(&self) -> Option<&CustomClip> {
        self.clips.get(self.active?)
    }

    pub fn find_clip(&self, name: &str) -> Option<usize> {
        self.clips
            .iter()
            .position(|clip| fascia_ai::tools::names_match(&clip.name, name))
    }

    /// `name`, or `name 2`, `name 3`… if a clip already has it.
    pub fn unique_name(&self, name: &str) -> String {
        let base = name.trim();
        let base = if base.is_empty() { "Clip" } else { base };
        let taken = |candidate: &str| self.clips.iter().any(|clip| clip.name == candidate);
        if !taken(base) {
            return base.to_string();
        }
        (2..)
            .map(|n| format!("{base} {n}"))
            .find(|candidate| !taken(candidate))
            .expect("some suffix is free")
    }

    /// Creates a clip whose first key is `first_pose`, and makes it the
    /// one being edited, paused at its start.
    pub fn new_clip(
        &mut self,
        name: &str,
        duration: f32,
        looping: bool,
        first_pose: &[JointPose],
        skeleton: &Skeleton,
        rig: &Rig,
    ) -> usize {
        let name = self.unique_name(name);
        let key = Keyframe::from_pose(0.0, first_pose, skeleton, rig.leg_length());
        self.clips
            .push(CustomClip::new(name, duration, looping, key));
        let index = self.clips.len() - 1;
        self.activate(index);
        self.playing = false;
        self.touch(index);
        index
    }

    /// Adds an imported clip (renamed if its name is taken), saves it, and
    /// makes it the one being edited. Returns its index.
    pub fn add_clip(&mut self, mut clip: CustomClip) -> usize {
        clip.name = self.unique_name(&clip.name);
        self.clips.push(clip);
        let index = self.clips.len() - 1;
        self.activate(index);
        self.touch(index);
        index
    }

    /// Puts `clip` in place of clip `index` (keeping its name), saves it,
    /// and plays it from the start.
    pub fn replace_clip(&mut self, index: usize, mut clip: CustomClip) {
        clip.name = self.clips[index].name.clone();
        self.clips[index] = clip;
        self.activate(index);
        self.touch(index);
    }

    pub fn activate(&mut self, index: usize) {
        if index < self.clips.len() {
            self.active = Some(index);
            self.time = 0.0;
            self.playing = true;
        }
    }

    pub fn delete_clip(&mut self, index: usize) {
        if index >= self.clips.len() {
            return;
        }
        let clip = self.clips.remove(index);
        self.dirty.retain(|name| *name != clip.name);
        self.removed.push(clip.name);
        self.last_edit = Instant::now();
        self.active = match self.active {
            Some(active) if active == index => None,
            Some(active) if active > index => Some(active - 1),
            other => other,
        };
    }

    pub fn rename_clip(&mut self, index: usize, name: &str) {
        let name = name.trim();
        if name.is_empty() || self.clips[index].name == name {
            return;
        }
        let name = self.unique_name(name);
        let old = std::mem::replace(&mut self.clips[index].name, name);
        self.dirty.retain(|dirty| *dirty != old);
        self.removed.push(old);
        self.touch(index);
    }

    /// Applies a change to a clip's settings (duration, looping…).
    pub fn change_clip(&mut self, index: usize, change: impl FnOnce(&mut CustomClip)) {
        if let Some(clip) = self.clips.get_mut(index) {
            change(clip);
            clip.duration = clip.duration.max(0.1);
            for key in &mut clip.keys {
                key.time = key.time.min(clip.duration);
            }
            self.edited(index);
        }
    }

    /// Advances playback of the active clip.
    pub fn advance(&mut self, dt: f32) {
        let Some(clip) = self.active_clip() else {
            return;
        };
        if !self.playing {
            return;
        }
        let time = self.time + dt * self.speed;
        self.time = if clip.looping {
            time.rem_euclid(clip.duration)
        } else {
            time.min(clip.duration)
        };
    }

    /// Clip `index`'s pose at `time`, feet attached.
    pub fn pose_of(
        &self,
        index: usize,
        time: f32,
        skeleton: &Skeleton,
        rig: &Rig,
    ) -> Vec<JointPose> {
        let mut pose = self.clips[index].sample(time, skeleton, rig.leg_length());
        attach_feet(skeleton, rig, &mut pose);
        pose
    }

    /// The active clip's pose now, if a custom clip is active.
    pub fn pose(&self, skeleton: &Skeleton, rig: &Rig) -> Option<Vec<JointPose>> {
        Some(self.pose_of(self.active?, self.time, skeleton, rig))
    }

    /// Edits the active clip's key at `time` (creating it from what the clip
    /// shows there if there's none yet) and returns the key's index.
    pub fn edit_key_at(
        &mut self,
        time: f32,
        skeleton: &Skeleton,
        rig: &Rig,
        edit: impl FnOnce(&mut Vec<JointPose>),
    ) -> Option<usize> {
        let index = self.active?;
        let time = self.clips[index].wrap_time(time);
        let leg_length = rig.leg_length();
        let mut pose = match self.clips[index].key_at(time) {
            Some(key) => self.clips[index].keys[key].to_pose(skeleton, leg_length),
            None => self.pose_of(index, time, skeleton, rig),
        };
        edit(&mut pose);
        attach_feet(skeleton, rig, &mut pose);
        let key =
            self.clips[index].insert_key(Keyframe::from_pose(time, &pose, skeleton, leg_length));
        self.edited(index);
        Some(key)
    }

    /// Turns `joint` at the current time (see `turn_joint`).
    pub fn turn(&mut self, skeleton: &Skeleton, rig: &Rig, joint: usize, turn: Quat) {
        self.playing = false;
        self.edit_key_at(self.time, skeleton, rig, |pose| {
            turn_joint(skeleton, rig, pose, joint, turn)
        });
    }

    /// Sets the pelvis offset from rest at the current time, in the
    /// character's own units.
    pub fn set_pelvis_offset(&mut self, skeleton: &Skeleton, rig: &Rig, offset: Vec3) {
        let Some(pelvis) = rig.pelvis else { return };
        self.playing = false;
        self.edit_key_at(self.time, skeleton, rig, |pose| {
            pose[pelvis].translation = offset
        });
    }

    /// Puts `joint` (and, for the pelvis, its offset) back to rest at the
    /// current time, carrying its subtree back with it.
    pub fn reset_joint(&mut self, skeleton: &Skeleton, rig: &Rig, joint: usize) {
        self.playing = false;
        self.edit_key_at(self.time, skeleton, rig, |pose| {
            let undo = pose[joint].rotation.inverse();
            turn_joint(skeleton, rig, pose, joint, undo);
            if Some(joint) == rig.pelvis {
                pose[joint].translation = Vec3::ZERO;
            }
        });
    }

    /// Adds a key at the current time holding the pose shown there.
    pub fn add_key(&mut self, skeleton: &Skeleton, rig: &Rig) -> Option<usize> {
        self.playing = false;
        self.edit_key_at(self.time, skeleton, rig, |_| {})
    }

    pub fn delete_key(&mut self, key: usize) {
        let Some(index) = self.active else { return };
        if self.clips[index].remove_key(key) {
            self.edited(index);
        }
    }

    pub fn move_key(&mut self, key: usize, time: f32) -> Option<usize> {
        let index = self.active?;
        let moved = self.clips[index].move_key(key, time);
        self.edited(index);
        Some(moved)
    }

    /// Jumps to the previous (`-1`) or next (`+1`) key.
    pub fn step_key(&mut self, direction: i32) {
        let Some(clip) = self.active_clip() else {
            return;
        };
        let time = self.time;
        let target = if direction < 0 {
            clip.keys
                .iter()
                .rev()
                .find(|k| k.time < time - 1e-3)
                .map(|k| k.time)
        } else {
            clip.keys
                .iter()
                .find(|k| k.time > time + 1e-3)
                .map(|k| k.time)
        };
        if let Some(target) = target {
            self.time = target;
            self.playing = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skinned_mesh::test_characters;

    fn joint_position(skeleton: &Skeleton, pose: &[JointPose], joint: usize) -> Vec3 {
        skeleton.world_transforms(pose)[joint].transform_point3(Vec3::ZERO)
    }

    #[test]
    fn turning_a_joint_moves_its_subtree_rigidly() {
        for (character, rig) in test_characters() {
            let skeleton = &character.skeleton;
            let upper = find_joint(skeleton, "UpperArm.L").unwrap();
            let fore = find_joint(skeleton, "Forearm.L").unwrap();
            let hand = find_joint(skeleton, "Palm.L").unwrap();
            let mut pose = rig.new_pose();
            // Bend the elbow first, so the forearm carries its own delta.
            turn_joint(skeleton, &rig, &mut pose, fore, Quat::from_rotation_x(1.0));
            let before = [upper, fore, hand].map(|j| joint_position(skeleton, &pose, j));

            let turn = Quat::from_rotation_z(0.8);
            turn_joint(skeleton, &rig, &mut pose, upper, turn);
            let after = [upper, fore, hand].map(|j| joint_position(skeleton, &pose, j));

            assert!(
                (after[0] - before[0]).length() < 1e-5,
                "the pivot stays put"
            );
            for i in 1..3 {
                let expected = before[0] + turn * (before[i] - before[0]);
                assert!(
                    (after[i] - expected).length() < 1e-4,
                    "joint {i} didn't follow rigidly: {:?} vs {expected:?}",
                    after[i]
                );
            }
        }
    }

    #[test]
    fn feet_follow_turned_legs() {
        for (character, rig) in test_characters() {
            let skeleton = &character.skeleton;
            let leg = rig.legs[0].unwrap();
            let foot = leg.foot.unwrap();
            let mut pose = rig.new_pose();
            let ankle_before = joint_position(skeleton, &pose, foot);
            turn_joint(
                skeleton,
                &rig,
                &mut pose,
                leg.hip,
                Quat::from_rotation_x(0.9),
            );
            let worlds = skeleton.world_transforms(&pose);
            let bind = skeleton.bind_world_transforms();
            let shin_end = worlds[leg.shin].transform_point3(
                bind[leg.shin]
                    .inverse()
                    .transform_point3(bind[foot].transform_point3(Vec3::ZERO)),
            );
            let ankle = worlds[foot].transform_point3(Vec3::ZERO);
            assert!((ankle - shin_end).length() < 1e-4, "foot left the shin");
            assert!(
                (ankle - ankle_before).length() > 0.1,
                "foot didn't move with the leg"
            );
        }
    }

    #[test]
    fn editing_creates_and_reuses_keys_and_reset_restores_rest() {
        let (character, rig) = test_characters().remove(0);
        let skeleton = &character.skeleton;
        let mut editor = Editor::new(None);
        editor.new_clip("Wave", 2.0, true, &rig.new_pose(), skeleton, &rig);
        assert_eq!(editor.clips[0].keys.len(), 1);

        let arm = find_joint(skeleton, "upperarm l").unwrap();
        editor.time = 1.0;
        editor.turn(skeleton, &rig, arm, Quat::from_rotation_z(1.2));
        editor.turn(skeleton, &rig, arm, Quat::from_rotation_z(0.1));
        let clip = &editor.clips[0];
        assert_eq!(clip.keys.len(), 2, "the second turn edits the same key");
        let pose = editor.pose(skeleton, &rig).unwrap();
        assert!((pose[arm].rotation.angle_between(Quat::IDENTITY) - 1.3).abs() < 1e-3);

        editor.reset_joint(skeleton, &rig, arm);
        let pose = editor.pose(skeleton, &rig).unwrap();
        assert!(pose[arm].rotation.angle_between(Quat::IDENTITY) < 1e-4);
    }

    fn reloaded_clip_json(name: &str) -> serde_json::Value {
        let (character, rig) = test_characters().remove(0);
        let key = Keyframe::from_pose(0.0, &rig.new_pose(), &character.skeleton, rig.leg_length());
        CustomClip::new(name.into(), 1.0, true, key).to_json()
    }

    #[test]
    fn clips_save_load_rename_and_delete_on_disk() {
        let dir = std::env::temp_dir().join(format!("fascia-editor-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (character, rig) = test_characters().remove(0);
        let skeleton = &character.skeleton;

        let mut editor = Editor::new(Some(dir.clone()));
        editor.new_clip("Wave/Hello", 1.0, true, &rig.new_pose(), skeleton, &rig);
        editor.new_clip("Wave/Hello", 1.0, true, &rig.new_pose(), skeleton, &rig);
        assert_eq!(editor.clips[1].name, "Wave/Hello 2");
        editor.save_now();
        assert!(dir.join("Wave_Hello.fanim").exists());

        editor.rename_clip(0, "Bow");
        editor.delete_clip(1);
        editor.save_now();
        assert!(dir.join("Bow.fanim").exists());
        assert!(!dir.join("Wave_Hello.fanim").exists());
        assert!(!dir.join("Wave_Hello_2.fanim").exists());

        // A clip saved before `.fanim` existed still loads.
        let mut legacy = reloaded_clip_json("Old");
        legacy.as_object_mut().unwrap().remove("format");
        std::fs::write(dir.join("Old.json"), legacy.to_string()).unwrap();

        let reloaded = Editor::new(Some(dir.clone()));
        let names: Vec<&str> = reloaded.clips.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, vec!["Bow", "Old"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
