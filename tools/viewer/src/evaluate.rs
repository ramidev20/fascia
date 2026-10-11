//! Motion evaluation: measuring a clip for the problems a viewer would
//! notice, so the assistant (or anyone) can check a motion by numbers
//! rather than by eye.
//!
//! A clip is checked as it will actually play — baked at `exchange::FPS`
//! from its keys, feet re-attached — so problems introduced by key
//! interpolation show up too. Each check is a measurement with a
//! threshold, and what it finds comes back as time ranges with the worst
//! value in each, not as a single score:
//!
//! - **Foot sliding.** A foot touches the floor at its heel and at the ball
//!   of the foot (the toe joint), and a point on the floor shouldn't move.
//!   Fascia's gaits are in place, though — the floor runs back under the
//!   feet like a treadmill — so a planted point is measured against the
//!   floor's own speed, estimated from every planted point nearby in time
//!   (a line fitted through their forward speeds, so a gait speeding up or
//!   slowing down isn't mistaken for slipping), and any sideways motion. That
//!   treadmill speed is reported as well: it's the root motion an engine
//!   needs to move the character through a scene.
//! - **Floor penetration**: foot points below where they stand, or any
//!   joint below the floor.
//! - **Joints bent backwards**: knees and elbows hyperextended, measured as
//!   the hinge angle about the limb's own side-to-side axis.
//! - **Balance**: the centre of mass (approximated from pelvis, chest and
//!   head) outside everything that has touched the floor within a moment
//!   either side — a window, since a gait is balanced over its steps, not
//!   at every instant.
//! - **Pops**: a frame where the pose jumps much further than in the frames
//!   around it.
//! - **Time in the air**, as information: it's the point of a jump.

use crate::action::PALM_HEIGHT;
use crate::exchange::{Baked, FPS};
use crate::keyframe::{is_poseable, joint_label};
use crate::rig::Rig;
use crate::skeleton::Skeleton;
use fascia_ai::plan::AnimationPlan;
use glam::{Mat4, Vec2, Vec3};
use serde_json::{json, Value};

/// A point within this far (metres) of where it stands counts as on the
/// floor.
const CONTACT_M: f32 = 0.012;
/// Planted points moving faster than this against the floor are sliding...
const SLIDE_M_PER_S: f32 = 0.1;
/// ...plus this fraction of the floor's own speed in place: an in-place
/// gait's floor doesn't run at a perfectly even speed, and a runner's foot
/// lands still travelling a little, so a few percent is the motion itself.
const SLIDE_OF_GROUND_SPEED: f32 = 0.06;
/// Deeper than this into the floor is a problem.
const PENETRATION_M: f32 = 0.02;
/// Knees and elbows bent backwards by more than this are a problem.
const HYPEREXTENSION_DEG: f32 = 10.0;
/// The centre of mass this far outside the support is off balance...
const BALANCE_M: f32 = 0.08;
/// ...if it stays there at least this long.
const BALANCE_SECONDS: f32 = 0.25;
/// Half-width of the window a balance check looks for support in.
const SUPPORT_WINDOW_SECONDS: f32 = 0.3;
/// Half-width of the window the floor's speed is estimated over.
const FLOOR_WINDOW_SECONDS: f32 = 0.25;
/// A frame-to-frame jump bigger than this, and much bigger than its
/// neighbours', is a pop.
const POP_M: f32 = 0.03;
/// Most findings reported in full; the rest are counted.
const MAX_FINDINGS: usize = 15;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Info,
    Warning,
    Error,
}

impl Severity {
    fn label(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Error => "error",
        }
    }
}

/// One problem over one stretch of time.
#[derive(Clone, Debug)]
pub struct Finding {
    pub check: &'static str,
    pub severity: Severity,
    pub what: String,
    pub from: f32,
    pub to: f32,
    /// The worst value in the stretch, in `unit`.
    pub worst: f32,
    pub unit: &'static str,
}

/// The headline numbers. `None` where the rig lacks the parts to measure.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub foot_sliding_m_per_s: Option<f32>,
    pub in_place_ground_speed_m_per_s: Option<f32>,
    pub floor_penetration_m: f32,
    pub knee_hyperextension_deg: Option<f32>,
    pub elbow_hyperextension_deg: Option<f32>,
    pub balance_excess_m: f32,
    pub airborne_s: f32,
    pub pops: usize,
    pub peak_joint_speed_m_per_s: f32,
}

pub struct Report {
    pub duration: f32,
    pub frames: usize,
    pub metrics: Metrics,
    /// Worst first.
    pub findings: Vec<Finding>,
}

impl Report {
    /// Whether nothing was found that's worse than a warning.
    pub fn valid(&self) -> bool {
        self.findings.iter().all(|f| f.severity < Severity::Error)
    }

    /// The report for a model: numbers rounded, findings worst first, and
    /// — for a clip made from a plan — the actions running during each.
    pub fn to_json(&self, plan: Option<&AnimationPlan>) -> Value {
        let r = |v: f32| (v as f64 * 1000.0).round() / 1000.0;
        let m = &self.metrics;
        let findings: Vec<Value> = self
            .findings
            .iter()
            .take(MAX_FINDINGS)
            .map(|f| {
                let mut entry = json!({
                    "check": f.check,
                    "severity": f.severity.label(),
                    "what": f.what,
                    "from_s": r(f.from),
                    "to_s": r(f.to),
                    "worst": r(f.worst),
                    "unit": f.unit,
                });
                if let Some(plan) = plan {
                    let during: Vec<String> = plan
                        .actions
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| a.start <= f.to && f.from <= a.end())
                        .map(|(i, a)| format!("actions[{i}] {}", a.kind.type_name()))
                        .collect();
                    entry["during"] = json!(during);
                }
                entry
            })
            .collect();
        let mut report = json!({
            "valid": self.valid(),
            "duration_s": r(self.duration),
            "frames_checked": self.frames,
            "metrics": {
                "foot_sliding_m_per_s": m.foot_sliding_m_per_s.map(r),
                "in_place_ground_speed_m_per_s": m.in_place_ground_speed_m_per_s.map(r),
                "floor_penetration_m": r(m.floor_penetration_m),
                "knee_hyperextension_deg": m.knee_hyperextension_deg.map(r),
                "elbow_hyperextension_deg": m.elbow_hyperextension_deg.map(r),
                "balance_excess_m": r(m.balance_excess_m),
                "airborne_s": r(m.airborne_s),
                "pops": m.pops,
                "peak_joint_speed_m_per_s": r(m.peak_joint_speed_m_per_s),
            },
            "thresholds": {
                "foot_sliding_m_per_s": format!(
                    "{SLIDE_M_PER_S} + {}% of the in-place ground speed",
                    SLIDE_OF_GROUND_SPEED * 100.0
                ),
                "floor_penetration_m": PENETRATION_M,
                "hyperextension_deg": HYPEREXTENSION_DEG,
                "balance_excess_m": BALANCE_M,
            },
            "findings": findings,
        });
        if self.findings.len() > MAX_FINDINGS {
            report["more_findings"] = json!(self.findings.len() - MAX_FINDINGS);
        }
        report
    }
}

/// A point that touches the floor: a joint's bind position, carried with
/// that joint.
struct ContactPoint {
    joint: usize,
    bind: Vec3,
    /// Height above the floor when standing.
    standing: f32,
}

/// Values above a threshold over frames, gathered into stretches.
fn stretches(values: &[f32], threshold: f32) -> Vec<(usize, usize, f32)> {
    let mut out: Vec<(usize, usize, f32)> = Vec::new();
    for (frame, &value) in values.iter().enumerate() {
        if value <= threshold {
            continue;
        }
        match out.last_mut() {
            // A one-frame dip doesn't split a stretch.
            Some(last) if frame <= last.1 + 2 => {
                last.1 = frame;
                last.2 = last.2.max(value);
            }
            _ => out.push((frame, frame, value)),
        }
    }
    out
}

/// The convex hull of `points`, counter-clockwise (monotone chain).
fn convex_hull(points: &[Vec2]) -> Vec<Vec2> {
    let mut sorted = points.to_vec();
    sorted.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    sorted.dedup_by(|a, b| a.distance(*b) < 1e-6);
    if sorted.len() < 3 {
        return sorted;
    }
    let cross = |o: Vec2, a: Vec2, b: Vec2| (a - o).perp_dot(b - o);
    let mut hull: Vec<Vec2> = Vec::new();
    for pass in 0..2 {
        let start = hull.len();
        let points: Box<dyn Iterator<Item = &Vec2>> = if pass == 0 {
            Box::new(sorted.iter())
        } else {
            Box::new(sorted.iter().rev())
        };
        for &p in points {
            while hull.len() >= start + 2
                && cross(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        }
        hull.pop();
    }
    hull
}

fn segment_distance(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = if ab.length_squared() > 1e-12 {
        ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0)
    } else {
        0.0
    };
    p.distance(a + ab * t)
}

/// How far `p` is outside the convex hull of `points` (0 inside).
fn distance_outside(points: &[Vec2], p: Vec2) -> f32 {
    let hull = convex_hull(points);
    match hull.len() {
        0 => f32::INFINITY,
        1 => p.distance(hull[0]),
        2 => segment_distance(p, hull[0], hull[1]),
        n => {
            let edges = (0..n).map(|i| (hull[i], hull[(i + 1) % n]));
            if edges.clone().all(|(a, b)| (b - a).perp_dot(p - a) >= 0.0) {
                0.0
            } else {
                edges
                    .map(|(a, b)| segment_distance(p, a, b))
                    .fold(f32::INFINITY, f32::min)
            }
        }
    }
}

/// The least-squares line through `(x, y)` samples, evaluated at `x = 0`;
/// their mean if they don't spread along `x`, 0 if there are none.
fn fitted_at_zero(samples: &[Vec2]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let n = samples.len() as f32;
    let mean = samples.iter().copied().sum::<Vec2>() / n;
    let (mut sxx, mut sxy) = (0.0, 0.0);
    for s in samples {
        let d = *s - mean;
        sxx += d.x * d.x;
        sxy += d.x * d.y;
    }
    if sxx < 1e-6 {
        return mean.y;
    }
    mean.y - sxy / sxx * mean.x
}

/// The signed hinge angle from `a` to `b` about `axis`.
fn hinge(a: Vec3, b: Vec3, axis: Vec3) -> f32 {
    a.cross(b).dot(axis).atan2(a.dot(b))
}

/// Measures `baked` on `skeleton`/`rig`, at `metres` per model unit.
pub fn evaluate(baked: &Baked, skeleton: &Skeleton, rig: &Rig, metres: f32) -> Report {
    let basis = rig.basis;
    let up = basis.up;
    let dt = 1.0 / FPS;
    let frame_count = baked.frames.len();
    let bind = skeleton.bind_world_transforms();
    let worlds: Vec<Vec<Mat4>> = baked
        .frames
        .iter()
        .map(|pose| skeleton.world_transforms(pose))
        .collect();
    let at = |frame: usize, joint: usize| worlds[frame][joint].transform_point3(Vec3::ZERO);
    let height = |p: Vec3| (p.dot(up) - rig.ground_y) * metres;
    let flat = |v: Vec3| Vec2::new(v.dot(basis.right), v.dot(basis.forward)) * metres;
    let carried = |frame: usize, point: &ContactPoint| {
        (worlds[frame][point.joint] * bind[point.joint].inverse()).transform_point3(point.bind)
    };

    // --- contact points ----------------------------------------------------
    let feet: Vec<(usize, Vec<ContactPoint>)> = rig
        .legs
        .iter()
        .enumerate()
        .filter_map(|(side, leg)| {
            let leg = (*leg)?;
            let foot = leg.foot?;
            let heel = leg.ankle_bind + basis.forward * leg.heel.x + basis.up * leg.heel.y;
            let ball = leg.ankle_bind + basis.forward * leg.ball.x + basis.up * leg.ball.y;
            let ball_joint = leg.toes.unwrap_or(foot);
            let point = |joint: usize, bind: Vec3| ContactPoint {
                joint,
                bind,
                standing: height(bind),
            };
            Some((side, vec![point(foot, heel), point(ball_joint, ball)]))
        })
        .collect();
    let side_name = |side: usize| if side == 0 { "left" } else { "right" };
    let in_contact = |frame: usize, point: &ContactPoint| {
        height(carried(frame, point)) - point.standing < CONTACT_M
    };
    let hands: Vec<usize> = rig.arms.iter().filter_map(|arm| arm.hand).collect();
    let palm_height = PALM_HEIGHT * rig.leg_length() * metres;

    // Every point touching the floor, per frame, in floor coordinates.
    let support: Vec<Vec<Vec2>> = (0..frame_count)
        .map(|frame| {
            let mut points: Vec<Vec2> = feet
                .iter()
                .flat_map(|(_, points)| points)
                .filter(|p| in_contact(frame, p))
                .map(|p| flat(carried(frame, p)))
                .collect();
            points.extend(
                hands
                    .iter()
                    .map(|&hand| at(frame, hand))
                    .filter(|&p| height(p) < palm_height + CONTACT_M)
                    .map(flat),
            );
            points
        })
        .collect();

    let mut metrics = Metrics::default();
    let mut findings = Vec::new();
    let time = |frame: usize| baked.time(frame);
    let mut report = |check: &'static str,
                      severity: Severity,
                      what: String,
                      values: &[f32],
                      threshold: f32,
                      unit: &'static str,
                      min_seconds: f32| {
        for (from, to, worst) in stretches(values, threshold) {
            if time(to) - time(from) + dt < min_seconds {
                continue;
            }
            findings.push(Finding {
                check,
                severity,
                what: what.clone(),
                from: time(from),
                to: time(to),
                worst,
                unit,
            });
        }
    };

    // --- foot sliding ------------------------------------------------------
    if !feet.is_empty() && frame_count > 1 {
        // Velocity of every point that's been planted for three frames: a
        // foot still settling as it lands (a runner's does) isn't sliding.
        let velocity: Vec<Vec<Option<Vec2>>> = feet
            .iter()
            .flat_map(|(_, points)| points)
            .map(|point| {
                (0..frame_count)
                    .map(|frame| {
                        (frame > 1 && (frame - 2..=frame).all(|f| in_contact(f, point))).then(
                            || (flat(carried(frame, point)) - flat(carried(frame - 1, point))) / dt,
                        )
                    })
                    .collect()
            })
            .collect();
        // The floor's forward speed: a straight line fitted through nearby
        // planted points' forward speeds, so a gait speeding up or slowing
        // down is followed rather than read as slipping.
        let window = (FLOOR_WINDOW_SECONDS * FPS) as usize;
        let floor: Vec<f32> = (0..frame_count)
            .map(|frame| {
                let range = frame.saturating_sub(window)..(frame + window + 1).min(frame_count);
                let samples: Vec<Vec2> = velocity
                    .iter()
                    .flat_map(|v| {
                        range.clone().filter_map(move |f| {
                            v[f].map(|v| Vec2::new(f as f32 - frame as f32, v.y))
                        })
                    })
                    .collect();
                fitted_at_zero(&samples)
            })
            .collect();
        metrics.in_place_ground_speed_m_per_s =
            Some(floor.iter().map(|s| s.abs()).fold(0.0, f32::max));
        let mut worst = 0.0f32;
        for (index, (side, points)) in feet.iter().enumerate() {
            let slides: Vec<f32> = (0..frame_count)
                .map(|frame| {
                    (0..points.len())
                        .filter_map(|p| velocity[index * 2 + p][frame])
                        .map(|v| Vec2::new(v.x, v.y - floor[frame]).length())
                        .fold(0.0, f32::max)
                })
                .collect();
            worst = slides.iter().copied().fold(worst, f32::max);
            let beyond: Vec<f32> = slides
                .iter()
                .zip(&floor)
                .map(|(&slide, floor)| {
                    let limit = SLIDE_M_PER_S + SLIDE_OF_GROUND_SPEED * floor.abs();
                    if slide > limit {
                        slide
                    } else {
                        0.0
                    }
                })
                .collect();
            report(
                "foot_sliding",
                Severity::Warning,
                format!("{} foot slides while planted", side_name(*side)),
                &beyond,
                0.0,
                "m/s",
                0.0,
            );
        }
        metrics.foot_sliding_m_per_s = Some(worst);
    }

    // --- floor penetration -------------------------------------------------
    let poseable: Vec<usize> = skeleton
        .joints
        .iter()
        .enumerate()
        .filter(|(_, joint)| is_poseable(&joint.name))
        .map(|(i, _)| i)
        .collect();
    let mut deepest: Vec<(f32, String)> = vec![(0.0, String::new()); frame_count];
    for (frame, deepest) in deepest.iter_mut().enumerate() {
        for (side, points) in &feet {
            for point in points {
                let depth = point.standing - height(carried(frame, point));
                if depth > deepest.0 {
                    *deepest = (depth, format!("{} foot", side_name(*side)));
                }
            }
        }
        for &joint in &poseable {
            let depth = -height(at(frame, joint));
            if depth > deepest.0 {
                *deepest = (depth, joint_label(&skeleton.joints[joint].name).to_string());
            }
        }
    }
    metrics.floor_penetration_m = deepest.iter().map(|d| d.0).fold(0.0, f32::max);
    let mut sinking: Vec<&str> = deepest
        .iter()
        .filter(|d| d.0 > PENETRATION_M)
        .map(|d| d.1.as_str())
        .collect();
    sinking.sort_unstable();
    sinking.dedup();
    report(
        "floor_penetration",
        Severity::Error,
        format!("sinks into the floor: {}", sinking.join(", ")),
        &deepest.iter().map(|d| d.0).collect::<Vec<_>>(),
        PENETRATION_M,
        "m",
        0.0,
    );

    // --- joints bent backwards ---------------------------------------------
    let down = -up;
    // Which way a healthy knee and elbow bend about the limb's side axis:
    // the shin swings back from the thigh, the forearm forward from the
    // upper arm.
    let knee_sense = hinge(down, rig.swing(-0.5) * down, basis.right).signum();
    let elbow_sense = hinge(down, rig.swing(0.5) * down, basis.right).signum();
    let side_axis = |frame: usize, joint: usize| {
        (worlds[frame][joint] * bind[joint].inverse())
            .transform_vector3(basis.right)
            .normalize_or_zero()
    };
    let mut hinge_check =
        |name: &str, chains: Vec<(usize, [usize; 3])>, sense: f32| -> Option<f32> {
            if chains.is_empty() {
                return None;
            }
            let mut worst = 0.0f32;
            for (side, [root, middle, tip]) in chains {
                let bent_back: Vec<f32> = (0..frame_count)
                    .map(|frame| {
                        let (a, b, c) = (at(frame, root), at(frame, middle), at(frame, tip));
                        let angle = hinge(b - a, c - b, side_axis(frame, root));
                        (-angle * sense).to_degrees().max(0.0)
                    })
                    .collect();
                worst = bent_back.iter().copied().fold(worst, f32::max);
                report(
                    "hyperextension",
                    Severity::Error,
                    format!("{} {name} bends backwards", side_name(side)),
                    &bent_back,
                    HYPEREXTENSION_DEG,
                    "deg",
                    0.0,
                );
            }
            Some(worst)
        };
    let knees: Vec<(usize, [usize; 3])> = rig
        .legs
        .iter()
        .enumerate()
        .filter_map(|(side, leg)| {
            Some((
                side,
                [leg.as_ref()?.hip, leg.as_ref()?.shin, leg.as_ref()?.foot?],
            ))
        })
        .collect();
    metrics.knee_hyperextension_deg = hinge_check("knee", knees, knee_sense);
    let elbows: Vec<(usize, [usize; 3])> = rig
        .arms
        .iter()
        .enumerate()
        .filter_map(|(side, arm)| Some((side, [arm.upper?, arm.fore?, arm.hand?])))
        .collect();
    metrics.elbow_hyperextension_deg = hinge_check("elbow", elbows, elbow_sense);

    // --- balance and time in the air ---------------------------------------
    let mass: Vec<(usize, f32)> = [(rig.pelvis, 0.5), (rig.chest, 0.35), (rig.head, 0.15)]
        .into_iter()
        .filter_map(|(joint, weight)| Some((joint?, weight)))
        .collect();
    if !mass.is_empty() {
        let total: f32 = mass.iter().map(|(_, w)| w).sum();
        let window = (SUPPORT_WINDOW_SECONDS * FPS) as usize;
        let mut excess = vec![0.0f32; frame_count];
        let mut airborne = vec![0.0f32; frame_count];
        for frame in 0..frame_count {
            if support[frame].is_empty() {
                airborne[frame] = 1.0;
                continue;
            }
            let centre = mass
                .iter()
                .map(|&(joint, weight)| flat(at(frame, joint)) * weight)
                .sum::<Vec2>()
                / total;
            let range = frame.saturating_sub(window)..(frame + window + 1).min(frame_count);
            let nearby: Vec<Vec2> = support[range].iter().flatten().copied().collect();
            excess[frame] = distance_outside(&nearby, centre);
        }
        metrics.balance_excess_m = excess.iter().copied().fold(0.0, f32::max);
        // Only count air time between frames, so a single frame isn't 1/30 s.
        metrics.airborne_s = airborne.iter().sum::<f32>() * dt;
        report(
            "balance",
            Severity::Warning,
            "centre of mass outside the feet (and hands) on the floor".into(),
            &excess,
            BALANCE_M,
            "m",
            BALANCE_SECONDS,
        );
        report(
            "airborne",
            Severity::Info,
            "nothing touches the floor".into(),
            &airborne,
            0.5,
            "",
            0.1,
        );
    }

    // --- pops and speed ----------------------------------------------------
    let moved: Vec<f32> = (0..frame_count)
        .map(|frame| {
            if frame == 0 {
                return 0.0;
            }
            poseable
                .iter()
                .map(|&j| at(frame, j).distance(at(frame - 1, j)) * metres)
                .fold(0.0, f32::max)
        })
        .collect();
    metrics.peak_joint_speed_m_per_s = moved.iter().copied().fold(0.0, f32::max) / dt;
    let spikes: Vec<f32> = (0..frame_count)
        .map(|frame| {
            let around = [frame.checked_sub(1), Some(frame + 1)]
                .into_iter()
                .flatten()
                .filter_map(|f| moved.get(f).copied())
                .fold(0.0, f32::max);
            if moved[frame] > POP_M && moved[frame] > 3.0 * around.max(0.002) {
                moved[frame]
            } else {
                0.0
            }
        })
        .collect();
    metrics.pops = spikes.iter().filter(|&&s| s > 0.0).count();
    report(
        "pop",
        Severity::Error,
        "the pose jumps between two frames".into(),
        &spikes,
        0.0,
        "m",
        0.0,
    );

    findings.sort_by(|a, b| b.severity.cmp(&a.severity).then(a.from.total_cmp(&b.from)));
    Report {
        duration: baked.duration,
        frames: frame_count,
        metrics,
        findings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::AnimationClip;
    use crate::exchange::{bake, Source};
    use crate::keyframe::{CustomClip, Keyframe};
    use crate::skinned_mesh::test_characters;
    use glam::Quat;

    /// About 1.75 m tall, like the viewer's default.
    fn metres(rig: &Rig) -> f32 {
        1.75 / (rig.leg_length() * 1.9)
    }

    #[test]
    fn hulls_and_distances() {
        let square = [
            Vec2::new(0.0, 0.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(0.0, 1.0),
            Vec2::new(0.5, 0.5),
        ];
        assert_eq!(convex_hull(&square).len(), 4);
        assert_eq!(distance_outside(&square, Vec2::new(0.5, 0.2)), 0.0);
        assert!((distance_outside(&square, Vec2::new(2.0, 0.5)) - 1.0).abs() < 1e-5);
        let line = [Vec2::new(0.0, 0.0), Vec2::new(2.0, 0.0)];
        assert!((distance_outside(&line, Vec2::new(1.0, 0.5)) - 0.5).abs() < 1e-5);
        assert_eq!(
            stretches(&[0.0, 2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.5], 1.0),
            vec![(1, 3, 3.0), (7, 7, 1.5)]
        );
        // A steadily slowing floor is followed exactly, not averaged.
        let slowing: Vec<Vec2> = (-5..=3)
            .map(|x| Vec2::new(x as f32, 2.0 - 0.5 * x as f32))
            .collect();
        assert!((fitted_at_zero(&slowing) - 2.0).abs() < 1e-5);
        assert_eq!(fitted_at_zero(&[]), 0.0);
    }

    /// The built-in clips are IK-planted: the gaits slide no faster than
    /// the floor runs under them, nothing sinks or bends backwards, and the
    /// gaits report the speed they'd move at with root motion.
    #[test]
    fn built_in_clips_evaluate_clean() {
        for (character, rig) in test_characters() {
            let skeleton = &character.skeleton;
            for clip in AnimationClip::ALL {
                let report = evaluate(
                    &bake(&Source::Builtin(clip), skeleton, &rig),
                    skeleton,
                    &rig,
                    metres(&rig),
                );
                let bad: Vec<&Finding> = report
                    .findings
                    .iter()
                    .filter(|f| {
                        matches!(
                            f.check,
                            "foot_sliding" | "floor_penetration" | "hyperextension" | "pop"
                        )
                    })
                    // Being pushed, the feet slide out in front as the seat
                    // drops: that's the motion, and it's reported as such.
                    .filter(|f| !(clip == AnimationClip::Pushed && f.check == "foot_sliding"))
                    .collect();
                assert!(bad.is_empty(), "{clip:?}: {bad:#?}");
                let speed = report.metrics.in_place_ground_speed_m_per_s.unwrap();
                if matches!(clip, AnimationClip::Walk | AnimationClip::Run) {
                    assert!(speed > 0.5, "{clip:?} ground speed {speed}");
                }
                if clip == AnimationClip::Idle {
                    assert!(speed < 0.05, "idle ground speed {speed}");
                    assert!(
                        report.valid() && report.findings.is_empty(),
                        "{:#?}",
                        report.findings
                    );
                }
            }
        }
    }

    #[test]
    fn a_jump_is_airborne_and_a_push_is_off_balance() {
        for (character, rig) in test_characters() {
            let skeleton = &character.skeleton;
            let run = |clip| {
                evaluate(
                    &bake(&Source::Builtin(clip), skeleton, &rig),
                    skeleton,
                    &rig,
                    metres(&rig),
                )
            };
            let jump = run(AnimationClip::Jump);
            assert!(
                jump.metrics.airborne_s > 0.2,
                "jump air time {}",
                jump.metrics.airborne_s
            );
            // Shoved backwards, the body falls behind its feet before the
            // hands catch it.
            let pushed = run(AnimationClip::Pushed);
            assert!(
                pushed.metrics.balance_excess_m > 0.1,
                "pushed balance excess {}",
                pushed.metrics.balance_excess_m
            );
        }
    }

    /// A hand-keyed clip with the knee bent forward, the pelvis sunk into
    /// the floor, and a one-frame snap: every problem is caught and timed.
    #[test]
    fn broken_keys_are_caught() {
        for (character, rig) in test_characters() {
            let skeleton = &character.skeleton;
            let leg = rig.legs[0].unwrap();
            let mut pose = rig.new_pose();
            let rest = Keyframe::from_pose(0.0, &pose, skeleton, rig.leg_length());
            // Bend the left knee the wrong way: the shin forward.
            crate::editor::turn_joint(
                skeleton,
                &rig,
                &mut pose,
                leg.shin,
                Quat::from_axis_angle(rig.basis.right, rig.swing_sign * 0.6),
            );
            let wrong = Keyframe::from_pose(1.0, &pose, skeleton, rig.leg_length());
            let mut sunk = rig.new_pose();
            sunk[rig.pelvis.unwrap()].translation = -rig.basis.up * rig.leg_length() * 1.2;
            let sunk_key = Keyframe::from_pose(2.0, &sunk, skeleton, rig.leg_length());
            let mut clip = CustomClip::new("Broken".into(), 2.0, false, rest);
            clip.insert_key(wrong);
            clip.insert_key(sunk_key);
            clip.interpolation = crate::keyframe::Interpolation::Linear;
            let report = evaluate(
                &bake(&Source::Custom(&clip), skeleton, &rig),
                skeleton,
                &rig,
                metres(&rig),
            );
            assert!(!report.valid());
            assert!(report.metrics.knee_hyperextension_deg.unwrap() > 20.0);
            assert!(report.metrics.floor_penetration_m > 0.1);
            let knee = report
                .findings
                .iter()
                .find(|f| f.check == "hyperextension")
                .expect("knee finding");
            assert!(knee.what.contains("left knee"), "{}", knee.what);
            assert!(knee.from > 0.0 && knee.to < 2.0, "{knee:?}");

            let json = report.to_json(None);
            assert_eq!(json["valid"], json!(false));
            assert!(json["findings"].as_array().unwrap().len() >= 2);
        }
    }
}
