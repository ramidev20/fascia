use crate::particle::Particle;
use glam::Vec3;

/// A single position-based constraint that can nudge particle positions
/// toward satisfying itself. Constraints are solved iteratively and don't
/// need to be satisfied in one pass — that's what makes the solver stable
/// and cheap.
///
/// `lambda` is the constraint's accumulated Lagrange multiplier for the
/// current substep (XPBD); the caller owns it and resets it to zero at the
/// start of each substep. Purely kinematic constraints that clamp a pose
/// rather than model a force (see [`AngularConstraint`]) ignore it.
pub trait Constraint {
    fn solve(&self, particles: &mut [Particle], lambda: &mut f32, dt: f32);
}

/// Keeps two particles a fixed distance apart, distributing the correction
/// by inverse mass (pinned particles with `inverse_mass == 0` don't move).
///
/// Solved with XPBD (Macklin et al. 2016) rather than classic PBD: the link's
/// springiness is given as a physical *compliance* (metres per newton, the
/// inverse of stiffness) and the accumulated multiplier is regularised by
/// `compliance / dt²`. The practical difference is that the resulting
/// stiffness is real and reproducible — classic PBD's 0..1 stiffness silently
/// gets stiffer with more solver iterations and changes meaning with the
/// timestep, so the same number behaves differently on different hardware.
///
/// This is the only constraint needed to keep a chain (or, later, a cloth
/// grid) from stretching or collapsing.
#[derive(Debug, Clone, Copy)]
pub struct DistanceConstraint {
    pub particle_a: usize,
    pub particle_b: usize,
    pub rest_length: f32,
    /// Inverse stiffness, in metres per newton. `0.0` is perfectly rigid;
    /// larger values give a softer, springier link.
    pub compliance: f32,
}

impl DistanceConstraint {
    /// Creates a rigid link. Use [`Self::with_compliance`] for a springy one.
    pub fn new(particle_a: usize, particle_b: usize, rest_length: f32) -> Self {
        Self {
            particle_a,
            particle_b,
            rest_length,
            compliance: 0.0,
        }
    }

    pub fn with_compliance(mut self, compliance: f32) -> Self {
        self.compliance = compliance.max(0.0);
        self
    }
}

impl Constraint for DistanceConstraint {
    fn solve(&self, particles: &mut [Particle], lambda: &mut f32, dt: f32) {
        let (a, b) = index_two_mut(particles, self.particle_a, self.particle_b);

        let inverse_mass_sum = a.inverse_mass + b.inverse_mass;
        if inverse_mass_sum <= 0.0 {
            return; // both particles pinned; nothing can move
        }

        let delta = b.position - a.position;
        let current_length = delta.length();
        if current_length < 1e-6 {
            return; // coincident particles; direction is undefined
        }
        let direction = delta / current_length;

        // C(x) = |b - a| - rest_length, with unit gradients along `direction`.
        let error = current_length - self.rest_length;
        // α̃ = compliance / dt²  — the regularisation that makes the
        // resulting stiffness independent of substep count and timestep.
        let alpha = if dt > 0.0 {
            self.compliance / (dt * dt)
        } else {
            0.0
        };
        let delta_lambda = (-error - alpha * *lambda) / (inverse_mass_sum + alpha);
        *lambda += delta_lambda;

        let impulse = direction * delta_lambda;
        a.position -= impulse * a.inverse_mass;
        b.position += impulse * b.inverse_mass;
    }
}

/// Pulls a child particle back toward its animated rest-pose direction
/// relative to its parent, within `max_angle` radians of bend. This is what
/// gives a chain "stiffness" beyond pure distance-keeping: without it a
/// distance-constrained chain behaves like a limp rope.
///
/// `rest_direction` is the parent-to-child direction in the chain's rest
/// pose (i.e. the animated bone direction with no secondary motion
/// applied), and should be updated by the caller each frame if the
/// underlying skeleton animates.
#[derive(Debug, Clone, Copy)]
pub struct AngularConstraint {
    pub parent: usize,
    pub child: usize,
    pub rest_direction: Vec3,
    /// 0..=1. How strongly the child is pulled back toward `rest_direction`
    /// each iteration; 0 = free hinge, 1 = fully rigid.
    pub stiffness: f32,
    /// Maximum allowed angle (radians) between the current parent->child
    /// direction and `rest_direction`, enforced before stiffness blending.
    pub max_angle: f32,
}

impl AngularConstraint {
    pub fn new(
        parent: usize,
        child: usize,
        rest_direction: Vec3,
        stiffness: f32,
        max_angle: f32,
    ) -> Self {
        Self {
            parent,
            child,
            rest_direction: rest_direction.normalize_or_zero(),
            stiffness,
            max_angle,
        }
    }
}

impl Constraint for AngularConstraint {
    /// Kinematic: this clamps the pose directly rather than modelling a
    /// force, so there's no multiplier to accumulate and no timestep term.
    fn solve(&self, particles: &mut [Particle], _lambda: &mut f32, _dt: f32) {
        if particles[self.child].is_fixed() {
            return;
        }

        let parent_position = particles[self.parent].position;
        let current = particles[self.child].position - parent_position;
        let current_length = current.length();
        if current_length < 1e-6 || self.rest_direction == Vec3::ZERO {
            return;
        }
        let current_direction = current / current_length;

        let clamped_direction = clamp_angle(current_direction, self.rest_direction, self.max_angle);
        let target_direction = slerp_unit(clamped_direction, self.rest_direction, self.stiffness);

        particles[self.child].position = parent_position + target_direction * current_length;
    }
}

/// Clamps `direction` so it is at most `max_angle` radians away from
/// `reference`, sliding it along the shortest arc back toward `reference`
/// if it exceeds the limit.
fn clamp_angle(direction: Vec3, reference: Vec3, max_angle: f32) -> Vec3 {
    let cos_angle = direction.dot(reference).clamp(-1.0, 1.0);
    let angle = cos_angle.acos();
    if angle <= max_angle || angle < 1e-6 {
        return direction;
    }
    let t = max_angle / angle;
    slerp_unit(reference, direction, t)
}

/// Spherical interpolation between two unit vectors. Falls back to linear
/// interpolation (then re-normalizes) when they're nearly parallel, where
/// slerp's angle-based weights become numerically unstable.
fn slerp_unit(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    let dot = a.dot(b).clamp(-1.0, 1.0);
    let theta = dot.acos();
    if theta < 1e-6 {
        return a.lerp(b, t).normalize_or_zero();
    }
    let sin_theta = theta.sin();
    let w_a = ((1.0 - t) * theta).sin() / sin_theta;
    let w_b = (t * theta).sin() / sin_theta;
    (a * w_a + b * w_b).normalize_or_zero()
}

/// Safe mutable access to two distinct elements of a slice, needed because
/// the borrow checker can't otherwise see that `particle_a != particle_b`.
pub(crate) fn index_two_mut<T>(slice: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    assert_ne!(a, b, "cannot borrow the same particle twice");
    if a < b {
        let (left, right) = slice.split_at_mut(b);
        (&mut left[a], &mut right[0])
    } else {
        let (left, right) = slice.split_at_mut(a);
        (&mut right[0], &mut left[b])
    }
}

/// Runs one solver pass (a fixed number of iterations) over the given
/// constraints. Iterating the whole constraint set multiple times (rather
/// than once) is what lets a chain of several links converge on a
/// mutually-consistent solution instead of only ever satisfying the last
/// constraint solved.
///
/// Multipliers are zeroed on entry, so one call corresponds to one XPBD
/// substep — see [`crate::Chain::step`] for the substepping loop.
pub fn solve_constraints(
    constraints: &[Box<dyn Constraint>],
    particles: &mut [Particle],
    iterations: usize,
    dt: f32,
) {
    let mut lambdas = vec![0.0; constraints.len()];
    for _ in 0..iterations {
        for (constraint, lambda) in constraints.iter().zip(&mut lambdas) {
            constraint.solve(particles, lambda, dt);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A representative 60 Hz timestep for the constraint tests.
    const DT: f32 = 1.0 / 60.0;

    #[test]
    fn distance_constraint_pulls_stretched_particle_back() {
        let mut particles = vec![
            Particle::new_fixed(Vec3::ZERO),
            Particle::new(Vec3::new(3.0, 0.0, 0.0), 1.0),
        ];
        let constraint = DistanceConstraint::new(0, 1, 1.0);
        for _ in 0..30 {
            constraint.solve(&mut particles, &mut 0.0, DT);
        }
        let length = (particles[1].position - particles[0].position).length();
        assert!(
            (length - 1.0).abs() < 1e-3,
            "expected length ~1.0, got {length}"
        );
    }

    #[test]
    fn distance_constraint_pushes_compressed_particle_out() {
        let mut particles = vec![
            Particle::new_fixed(Vec3::ZERO),
            Particle::new(Vec3::new(0.2, 0.0, 0.0), 1.0),
        ];
        let constraint = DistanceConstraint::new(0, 1, 1.0);
        for _ in 0..30 {
            constraint.solve(&mut particles, &mut 0.0, DT);
        }
        let length = (particles[1].position - particles[0].position).length();
        assert!(
            (length - 1.0).abs() < 1e-3,
            "expected length ~1.0, got {length}"
        );
    }

    #[test]
    fn distance_constraint_never_moves_pinned_particle() {
        let mut particles = vec![
            Particle::new_fixed(Vec3::ZERO),
            Particle::new(Vec3::new(5.0, 0.0, 0.0), 1.0),
        ];
        let constraint = DistanceConstraint::new(0, 1, 1.0);
        constraint.solve(&mut particles, &mut 0.0, DT);
        assert_eq!(particles[0].position, Vec3::ZERO);
    }

    #[test]
    fn angular_constraint_clamps_to_max_angle() {
        let mut particles = vec![
            Particle::new_fixed(Vec3::ZERO),
            Particle::new(Vec3::new(0.0, 1.0, 1.0).normalize(), 1.0), // ~45 degrees off +Y
        ];
        let constraint = AngularConstraint::new(0, 1, Vec3::Y, 1.0, 0.0);
        constraint.solve(&mut particles, &mut 0.0, DT);
        let direction = particles[1].position.normalize();
        let angle = direction.dot(Vec3::Y).clamp(-1.0, 1.0).acos();
        assert!(
            angle < 1e-3,
            "expected fully clamped to rest direction, angle = {angle}"
        );
    }

    #[test]
    fn angular_constraint_allows_motion_within_max_angle() {
        let bent = (Vec3::Y + Vec3::X * 0.05).normalize();
        let mut particles = vec![Particle::new_fixed(Vec3::ZERO), Particle::new(bent, 1.0)];
        let constraint = AngularConstraint::new(0, 1, Vec3::Y, 0.0, 1.0); // no stiffness, generous max angle
        constraint.solve(&mut particles, &mut 0.0, DT);
        assert!((particles[1].position - bent).length() < 1e-5);
    }
}
