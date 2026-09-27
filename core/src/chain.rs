use crate::colliders::Collider;
use crate::constraints::{AngularConstraint, Constraint, DistanceConstraint};
use crate::integrator::verlet_integrate;
use crate::particle::Particle;
use glam::Vec3;

/// Per-chain tunable parameters exposed to the game/engine side (e.g. as
/// inspector fields in Godot).
#[derive(Debug, Clone, Copy)]
pub struct ChainParams {
    /// Blend factor (0..=1) the angular constraint pulls the chain back
    /// toward its animated rest pose with, each solver iteration.
    pub stiffness: f32,
    /// Velocity retained each frame (0..=1). Lower values settle faster but
    /// look less lively.
    pub damping: f32,
    pub gravity: Vec3,
    /// Additional constant force (e.g. wind), applied like gravity.
    pub external_force: Vec3,
    /// Maximum bend, in radians, a link may deviate from its rest-pose
    /// direction relative to its parent.
    pub max_angle: f32,
    /// Number of solver passes per substep. 2-4 is typically enough for
    /// short hair/tail chains.
    pub solver_iterations: usize,
    /// Number of substeps per frame. Substepping converges far faster than
    /// adding solver iterations at the same cost (Macklin et al.), and with
    /// XPBD the resulting stiffness stays the same either way — so this is
    /// the knob to turn for accuracy under fast motion.
    pub substeps: usize,
    /// Collision radius used for every particle in the chain.
    pub collision_radius: f32,
}

impl Default for ChainParams {
    fn default() -> Self {
        Self {
            stiffness: 0.5,
            damping: 0.98,
            gravity: Vec3::new(0.0, -9.8, 0.0),
            external_force: Vec3::ZERO,
            max_angle: std::f32::consts::FRAC_PI_4,
            solver_iterations: 4,
            substeps: 1,
            collision_radius: 0.0,
        }
    }
}

/// A simulated 1D chain of particles representing one bone chain (hair
/// strand, tail, cape edge, etc). The root particle is pinned and expected
/// to be driven every frame from the animated skeleton via
/// [`Chain::set_root_position`]; every other particle is free and settles
/// under gravity/wind/collision subject to the distance and angular
/// constraints linking it back to its parent.
pub struct Chain {
    pub particles: Vec<Particle>,
    pub distance_constraints: Vec<DistanceConstraint>,
    pub angular_constraints: Vec<AngularConstraint>,
    pub params: ChainParams,
    /// XPBD Lagrange multipliers, one per distance constraint, reset at the
    /// start of every substep.
    distance_lambdas: Vec<f32>,
}

impl Chain {
    /// Builds a chain from a list of rest-pose positions (root first, in
    /// world/model space). The root is pinned; every subsequent particle
    /// gets a distance constraint to its parent (rest length = the gap
    /// between the two rest positions) and an angular constraint keeping
    /// its direction from that parent close to its rest-pose direction.
    pub fn from_rest_positions(rest_positions: &[Vec3], mass: f32, params: ChainParams) -> Self {
        assert!(
            rest_positions.len() >= 2,
            "a chain needs at least a root and one link"
        );

        let mut particles = Vec::with_capacity(rest_positions.len());
        particles.push(Particle::new_fixed(rest_positions[0]));
        for &position in &rest_positions[1..] {
            particles.push(Particle::new(position, mass));
        }

        let mut distance_constraints = Vec::with_capacity(rest_positions.len() - 1);
        for i in 0..rest_positions.len() - 1 {
            let rest_length = (rest_positions[i + 1] - rest_positions[i]).length();
            // Bone links are inextensible: zero compliance.
            distance_constraints.push(DistanceConstraint::new(i, i + 1, rest_length));
        }

        let mut angular_constraints = Vec::with_capacity(rest_positions.len() - 1);
        for i in 0..rest_positions.len() - 1 {
            let rest_direction = rest_positions[i + 1] - rest_positions[i];
            angular_constraints.push(AngularConstraint::new(
                i,
                i + 1,
                rest_direction,
                params.stiffness,
                params.max_angle,
            ));
        }

        Self {
            distance_lambdas: vec![0.0; distance_constraints.len()],
            particles,
            distance_constraints,
            angular_constraints,
            params,
        }
    }

    /// Moves the pinned root particle to follow the animated skeleton,
    /// without imparting an artificial velocity spike.
    pub fn set_root_position(&mut self, position: Vec3) {
        self.particles[0].set_fixed_position(position);
    }

    /// Advances the simulation by one frame, as `substeps` XPBD substeps.
    ///
    /// Each substep:
    /// 1. Verlet-integrates every free particle under gravity + external force.
    /// 2. Zeroes the constraint multipliers, then runs `solver_iterations`
    ///    passes of the distance and angular constraints.
    /// 3. Resolves any provided colliders after each pass.
    ///
    /// Splitting the frame into substeps (rather than only adding iterations)
    /// is what keeps a fast-moving anchor from stretching the chain: each
    /// substep re-integrates with a smaller `dt`, so the solver never has to
    /// recover from a large single-frame displacement.
    pub fn step(&mut self, dt: f32, colliders: &[&dyn Collider]) {
        let substeps = self.params.substeps.max(1);
        let substep_dt = dt / substeps as f32;
        let acceleration = self.params.gravity + self.params.external_force;

        self.distance_lambdas
            .resize(self.distance_constraints.len(), 0.0);

        for _ in 0..substeps {
            for particle in self.particles.iter_mut() {
                verlet_integrate(particle, acceleration, substep_dt, self.params.damping);
            }

            // Multipliers are per-substep state; they accumulate across this
            // substep's iterations and start fresh on the next one.
            self.distance_lambdas.fill(0.0);
            let mut angular_lambda = 0.0;

            for _ in 0..self.params.solver_iterations {
                for (constraint, lambda) in self
                    .distance_constraints
                    .iter()
                    .zip(self.distance_lambdas.iter_mut())
                {
                    constraint.solve(&mut self.particles, lambda, substep_dt);
                }
                for constraint in &self.angular_constraints {
                    constraint.solve(&mut self.particles, &mut angular_lambda, substep_dt);
                }
                for particle in self.particles.iter_mut() {
                    for collider in colliders {
                        collider.resolve(particle, self.params.collision_radius);
                    }
                }
            }
        }
    }

    pub fn tip_position(&self) -> Vec3 {
        self.particles
            .last()
            .expect("chain always has at least 2 particles")
            .position
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn straight_rest_positions(count: usize, spacing: f32) -> Vec<Vec3> {
        (0..count)
            .map(|i| Vec3::new(0.0, -(i as f32) * spacing, 0.0))
            .collect()
    }

    #[test]
    fn chain_does_not_stretch_under_gravity() {
        let rest = straight_rest_positions(5, 0.2);
        let mut chain = Chain::from_rest_positions(&rest, 1.0, ChainParams::default());

        for _ in 0..600 {
            chain.step(1.0 / 60.0, &[]);
        }

        for constraint in &chain.distance_constraints {
            let a = chain.particles[constraint.particle_a].position;
            let b = chain.particles[constraint.particle_b].position;
            let length = (b - a).length();
            assert!(
                (length - constraint.rest_length).abs() < 0.02,
                "segment stretched: expected ~{}, got {length}",
                constraint.rest_length
            );
        }
    }

    #[test]
    fn chain_positions_stay_finite_and_bounded() {
        let rest = straight_rest_positions(6, 0.15);
        let total_length: f32 = 0.15 * 5.0;
        let mut chain = Chain::from_rest_positions(&rest, 1.0, ChainParams::default());

        for _ in 0..1000 {
            chain.step(1.0 / 60.0, &[]);
            for particle in &chain.particles {
                assert!(
                    particle.position.is_finite(),
                    "particle position exploded to non-finite"
                );
                let distance_from_root = (particle.position - chain.particles[0].position).length();
                assert!(
                    distance_from_root <= total_length * 1.5,
                    "particle flew out to distance {distance_from_root}, chain should stay bounded"
                );
            }
        }
    }

    #[test]
    fn chain_settles_to_low_velocity_under_constant_gravity() {
        let rest = straight_rest_positions(4, 0.2);
        let mut chain = Chain::from_rest_positions(&rest, 1.0, ChainParams::default());

        for _ in 0..600 {
            chain.step(1.0 / 60.0, &[]);
        }

        let dt = 1.0 / 60.0;
        for particle in &chain.particles {
            let speed = particle.velocity(dt).length();
            assert!(
                speed < 0.05,
                "expected chain to settle, tip speed = {speed}"
            );
        }
    }

    #[test]
    fn chain_recovers_rest_direction_after_external_force_is_removed() {
        let rest = straight_rest_positions(5, 0.2);
        let params = ChainParams {
            gravity: Vec3::ZERO,
            stiffness: 0.02,
            ..ChainParams::default()
        };
        let mut chain = Chain::from_rest_positions(&rest, 1.0, params);

        // Blow the chain sideways.
        chain.params.external_force = Vec3::new(20.0, 0.0, 0.0);
        for _ in 0..90 {
            chain.step(1.0 / 60.0, &[]);
        }
        let displaced_tip = chain.tip_position();
        assert!(
            displaced_tip.x > 0.1,
            "expected the chain to be pushed sideways first"
        );

        // Remove the force and let stiffness pull it back toward rest.
        chain.params.external_force = Vec3::ZERO;
        for _ in 0..300 {
            chain.step(1.0 / 60.0, &[]);
        }

        let recovered_tip = chain.tip_position();
        let rest_tip = rest[rest.len() - 1];
        let recovery_error = (recovered_tip - rest_tip).length();
        let displaced_error = (displaced_tip - rest_tip).length();
        assert!(
            recovery_error < displaced_error * 0.5,
            "expected chain to move back toward rest pose: displaced_error={displaced_error}, recovery_error={recovery_error}"
        );
    }

    #[test]
    fn simulation_is_deterministic_given_the_same_initial_state() {
        let rest = straight_rest_positions(5, 0.2);
        let params = ChainParams::default();

        let mut chain_a = Chain::from_rest_positions(&rest, 1.0, params);
        let mut chain_b = Chain::from_rest_positions(&rest, 1.0, params);

        for step in 0..200 {
            // A little time-varying "wind" so the test also covers a
            // non-constant force, not just static gravity.
            let wind = Vec3::new((step as f32 * 0.1).sin(), 0.0, (step as f32 * 0.07).cos());
            chain_a.params.external_force = wind;
            chain_b.params.external_force = wind;
            chain_a.step(1.0 / 60.0, &[]);
            chain_b.step(1.0 / 60.0, &[]);
        }

        for (a, b) in chain_a.particles.iter().zip(chain_b.particles.iter()) {
            assert_eq!(a.position, b.position, "identical simulations diverged");
            assert_eq!(a.prev_position, b.prev_position);
        }
    }

    /// XPBD's whole point: a link's springiness is a physical property, not
    /// an artifact of how finely the frame is subdivided. A compliant link
    /// should settle to the same extension whether it's solved in one
    /// substep or eight — the classic PBD stiffness parameter does not.
    #[test]
    fn compliance_settles_to_the_same_extension_at_any_substep_count() {
        fn settled_extension(substeps: usize) -> f32 {
            let rest = straight_rest_positions(2, 0.5);
            let params = ChainParams {
                // Disable the angular constraint so only the distance
                // constraint is under test.
                stiffness: 0.0,
                max_angle: std::f32::consts::PI,
                damping: 0.6,
                substeps,
                ..ChainParams::default()
            };
            let mut chain = Chain::from_rest_positions(&rest, 1.0, params);
            chain.distance_constraints[0].compliance = 0.01;

            for _ in 0..2000 {
                chain.step(1.0 / 60.0, &[]);
            }
            (chain.particles[1].position - chain.particles[0].position).length() - 0.5
        }

        let one = settled_extension(1);
        let eight = settled_extension(8);
        // Physical prediction: extension = compliance * mass * gravity.
        let expected = 0.01 * 1.0 * 9.8;
        assert!(
            (one - expected).abs() < expected * 0.1,
            "1 substep settled at {one}, expected ~{expected}"
        );
        assert!(
            (one - eight).abs() < expected * 0.05,
            "substep count changed the stiffness: {one} vs {eight}"
        );
    }

    /// Damping is specified per 60 Hz frame and converted to exponential
    /// decay, so running at a different rate must not change how fast the
    /// motion dies away.
    #[test]
    fn damping_is_independent_of_timestep() {
        fn speed_after_one_second(steps: usize) -> f32 {
            let rest = straight_rest_positions(3, 0.2);
            let params = ChainParams {
                gravity: Vec3::ZERO,
                damping: 0.9,
                ..ChainParams::default()
            };
            let mut chain = Chain::from_rest_positions(&rest, 1.0, params);
            // Kick the chain sideways, then let it damp out.
            chain.params.external_force = Vec3::new(30.0, 0.0, 0.0);
            let dt = 1.0 / steps as f32;
            for _ in 0..steps / 4 {
                chain.step(dt, &[]);
            }
            chain.params.external_force = Vec3::ZERO;
            for _ in 0..steps {
                chain.step(dt, &[]);
            }
            chain.particles[2].velocity(dt).length()
        }

        let at_60 = speed_after_one_second(60);
        let at_240 = speed_after_one_second(240);
        assert!(
            (at_60 - at_240).abs() < 0.05_f32.max(at_60 * 0.25),
            "damping changed with the timestep: {at_60} at 60 Hz vs {at_240} at 240 Hz"
        );
    }

    #[test]
    fn root_follows_animated_skeleton_without_dragging_velocity() {
        let rest = straight_rest_positions(3, 0.2);
        let mut chain = Chain::from_rest_positions(&rest, 1.0, ChainParams::default());
        chain.set_root_position(Vec3::new(5.0, 0.0, 0.0));
        assert_eq!(chain.particles[0].position, Vec3::new(5.0, 0.0, 0.0));
        assert_eq!(chain.particles[0].prev_position, Vec3::new(5.0, 0.0, 0.0));
    }
}
