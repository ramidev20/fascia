use crate::particle::Particle;
use glam::Vec3;

/// The rate `damping` is expressed against: a `damping` of 0.98 means "98%
/// of velocity survives one 1/60 s frame", whatever the actual timestep is.
pub const DAMPING_REFERENCE_RATE: f32 = 60.0;

/// Advances a single particle by one Verlet integration step.
///
/// `damping` bleeds off energy so chains settle instead of oscillating
/// forever (1.0 = no damping, 0.0 = freeze in place). It's specified per
/// [`DAMPING_REFERENCE_RATE`] frame and converted to an exponential decay
/// over `dt`, so halving the timestep (or doubling the substep count)
/// leaves the settling behaviour unchanged — multiplying by `damping` once
/// per step, as naive Verlet does, silently damps twice as hard when you
/// substep twice as often.
///
/// Fixed particles are left in place (their `prev_position` is snapped to
/// `position` so they don't accumulate a phantom velocity if they were
/// externally moved between steps).
pub fn verlet_integrate(particle: &mut Particle, acceleration: Vec3, dt: f32, damping: f32) {
    if particle.is_fixed() {
        particle.prev_position = particle.position;
        return;
    }

    let retained = damping.clamp(0.0, 1.0).powf(dt * DAMPING_REFERENCE_RATE);
    let velocity = (particle.position - particle.prev_position) * retained;
    let next_position = particle.position + velocity + acceleration * dt * dt;

    particle.prev_position = particle.position;
    particle.position = next_position;
}

/// Integrates every particle in a slice with the same acceleration.
pub fn verlet_integrate_all(particles: &mut [Particle], acceleration: Vec3, dt: f32, damping: f32) {
    for particle in particles.iter_mut() {
        verlet_integrate(particle, acceleration, dt, damping);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_particle_does_not_move_under_gravity() {
        let start = Vec3::new(1.0, 2.0, 3.0);
        let mut p = Particle::new_fixed(start);
        verlet_integrate(&mut p, Vec3::new(0.0, -9.8, 0.0), 1.0 / 60.0, 0.98);
        assert_eq!(p.position, start);
        assert_eq!(p.prev_position, start);
    }

    #[test]
    fn free_particle_falls_under_gravity() {
        let mut p = Particle::new(Vec3::ZERO, 1.0);
        let gravity = Vec3::new(0.0, -9.8, 0.0);
        let dt = 1.0 / 60.0;
        verlet_integrate(&mut p, gravity, dt, 1.0);
        assert!(p.position.y < 0.0, "particle should fall under gravity");
        assert_eq!(p.position.x, 0.0);
        assert_eq!(p.position.z, 0.0);
    }

    #[test]
    fn damping_bleeds_off_existing_velocity() {
        // Simulate an existing upward velocity by offsetting prev_position.
        let mut p = Particle::new(Vec3::ZERO, 1.0);
        p.prev_position = Vec3::new(0.0, -1.0, 0.0); // was moving +Y
        verlet_integrate(&mut p, Vec3::ZERO, 1.0 / 60.0, 0.5);
        // With no acceleration and damping 0.5, displacement should be half
        // of the prior step's displacement.
        assert!((p.position.y - 0.5).abs() < 1e-6);
    }
}
