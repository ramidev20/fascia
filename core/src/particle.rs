use glam::Vec3;

/// A single simulated point mass, integrated with Verlet integration.
///
/// Particles don't store velocity directly — it's implicit in the
/// difference between `position` and `prev_position`, which is what makes
/// Verlet integration unconditionally stable for the stiff constraints PBD
/// solvers apply on top of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Particle {
    pub position: Vec3,
    pub prev_position: Vec3,
    /// 1/mass. Zero means the particle is pinned (infinite mass) and is
    /// never moved by integration or constraint solving.
    pub inverse_mass: f32,
}

impl Particle {
    /// Creates a free particle at rest (zero initial velocity).
    pub fn new(position: Vec3, mass: f32) -> Self {
        assert!(
            mass > 0.0,
            "mass must be positive; use new_fixed for pinned particles"
        );
        Self {
            position,
            prev_position: position,
            inverse_mass: 1.0 / mass,
        }
    }

    /// Creates a pinned particle (e.g. the root of a bone chain attached to
    /// the animated skeleton) that ignores forces and constraint corrections.
    pub fn new_fixed(position: Vec3) -> Self {
        Self {
            position,
            prev_position: position,
            inverse_mass: 0.0,
        }
    }

    pub fn is_fixed(&self) -> bool {
        self.inverse_mass == 0.0
    }

    /// Current implicit velocity, derived from position history. Only
    /// meaningful once at least one integration step has run at a known dt.
    pub fn velocity(&self, dt: f32) -> Vec3 {
        if dt <= 0.0 {
            return Vec3::ZERO;
        }
        (self.position - self.prev_position) / dt
    }

    /// Directly moves a pinned particle, e.g. to follow the animated
    /// skeleton bone it's attached to. `prev_position` is snapped along so
    /// the particle carries no artificial velocity from the teleport.
    pub fn set_fixed_position(&mut self, position: Vec3) {
        self.position = position;
        self.prev_position = position;
    }
}
