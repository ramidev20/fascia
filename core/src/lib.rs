//! Engine-agnostic particle/constraint simulation core for Fascia.
//!
//! The same building blocks — [`Particle`], Verlet integration, and PBD
//! [`Constraint`]s — drive both a 1D bone chain today (hair, tails, capes)
//! and, later, a 2D particle grid for full cloth, without a rewrite.

pub mod chain;
pub mod colliders;
pub mod constraints;
pub mod integrator;
pub mod particle;

pub use chain::{Chain, ChainParams};
pub use colliders::{CapsuleCollider, Collider, PlaneCollider, SphereCollider};
pub use constraints::{AngularConstraint, Constraint, DistanceConstraint};
pub use integrator::{verlet_integrate, verlet_integrate_all};
pub use particle::Particle;

pub use glam::Vec3;
