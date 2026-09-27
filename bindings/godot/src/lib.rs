//! GDExtension binding exposing `fascia-core` chains as a Godot 4 node.
//!
//! This is intentionally a thin adapter: all simulation logic lives in
//! `fascia-core`, this crate only converts to/from Godot types and drives
//! the chain from `_physics_process` so the same solver can later back a
//! Unity/Unreal binding without duplicating any physics code.

use fascia_core::{Chain, ChainParams, Vec3 as FVec3};
use godot::prelude::*;

struct FasciaExtension;

#[gdextension]
unsafe impl ExtensionLibrary for FasciaExtension {}

/// A single jiggling bone chain (hair strand, tail, cape edge, ...).
///
/// Attach as a child of the bone/socket that should act as the chain's
/// root; the node follows its own global position each frame as the
/// pinned root, and [`FasciaChain::get_particle_position`] exposes every
/// simulated link's world position so a `Skeleton3D`/mesh can be driven
/// from GDScript.
#[derive(GodotClass)]
#[class(base=Node3D, init)]
struct FasciaChain {
    base: Base<Node3D>,

    /// Number of simulated links beyond the pinned root.
    #[export]
    #[init(val = 4)]
    link_count: i32,

    /// Rest-pose distance between consecutive links, in the chain's local
    /// down direction (-Y). Rebuild the chain after changing this.
    #[export]
    #[init(val = 0.15)]
    link_spacing: f32,

    /// 0..1, how strongly the chain is pulled back toward its rest pose.
    #[export]
    #[init(val = 0.5)]
    stiffness: f32,

    /// 0..1 velocity retained per frame.
    #[export]
    #[init(val = 0.98)]
    damping: f32,

    #[export]
    #[init(val = Vector3::new(0.0, -9.8, 0.0))]
    gravity: Vector3,

    /// Constant external force (e.g. wind), in world space.
    #[export]
    wind: Vector3,

    #[export]
    #[init(val = 45.0)]
    max_angle_degrees: f32,

    #[export]
    #[init(val = 4)]
    solver_iterations: i32,

    /// Physics substeps per frame. Raising this is the most effective way
    /// to keep a chain stable under fast motion; with XPBD the link
    /// stiffness stays the same either way.
    #[export]
    #[init(val = 1)]
    substeps: i32,

    #[export]
    collision_radius: f32,

    chain: Option<Chain>,
}

#[godot_api]
impl INode3D for FasciaChain {
    fn ready(&mut self) {
        self.rebuild_chain();
    }

    fn physics_process(&mut self, delta: f64) {
        let root_position = self.base().get_global_position();
        let wind = self.wind;
        let Some(chain) = self.chain.as_mut() else {
            return;
        };
        chain.set_root_position(to_fascia(root_position));
        chain.params.external_force = to_fascia(wind);
        chain.step(delta as f32, &[]);
    }
}

#[godot_api]
impl FasciaChain {
    /// Rebuilds the chain from the current exported parameters. Call this
    /// from the editor or GDScript after changing `link_count` or
    /// `link_spacing` at runtime.
    #[func]
    fn rebuild_chain(&mut self) {
        let root = self.base().get_global_position();
        let link_count = self.link_count.max(1);
        let rest_positions: Vec<FVec3> = (0..=link_count)
            .map(|i| to_fascia(root) - FVec3::new(0.0, i as f32 * self.link_spacing, 0.0))
            .collect();

        let params = ChainParams {
            stiffness: self.stiffness,
            damping: self.damping,
            gravity: to_fascia(self.gravity),
            external_force: to_fascia(self.wind),
            max_angle: self.max_angle_degrees.to_radians(),
            solver_iterations: self.solver_iterations.max(1) as usize,
            substeps: self.substeps.max(1) as usize,
            collision_radius: self.collision_radius,
        };

        self.chain = Some(Chain::from_rest_positions(&rest_positions, 1.0, params));
    }

    /// World-space position of link `index` (0 = pinned root).
    #[func]
    fn get_particle_position(&self, index: i32) -> Vector3 {
        match self
            .chain
            .as_ref()
            .and_then(|c| c.particles.get(index as usize))
        {
            Some(particle) => to_godot(particle.position),
            None => Vector3::ZERO,
        }
    }

    #[func]
    fn get_particle_count(&self) -> i32 {
        self.chain.as_ref().map_or(0, |c| c.particles.len() as i32)
    }
}

fn to_fascia(v: Vector3) -> FVec3 {
    FVec3::new(v.x, v.y, v.z)
}

fn to_godot(v: FVec3) -> Vector3 {
    Vector3::new(v.x, v.y, v.z)
}
