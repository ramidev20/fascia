use crate::particle::Particle;
use glam::Vec3;

/// A static collision primitive that chain particles are pushed out of.
/// Resolution treats each particle as a sphere of `particle_radius` and
/// simply projects it back to the collider surface — no velocity response
/// beyond what naturally falls out of Verlet integration (the particle's
/// `prev_position` is left alone, which acts like friction against the
/// surface on the next integration step).
pub trait Collider {
    fn resolve(&self, particle: &mut Particle, particle_radius: f32);
}

#[derive(Debug, Clone, Copy)]
pub struct SphereCollider {
    pub center: Vec3,
    pub radius: f32,
}

impl Collider for SphereCollider {
    fn resolve(&self, particle: &mut Particle, particle_radius: f32) {
        if particle.is_fixed() {
            return;
        }
        let min_distance = self.radius + particle_radius;
        let offset = particle.position - self.center;
        let distance = offset.length();
        if distance >= min_distance || distance < 1e-6 {
            return;
        }
        particle.position = self.center + offset / distance * min_distance;
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CapsuleCollider {
    pub point_a: Vec3,
    pub point_b: Vec3,
    pub radius: f32,
}

impl Collider for CapsuleCollider {
    fn resolve(&self, particle: &mut Particle, particle_radius: f32) {
        if particle.is_fixed() {
            return;
        }
        let min_distance = self.radius + particle_radius;
        let segment = self.point_b - self.point_a;
        let segment_length_sq = segment.length_squared();

        let t = if segment_length_sq < 1e-12 {
            0.0
        } else {
            ((particle.position - self.point_a).dot(segment) / segment_length_sq).clamp(0.0, 1.0)
        };
        let closest_point = self.point_a + segment * t;

        let offset = particle.position - closest_point;
        let distance = offset.length();
        if distance >= min_distance || distance < 1e-6 {
            return;
        }
        particle.position = closest_point + offset / distance * min_distance;
    }
}

/// An infinite plane defined by a unit `normal` and `distance` from the
/// origin along that normal (i.e. any point `p` on the plane satisfies
/// `dot(normal, p) == distance`).
#[derive(Debug, Clone, Copy)]
pub struct PlaneCollider {
    pub normal: Vec3,
    pub distance: f32,
}

impl PlaneCollider {
    pub fn new(normal: Vec3, distance: f32) -> Self {
        Self {
            normal: normal.normalize(),
            distance,
        }
    }
}

impl Collider for PlaneCollider {
    fn resolve(&self, particle: &mut Particle, particle_radius: f32) {
        if particle.is_fixed() {
            return;
        }
        let signed_distance = particle.position.dot(self.normal) - self.distance;
        if signed_distance >= particle_radius {
            return;
        }
        particle.position += self.normal * (particle_radius - signed_distance);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sphere_collider_pushes_particle_to_surface() {
        let collider = SphereCollider {
            center: Vec3::ZERO,
            radius: 1.0,
        };
        let mut p = Particle::new(Vec3::new(0.5, 0.0, 0.0), 1.0);
        collider.resolve(&mut p, 0.0);
        assert!((p.position.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn sphere_collider_ignores_particle_outside_radius() {
        let collider = SphereCollider {
            center: Vec3::ZERO,
            radius: 1.0,
        };
        let mut p = Particle::new(Vec3::new(5.0, 0.0, 0.0), 1.0);
        collider.resolve(&mut p, 0.0);
        assert_eq!(p.position, Vec3::new(5.0, 0.0, 0.0));
    }

    #[test]
    fn capsule_collider_pushes_particle_off_the_segment() {
        let collider = CapsuleCollider {
            point_a: Vec3::new(0.0, -1.0, 0.0),
            point_b: Vec3::new(0.0, 1.0, 0.0),
            radius: 0.5,
        };
        let mut p = Particle::new(Vec3::new(0.1, 0.0, 0.0), 1.0);
        collider.resolve(&mut p, 0.0);
        let closest = Vec3::new(0.0, 0.0, 0.0);
        assert!(((p.position - closest).length() - 0.5).abs() < 1e-5);
    }

    #[test]
    fn capsule_collider_clamps_to_segment_endpoints() {
        let collider = CapsuleCollider {
            point_a: Vec3::new(0.0, -1.0, 0.0),
            point_b: Vec3::new(0.0, 1.0, 0.0),
            radius: 0.5,
        };
        let mut p = Particle::new(Vec3::new(0.1, 1.2, 0.0), 1.0);
        collider.resolve(&mut p, 0.0);
        let distance_from_top = (p.position - Vec3::new(0.0, 1.0, 0.0)).length();
        assert!((distance_from_top - 0.5).abs() < 1e-5);
    }

    #[test]
    fn plane_collider_pushes_particle_above_surface() {
        let collider = PlaneCollider::new(Vec3::Y, 0.0);
        let mut p = Particle::new(Vec3::new(0.0, -0.5, 0.0), 1.0);
        collider.resolve(&mut p, 0.0);
        assert!(p.position.y >= -1e-5);
    }
}
