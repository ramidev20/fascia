use glam::{Mat4, Vec3};

/// An orbit camera around `target`: orbit, pan and zoom (driven from
/// `viewport.rs`). Deliberately minimal — the editor looks at one
/// character, not a full scene.
pub struct Camera {
    pub target: Vec3,
    pub distance: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub aspect: f32,
    fov_y_radians: f32,
    near: f32,
    far: f32,
}

impl Camera {
    pub fn new(target: Vec3, distance: f32) -> Self {
        Self {
            target,
            distance,
            yaw: 0.6,
            pitch: 0.35,
            aspect: 1.0,
            fov_y_radians: 45f32.to_radians(),
            near: 0.05,
            far: 100.0,
        }
    }

    pub fn orbit(&mut self, delta_yaw: f32, delta_pitch: f32) {
        const PITCH_LIMIT: f32 = std::f32::consts::FRAC_PI_2 - 0.01;
        self.yaw += delta_yaw;
        self.pitch = (self.pitch + delta_pitch).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    }

    pub fn zoom(&mut self, delta: f32) {
        self.distance = (self.distance - delta).clamp(0.2, 50.0);
    }

    /// Slides the view sideways/up by a fraction of the view height, so a
    /// drag pans the same on-screen distance at any zoom.
    pub fn pan(&mut self, right: f32, up: f32) {
        let forward = (self.target - self.eye()).normalize_or(Vec3::NEG_Z);
        let right_axis = forward.cross(Vec3::Y).normalize_or(Vec3::X);
        let up_axis = right_axis.cross(forward);
        let span = 2.0 * self.distance * (self.fov_y_radians * 0.5).tan();
        self.target += (right_axis * right + up_axis * up) * span;
    }

    pub fn fov_y(&self) -> f32 {
        self.fov_y_radians
    }

    pub fn eye(&self) -> Vec3 {
        let x = self.distance * self.pitch.cos() * self.yaw.sin();
        let y = self.distance * self.pitch.sin();
        let z = self.distance * self.pitch.cos() * self.yaw.cos();
        self.target + Vec3::new(x, y, z)
    }

    /// Combined view-projection matrix, using wgpu's 0..1 clip-space depth
    /// convention (glam's non-`_gl` perspective constructor).
    pub fn view_projection(&self) -> Mat4 {
        let view = glam::camera::rh::view::look_at_mat4(self.eye(), self.target, Vec3::Y);
        let projection = glam::camera::rh::proj::directx::perspective(
            self.fov_y_radians,
            self.aspect.max(0.01),
            self.near,
            self.far,
        );
        projection * view
    }
}
