mod action;
mod animation;
mod camera;
mod gpu;
mod mesh;
mod pose;
mod rig;
mod scene;
mod skeleton;
mod skinned_mesh;
mod ui;

use animation::AnimationState;
use camera::Camera;
use fascia_core::{Chain, ChainParams, PlaneCollider, Vec3};
use glam::Mat4;
use gpu::{CharacterGpu, GpuContext};
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const FIXED_DT: f32 = 1.0 / 60.0;

fn build_chain(ui_state: &ui::UiState) -> Chain {
    let rest_positions: Vec<Vec3> = (0..=ui_state.link_count)
        .map(|i| Vec3::new(0.0, -(i as f32) * ui_state.link_spacing, 0.0))
        .collect();

    let params = ChainParams {
        stiffness: ui_state.stiffness,
        damping: ui_state.damping,
        gravity: Vec3::from(ui_state.gravity),
        external_force: Vec3::from(ui_state.wind),
        max_angle: ui_state.max_angle_degrees.to_radians(),
        solver_iterations: ui_state.solver_iterations,
        substeps: ui_state.substeps,
        collision_radius: ui_state.collision_radius,
    };

    Chain::from_rest_positions(&rest_positions, 1.0, params)
}

struct AppState {
    window: Arc<Window>,
    gpu: GpuContext,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    camera: Camera,
    chain: Chain,
    ui_state: ui::UiState,
    animation: AnimationState,

    last_frame: Instant,
    physics_accumulator: f32,
    /// Hair anchor from the previous frame, so the pinned root can glide to
    /// the new one across the fixed steps instead of jumping once a frame.
    last_anchor: Option<Vec3>,
    /// Particle positions from just before the most recent physics step.
    prev_positions: Vec<Vec3>,
    /// Exponentially smoothed frame time, so the stats panel doesn't flicker.
    smoothed_frame_seconds: f32,
    dragging: bool,
    last_cursor: Option<(f64, f64)>,
}

impl AppState {
    fn new(window: Arc<Window>) -> Self {
        let gpu = pollster::block_on(GpuContext::new(window.clone()));

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            None,
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &gpu.device,
            gpu.config.format,
            egui_wgpu::RendererOptions::default(),
        );

        let ui_state = ui::UiState::default();
        let chain = build_chain(&ui_state);

        let camera_target = Vec3::new(0.0, ui_state.body_height * 0.55, 0.0);
        let camera_distance = ui_state.body_height * 1.8;

        Self {
            window,
            gpu,
            egui_ctx,
            egui_state,
            egui_renderer,
            camera: Camera::new(camera_target, camera_distance),
            chain,
            ui_state,
            animation: AnimationState::default(),
            last_frame: Instant::now(),
            physics_accumulator: 0.0,
            last_anchor: None,
            prev_positions: Vec::new(),
            smoothed_frame_seconds: 1.0 / 60.0,
            dragging: false,
            last_cursor: None,
        }
    }

    fn active_character(&self) -> &CharacterGpu {
        match self.ui_state.character {
            ui::Character::Male => &self.gpu.male,
            ui::Character::Female => &self.gpu.female,
        }
    }

    fn floor_collider(&self) -> Option<PlaneCollider> {
        self.ui_state
            .show_floor_collider
            .then(|| PlaneCollider::new(Vec3::Y, self.ui_state.floor_height))
    }

    /// Runs the chain at a fixed rate regardless of frame rate, gliding the
    /// pinned root from last frame's anchor to this one across the steps
    /// rather than teleporting it once per frame. Returns where the clock
    /// sits between the last two physics states (0..1), for
    /// `render_chain_positions`.
    fn step_physics(&mut self, dt: f32, anchor: Vec3) -> f32 {
        let from = self.last_anchor.replace(anchor).unwrap_or(anchor);
        if self.ui_state.paused {
            self.chain.set_root_position(anchor);
            return 1.0;
        }
        let dt = dt.clamp(1e-6, 0.25);
        // Time owed from earlier frames; each step below ends
        // `simulated - backlog` seconds into this frame.
        let backlog = self.physics_accumulator;
        self.physics_accumulator += dt;
        let floor = self.floor_collider();
        let colliders: Vec<&dyn fascia_core::Collider> = match &floor {
            Some(plane) => vec![plane],
            None => vec![],
        };
        let mut simulated = 0.0;
        while self.physics_accumulator >= FIXED_DT {
            simulated += FIXED_DT;
            let t = ((simulated - backlog) / dt).clamp(0.0, 1.0);
            self.chain.set_root_position(from.lerp(anchor, t));
            self.prev_positions.clear();
            self.prev_positions
                .extend(self.chain.particles.iter().map(|p| p.position));
            self.chain.step(FIXED_DT, &colliders);
            self.physics_accumulator -= FIXED_DT;
        }
        self.physics_accumulator / FIXED_DT
    }

    /// Chain positions to draw this frame. Drawing the raw latest physics
    /// state judders whenever the display rate isn't a multiple of the
    /// physics rate (at 144 Hz, frames alternate between zero and one step),
    /// so blend the last two states by where the clock sits between them.
    /// That trails real time by under a step, so pull the root onto the
    /// head, fading the correction out toward the tip so a resting tip
    /// stays exactly where the solver put it.
    fn render_chain_positions(&self, alpha: f32, anchor: Vec3) -> Vec<Vec3> {
        let current = self.chain.particles.iter().map(|p| p.position);
        let mut positions: Vec<Vec3> = if self.prev_positions.len() == self.chain.particles.len() {
            self.prev_positions
                .iter()
                .zip(current)
                .map(|(prev, now)| prev.lerp(now, alpha))
                .collect()
        } else {
            current.collect()
        };
        if let Some(&root) = positions.first() {
            let shift = anchor - root;
            let count = positions.len() as f32;
            for (i, position) in positions.iter_mut().enumerate() {
                *position += shift * (1.0 - i as f32 / count);
            }
        }
        positions
    }

    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.smoothed_frame_seconds = self.smoothed_frame_seconds * 0.9 + dt.clamp(0.0, 0.25) * 0.1;

        let stats = ui::Stats {
            fps: 1.0 / self.smoothed_frame_seconds.max(1e-4),
            frame_ms: self.smoothed_frame_seconds * 1000.0,
            joints: self.active_character().skeleton.joints.len(),
            particles: self.chain.particles.len(),
            solver_iterations: self.ui_state.solver_iterations,
        };

        let raw_input = self.egui_state.take_egui_input(self.window.as_ref());
        let ui_state = &mut self.ui_state;
        let animation = &mut self.animation;
        let mut outcome = ui::UiOutcome::default();
        let mut full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            outcome = ui::draw_editor_ui(ui, ui_state, animation, stats);
        });
        self.egui_state
            .handle_platform_output(self.window.as_ref(), full_output.platform_output.clone());

        if outcome.rebuild_requested {
            self.chain.params.stiffness = self.ui_state.stiffness;
            self.chain.params.damping = self.ui_state.damping;
            self.chain.params.max_angle = self.ui_state.max_angle_degrees.to_radians();
            self.chain.params.solver_iterations = self.ui_state.solver_iterations;
            self.chain.params.substeps = self.ui_state.substeps;
            self.chain.params.collision_radius = self.ui_state.collision_radius;
            self.chain = build_chain(&self.ui_state);
            self.prev_positions.clear();
        } else {
            self.chain.params.stiffness = self.ui_state.stiffness;
            self.chain.params.damping = self.ui_state.damping;
            self.chain.params.gravity = Vec3::from(self.ui_state.gravity);
            self.chain.params.external_force = Vec3::from(self.ui_state.wind);
            self.chain.params.max_angle = self.ui_state.max_angle_degrees.to_radians();
            self.chain.params.solver_iterations = self.ui_state.solver_iterations;
            self.chain.params.substeps = self.ui_state.substeps;
            self.chain.params.collision_radius = self.ui_state.collision_radius;
        }
        if outcome.reset_camera_requested {
            self.camera = Camera::new(
                Vec3::new(0.0, self.ui_state.body_height * 0.55, 0.0),
                self.ui_state.body_height * 1.8,
            );
        }
        if let Some((yaw, pitch)) = outcome.camera_preset {
            self.camera.yaw = yaw;
            self.camera.pitch = pitch;
        }

        // Advance on the smoothed frame time, not the raw per-frame delta:
        // OS/driver scheduling noise makes `dt` jitter a millisecond or two
        // frame to frame even at a steady refresh rate, and since the pose
        // is a direct function of elapsed time, that noise showed up as
        // visible jitter in every clip.
        self.animation.advance(self.smoothed_frame_seconds);

        let (model_transform, skinning_matrices, skeleton_lines, hair_anchor_world) = {
            // Borrowed field by field (not via `active_character`) so the
            // animation state can be updated while the character is held.
            let character = match self.ui_state.character {
                ui::Character::Male => &self.gpu.male,
                ui::Character::Female => &self.gpu.female,
            };
            let raw_height = (character.bounds_max.y - character.bounds_min.y).max(0.001);
            let body_scale = self.ui_state.body_height / raw_height;
            // The pose grounds the feet itself (see `pose.rs`), so the model
            // transform only has to scale the character to the target height.
            let model_transform = Mat4::from_scale(Vec3::splat(body_scale));

            let pose = self.animation.pose(&character.rig);
            let worlds = character.skeleton.world_transforms(&pose);
            let skinning_matrices = character.skeleton.skinning_matrices_from_worlds(&worlds);

            let skeleton_lines = if self.ui_state.show_skeleton {
                scene::build_skeleton_lines(&character.skeleton, &worlds, model_transform)
            } else {
                Vec::new()
            };

            // "Head" bone's own origin approximates the base of the skull;
            // nudge up a little toward the top of the head.
            let head_local = character
                .skeleton
                .find_by_prefix("Head")
                .map(|index| {
                    worlds[index].transform_point3(Vec3::ZERO)
                        + Vec3::new(0.0, raw_height * 0.06, 0.0)
                })
                .unwrap_or(Vec3::new(0.0, raw_height, 0.0));
            let hair_anchor_world = model_transform.transform_point3(head_local);

            (
                model_transform,
                skinning_matrices,
                skeleton_lines,
                hair_anchor_world,
            )
        };

        let alpha = self.step_physics(dt, hair_anchor_world);
        let chain_positions = self.render_chain_positions(alpha, hair_anchor_world);

        self.gpu.update_camera(self.camera.view_projection());
        self.gpu.update_model_transform(model_transform);
        self.gpu.update_joint_matrices(&skinning_matrices);

        let (instances, mut lines) = scene::build_render_data(
            &self.chain,
            &chain_positions,
            self.ui_state.particle_visual_radius,
        );
        // Skeleton overlay shares the line pipeline with the chain segments.
        lines.extend(skeleton_lines);

        let mut frame = match self.gpu.begin_frame() {
            Ok(frame) => frame,
            Err(gpu::FrameError::Reconfigure) => {
                self.gpu
                    .resize(self.gpu.config.width, self.gpu.config.height);
                return;
            }
            Err(gpu::FrameError::Skip) => return,
        };

        self.gpu.draw_character(&mut frame, self.active_character());
        self.gpu
            .draw_scene(&mut frame, &instances, &lines, self.ui_state.show_grid);

        let paint_jobs = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.gpu.config.width, self.gpu.config.height],
            pixels_per_point: full_output.pixels_per_point,
        };
        for (id, deltas) in &full_output.textures_delta.set {
            for delta in deltas {
                self.egui_renderer
                    .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
            }
        }
        self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut frame.encoder,
            &paint_jobs,
            &screen_descriptor,
        );
        {
            let mut egui_pass = frame
                .encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("egui pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &frame.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime();
            self.egui_renderer
                .render(&mut egui_pass, &paint_jobs, &screen_descriptor);
        }
        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        full_output.textures_delta.clear();

        self.gpu.finish_frame(frame);
        self.window.request_redraw();
    }
}

#[derive(Default)]
struct App {
    state: Option<AppState>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title("Fascia Viewer")
            .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0));
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .expect("failed to create viewer window"),
        );
        self.state = Some(AppState::new(window));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if state.window.id() != window_id {
            return;
        }

        let response = state
            .egui_state
            .on_window_event(state.window.as_ref(), &event);
        if response.repaint {
            state.window.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.gpu.resize(size.width, size.height),
            WindowEvent::RedrawRequested => state.redraw(),
            WindowEvent::MouseInput {
                state: element_state,
                button: MouseButton::Left,
                ..
            } if !response.consumed => {
                state.dragging = element_state == ElementState::Pressed;
                if !state.dragging {
                    state.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } if !response.consumed => {
                if state.dragging {
                    if let Some((last_x, last_y)) = state.last_cursor {
                        let dx = (position.x - last_x) as f32;
                        let dy = (position.y - last_y) as f32;
                        state.camera.orbit(dx * 0.005, -dy * 0.005);
                    }
                }
                state.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::MouseWheel { delta, .. } if !response.consumed => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 0.3,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.01,
                };
                state.camera.zoom(amount);
            }
            _ => {}
        }
    }
}

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("event loop error");
}
