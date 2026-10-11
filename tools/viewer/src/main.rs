mod action;
mod ai_host;
mod ai_panel;
mod animation;
mod bundle;
mod camera;
mod editor;
mod evaluate;
mod exchange;
mod gpu;
mod keyframe;
mod markdown;
mod mesh;
mod planner;
mod pose;
mod rig;
mod scene;
mod settings;
mod skeleton;
mod skinned_mesh;
mod ui;
mod viewport;
mod windows;

use ai_panel::{AiAction, AiPanel};
use animation::AnimationState;
use camera::Camera;
use editor::Editor;
use fascia_ai::mcp::McpServer;
use fascia_ai::tools::DisplayMode;
use fascia_ai::tools::ExportFormat;
use glam::Vec3;
use gpu::{CharacterGpu, GpuContext, MeshStyle};
use keyframe::blend_poses;
use settings::McpSettings;
use skeleton::JointPose;
use std::sync::Arc;
use std::time::Instant;
use viewport::ViewportState;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// How long switching between a built-in and a custom clip (or between
/// custom clips) takes to blend.
const SOURCE_FADE_SECONDS: f32 = 0.35;
/// Ghost poses drawn on each side of now, and how far apart (as a fraction
/// of the clip) they are.
const GHOST_STEPS: i32 = 3;
const GHOST_SPACING: f32 = 0.08;

/// What's driving the character.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Builtin,
    Custom(usize),
}

struct AppState {
    window: Arc<Window>,
    gpu: GpuContext,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    camera: Camera,
    ui_state: ui::UiState,
    animation: AnimationState,
    editor: Editor,
    ai: AiPanel,
    viewport: ViewportState,

    /// The pose on screen last frame, and a fade in progress from it.
    shown_pose: Vec<JointPose>,
    fade: Option<(Vec<JointPose>, f32)>,
    source: Source,

    /// The MCP server Claude Code connects to, its settings, why it isn't
    /// running (if it isn't), and the calls it has handled.
    mcp: Option<McpServer>,
    mcp_settings: McpSettings,
    mcp_error: Option<String>,
    mcp_calls: Vec<ui::McpCall>,
    /// The floating tool windows and dialogs.
    windows: windows::Windows,
    /// A short message about the last import or export.
    notice: Option<(String, Instant)>,

    last_frame: Instant,
    /// Exponentially smoothed frame time, so the stats panel doesn't flicker.
    smoothed_frame_seconds: f32,
}

/// How long an import/export notice stays on screen.
const NOTICE_SECONDS: f32 = 8.0;
/// MCP calls remembered for the MCP menu.
const MCP_LOG: usize = 50;

fn default_camera(body_height: f32) -> Camera {
    Camera::new(Vec3::new(0.0, body_height * 0.55, 0.0), body_height * 2.0)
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
        let mut state = Self {
            window,
            gpu,
            egui_ctx,
            egui_state,
            egui_renderer,
            camera: default_camera(ui_state.body_height),
            ui_state,
            animation: AnimationState::default(),
            editor: Editor::new(settings::clips_dir()),
            ai: AiPanel::default(),
            viewport: ViewportState::default(),
            shown_pose: Vec::new(),
            fade: None,
            source: Source::Builtin,
            mcp: None,
            mcp_settings: McpSettings::load(),
            mcp_error: None,
            mcp_calls: Vec::new(),
            windows: windows::Windows::default(),
            notice: None,
            last_frame: Instant::now(),
            smoothed_frame_seconds: 1.0 / 60.0,
        };
        state.start_mcp();
        state
    }

    /// (Re)starts the MCP server per the settings.
    fn start_mcp(&mut self) {
        self.mcp = None;
        self.mcp_error = None;
        if !self.mcp_settings.enabled {
            return;
        }
        match McpServer::start(self.mcp_settings.port, env!("CARGO_PKG_VERSION")) {
            Ok(server) => self.mcp = Some(server),
            Err(error) => self.mcp_error = Some(error),
        }
    }

    /// Runs the tool calls MCP clients have sent since last time. Called
    /// every frame, and between frames, so a client isn't kept waiting.
    fn poll_mcp(&mut self) {
        let Some(server) = &self.mcp else {
            return;
        };
        let requests: Vec<_> = server.requests.try_iter().collect();
        for request in requests {
            let tool = request.command.tool_name();
            let started = Instant::now();
            let result = ai_host::execute(self, &request.command);
            self.mcp_calls.push(ui::McpCall {
                tool,
                ok: result.is_ok(),
                at: Instant::now(),
                input: abbreviate(&format!("{:#?}", request.command)),
                result: abbreviate(&match &result {
                    Ok(value) => serde_json::to_string_pretty(value).unwrap_or_default(),
                    Err(error) => error.clone(),
                }),
                millis: started.elapsed().as_secs_f32() * 1000.0,
            });
            if self.mcp_calls.len() > MCP_LOG {
                self.mcp_calls.remove(0);
            }
            request.respond(result);
        }
    }

    fn notify(&mut self, message: String) {
        self.notice = Some((message, Instant::now()));
    }

    /// The name of what's playing, for a default export file name.
    fn playing_name(&self) -> String {
        match self.editor.active_clip() {
            Some(clip) => clip.name.clone(),
            None => self.animation.clip.label().to_string(),
        }
    }

    fn handle_file_action(&mut self, action: ui::FileAction) {
        let folder = settings::exports_dir();
        match action {
            ui::FileAction::Import => {
                let mut dialog = rfd::FileDialog::new()
                    .set_title("Import animation")
                    .add_filter("Animation (.fanim, .glb, .gltf)", &ai_host::IMPORTABLE);
                if let Some(folder) = folder.filter(|f| f.exists()) {
                    dialog = dialog.set_directory(folder);
                }
                if let Some(path) = dialog.pick_file() {
                    let message = match ai_host::import_path(self, &path) {
                        Ok(names) => format!("Imported {}", names.join(", ")),
                        Err(error) => format!("Import failed: {error}"),
                    };
                    self.notify(message);
                }
            }
            ui::FileAction::Export(format) => {
                let (label, extension) = match format {
                    ExportFormat::Fanim => ("Fascia animation", "fanim"),
                    ExportFormat::Glb => ("glTF binary (Unity, Unreal, Godot, Blender)", "glb"),
                    ExportFormat::Bvh => ("BVH motion capture", "bvh"),
                };
                let mut dialog = rfd::FileDialog::new()
                    .set_title("Export animation")
                    .set_file_name(ai_host::export_file_name(&self.playing_name(), format))
                    .add_filter(label, &[extension]);
                if let Some(folder) = folder {
                    let _ = std::fs::create_dir_all(&folder);
                    dialog = dialog.set_directory(folder);
                }
                if let Some(path) = dialog.save_file() {
                    let message = match ai_host::export_to(self, None, format, &path) {
                        Ok(name) => format!("Exported {name} to {}", path.display()),
                        Err(error) => format!("Export failed: {error}"),
                    };
                    self.notify(message);
                }
            }
            ui::FileAction::OpenExportFolder => {
                if let Some(folder) = folder {
                    let _ = std::fs::create_dir_all(&folder);
                    if let Err(error) =
                        fascia_ai::oauth::open_browser(&folder.display().to_string())
                    {
                        self.notify(error);
                    }
                }
            }
        }
    }

    fn handle_mcp_action(&mut self, action: ui::McpAction) {
        match action {
            ui::McpAction::SetEnabled(enabled) => self.mcp_settings.enabled = enabled,
            ui::McpAction::SetPort(port) => self.mcp_settings.port = port,
            ui::McpAction::CreateDesktopExtension => {
                let message = match (std::env::current_exe(), settings::exports_dir()) {
                    (Ok(exe), Some(folder)) => {
                        let out = folder.join("Fascia.mcpb");
                        match bundle::build_extension(&exe, &out, env!("CARGO_PKG_VERSION")) {
                            Ok(()) => {
                                let _ =
                                    fascia_ai::oauth::open_browser(&folder.display().to_string());
                                format!(
                                    "Created {}: double-click it to install Fascia in Claude Desktop",
                                    out.display()
                                )
                            }
                            Err(error) => format!("Couldn't create the extension: {error}"),
                        }
                    }
                    _ => "Couldn't find this program or a folder to save the extension in".into(),
                };
                self.notify(message);
                return;
            }
            ui::McpAction::AddToClaudeCode => {
                let message = add_to_claude_code(self.mcp_settings.port);
                self.notify(message);
                return;
            }
            ui::McpAction::WriteProjectConfig => {
                if let Some(folder) = rfd::FileDialog::new()
                    .set_title("Choose the project folder to connect to Fascia")
                    .pick_folder()
                {
                    let message = match write_project_config(&folder, self.mcp_settings.port) {
                        Ok(path) => format!(
                            "Wrote {}: Claude Code will offer Fascia's tools when it opens that project",
                            path.display()
                        ),
                        Err(error) => format!("Couldn't write .mcp.json: {error}"),
                    };
                    self.notify(message);
                }
                return;
            }
            ui::McpAction::ClearLog => {
                self.mcp_calls.clear();
                return;
            }
            ui::McpAction::OpenClaudeConfigFolder => {
                match bundle::claude_config_dir().filter(|dir| dir.exists()) {
                    Some(dir) => {
                        let _ = fascia_ai::oauth::open_browser(&dir.display().to_string());
                    }
                    None => self.notify("Claude Desktop's settings folder wasn't found; is Claude Desktop installed?".into()),
                }
                return;
            }
        }
        let _ = self.mcp_settings.save();
        self.start_mcp();
    }

    fn active_character(&self) -> &CharacterGpu {
        match self.ui_state.character {
            ui::Character::Male => &self.gpu.male,
            ui::Character::Female => &self.gpu.female,
        }
    }

    /// Runs the commands the AI assistant's turn has sent since last frame
    /// against the scene, and passes its progress to the panel.
    fn poll_ai(&mut self) {
        let Some(turn) = self.ai.turn() else {
            return;
        };
        let requests: Vec<_> = turn.requests.try_iter().collect();
        for request in requests {
            let result = ai_host::execute(self, &request.command);
            request.respond(result);
        }
        let Some(turn) = self.ai.turn() else {
            return;
        };
        let events: Vec<_> = turn.events.try_iter().collect();
        for event in events {
            self.ai.handle(event);
        }
    }

    fn handle_ai_action(&mut self, action: AiAction) {
        match action {
            AiAction::Send(text) => {
                let snapshot = ai_host::Snapshot::capture(self);
                let clips = ai_host::clip_names(self);
                self.ai.start(text, snapshot, clips);
            }
            AiAction::Stop => self.ai.stop(),
            AiAction::Clear => self.ai.clear(),
            AiAction::Revert => {
                if let Some(snapshot) = self.ai.take_snapshot() {
                    snapshot.restore(self);
                }
            }
        }
    }

    /// The pose the active clip calls for right now, before any fade.
    fn target_pose(&mut self) -> Vec<JointPose> {
        let character = match self.ui_state.character {
            ui::Character::Male => &self.gpu.male,
            ui::Character::Female => &self.gpu.female,
        };
        match self.editor.pose(&character.skeleton, &character.rig) {
            Some(pose) => pose,
            None => self.animation.pose(&character.rig),
        }
    }

    /// Poses for onion skinning: a few steps before and after now.
    fn ghost_poses(&self) -> Vec<(i32, Vec<JointPose>)> {
        let character = self.active_character();
        let (skeleton, rig) = (&character.skeleton, &character.rig);
        let (time, duration, looping) = match self.editor.active_clip() {
            Some(clip) => (self.editor.time, clip.duration, clip.looping),
            None => {
                let clip = self.animation.clip;
                (self.animation.time, clip.duration(), clip.looping())
            }
        };
        let step = (duration * GHOST_SPACING).max(0.03);
        (-GHOST_STEPS..=GHOST_STEPS)
            .filter(|offset| *offset != 0)
            .filter_map(|offset| {
                let t = time + offset as f32 * step;
                let t = if looping {
                    t.rem_euclid(duration)
                } else if (0.0..=duration).contains(&t) {
                    t
                } else {
                    return None;
                };
                let pose = match self.editor.active {
                    Some(index) => self.editor.pose_of(index, t, skeleton, rig),
                    None => self.animation.clip.sample(rig, t),
                };
                Some((offset, pose))
            })
            .collect()
    }

    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.smoothed_frame_seconds = self.smoothed_frame_seconds * 0.9 + dt.clamp(0.0, 0.25) * 0.1;

        self.poll_ai();
        self.poll_mcp();
        if self
            .notice
            .as_ref()
            .is_some_and(|(_, at)| at.elapsed().as_secs_f32() > NOTICE_SECONDS)
        {
            self.notice = None;
        }

        // Advance on the smoothed frame time, not the raw per-frame delta:
        // OS/driver scheduling noise makes `dt` jitter a millisecond or two
        // frame to frame even at a steady refresh rate, and since the pose
        // is a direct function of elapsed time, that noise showed up as
        // visible jitter in every clip.
        self.animation.advance(self.smoothed_frame_seconds);
        self.editor.advance(self.smoothed_frame_seconds);

        // Pick the pose, fading when what drives the character changes.
        let source = self.editor.active.map_or(Source::Builtin, Source::Custom);
        let target = self.target_pose();
        if source != self.source && self.shown_pose.len() == target.len() {
            self.fade = Some((self.shown_pose.clone(), 0.0));
        }
        self.source = source;
        let pose = match &mut self.fade {
            Some((from, progress)) => {
                *progress += self.smoothed_frame_seconds / SOURCE_FADE_SECONDS;
                let t = progress.min(1.0);
                let blended = blend_poses(from, &target, t * t * (3.0 - 2.0 * t));
                if *progress >= 1.0 {
                    self.fade = None;
                }
                blended
            }
            None => target,
        };
        self.shown_pose = pose.clone();

        let character = match self.ui_state.character {
            ui::Character::Male => &self.gpu.male,
            ui::Character::Female => &self.gpu.female,
        };
        let figure = character.figure();
        let model_transform = figure.model_transform(self.ui_state.body_height);
        let worlds = character.skeleton.world_transforms(&pose);
        let positions = scene::joint_positions(&worlds, model_transform);
        let skinning_matrices = character.skeleton.skinning_matrices_from_worlds(&worlds);

        self.camera.aspect = self.gpu.viewport_aspect();
        let view_proj = self.camera.view_projection();

        let stats = ui::Stats {
            fps: 1.0 / self.smoothed_frame_seconds.max(1e-4),
            frame_ms: self.smoothed_frame_seconds * 1000.0,
            joints: character.skeleton.joints.len(),
            vertices: character.vertices.len(),
        };

        let raw_input = self.egui_state.take_egui_input(self.window.as_ref());
        let mut outcome = ui::UiOutcome::default();
        let mut context = ui::UiContext {
            state: &mut self.ui_state,
            animation: &mut self.animation,
            editor: &mut self.editor,
            ai: &mut self.ai,
            camera: &mut self.camera,
            viewport: &mut self.viewport,
            figure,
            pose: &pose,
            positions: &positions,
            view_proj,
            stats,
            mcp: ui::McpStatus {
                enabled: self.mcp_settings.enabled,
                port: self.mcp_settings.port,
                url: self.mcp.as_ref().map(McpServer::url),
                error: self.mcp_error.as_deref(),
                client: self
                    .mcp
                    .as_ref()
                    .and_then(|server| server.client.lock().ok()?.clone()),
                calls: &self.mcp_calls,
            },
            notice: self.notice.as_ref().map(|(text, _)| text.as_str()),
            file_action: None,
            windows: &mut self.windows,
        };
        let mut full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            outcome = ui::draw_editor_ui(ui, &mut context);
        });
        self.egui_state
            .handle_platform_output(self.window.as_ref(), full_output.platform_output.clone());

        if let Some(rect) = outcome.viewport {
            let ppp = full_output.pixels_per_point;
            self.gpu.viewport = Some([
                rect.left() * ppp,
                rect.top() * ppp,
                rect.width() * ppp,
                rect.height() * ppp,
            ]);
        }
        if outcome.reset_camera_requested {
            self.camera = default_camera(self.ui_state.body_height);
        }
        if let Some(action) = outcome.ai_action.take() {
            self.handle_ai_action(action);
        }
        if let Some(action) = outcome.file.take() {
            self.handle_file_action(action);
        }
        if let Some(action) = outcome.mcp.take() {
            self.handle_mcp_action(action);
        }
        if let Some(request) = outcome.plan.take() {
            let result = ai_host::execute(self, &fascia_ai::Command::PlanAnimation(request));
            if let Ok(value) = &result {
                if let Some(revision) = value["revision"].as_u64() {
                    self.windows.draft.revision = Some(revision as u32);
                }
            }
            self.windows.plan_result = Some(result);
        }
        self.editor.autosave();

        // --- overlays ---------------------------------------------------------
        let character = self.active_character();
        let skeleton = &character.skeleton;
        let pairs = scene::bone_pairs(skeleton, &character.rig);
        let display = self.ui_state.display;
        let editing = self.editor.active.is_some();
        let mut lines = Vec::new();
        if self.ui_state.ghosts {
            for (offset, ghost) in self.ghost_poses() {
                let ghost_positions =
                    scene::joint_positions(&skeleton.world_transforms(&ghost), model_transform);
                lines.extend(scene::ghost_lines(
                    &pairs,
                    &ghost_positions,
                    offset,
                    GHOST_STEPS,
                ));
            }
        }
        if self.ui_state.show_skeleton || matches!(display, DisplayMode::Bones | DisplayMode::XRay)
        {
            lines.extend(scene::skeleton_lines(skeleton, &pairs, &positions));
        }
        // With joints hidden, the selected and hovered ones still show.
        let spheres = scene::joint_spheres(
            skeleton,
            &positions,
            self.ui_state.body_height,
            self.editor.selected_joint,
            self.viewport.hovered,
            self.ui_state.show_joints || display == DisplayMode::Bones || editing,
        );

        self.gpu.update_camera(view_proj);
        self.gpu.update_model_transform(model_transform);
        self.gpu.update_joint_matrices(&skinning_matrices);

        let mut frame = match self.gpu.begin_frame() {
            Ok(frame) => frame,
            Err(gpu::FrameError::Reconfigure) => {
                self.gpu
                    .resize(self.gpu.config.width, self.gpu.config.height);
                return;
            }
            Err(gpu::FrameError::Skip) => return,
        };

        let style = match display {
            DisplayMode::Shaded => MeshStyle::Shaded,
            DisplayMode::Wireframe => MeshStyle::Wireframe,
            DisplayMode::XRay => MeshStyle::XRay,
            DisplayMode::Bones => MeshStyle::Hidden,
        };
        self.gpu.draw_scene(
            &mut frame,
            self.active_character(),
            style,
            self.ui_state.show_grid,
        );
        self.gpu.draw_overlay(&mut frame, &spheres, &lines);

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
    /// MCP calls are answered here too, so a client isn't kept waiting
    /// while the window is minimised and not redrawing.
    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_mut() {
            state.poll_mcp();
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attributes = Window::default_attributes()
            .with_title("Fascia")
            .with_inner_size(winit::dpi::LogicalSize::new(1440.0, 880.0));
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

        // All viewport input (orbit, pan, zoom, picking, the gizmo) goes
        // through egui; see `viewport.rs`.
        let response = state
            .egui_state
            .on_window_event(state.window.as_ref(), &event);
        if response.repaint {
            state.window.request_redraw();
        }

        match event {
            WindowEvent::CloseRequested => {
                state.editor.save_now();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => state.gpu.resize(size.width, size.height),
            WindowEvent::RedrawRequested => state.redraw(),
            _ => {}
        }
    }
}

/// Stops the app this bridge launches from inheriting the bridge's own
/// stdin/stdout/stderr. On Windows a child inherits every inheritable
/// handle, and these are the pipes to Claude Desktop: an app holding them
/// would keep them open after the bridge exits, and Claude would wait on it.
fn detach_std_handles() {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        extern "system" {
            fn GetStdHandle(which: u32) -> *mut c_void;
            fn SetHandleInformation(handle: *mut c_void, mask: u32, flags: u32) -> i32;
        }
        const HANDLE_FLAG_INHERIT: u32 = 1;
        // STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE: -10, -11, -12.
        for which in [-10i32, -11, -12] {
            // SAFETY: plain Win32 calls on this process's own standard
            // handles; a null or invalid handle just makes them fail.
            unsafe {
                let handle = GetStdHandle(which as u32);
                if !handle.is_null() && handle as isize != -1 {
                    SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
                }
            }
        }
    }
}

/// `fascia-viewer --mcp-stdio`: the process Claude Desktop launches. It
/// relays MCP over stdin/stdout to the running app, starting the app first
/// if it isn't open. Nothing else may be written to stdout here.
fn run_stdio_bridge() {
    let settings = McpSettings::load();
    let port = settings.port;
    let url = format!("http://127.0.0.1:{port}/mcp");
    let mut start_app = || {
        // With MCP switched off, the app may well be open already; starting
        // another copy wouldn't help.
        if !settings.enabled {
            return false;
        }
        let Ok(exe) = std::env::current_exe() else {
            return false;
        };
        detach_std_handles();
        let mut command = std::process::Command::new(exe);
        command
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // No console window for the app this console program starts.
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }
        let launched = command.spawn();
        if launched.is_err() {
            return false;
        }
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        while Instant::now() < deadline {
            if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        false
    };
    let stdin = std::io::stdin();
    if let Err(error) = fascia_ai::mcp::run_stdio_bridge(
        &url,
        stdin.lock(),
        std::io::stdout().lock(),
        &mut start_app,
    ) {
        eprintln!("fascia MCP bridge: {error}");
    }
}

fn main() {
    if std::env::args().any(|arg| arg == bundle::STDIO_FLAG) {
        run_stdio_bridge();
        return;
    }
    env_logger::init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("event loop error");
}

/// `text` cut to a size worth showing in the MCP activity window.
fn abbreviate(text: &str) -> String {
    const LIMIT: usize = 4000;
    match text.char_indices().nth(LIMIT) {
        Some((cut, _)) => format!(
            "{}\n... ({} more characters)",
            &text[..cut],
            text.len() - cut
        ),
        None => text.to_string(),
    }
}

/// Registers Fascia with Claude Code for this user by running Claude
/// Code's own `claude mcp add`; returns what to tell the user.
fn add_to_claude_code(port: u16) -> String {
    let args = bundle::claude_code_add_args(port);
    // On Windows the CLI is usually a `claude.cmd` shim, which only the
    // shell resolves.
    let output = if cfg!(target_os = "windows") {
        std::process::Command::new("cmd")
            .arg("/C")
            .arg("claude")
            .args(&args)
            .output()
    } else {
        std::process::Command::new("claude").args(&args).output()
    };
    match output {
        Ok(output) if output.status.success() => {
            "Added Fascia to Claude Code. Start a new Claude Code session and ask it to animate in Fascia.".into()
        }
        Ok(output) => {
            let said = String::from_utf8_lossy(&output.stderr);
            let said = if said.trim().is_empty() {
                String::from_utf8_lossy(&output.stdout).into_owned()
            } else {
                said.into_owned()
            };
            if said.contains("already exists") {
                "Fascia is already registered with Claude Code.".into()
            } else if said.contains("not recognized") || said.contains("not found") {
                "Claude Code's `claude` command wasn't found. Install Claude Code, or copy the command from Settings > Claude & MCP.".into()
            } else {
                format!("claude mcp add failed: {}", said.trim())
            }
        }
        Err(error) => format!(
            "Couldn't run Claude Code ({error}). Install it, or copy the command from Settings > Claude & MCP."
        ),
    }
}

/// Adds Fascia to the `.mcp.json` in `folder`, keeping whatever else is
/// there; returns the file's path.
fn write_project_config(folder: &std::path::Path, port: u16) -> Result<std::path::PathBuf, String> {
    let path = folder.join(".mcp.json");
    let existing = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(error.to_string()),
    };
    let text = bundle::merge_project_config(existing.as_deref(), port)?;
    std::fs::write(&path, text).map_err(|e| e.to_string())?;
    Ok(path)
}
