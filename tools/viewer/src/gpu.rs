use crate::mesh::{ground_grid, icosphere, LineVertex, SphereInstance, SphereVertex};
use crate::rig::Rig;
use crate::skeleton::Skeleton;
use crate::skinned_mesh::{load_character, SkinnedVertex};
use glam::{Mat4, Vec3};
use std::sync::Arc;
use wgpu::util::DeviceExt;
use winit::window::Window;

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The two rigged characters ship in one glTF file (see
/// `assets/ATTRIBUTION.md`): mesh/skin index 0 is male, 1 is female.
const RIGGED_FIGURES_BYTES: &[u8] = include_bytes!("../assets/rigged_figures.glb");

/// Upper bound on joints per character, sized with headroom over the
/// source rig's 60 — the joint storage buffer is allocated once at this
/// size and only ever partially filled.
const MAX_JOINTS: usize = 64;

/// One loaded, GPU-resident skinned character: its skeleton (for `main.rs`
/// to pose every frame) plus the static vertex/index buffers built from its
/// bind-pose geometry (skinning happens in the vertex shader, so these
/// never need re-uploading).
pub struct CharacterGpu {
    pub skeleton: Skeleton,
    /// Resolved bones, limb measurements and anatomical axes for this
    /// character, measured once from its bind pose (see `rig.rs`).
    pub rig: Rig,
    /// Bind-pose bounding box, used to normalize the character to a target
    /// height without hardcoding coordinates for these specific assets.
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    /// The bind-pose mesh, kept on the CPU for exporting.
    pub vertices: Vec<SkinnedVertex>,
    pub indices: Vec<u32>,
    /// Each unique triangle edge once, as a line list, for wireframe.
    edge_buffer: wgpu::Buffer,
    edge_count: u32,
}

/// How the character's mesh is drawn.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MeshStyle {
    Shaded,
    Wireframe,
    XRay,
    Hidden,
}

impl CharacterGpu {
    pub fn figure(&self) -> crate::scene::Figure<'_> {
        crate::scene::Figure {
            skeleton: &self.skeleton,
            rig: &self.rig,
            bounds_min: self.bounds_min,
            bounds_max: self.bounds_max,
        }
    }
}

/// Owns every wgpu resource the viewer needs: the surface/device/queue, the
/// render pipelines (the skinned character shaded, as wireframe and as
/// x-ray; instanced spheres for joints; plain lines for bones and the
/// reference grid), and the uniforms they share.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    surface: wgpu::Surface<'static>,
    depth_view: wgpu::TextureView,

    camera_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,

    skinned_pipeline: wgpu::RenderPipeline,
    wire_pipeline: wgpu::RenderPipeline,
    xray_pipeline: wgpu::RenderPipeline,
    model_buffer: wgpu::Buffer,
    model_bind_group: wgpu::BindGroup,
    joint_buffer: wgpu::Buffer,
    joint_bind_group: wgpu::BindGroup,

    pub male: CharacterGpu,
    pub female: CharacterGpu,

    sphere_pipeline: wgpu::RenderPipeline,
    sphere_vertex_buffer: wgpu::Buffer,
    sphere_index_buffer: wgpu::Buffer,
    sphere_index_count: u32,

    line_pipeline: wgpu::RenderPipeline,
    ground_vertex_buffer: wgpu::Buffer,
    ground_vertex_count: u32,

    /// Where the 3D view goes, in physical pixels (x, y, width, height):
    /// the space the UI panels leave free. `None` uses the whole window.
    pub viewport: Option<[f32; 4]>,
}

/// A frame in progress: the surface texture to present, the view every
/// render pass targets, and the encoder passes are recorded into. Held
/// open across `draw_scene` and the caller's own egui pass so both land in
/// the same submission.
pub struct Frame {
    output: wgpu::SurfaceTexture,
    pub view: wgpu::TextureView,
    pub encoder: wgpu::CommandEncoder,
}

impl GpuContext {
    pub async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(window)
            .expect("failed to create wgpu surface");

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .expect("failed to find a compatible GPU adapter");

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("fascia-viewer device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::default(),
                trace: wgpu::Trace::Off,
            })
            .await
            .expect("failed to create wgpu device");

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let depth_view = create_depth_view(&device, config.width, config.height);

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera uniform"),
            size: std::mem::size_of::<[[f32; 4]; 4]>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("camera bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera bind group"),
            layout: &camera_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });

        let model_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("character model uniform"),
            size: (std::mem::size_of::<[[f32; 4]; 4]>() * 2) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let model_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("model bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let model_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("model bind group"),
            layout: &model_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: model_buffer.as_entire_binding(),
            }],
        });

        let joint_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("joint skinning matrices"),
            size: (std::mem::size_of::<[[f32; 4]; 4]>() * MAX_JOINTS) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let joint_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("joint bind group layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let joint_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("joint bind group"),
            layout: &joint_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: joint_buffer.as_entire_binding(),
            }],
        });

        let skinned_layouts = [
            &camera_bind_group_layout,
            &model_bind_group_layout,
            &joint_bind_group_layout,
        ];
        let skinned_pipeline =
            create_skinned_pipeline(&device, &skinned_layouts, config.format, MeshStyle::Shaded);
        let wire_pipeline = create_skinned_pipeline(
            &device,
            &skinned_layouts,
            config.format,
            MeshStyle::Wireframe,
        );
        let xray_pipeline =
            create_skinned_pipeline(&device, &skinned_layouts, config.format, MeshStyle::XRay);

        let (document, buffers, _images) =
            gltf::import_slice(RIGGED_FIGURES_BYTES).expect("failed to parse rigged figures glTF");
        // mesh/skin 0 is the female figure and 1 is male in this source file
        // (confirmed by rendering both and checking body shape).
        let female = upload_character(&device, load_character(&document, &buffers, 0, 0));
        let male = upload_character(&device, load_character(&document, &buffers, 1, 1));

        let sphere_pipeline =
            create_sphere_pipeline(&device, &camera_bind_group_layout, config.format);
        let line_pipeline = create_line_pipeline(&device, &camera_bind_group_layout, config.format);

        let (sphere_vertices, sphere_indices) = icosphere();
        let sphere_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sphere vertices"),
            contents: bytemuck::cast_slice(&sphere_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sphere_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sphere indices"),
            contents: bytemuck::cast_slice(&sphere_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        let ground_vertices = ground_grid(5, [0.25, 0.25, 0.28]);
        let ground_vertex_count = ground_vertices.len() as u32;
        let ground_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ground grid"),
            contents: bytemuck::cast_slice(&ground_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        Self {
            device,
            queue,
            config,
            surface,
            depth_view,
            camera_buffer,
            camera_bind_group,
            skinned_pipeline,
            wire_pipeline,
            xray_pipeline,
            model_buffer,
            model_bind_group,
            joint_buffer,
            joint_bind_group,
            male,
            female,
            sphere_pipeline,
            sphere_vertex_buffer,
            sphere_index_buffer,
            sphere_index_count: sphere_indices.len() as u32,
            line_pipeline,
            ground_vertex_buffer,
            ground_vertex_count,
            viewport: None,
        }
    }

    /// Width over height of the 3D view.
    pub fn viewport_aspect(&self) -> f32 {
        match self.viewport {
            Some([_, _, w, h]) => w / h.max(1.0),
            None => self.config.width as f32 / self.config.height.max(1) as f32,
        }
    }

    fn set_viewport(&self, pass: &mut wgpu::RenderPass<'_>) {
        let (width, height) = (self.config.width as f32, self.config.height as f32);
        if let Some([x, y, w, h]) = self.viewport {
            // Clamp into the surface: a stale rect after a resize would be
            // a validation error.
            let x = x.clamp(0.0, width - 1.0);
            let y = y.clamp(0.0, height - 1.0);
            let w = w.min(width - x).max(1.0);
            let h = h.min(height - y).max(1.0);
            pass.set_viewport(x, y, w, h, 0.0, 1.0);
        }
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_view = create_depth_view(&self.device, width, height);
    }

    pub fn update_camera(&self, view_projection: Mat4) {
        let matrix: [[f32; 4]; 4] = view_projection.to_cols_array_2d();
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::cast_slice(&matrix));
    }

    /// Updates the active character's rigid root-motion transform. The
    /// normal matrix is the inverse-transpose so lighting stays correct if
    /// the transform ever carries non-uniform scale.
    pub fn update_model_transform(&self, transform: Mat4) {
        let normal_transform = transform.inverse().transpose();
        let mut data = [0u8; std::mem::size_of::<[[f32; 4]; 4]>() * 2];
        data[..64].copy_from_slice(bytemuck::cast_slice(&transform.to_cols_array_2d()));
        data[64..].copy_from_slice(bytemuck::cast_slice(&normal_transform.to_cols_array_2d()));
        self.queue.write_buffer(&self.model_buffer, 0, &data);
    }

    /// Uploads the active character's per-joint skinning matrices (see
    /// `Skeleton::skinning_matrices`) for this frame's pose.
    pub fn update_joint_matrices(&self, matrices: &[Mat4]) {
        let cols: Vec<[[f32; 4]; 4]> = matrices
            .iter()
            .take(MAX_JOINTS)
            .map(|m| m.to_cols_array_2d())
            .collect();
        self.queue
            .write_buffer(&self.joint_buffer, 0, bytemuck::cast_slice(&cols));
    }

    pub fn begin_frame(&self) -> Result<Frame, FrameError> {
        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => texture,
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                return Err(FrameError::Reconfigure);
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => {
                return Err(FrameError::Skip);
            }
        };
        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fascia-viewer frame encoder"),
            });
        Ok(Frame {
            output,
            view,
            encoder,
        })
    }

    /// Clears the frame, then draws the ground grid and `character` in
    /// `style` (its skinning matrices and model transform must already be
    /// uploaded this frame).
    pub fn draw_scene(
        &self,
        frame: &mut Frame,
        character: &CharacterGpu,
        style: MeshStyle,
        show_grid: bool,
    ) {
        let mut pass = frame
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.06,
                            g: 0.06,
                            b: 0.08,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        self.set_viewport(&mut pass);

        // Grid first, so an x-ray mesh (which writes no depth) blends over it.
        if show_grid {
            pass.set_pipeline(&self.line_pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            pass.set_vertex_buffer(0, self.ground_vertex_buffer.slice(..));
            pass.draw(0..self.ground_vertex_count, 0..1);
        }

        let pipeline = match style {
            MeshStyle::Hidden => return,
            MeshStyle::Shaded => &self.skinned_pipeline,
            MeshStyle::Wireframe => &self.wire_pipeline,
            MeshStyle::XRay => &self.xray_pipeline,
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        pass.set_bind_group(1, &self.model_bind_group, &[]);
        pass.set_bind_group(2, &self.joint_bind_group, &[]);
        pass.set_vertex_buffer(0, character.vertex_buffer.slice(..));
        if style == MeshStyle::Wireframe {
            pass.set_index_buffer(character.edge_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..character.edge_count, 0, 0..1);
        } else {
            pass.set_index_buffer(character.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..character.index_count, 0, 0..1);
        }
    }

    /// Draws `lines` (bones, ghosts) and `spheres` (joints) on top of the
    /// scene: depth is cleared first, so they're never hidden inside the
    /// mesh but still sort correctly among themselves. Buffers are small
    /// (one entry per joint), so they're rebuilt each frame.
    pub fn draw_overlay(
        &self,
        frame: &mut Frame,
        spheres: &[SphereInstance],
        lines: &[LineVertex],
    ) {
        if spheres.is_empty() && lines.is_empty() {
            return;
        }
        let mut pass = frame
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &frame.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        self.set_viewport(&mut pass);

        if !lines.is_empty() {
            let line_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("overlay lines"),
                    contents: bytemuck::cast_slice(lines),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            pass.set_pipeline(&self.line_pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            pass.set_vertex_buffer(0, line_buffer.slice(..));
            pass.draw(0..lines.len() as u32, 0..1);
        }
        if !spheres.is_empty() {
            let instance_buffer =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("joint spheres"),
                        contents: bytemuck::cast_slice(spheres),
                        usage: wgpu::BufferUsages::VERTEX,
                    });
            pass.set_pipeline(&self.sphere_pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            pass.set_vertex_buffer(0, self.sphere_vertex_buffer.slice(..));
            pass.set_vertex_buffer(1, instance_buffer.slice(..));
            pass.set_index_buffer(
                self.sphere_index_buffer.slice(..),
                wgpu::IndexFormat::Uint16,
            );
            pass.draw_indexed(0..self.sphere_index_count, 0, 0..spheres.len() as u32);
        }
    }

    pub fn finish_frame(&self, frame: Frame) {
        self.queue.submit(std::iter::once(frame.encoder.finish()));
        self.queue.present(frame.output);
    }
}

/// Non-fatal outcomes from acquiring the next surface texture.
pub enum FrameError {
    /// Skip this frame and try again next time (e.g. the window is occluded).
    Skip,
    /// The surface needs reconfiguring (e.g. after a resize) before retrying.
    Reconfigure,
}

fn upload_character(
    device: &wgpu::Device,
    character: crate::skinned_mesh::SkinnedCharacter,
) -> CharacterGpu {
    let bounds_min = character
        .vertices
        .iter()
        .fold(Vec3::splat(f32::INFINITY), |acc, v| {
            acc.min(Vec3::from(v.position))
        });
    let bounds_max = character
        .vertices
        .iter()
        .fold(Vec3::splat(f32::NEG_INFINITY), |acc, v| {
            acc.max(Vec3::from(v.position))
        });

    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("character vertices"),
        contents: bytemuck::cast_slice(&character.vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("character indices"),
        contents: bytemuck::cast_slice(&character.indices),
        usage: wgpu::BufferUsages::INDEX,
    });

    let edges = unique_edges(&character.indices);
    let edge_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("character edges"),
        contents: bytemuck::cast_slice(&edges),
        usage: wgpu::BufferUsages::INDEX,
    });

    let rig = Rig::bind(&character.skeleton, bounds_min.y);

    CharacterGpu {
        skeleton: character.skeleton,
        rig,
        bounds_min,
        bounds_max,
        vertex_buffer,
        index_buffer,
        index_count: character.indices.len() as u32,
        vertices: character.vertices,
        indices: character.indices,
        edge_buffer,
        edge_count: edges.len() as u32,
    }
}

/// Every edge of a triangle list once, as line-list indices.
fn unique_edges(triangles: &[u32]) -> Vec<u32> {
    let mut seen = std::collections::HashSet::new();
    let mut edges = Vec::new();
    for triangle in triangles.as_chunks::<3>().0 {
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let (a, b) = (triangle[a], triangle[b]);
            if seen.insert((a.min(b), a.max(b))) {
                edges.extend([a, b]);
            }
        }
    }
    edges
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth texture"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_sphere_pipeline(
    device: &wgpu::Device,
    camera_bind_group_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("sphere shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sphere.wgsl").into()),
    });

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("sphere pipeline layout"),
        bind_group_layouts: &[Some(camera_bind_group_layout)],
        immediate_size: 0,
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sphere pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(SphereVertex::layout()), Some(SphereInstance::layout())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn create_line_pipeline(
    device: &wgpu::Device,
    camera_bind_group_layout: &wgpu::BindGroupLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("line shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/line.wgsl").into()),
    });

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("line pipeline layout"),
        bind_group_layouts: &[Some(camera_bind_group_layout)],
        immediate_size: 0,
    });

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("line pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(LineVertex::layout())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn create_skinned_pipeline(
    device: &wgpu::Device,
    bind_group_layouts: &[&wgpu::BindGroupLayout; 3],
    format: wgpu::TextureFormat,
    style: MeshStyle,
) -> wgpu::RenderPipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("skinned shader"),
        source: wgpu::ShaderSource::Wgsl(include_str!("shaders/skinned.wgsl").into()),
    });

    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("skinned pipeline layout"),
        bind_group_layouts: &bind_group_layouts.map(Some),
        immediate_size: 0,
    });

    let (fragment, topology, blend, depth_write) = match style {
        MeshStyle::Wireframe => (
            "fs_wire",
            wgpu::PrimitiveTopology::LineList,
            wgpu::BlendState::REPLACE,
            true,
        ),
        MeshStyle::XRay => (
            "fs_xray",
            wgpu::PrimitiveTopology::TriangleList,
            wgpu::BlendState::ALPHA_BLENDING,
            false,
        ),
        MeshStyle::Shaded | MeshStyle::Hidden => (
            "fs_main",
            wgpu::PrimitiveTopology::TriangleList,
            wgpu::BlendState::REPLACE,
            true,
        ),
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("skinned pipeline"),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(SkinnedVertex::layout())],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some(fragment),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology,
            // Cull backfaces: without this, the far side of these thin
            // low-poly limbs renders on top of the near side and z-fights,
            // which showed up as blotchy shading patches across the body.
            // glTF guarantees counter-clockwise winding, and the skinning
            // matrices carry no mirroring, so back-face culling is correct.
            // (Lines have no faces to cull.)
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: (topology == wgpu::PrimitiveTopology::TriangleList)
                .then_some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(depth_write),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}
