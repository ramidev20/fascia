use glam::Vec3;

/// Vertex for the instanced sphere mesh used to draw particles. Only local
/// (unit-sphere) position is needed here — world position, radius, and
/// color come from per-instance data so one small mesh can draw every
/// particle in a single instanced draw call.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SphereVertex {
    pub position: [f32; 3],
}

impl SphereVertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[wgpu::VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: wgpu::VertexFormat::Float32x3,
            }],
        }
    }
}

/// Per-instance data for one drawn sphere.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SphereInstance {
    pub position: [f32; 3],
    pub radius: f32,
    pub color: [f32; 3],
    pub _padding: f32,
}

impl SphereInstance {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 4]>() as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

/// Vertex for plain (non-instanced) line geometry: chain segments and the
/// reference ground grid.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LineVertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
}

impl LineVertex {
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}

/// Builds a low-poly icosahedron (12 vertices, 20 faces) as the shared
/// "unit sphere" mesh every particle instance scales and translates. No
/// subdivision — at the size particles are drawn on screen, a plain
/// icosahedron reads fine and keeps vertex/index counts trivial.
pub fn icosphere() -> (Vec<SphereVertex>, Vec<u16>) {
    let t = (1.0 + 5f32.sqrt()) / 2.0;

    let raw_positions = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ];

    let vertices = raw_positions
        .iter()
        .map(|&(x, y, z)| SphereVertex {
            position: Vec3::new(x, y, z).normalize().into(),
        })
        .collect();

    let indices: Vec<u16> = [
        [0u16, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ]
    .into_iter()
    .flatten()
    .collect();

    (vertices, indices)
}

/// A flat reference grid in the XZ plane, centered on the origin, to make
/// depth and scale legible in the viewport.
pub fn ground_grid(half_extent: i32, color: [f32; 3]) -> Vec<LineVertex> {
    let mut vertices = Vec::new();
    for i in -half_extent..=half_extent {
        let i = i as f32;
        let extent = half_extent as f32;
        vertices.push(LineVertex {
            position: [i, 0.0, -extent],
            color,
        });
        vertices.push(LineVertex {
            position: [i, 0.0, extent],
            color,
        });
        vertices.push(LineVertex {
            position: [-extent, 0.0, i],
            color,
        });
        vertices.push(LineVertex {
            position: [extent, 0.0, i],
            color,
        });
    }
    vertices
}
