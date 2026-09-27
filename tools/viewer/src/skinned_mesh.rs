use crate::skeleton::{load_skeleton, Skeleton};

/// A skinned vertex: bind-pose position/normal plus up to 4 influencing
/// joints and their blend weights (standard glTF `JOINTS_0`/`WEIGHTS_0`).
/// Actual deformation happens in the vertex shader from the skeleton's
/// per-frame skinning matrices — nothing here changes after load.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub joint_indices: [u32; 4],
    pub joint_weights: [f32; 4],
}

impl SkinnedVertex {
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
                wgpu::VertexAttribute {
                    offset: std::mem::size_of::<[f32; 6]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Uint32x4,
                },
                wgpu::VertexAttribute {
                    offset: (std::mem::size_of::<[f32; 6]>() + std::mem::size_of::<[u32; 4]>())
                        as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        }
    }
}

/// One loaded, skinned character: geometry plus the skeleton that deforms
/// it. Both come from the same glTF mesh/skin pair — the source file bundles
/// two independent characters (male, female) sharing the same 60-joint bone
/// naming scheme, which is what `pose.rs` name-matches against.
pub struct SkinnedCharacter {
    pub vertices: Vec<SkinnedVertex>,
    pub indices: Vec<u32>,
    pub skeleton: Skeleton,
}

pub fn load_character(
    document: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    mesh_index: usize,
    skin_index: usize,
) -> SkinnedCharacter {
    let skin = document
        .skins()
        .nth(skin_index)
        .expect("skin index out of range");
    let skeleton = load_skeleton(&skin, buffers);

    let mesh = document
        .meshes()
        .nth(mesh_index)
        .expect("mesh index out of range");
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for primitive in mesh.primitives() {
        let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));

        let positions: Vec<[f32; 3]> = reader
            .read_positions()
            .expect("skinned mesh primitive is missing POSITION attribute")
            .collect();
        let normals: Vec<[f32; 3]> = match reader.read_normals() {
            Some(iter) => iter.collect(),
            None => vec![[0.0, 1.0, 0.0]; positions.len()],
        };
        let joints: Vec<[u16; 4]> = reader
            .read_joints(0)
            .expect("skinned mesh primitive is missing JOINTS_0 attribute")
            .into_u16()
            .collect();
        let weights: Vec<[f32; 4]> = reader
            .read_weights(0)
            .expect("skinned mesh primitive is missing WEIGHTS_0 attribute")
            .into_f32()
            .collect();

        let base_index = vertices.len() as u32;
        for i in 0..positions.len() {
            let joint_indices = joints[i];
            vertices.push(SkinnedVertex {
                position: positions[i],
                normal: normals[i],
                joint_indices: [
                    joint_indices[0] as u32,
                    joint_indices[1] as u32,
                    joint_indices[2] as u32,
                    joint_indices[3] as u32,
                ],
                joint_weights: weights[i],
            });
        }

        if let Some(index_reader) = reader.read_indices() {
            indices.extend(index_reader.into_u32().map(|i| base_index + i));
        }
    }

    SkinnedCharacter {
        vertices,
        indices,
        skeleton,
    }
}

/// Both bundled characters, each with its rig bound to its real floor (the
/// mesh's lowest point, as `gpu.rs` binds it): for tests that care where
/// the ground is, or what the skin does, rather than just the skeleton.
#[cfg(test)]
pub fn test_characters() -> Vec<(SkinnedCharacter, crate::rig::Rig)> {
    let (document, buffers, _images) =
        gltf::import_slice(include_bytes!("../assets/rigged_figures.glb"))
            .expect("failed to parse rigged figures glTF");
    (0..document.skins().count())
        .map(|index| {
            let character = load_character(&document, &buffers, index, index);
            let ground_y = character
                .vertices
                .iter()
                .map(|v| v.position[1])
                .fold(f32::INFINITY, f32::min);
            let rig = crate::rig::Rig::bind(&character.skeleton, ground_y);
            (character, rig)
        })
        .collect()
}

#[cfg(test)]
impl SkinnedCharacter {
    /// Where each vertex lands under `worlds`, skinned on the CPU exactly
    /// as `skinned.wgsl` does on the GPU.
    pub fn skin(&self, worlds: &[glam::Mat4]) -> Vec<glam::Vec3> {
        let skinning = self.skeleton.skinning_matrices_from_worlds(worlds);
        self.vertices
            .iter()
            .map(|vertex| {
                let position = glam::Vec3::from(vertex.position);
                (0..4)
                    .map(|i| {
                        skinning[vertex.joint_indices[i] as usize].transform_point3(position)
                            * vertex.joint_weights[i]
                    })
                    .sum()
            })
            .collect()
    }
}
