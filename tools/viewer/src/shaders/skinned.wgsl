struct Camera {
    view_proj: mat4x4<f32>,
};
@group(0) @binding(0)
var<uniform> camera: Camera;

struct Model {
    transform: mat4x4<f32>,
    normal_transform: mat4x4<f32>,
};
@group(1) @binding(0)
var<uniform> model: Model;

@group(2) @binding(0)
var<storage, read> joints: array<mat4x4<f32>>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) joint_indices: vec4<u32>,
    @location(3) joint_weights: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_normal: vec3<f32>,
};

@vertex
fn vs_main(v: VertexInput) -> VertexOutput {
    let skin_matrix =
        joints[v.joint_indices.x] * v.joint_weights.x +
        joints[v.joint_indices.y] * v.joint_weights.y +
        joints[v.joint_indices.z] * v.joint_weights.z +
        joints[v.joint_indices.w] * v.joint_weights.w;

    let skinned_position = skin_matrix * vec4<f32>(v.position, 1.0);
    let skinned_normal = (skin_matrix * vec4<f32>(v.normal, 0.0)).xyz;

    let world_position = model.transform * skinned_position;

    var out: VertexOutput;
    out.clip_position = camera.view_proj * world_position;
    out.world_normal = normalize((model.normal_transform * vec4<f32>(skinned_normal, 0.0)).xyz);
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(0.4, 0.8, 0.5));
    let ambient = 0.35;
    let diffuse = max(dot(in.world_normal, light_dir), 0.0) * 0.65;
    let base_color = vec3<f32>(0.8, 0.75, 0.7);
    let color = base_color * (ambient + diffuse);
    return vec4<f32>(color, 1.0);
}

// Wireframe: the skinned mesh's edges, drawn as lines in flat blue.
@fragment
fn fs_wire(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(0.42, 0.68, 0.95, 1.0);
}

// X-ray: the shaded mesh made see-through (drawn without writing depth), so
// the skeleton and joints inside stay visible.
@fragment
fn fs_xray(in: VertexOutput) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(0.4, 0.8, 0.5));
    let shade = 0.45 + max(dot(in.world_normal, light_dir), 0.0) * 0.55;
    return vec4<f32>(vec3<f32>(0.62, 0.72, 0.85) * shade, 0.22);
}
