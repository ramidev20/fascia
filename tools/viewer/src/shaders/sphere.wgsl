struct Camera {
    view_proj: mat4x4<f32>,
};
@group(0) @binding(0)
var<uniform> camera: Camera;

struct VertexInput {
    @location(0) position: vec3<f32>,
};

struct InstanceInput {
    @location(1) i_position: vec3<f32>,
    @location(2) i_radius: f32,
    @location(3) i_color: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vs_main(model: VertexInput, instance: InstanceInput) -> VertexOutput {
    var out: VertexOutput;
    let world_position = model.position * instance.i_radius + instance.i_position;
    out.clip_position = camera.view_proj * vec4<f32>(world_position, 1.0);
    out.color = instance.i_color;
    // A unit sphere's position is its own normal.
    out.normal = model.position;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let light_dir = normalize(vec3<f32>(0.4, 0.8, 0.5));
    let shade = 0.55 + max(dot(normalize(in.normal), light_dir), 0.0) * 0.45;
    return vec4<f32>(in.color * shade, 1.0);
}
