#version 330 core
layout(location = 0) in vec3 vertex_position;
layout(location = 1) in vec3 vertex_normal;
uniform mat4 model_matrix;
uniform mat4 view_matrix;
uniform mat4 projection_matrix;
uniform mat3 normal_matrix;
uniform mat4 light_space_matrix;
out vec3 world_position;
out vec3 world_normal;
out vec3 object_position;
out vec3 object_normal;
out vec4 light_clip_position;

void main()
{
    // object space -> world space via model matrix
    vec4 world_point = model_matrix * vec4(vertex_position, 1.0);
    world_position = world_point.xyz;
    // normal matrix = inverse transpose of model, keeps normals correct under scaling
    world_normal = normal_matrix * vertex_normal;
    object_position = vertex_position;
    object_normal = vertex_normal;
    light_clip_position = light_space_matrix * world_point;
    // mvp, final screen position
    gl_Position = projection_matrix * view_matrix * world_point;
}
