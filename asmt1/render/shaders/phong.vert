#version 330 core
layout(location = 0) in vec3 vertex_position;
layout(location = 1) in vec3 vertex_normal;
layout(location = 2) in vec3 vertex_color;
layout(location = 3) in vec2 vertex_texture_coordinate;
uniform mat4 model_matrix;
uniform mat4 view_matrix;
uniform mat4 projection_matrix;
uniform mat3 normal_matrix;
out vec3 surface_position;
out vec3 surface_normal;
out vec3 surface_color;
out vec2 texture_coordinate;

void main()
{
    vec4 world_position = model_matrix * vec4(vertex_position, 1.0);
    surface_position = world_position.xyz;
    surface_normal = normal_matrix * vertex_normal;
    surface_color = vertex_color;
    texture_coordinate = vertex_texture_coordinate;
    gl_Position = projection_matrix * view_matrix * world_position;
}
