#version 330 core
layout(location = 0) in vec3 vertex_position;
layout(location = 1) in vec3 vertex_normal;
layout(location = 2) in vec3 vertex_color;
uniform mat4 model_matrix;
uniform mat4 view_matrix;
uniform mat4 projection_matrix;
uniform mat3 normal_matrix;
uniform vec3 object_color;
uniform bool use_vertex_colors;
uniform vec3 light_position;
uniform vec3 light_color;
uniform vec3 camera_position;
uniform float ambient_strength;
uniform float diffuse_strength;
uniform float specular_strength;
uniform float shininess;
out vec3 front_side_color;
out vec3 back_side_color;

vec3 phong_reflection(vec3 surface_normal, vec3 surface_position, vec3 base_color)
{
    vec3 light_direction = normalize(light_position - surface_position);
    vec3 view_direction = normalize(camera_position - surface_position);
    vec3 reflected_direction = reflect(-light_direction, surface_normal);
    float diffuse_amount = max(dot(surface_normal, light_direction), 0.0);
    float specular_amount = 0.0;
    if (diffuse_amount > 0.0)
    {
        specular_amount = pow(max(dot(view_direction, reflected_direction), 0.0), shininess);
    }
    vec3 ambient_part = ambient_strength * base_color;
    vec3 diffuse_part = diffuse_strength * diffuse_amount * base_color * light_color;
    vec3 specular_part = specular_strength * specular_amount * light_color;
    return ambient_part + diffuse_part + specular_part;
}

void main()
{
    vec4 world_position = model_matrix * vec4(vertex_position, 1.0);
    vec3 world_normal = normalize(normal_matrix * vertex_normal);
    vec3 base_color = use_vertex_colors ? vertex_color : object_color;
    front_side_color = phong_reflection(world_normal, world_position.xyz, base_color);
    back_side_color = phong_reflection(-world_normal, world_position.xyz, base_color);
    gl_Position = projection_matrix * view_matrix * world_position;
}
