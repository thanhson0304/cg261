#version 330 core
in vec3 surface_position;
in vec3 surface_normal;
in vec3 surface_color;
in vec2 texture_coordinate;
uniform vec3 object_color;
uniform bool use_vertex_colors;
uniform bool use_texture;
uniform sampler2D surface_texture;
uniform vec3 light_position;
uniform vec3 light_color;
uniform vec3 camera_position;
uniform float ambient_strength;
uniform float diffuse_strength;
uniform float specular_strength;
uniform float shininess;
out vec4 fragment_color;

void main()
{
    vec3 normal_direction = normalize(surface_normal);
    if (!gl_FrontFacing)
    {
        normal_direction = -normal_direction;
    }
    vec3 base_color = use_vertex_colors ? surface_color : object_color;
    if (use_texture)
    {
        base_color = texture(surface_texture, texture_coordinate).rgb;
    }
    vec3 light_direction = normalize(light_position - surface_position);
    vec3 view_direction = normalize(camera_position - surface_position);
    vec3 reflected_direction = reflect(-light_direction, normal_direction);
    float diffuse_amount = max(dot(normal_direction, light_direction), 0.0);
    float specular_amount = 0.0;
    if (diffuse_amount > 0.0)
    {
        specular_amount = pow(max(dot(view_direction, reflected_direction), 0.0), shininess);
    }
    vec3 ambient_part = ambient_strength * base_color;
    vec3 diffuse_part = diffuse_strength * diffuse_amount * base_color * light_color;
    vec3 specular_part = specular_strength * specular_amount * light_color;
    fragment_color = vec4(ambient_part + diffuse_part + specular_part, 1.0);
}
