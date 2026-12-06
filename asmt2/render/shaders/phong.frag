#version 330 core
in vec3 world_position;
in vec3 world_normal;
in vec3 object_position;
in vec3 object_normal;
in vec4 light_clip_position;
uniform vec3 base_color;
uniform bool use_texture;
uniform sampler2D surface_texture;
uniform float texture_scale;
uniform float specular_scale;
uniform float emission_strength;
uniform vec3 light_position;
uniform vec3 light_color;
uniform vec3 camera_position;
uniform float ambient_strength;
uniform float diffuse_strength;
uniform float specular_strength;
uniform float shininess;
uniform bool use_shadows;
uniform sampler2D shadow_map;
uniform float light_near;
uniform float light_far;
uniform float shadow_bias;
uniform float shadow_texel_size;
out vec4 fragment_color;

vec3 triplanar_texture_color()
{
    vec3 weights = pow(abs(object_normal), vec3(4.0));
    weights = weights / (weights.x + weights.y + weights.z);
    vec3 scaled_position = object_position * texture_scale;
    vec3 color_from_x = texture(surface_texture, scaled_position.yz).rgb;
    vec3 color_from_y = texture(surface_texture, scaled_position.xz).rgb;
    vec3 color_from_z = texture(surface_texture, scaled_position.xy).rgb;
    return color_from_x * weights.x + color_from_y * weights.y + color_from_z * weights.z;
}

float linear_light_depth(float stored_depth)
{
    float normalized_depth = stored_depth * 2.0 - 1.0;
    return 2.0 * light_near * light_far / (light_far + light_near - normalized_depth * (light_far - light_near));
}

float shadow_amount(vec3 normal_direction, vec3 light_direction)
{
    if (light_clip_position.w <= 0.0)
    {
        return 0.0;
    }
    vec3 projected = light_clip_position.xyz / light_clip_position.w * 0.5 + 0.5;
    if (projected.x < 0.0 || projected.x > 1.0 || projected.y < 0.0 || projected.y > 1.0)
    {
        return 0.0;
    }
    float slope = 1.0 - max(dot(normal_direction, light_direction), 0.0);
    float bias = shadow_bias * (1.0 + 3.0 * slope);
    float covered = 0.0;
    for (int offset_x = -2; offset_x <= 2; ++offset_x)
    {
        for (int offset_y = -2; offset_y <= 2; ++offset_y)
        {
            vec2 sample_position = projected.xy + vec2(offset_x, offset_y) * shadow_texel_size;
            float blocker_depth = linear_light_depth(texture(shadow_map, sample_position).r);
            covered += light_clip_position.w - bias > blocker_depth ? 1.0 : 0.0;
        }
    }
    return covered / 25.0;
}

void main()
{
    vec3 normal_direction = normalize(world_normal);
    if (!gl_FrontFacing)
    {
        normal_direction = -normal_direction;
    }
    vec3 surface_color = base_color;
    if (use_texture)
    {
        surface_color = base_color * triplanar_texture_color();
    }
    // phong vectors L (to light), V (to camera), R (reflected light)
    vec3 light_direction = normalize(light_position - world_position);
    vec3 view_direction = normalize(camera_position - world_position);
    vec3 reflected_direction = reflect(-light_direction, normal_direction);
    // diffuse = max(N.L, 0)
    float diffuse_amount = max(dot(normal_direction, light_direction), 0.0);
    float specular_amount = 0.0;
    if (diffuse_amount > 0.0)
    {
        // specular = (V.R)^shininess
        specular_amount = pow(max(dot(view_direction, reflected_direction), 0.0), shininess);
    }
    float lit_amount = 1.0;
    // shadow map test, 1 = lit, 0 = fully shadowed
    if (use_shadows)
    {
        lit_amount = 1.0 - shadow_amount(normal_direction, light_direction);
    }
    // ambient + lit * (diffuse + specular)
    vec3 ambient_part = ambient_strength * surface_color;
    vec3 diffuse_part = diffuse_strength * diffuse_amount * surface_color * light_color;
    vec3 specular_part = specular_strength * specular_scale * specular_amount * light_color;
    vec3 emission_part = emission_strength * surface_color;
    vec3 final_color = ambient_part + emission_part + lit_amount * (diffuse_part + specular_part);
    fragment_color = vec4(min(final_color, vec3(1.0)), 1.0);
}
