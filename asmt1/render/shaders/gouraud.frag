#version 330 core
in vec3 front_side_color;
in vec3 back_side_color;
out vec4 fragment_color;

void main()
{
    vec3 lit_color = gl_FrontFacing ? front_side_color : back_side_color;
    fragment_color = vec4(lit_color, 1.0);
}
