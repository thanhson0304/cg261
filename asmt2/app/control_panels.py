from imgui_bundle import imgui

from scene.scene_state import material_choice, object_state

section_open = imgui.TreeNodeFlags_.default_open
section_closed = imgui.TreeNodeFlags_.none
problem_color = imgui.ImVec4(1.0, 0.45, 0.35, 1.0)
good_color = imgui.ImVec4(0.45, 0.9, 0.5, 1.0)
no_texture_label = "none"


def edit_float(application, label, value, low, high):
    changed, new_value = imgui.slider_float(label, value, low, high)
    if changed:
        application.mark_dirty()
    return new_value


def edit_vector(application, label, values, low, high):
    changed, new_values = imgui.slider_float3(label, values, low, high)
    if changed:
        application.mark_dirty()
    return new_values


def edit_color(application, label, values):
    changed, new_values = imgui.color_edit3(label, values)
    if changed:
        application.mark_dirty()
    return new_values


def edit_choice(application, label, current_name, names):
    current_index = names.index(current_name) if current_name in names else 0
    changed, new_index = imgui.combo(label, current_index, names)
    if changed:
        application.mark_dirty()
    return names[new_index]


def default_materials(catalog, class_name):
    asset = catalog.model_by_name(class_name)
    choices = {}
    for material_name in asset.model.meshes:
        style = catalog.style_of(material_name, asset.model.material_colors[material_name])
        texture = style["textures"][0] if style["textures"] else ""
        choices[material_name] = material_choice(list(style["colors"][0]), texture)
    return choices


def change_object_class(application, item, class_name):
    item.class_name = class_name
    item.materials = default_materials(application.session.catalog, class_name)


def add_object(application):
    session = application.session
    state = session.state
    class_names = session.catalog.class_names()
    used_names = {existing.class_name for existing in state.objects}
    unused_names = [name for name in class_names if name not in used_names]
    new_name = unused_names[0] if unused_names else class_names[0]
    materials = default_materials(session.catalog, new_name)
    state.objects.append(object_state(new_name, 0.0, 0.0, 0.0, session.settings.world_scale, materials))
    application.selected_object = len(state.objects) - 1
    application.mark_dirty()


def remove_selected_object(application):
    state = application.session.state
    if len(state.objects) > 1:
        del state.objects[application.selected_object]
        application.mark_dirty()


def draw_scene_section(application):
    session = application.session
    imgui.text(f"scene {session.state.scene_index} attempt {session.state.scene_attempt}")
    if imgui.button("randomize"):
        application.next_scene()
    imgui.same_line()
    if imgui.button("reload"):
        application.load_scene(session.state.scene_index)
    changed, value = imgui.input_int("scene index", session.state.scene_index, 1, 10, imgui.InputTextFlags_.enter_returns_true)
    if changed:
        application.load_scene(max(1, value))
    settings = session.settings
    _, settings.min_objects = imgui.slider_int("min objects", settings.min_objects, 1, 6)
    _, settings.max_objects = imgui.slider_int("max objects", settings.max_objects, 1, 6)
    settings.max_objects = max(settings.max_objects, settings.min_objects)
    _, settings.max_box_overlap = imgui.slider_float("max box overlap", settings.max_box_overlap, 0.0, 0.9)
    problems = session.analysis.problems
    if problems:
        for problem in problems:
            imgui.text_colored(problem_color, problem)
    else:
        imgui.text_colored(good_color, "labels ok")


def draw_object_section(application):
    session = application.session
    state = session.state
    catalog = session.catalog
    class_names = catalog.class_names()
    for index, item in enumerate(state.objects):
        if imgui.selectable(f"{index + 1} {item.class_name}", index == application.selected_object)[0]:
            application.selected_object = index
    application.selected_object = min(application.selected_object, len(state.objects) - 1)
    item = state.objects[application.selected_object]
    imgui.separator()
    new_class = edit_choice(application, "class", item.class_name, class_names)
    if new_class != item.class_name:
        change_object_class(application, item, new_class)
    region_width = session.settings.region_half_width * 1.5
    region_depth = session.settings.region_half_depth * 1.5
    item.position_x = edit_float(application, "x", item.position_x, -region_width, region_width)
    item.position_z = edit_float(application, "z", item.position_z, -region_depth, region_depth)
    item.yaw_degrees = edit_float(application, "yaw", item.yaw_degrees, -180.0, 180.0)
    item.scale = edit_float(application, "scale", item.scale, 1.0, session.settings.world_scale * 2.0)
    texture_names = [no_texture_label] + catalog.texture_names("detail")
    for material_name, choice in item.materials.items():
        imgui.push_id(material_name)
        choice.color = edit_color(application, material_name, choice.color)
        shown = choice.texture if choice.texture else no_texture_label
        picked = edit_choice(application, "texture", shown, texture_names)
        choice.texture = "" if picked == no_texture_label else picked
        imgui.pop_id()
    if imgui.button("add object"):
        add_object(application)
    imgui.same_line()
    if imgui.button("remove selected"):
        remove_selected_object(application)


def draw_camera_section(application):
    camera = application.session.state.camera
    camera.eye = edit_vector(application, "eye", camera.eye, -30.0, 30.0)
    camera.target = edit_vector(application, "target", camera.target, -10.0, 10.0)
    camera.field_of_view_degrees = edit_float(application, "field of view", camera.field_of_view_degrees, 20.0, 80.0)


def draw_light_section(application):
    light = application.session.state.light
    light.position = edit_vector(application, "position", light.position, -20.0, 20.0)
    light.color = edit_color(application, "color", light.color)
    light.ambient = edit_float(application, "ambient", light.ambient, 0.0, 1.0)
    light.diffuse = edit_float(application, "diffuse", light.diffuse, 0.0, 1.0)
    light.specular = edit_float(application, "specular", light.specular, 0.0, 1.0)
    light.shininess = edit_float(application, "shininess", light.shininess, 1.0, 128.0)
    changed, light.shadows = imgui.checkbox("shadows", light.shadows)
    if changed:
        application.mark_dirty()


def draw_stage_section(application):
    stage = application.session.state.stage
    catalog = application.session.catalog
    stage.floor_texture = edit_choice(application, "floor", stage.floor_texture, catalog.texture_names("floor"))
    stage.floor_tint = edit_color(application, "floor tint", stage.floor_tint)
    stage.wall_texture = edit_choice(application, "wall", stage.wall_texture, catalog.texture_names("wall"))
    stage.wall_tint = edit_color(application, "wall tint", stage.wall_tint)
    stage.wall_z = edit_float(application, "wall z", stage.wall_z, -20.0, 0.0)
    stage.background_color = edit_color(application, "background", stage.background_color)


def draw_dataset_section(application):
    writer = application.writer
    imgui.text(f"images {writer.image_count()} instances {writer.instance_count()}")
    imgui.text(f"folder {application.output_folder.name}")
    if imgui.button("save current"):
        application.save_current()
    imgui.same_line()
    if imgui.button("screenshot"):
        application.screenshot_requested = True
    _, application.generate_count = imgui.input_int("count", application.generate_count)
    application.generate_count = max(1, application.generate_count)
    if application.remaining:
        imgui.text(f"left {application.remaining}")
    elif imgui.button("generate"):
        application.start_generation()
    if application.status:
        imgui.text(application.status)


def draw_controls(application):
    sections = (
        ("scene", draw_scene_section, section_open),
        ("dataset", draw_dataset_section, section_open),
        ("objects", draw_object_section, section_open),
        ("camera", draw_camera_section, section_closed),
        ("light", draw_light_section, section_closed),
        ("stage", draw_stage_section, section_closed),
    )
    for title, draw_section, flags in sections:
        if imgui.collapsing_header(title, flags):
            draw_section(application)
