using ModernGL
using FileIO
using ImageCore

include("./glmatrices.jl")
include("./glutils.jl")

############################################################################################
#                                        Constants                                         #
############################################################################################

# Define the colors used for the particles.
const _COLORS = (
    (1.0,  0.5,  0.5),
    (1.0,  0.75, 0.5),
    (1.0,  1.0,  0.5),
    (0.75, 1.0,  0.5),
    (0.5,  1.0,  0.5),
    (0.5,  1.0,  0.75),
    (0.5,  1.0,  1.0),
    (0.5,  0.75, 1.0),
    (0.5,  0.5,  1.0),
    (0.75, 0.5,  1.0),
    (1.0,  0.5,  1.0),
    (1.0,  0.5,  0.75)
)

############################################################################################
#                                     Particle System                                      #
############################################################################################

"""
    mutable struct Particle

Structure representing a single particle in the particle system.

# Fields

- `position::SVector{3, Float32}`: The current position of the particle.
- `velocity::SVector{3, Float32}`: The current velocity of the particle.
- `gravity::SVector{3, Float32}`: The gravity vector affecting the particle.
- `life::Float32`: The remaining life of the particle (from 1.0 to 0.0).
- `fade::Float32`: The rate at which the particle fades.
- `color::SVector{3, Float32}`: The RGB color of the particle.
"""
mutable struct Particle
    position::SVector{3, Float32}
    velocity::SVector{3, Float32}
    gravity::SVector{3, Float32}

    life::Float32
    fade::Float32
    color::SVector{3, Float32}
end

"""
    initialize_particles(num_particles::Int) -> Vector{Particle}

Initialize a vector of `num_particles` particles with random positions and velocities.
"""
function initialize_particles(num_particles::Int)
    particles = Vector{Particle}(undef, num_particles)
    reinitialize_particles!(particles)
    return particles
end

"""
    reinitialize_particles!(particles::Vector{Particle}) -> Nothing

Reinitialize the particles in `particles` with random positions and velocities.
"""
function reinitialize_particles!(particles::Vector{Particle})
    num_particles = length(particles)

    @inbounds for i in 1:num_particles
        color_id = (12 * (i - 1)) ÷ num_particles + 1
        r, g, b  = _COLORS[color_id]

        position = @SVector zeros(Float32, 3)
        velocity = 2 .* (@SVector rand(Float32, 3)) .- 1
        color    = SVector{3, Float32}(r, g, b)

        gravity = @SVector Float32[0.0, -0.0008f0, 0.0]
        fade    = 0.1f0rand(Float32) + 0.003f0
        life    = 1.0f0

        particles[i - 1 + begin] = Particle(position, velocity, gravity, life, fade, color)
    end

    return nothing
end

"""
    update_particles!(particles::Vector{Particle}, x_speed_offset::Number, y_speed_offset::Number, color_state::Int) -> Nothing

Update the `particles` by applying velocity, gravity, and fading. Respawn particles that
have expired. `x_speed_offset` and `y_speed_offset` are added to the initial velocity of
respawned particles. The `color_state` determines the color of respawned particles.
"""
function update_particles!(
    particles::Vector{Particle},
    x_speed_offset::Number,
    y_speed_offset::Number,
    color_state::Int
)
    for p in particles
        p.velocity += p.gravity
        p.position += p.velocity
        p.life     -= p.fade

        # Respawn particle if life ended.
        if p.life < 0
            r, g, b = _COLORS[color_state]

            p.position = @SVector Float32[0.0, 0.0, 0.0]
            p.life     = 1.0f0
            p.fade     = 0.1f0rand(Float32) + 0.003f0
            p.color    = SVector{3, Float32}(r, g, b)

            p.velocity = @SVector [
                0.06 * rand(Float32) - 0.03 + x_speed_offset
                0.06 * rand(Float32) - 0.03 + y_speed_offset
                0.06 * rand(Float32) - 0.03
            ]
        end
    end

    return nothing
end

"""
    update_vertice_colors!(colors::Vector{GLfloat}, particles::Vector{Particle}; kwargs...) -> Nothing

Update the colors of the vertices based on the particle colors.
"""
function update_vertice_colors!(colors::Vector{GLfloat}, particles::Vector{Particle})
    len_colors = length(colors)

    k = firstindex(colors)
    @inbounds for p in particles
        k + 24 >= len_colors && break

        life = p.life

        for _ in 1:6
            colors[k]     = p.color[1]
            colors[k + 1] = p.color[2]
            colors[k + 2] = p.color[3]
            colors[k + 3] = life
            k += 4
        end
    end

    return nothing
end

"""
    update_vertices!(vertices::Vector{GLfloat}, particles::Vector{Particle}; kwargs...) -> Nothing

Update the vertex positions in `vertices` based on the position of the `particles`.

# Keywords

- `edge_length::Float32`: The length of the edges in the square representing each particle.
    (**Default**: `1.0f0`)
"""
function update_vertices!(
    vertices::Vector{GLfloat},
    particles::Vector{Particle};
    edge_length::Float32 = 1.0f0
)
    len_vertices = length(vertices)

    k = firstindex(vertices)
    @inbounds for particle in particles
        k + 12 >= len_vertices && break

        p = particle.position

        vertices[k]     = p[1] - edge_length / 2
        vertices[k + 1] = p[2] - edge_length / 2
        vertices[k + 2] = p[3]
        k += 3

        vertices[k]     = p[1] - edge_length / 2
        vertices[k + 1] = p[2] + edge_length / 2
        vertices[k + 2] = p[3]
        k += 3

        vertices[k]     = p[1] + edge_length / 2
        vertices[k + 1] = p[2] - edge_length / 2
        vertices[k + 2] = p[3]
        k += 3

        vertices[k]     = p[1] + edge_length / 2
        vertices[k + 1] = p[2] - edge_length / 2
        vertices[k + 2] = p[3]
        k += 3

        vertices[k]     = p[1] - edge_length / 2
        vertices[k + 1] = p[2] + edge_length / 2
        vertices[k + 2] = p[3]
        k += 3

        vertices[k]     = p[1] + edge_length / 2
        vertices[k + 1] = p[2] + edge_length / 2
        vertices[k + 2] = p[3]
        k += 3
    end

    return nothing
end

"""
    update_tex_coordinates!(tex_coordinates::Vector{GLfloat}) -> Nothing

Update the texture coordinates of the particles.
"""
function update_tex_coordinates!(tex_coordinates::Vector{GLfloat})
    num_particles = length(tex_coordinates) ÷ 12

    i = firstindex(tex_coordinates)
    for p in 1:num_particles
        tex_coordinates[i]      = 0
        tex_coordinates[i + 1]  = 0

        tex_coordinates[i + 2]  = 0
        tex_coordinates[i + 3]  = 1

        tex_coordinates[i + 4]  = 1
        tex_coordinates[i + 5]  = 0

        tex_coordinates[i + 6]  = 1
        tex_coordinates[i + 7]  = 0

        tex_coordinates[i + 8]  = 0
        tex_coordinates[i + 9]  = 1

        tex_coordinates[i + 10] = 1
        tex_coordinates[i + 11] = 1

        i += 12
    end

    return nothing
end

############################################################################################
#                                           Main                                           #
############################################################################################

"""
    run() -> Nothing

Run the main loop of the application.
"""
function run()
    num_particles = 1000

    GLFW.Init()

    window = create_opengl_window(
        800,
        600,
        title = "NeHe Lesson 19 - Julia/ModernGL",
        verbose = true
    )

    glClearColor(0.0, 0.0, 0.0, 1.0)

    # == Shaders ===========================================================================

    vert_source = """
        #version 410 core

        layout(location = 0) in vec3 in_position;
        layout(location = 1) in vec2 in_texCoord;
        layout(location = 2) in vec4 in_color;

        uniform mat4 uProj;
        uniform mat4 uView;

        out vec2 vTexCoord;
        out vec4 vColor;

        void main(void)
        {
            gl_Position = uProj * uView * vec4(in_position, 1.0);
            vTexCoord = in_texCoord;
            vColor = in_color;
        }
        """

    frag_source = """
        #version 410 core

        in vec2 vTexCoord;
        in vec4 vColor;

        uniform sampler2D tex0;

        out vec4 frag_color;

        void main(void)
        {
            vec4 texColor = texture(tex0, vTexCoord);

            // We will discard pixels that are almost black in the texture.
            //if (texColor.r + texColor.g + texColor.b < 0.2)
              // discard;

            frag_color = texColor * vColor;
        }
        """

    vert_shader = compile_shader(GL_VERTEX_SHADER, vert_source)
    frag_shader = compile_shader(GL_FRAGMENT_SHADER, frag_source)
    program     = create_opengl_program(vert_shader, frag_shader)

    # == Texture ===========================================================================

    # Load the texture into the index 0 and assign to the location `tex0`.
    load_texture(0, "./Particle-transparent.png")
    glUniform1i(glGetUniformLocation(program, "tex0"), 0)

    # == Vertices, Texture Coordinates and Colors ==========================================

    # Allocate the arrays.
    vertices        = zeros(GLfloat, 18num_particles)
    tex_coordinates = zeros(GLfloat, 12num_particles)
    tex_colors      = zeros(GLfloat, 24num_particles)

    # Update the texture coordinates that will be fixed.
    update_tex_coordinates!(tex_coordinates)

    # == VBO and VAO =======================================================================

    # Create the buffers in the GPU memory.
    vertex_vbo         = create_opengl_vbo(vertices)
    tex_coordinate_vbo = create_opengl_vbo(tex_coordinates)
    tex_color_vbo      = create_opengl_vbo(tex_colors)

    vao = create_opengl_vao(
        [
            (vertex_vbo,         GL_ARRAY_BUFFER, 3, GL_FLOAT),
            (tex_coordinate_vbo, GL_ARRAY_BUFFER, 2, GL_FLOAT),
            (tex_color_vbo,      GL_ARRAY_BUFFER, 4, GL_FLOAT)
        ]
    )

    # == Matrices ==========================================================================

    # -- Projection Matrix -----------------------------------------------------------------

    configure_projection_matrix!(window, program; location = "uProj")

    # -- View Matrix -----------------------------------------------------------------------

    view_loc = glGetUniformLocation(program, "uView")

    view_matrix = camera_matrix(
        (@SVector [0, 0, 40]),
        (@SVector [0, 0,  0]),
        (@SVector [0, 1,  0])
    )

    glUniformMatrix4fv(view_loc, 1, GL_FALSE, view_matrix)

    # == Main Loop =========================================================================

    particles = initialize_particles(num_particles)
    update_vertices!(vertices, particles)

    glEnable(GL_CULL_FACE)
    glCullFace(GL_BACK)
    glFrontFace(GL_CW)

    glDisable(GL_DEPTH_TEST)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)

    # Variables to control the color.
    color_state       = 1
    color_state_delay = 0
    color_rainbow     = true

    # Variables to control the initial speed offset.
    x_speed_offset = 0.0
    y_speed_offset = 0.0

    tab_pressed = true

    @report_fps override_line = true while !GLFW.WindowShouldClose(window)
        GLFW.PollEvents()

        # == Key Handling ==================================================================

        if GLFW.GetKey(window, GLFW.KEY_SPACE) == GLFW.PRESS
            color_state = color_state % 12 + 1
            color_rainbow = false
        end

        if GLFW.GetKey(window, GLFW.KEY_ENTER) == GLFW.PRESS
            color_rainbow = true
        end

        if GLFW.GetKey(window, GLFW.KEY_RIGHT) == GLFW.PRESS
            x_speed_offset = min(x_speed_offset + 0.001, 0.2)
        end

        if GLFW.GetKey(window, GLFW.KEY_LEFT) == GLFW.PRESS
            x_speed_offset = max(x_speed_offset - 0.001, -0.2)
        end

        if GLFW.GetKey(window, GLFW.KEY_UP) == GLFW.PRESS
            y_speed_offset = min(y_speed_offset + 0.001, 0.2)
        end

        if GLFW.GetKey(window, GLFW.KEY_DOWN) == GLFW.PRESS
            y_speed_offset = max(y_speed_offset - 0.001, -0.2)
        end

        if GLFW.GetKey(window, GLFW.KEY_TAB) == GLFW.PRESS
            tab_pressed = true
            reinitialize_particles!(particles)
            update_vertices!(vertices, particles)
            update_vertice_colors!(tex_colors, particles)
        end

        if tab_pressed && GLFW.GetKey(window, GLFW.KEY_TAB) == GLFW.RELEASE
            tab_pressed = false
        end

        # == Color Algorithm ===============================================================

        if color_rainbow && color_state_delay > 25
            color_state = color_state % 12 + 1
            color_state_delay = 0
        end

        color_state_delay += 1

        # == Update Particles ==============================================================

        if !tab_pressed
            update_particles!(particles, x_speed_offset, y_speed_offset, color_state)
            update_vertices!(vertices, particles)
            update_vertice_colors!(tex_colors, particles)
        end

        # == Render Scene ==================================================================

        glBindBuffer(GL_ARRAY_BUFFER, vertex_vbo)
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(vertices), vertices)

        glBindBuffer(GL_ARRAY_BUFFER, tex_color_vbo)
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(tex_colors), tex_colors)

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glBindVertexArray(vao)
        glDrawArrays(GL_TRIANGLES, 0, 6num_particles)

        GLFW.SwapBuffers(window)
    end

    GLFW.DestroyWindow(window)

    # HACK: We need to wait for events before terminating GLFW to close the window properly.
    GLFW.WaitEvents()

    GLFW.Terminate()

    return nothing
end

run()