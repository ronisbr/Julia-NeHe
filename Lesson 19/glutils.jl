## Description #############################################################################
#
# Utilities for working with OpenGL in Julia.
#
############################################################################################

using FileIO
using GLFW
using ModernGL
using IndirectArrays
using StaticArrays

# Dictionary to map shader types to human-readable names for error reporting.
const _SHADER_NAME = Dict(
    GL_FRAGMENT_SHADER        => "Fragment shader",
    GL_GEOMETRY_SHADER        => "Geometry shader",
    GL_TESS_CONTROL_SHADER    => "Tessellation control shader",
    GL_TESS_EVALUATION_SHADER => "Tessellation evaluation shader",
    GL_VERTEX_SHADER          => "Vertex shader",
)

# Named tuple type for specifying VBO attributes in VAO creation.
_VAO_NT = @NamedTuple begin
    vbo::GLuint
    target::GLenum
    vsize::GLsizei
    type::GLenum
end

"""
    compile_shader(shader_type::GLenum, source::String) -> GLuint

Compile a shader of type `shader_type` from the provided GLSL `source` code.
"""
function compile_shader(shader_type::GLenum, source::String)
    shader = glCreateShader(shader_type)
    glShaderSource(shader, 1, Ptr{GLchar}[pointer(source)], C_NULL)
    glCompileShader(shader)

    status = Ref{GLint}(0)
    glGetShaderiv(shader, GL_COMPILE_STATUS, status)

    if status[] == GL_FALSE
        log_length = Ref{GLint}(0)
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, log_length)

        buf = Vector{UInt8}(undef, max(log_length[], 1))
        glGetShaderInfoLog(shader, length(buf), C_NULL, Ptr{GLchar}(pointer(buf)))

        msg = String(transcode(UInt8, buf))

        shader_name = get(_SHADER_NAME, shader_type, "Shader")

        throw(ErrorException("$shader_name compilation failed:\n$msg"))
    end

    return shader
end

"""
    create_opengl_program(shaders...) -> GLuint

Create an OpenGL program by linking the provided `shaders`.
"""
function create_opengl_program(shaders...)
    program = glCreateProgram()

    for shader in shaders
        glAttachShader(program, shader)
    end

    glLinkProgram(program)

    status = Ref{GLint}(0)
    glGetProgramiv(program, GL_LINK_STATUS, status)

    if status[] == GL_FALSE
        log_length = Ref{GLint}(0)
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, log_length)

        buf = Vector{UInt8}(undef, max(log_length[], 1))
        glGetProgramInfoLog(program, length(buf), C_NULL, Ptr{GLchar}(pointer(buf)))

        msg = String(transcode(UInt8, buf))

        throw(ErrorException("Program linking failed:\n$msg"))
    end

    glUseProgram(program)

    return program
end

"""
    create_opengl_vbo(data::AbstractArray) -> GLuint

Create an OpenGL Vertex Buffer Object (VBO) from the provided `data`.
"""
function create_opengl_vbo(data::AbstractArray)
    vbo = Ref{GLuint}(0)
    glGenBuffers(1, vbo)
    glBindBuffer(GL_ARRAY_BUFFER, vbo[])
    glBufferData(GL_ARRAY_BUFFER, sizeof(data), data, GL_STATIC_DRAW)
    return vbo[]
end

"""
    create_opengl_vao(vbos::AbstractVector) -> GLuint

Create an OpenGL Vertex Array Object (VAO) from the provided vector of Vector Buffer Objects
(VBO) specifications. The VBO specifications should be named tuples with the following
fields:

- `vbo::GLuint`: The VBO identifier.
- `target::GLenum`: The buffer target (e.g., `GL_ARRAY_BUFFER`).
- `vsize::GLsizei`: The number of components per vertex attribute.
- `type::GLenum`: The data type of each component (e.g., `GL_FLOAT`).
"""
create_opengl_vao(vbos::AbstractVector) = create_opengl_vao(Vector{_VAO_NT}(vbos))

function create_opengl_vao(vbos::Vector{_VAO_NT})
    id = 0

    vao = Ref{GLuint}(0)
    glGenVertexArrays(1, vao)
    glBindVertexArray(vao[])

    for vbo in vbos
        glBindBuffer(vbo.target, vbo.vbo)
        glVertexAttribPointer(id, vbo.vsize, vbo.type, GL_FALSE, 0, C_NULL)
        glEnableVertexAttribArray(id)

        id += 1
    end

    return vao[]
end

"""
    create_opengl_window(width::Int, height::Int; kwargs...) -> GLFW.Window

Create an OpenGL window using GLFW with the specified `width` and `height`.

# Keywords

- `title::String`: Window title.
    (**Default**: `"OpenGL Window"`)
- `verbose::Bool`: If `true`, prints OpenGL renderer and version information.
    (**Default**: `false`)
"""
function create_opengl_window(
    width::Int,
    height::Int;
    title::String = "OpenGL Window",
    verbose::Bool = false
)
    @static if Sys.isapple()
        GLFW.WindowHint(GLFW.CONTEXT_VERSION_MAJOR, 4)
        GLFW.WindowHint(GLFW.CONTEXT_VERSION_MINOR, 1)
        GLFW.WindowHint(GLFW.OPENGL_PROFILE, GLFW.OPENGL_CORE_PROFILE)
        GLFW.WindowHint(GLFW.OPENGL_FORWARD_COMPAT, GL_TRUE)
    else
        GLFW.DefaultWindowHints()
    end

    # Create the window.
    window = GLFW.CreateWindow(width, height, title)
    window == C_NULL && error("Could not open window with GLFW3.")
    GLFW.MakeContextCurrent(window)
    GLFW.SwapInterval(0)

    # Print debug information if required.
    if verbose
        renderer = unsafe_string(glGetString(GL_RENDERER))
        version  = unsafe_string(glGetString(GL_VERSION))
        println("OpenGL Renderer : $renderer")
        println("OpenGL Version  : $version")
    end

    return window
end

"""
    load_texture(index::Int, path::AbstractString) -> GLuint

Load a texture from the image file at `path` and bind it to the texture unit `index`.
"""
function load_texture(index::Int, path::AbstractString)
    img = load(path)

    # We need to convert the image to a raw array of bytes.
    # img_rgba = convert.(RGBA{N0f8}, img)
    img_rgba = img
    height, width = size(img_rgba)

    ch  = channelview(img_rgba)
    buf = Vector{UInt8}(undef, height * width * 4)

    # Ensure we have an interleaved RGBA8 buffer.
    p = 1
    for y in 1:height, x in 1:width
        r = ch[1, y, x].i
        g = ch[2, y, x].i
        b = ch[3, y, x].i
        a = ch[4, y, x].i

        buf[p]     = r
        buf[p + 1] = g
        buf[p + 2] = b
        buf[p + 3] = a

        p += 4
    end

    glActiveTexture(GL_TEXTURE0 + index)

    tex = Ref{GLuint}(0)
    glGenTextures(1, tex)
    glBindTexture(GL_TEXTURE_2D, index)
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1)

    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA8,
        GLsizei(width),
        GLsizei(height),
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        pointer(buf)
    )

    glGenerateMipmap(GL_TEXTURE_2D)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)

    return tex[]
end

function view(pos::AbstractVector)
    return @SMatrix GLfloat[
        1       0       0  -pos[1]
        0       1       0  -pos[2]
        0       0       1  -pos[3]
        0       0       0        1
    ]
end

"""
    @report_fps(args...) -> Nothing

Macro to report frames per second (FPS) in a loop.

The usage is as follows:

    @report_fps [interval = <seconds>] [override_line = <false | true>] while <cond> ... end

The keyword `interval` specifies the time interval (in seconds) over which to calculate and
report the FPS. The keyword `override_line` determines whether to overwrite the previous FPS
output on the same line (if `true`) or print each FPS value on a new line.
"""
macro report_fps(args...)
    interval      = 1.0
    loop          = nothing
    override_line = false

    # Check if the user provided a custom interval.
    for a in args
        if a isa Expr && a.head === :(=)
            lhs, rhs = a.args

            if lhs === :interval
                interval = rhs
            elseif lhs === :override_line
                override_line = rhs
            else
                error("Usage: @report_fps [interval = <seconds>] [override_line = <false | true>] while <cond> ... end")
            end
        elseif a isa Expr && a.head === :while
            loop = a
        end
    end

    # If we do not find our loop, throw an error.
    loop === nothing &&
        error("Usage: @report_fps [interval = <seconds>] [override_line = <false | true>] while <cond> ... end")

    # Condition and body of the loop.
    cond = loop.args[1]
    body = loop.args[2]

    quote
        local _interval      = $(esc(interval))
        local _override_line = $(esc(override_line))
        local _last_ns       = time_ns()
        local _now_ns        = time_ns()
        local _accum_s       = 0.0
        local _frames        = 0

        while $(esc(cond))
            $(esc(body))

            _now_ns  = time_ns()
            _accum_s += (_now_ns - _last_ns) * 1e-9
            _frames  += 1

            if _accum_s >= _interval
                local _fps

                _fps     = _frames / _accum_s
                _accum_s = 0.0
                _frames  = 0

                _override_line && print("\r")
                print("FPS: $(round(_fps; digits = 2))")
                !_override_line && println()
            end

            _last_ns = _now_ns
        end
    end
end
