## Description #############################################################################
#
# Utilities for creating matrices for the OpenGL application.
#
############################################################################################

using GLFW
using ModernGL
using LinearAlgebra
using StaticArrays

"""
    camera_matrix(eye::AbstractVector, center::AbstractVector, up::AbstractVector) -> SMatrix{4, 4, GLfloat}

Create a camera/view matrix given the `eye` position, `center` target point, and `up`
vector.
"""
function camera_matrix(eye::AbstractVector, center::AbstractVector, up::AbstractVector)
    f  = center - eye
    f  = f / norm(f)

    s = f × up
    s = s / norm(s)

    u = s × f

    m = @SMatrix GLfloat[
        s[1]  u[1] -f[1]  -(s ⋅ eye)
        s[2]  u[2] -f[2]  -(u ⋅ eye)
        s[3]  u[3] -f[3]   (f ⋅ eye)
         0     0     0        1
    ]

    return m
end

"""
    perspective_matrix(fov::Number, aspect::Number, znear::Number, zfar::Number) -> SMatrix{4, 4, GLfloat}

Create a perspective projection matrix where `fov` is the field of view in degrees, `aspect`
is the aspect ratio, and `znear` and `zfar` are the near and far clipping planes.
"""
function perspective_matrix(fov::Number, aspect::Number, znear::Number, zfar::Number)
    inv_Δz = 1 / (znear - zfar)

    f  = 1 / tand(fov / 2)
    Sx = f / aspect
    Sy = f
    Sz = (zfar  + znear) * inv_Δz
    Pz = (2zfar * znear) * inv_Δz

    m = @SMatrix GLfloat[
        Sx  0  0  0
         0 Sy  0  0
         0  0 Sz Pz
         0  0 -1  0
    ]
    return m
end

"""
    projection_matrix!(window::GLFW.Window, program::GLuint; kwargs...) -> Nothing

Configure the projection matrix uniform in the given shader program and set up a
framebuffer size callback to update it on window resize.

# Keywords

- `fov::Number`: Camera field of view [deg].
    (**Default**: `45`)
- `location::String`: Uniform location in the shader program.
    (**Default**: `"uProj"`)
- `znear::Number`: Near clipping plane.
    (**Default**: `0.1`)
- `zfar::Number`: Far clipping plane.
    (**Default**: `1000.0`)
"""
function projection_matrix!(
    window::GLFW.Window,
    program::GLuint;
    fov::Number = 45,
    location::String = "uProj",
    znear::Number = 0.1,
    zfar::Number = 1000.0,
)
    width, height = GLFW.GetFramebufferSize(window)
    T = typeof(width)
    aspect = height > 0 ? width / height : one(T)

    proj_loc = glGetUniformLocation(program, location)
    proj_matrix = perspective_matrix(fov, aspect, znear, zfar)
    glUniformMatrix4fv(proj_loc, 1, GL_FALSE, proj_matrix)

    GLFW.SetFramebufferSizeCallback(
        window,
        (win, width, height) -> begin
            T = typeof(width)
            aspect = height > 0 ? width / height : one(T)
            proj_matrix = perspective_matrix(fov, aspect, znear, zfar)
            glUniformMatrix4fv(proj_loc, 1, GL_FALSE, proj_matrix)
            return nothing
        end
    )

    return nothing
end