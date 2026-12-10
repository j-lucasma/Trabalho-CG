import numpy as np


def vec3(x, y, z):
    return np.array([float(x), float(y), float(z)], dtype=np.float64)


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    if v.ndim == 1:
        n = np.linalg.norm(v)
        return v / n if n > 1e-12 else np.zeros_like(v)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-12, v / np.where(n > 1e-12, n, 1.0), 0.0)


def translation(tx, ty, tz):
    M = np.eye(4, dtype=np.float64)
    M[0, 3] = tx
    M[1, 3] = ty
    M[2, 3] = tz
    return M


def scale(sx, sy, sz, pivot=None):
    M = np.eye(4, dtype=np.float64)
    M[0, 0] = sx
    M[1, 1] = sy
    M[2, 2] = sz
    if pivot is not None:
        px, py, pz = pivot
        return translation(px, py, pz) @ M @ translation(-px, -py, -pz)
    return M


def rotation_x(angle_deg, pivot=None):
    rad = np.radians(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    M = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0,   c,  -s, 0.0],
        [0.0,   s,   c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    if pivot is not None:
        px, py, pz = pivot
        return translation(px, py, pz) @ M @ translation(-px, -py, -pz)
    return M


def rotation_y(angle_deg, pivot=None):
    rad = np.radians(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    M = np.array([
        [  c, 0.0,   s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [ -s, 0.0,   c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    if pivot is not None:
        px, py, pz = pivot
        return translation(px, py, pz) @ M @ translation(-px, -py, -pz)
    return M


def rotation_z(angle_deg, pivot=None):
    rad = np.radians(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    M = np.array([
        [  c,  -s, 0.0, 0.0],
        [  s,   c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    if pivot is not None:
        px, py, pz = pivot
        return translation(px, py, pz) @ M @ translation(-px, -py, -pz)
    return M


def rotation_axis_basis_change(axis, angle_deg, pivot=None):
    """
    Rotação em torno de um eixo arbitrário via Mudança de Sistemas de Coordenadas.
    Constrói base ortonormal direita (v, w, u) onde u é o eixo normalizado,
    alinha u ao eixo Z via B, aplica Rz(theta) e retorna ao mundo via B^T.
    """
    u = normalize(axis)
    if np.linalg.norm(u) < 1e-12:
        return np.eye(4, dtype=np.float64)

    aux = vec3(1.0, 0.0, 0.0) if abs(u[0]) < 0.9 else vec3(0.0, 1.0, 0.0)
    v = normalize(np.cross(aux, u))
    w = np.cross(u, v)

    B = np.eye(4, dtype=np.float64)
    B[0, :3] = v
    B[1, :3] = w
    B[2, :3] = u

    R = B.T @ rotation_z(angle_deg) @ B
    if pivot is not None:
        px, py, pz = pivot
        return translation(px, py, pz) @ R @ translation(-px, -py, -pz)
    return R


def rotation_axis_quaternion(axis, angle_deg, pivot=None):
    """
    Rotação em torno de um eixo arbitrário via Quatérnios unitários.
    q = (cos(theta/2), u * sin(theta/2)), gerando a matriz equivalente a q * p * q^-1.
    """
    u = normalize(axis)
    if np.linalg.norm(u) < 1e-12:
        return np.eye(4, dtype=np.float64)

    half = np.radians(angle_deg) * 0.5
    w = np.cos(half)
    x, y, z = u * np.sin(half)

    R = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),       0.0],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),       0.0],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y), 0.0],
        [0.0,                         0.0,                         0.0,                         1.0],
    ], dtype=np.float64)

    if pivot is not None:
        px, py, pz = pivot
        return translation(px, py, pz) @ R @ translation(-px, -py, -pz)
    return R


def shear(xy=0.0, xz=0.0, yx=0.0, yz=0.0, zx=0.0, zy=0.0, pivot=None):
    """
    Matriz de cisalhamento 3D:
      x' = x + xy*y + xz*z
      y' = yx*x + y + yz*z
      z' = zx*x + zy*y + z
    """
    M = np.array([
        [1.0,  xy,  xz, 0.0],
        [ yx, 1.0,  yz, 0.0],
        [ zx,  zy, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    if pivot is not None:
        px, py, pz = pivot
        return translation(px, py, pz) @ M @ translation(-px, -py, -pz)
    return M


def reflection_plane(point, normal):
    """
    Espelho (reflexão) em relação a um plano arbitrário definido por
    um ponto P0 e um vetor normal n, usando matriz de Householder:
      H = I - 2 * (n * n^T)
      M = T(P0) * H * T(-P0)
    """
    n = normalize(normal)
    if np.linalg.norm(n) < 1e-12:
        return np.eye(4, dtype=np.float64)

    H = np.eye(4, dtype=np.float64)
    H[:3, :3] -= 2.0 * np.outer(n, n)
    px, py, pz = point
    return translation(px, py, pz) @ H @ translation(-px, -py, -pz)


def transform_points(M, pts):
    """Aplica matriz 4x4 a um conjunto de pontos (N, 3)."""
    pts = np.asarray(pts, dtype=np.float64)
    return pts @ M[:3, :3].T + M[:3, 3]


def transform_vectors(M, vecs):
    """Aplica a parte linear 3x3 de M a um conjunto de vetores (N, 3)."""
    vecs = np.asarray(vecs, dtype=np.float64)
    return vecs @ M[:3, :3].T
