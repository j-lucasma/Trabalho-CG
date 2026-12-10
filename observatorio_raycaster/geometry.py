import numpy as np
from math3d import normalize, transform_points, transform_vectors

EPS = 1e-4


def intersect_aabb(ray_o, ray_d, bmin, bmax, max_t):
    """Teste vetorizado de interseção Raio-AABB (método dos slabs)."""
    safe_d = np.where(np.abs(ray_d) > 1e-12, ray_d, np.where(ray_d >= 0.0, 1e-12, -1e-12))
    inv_d = 1.0 / safe_d

    t0 = (bmin - ray_o) * inv_d
    t1 = (bmax - ray_o) * inv_d

    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)

    t_enter = np.max(tmin, axis=1)
    t_exit = np.min(tmax, axis=1)

    return (t_exit >= np.maximum(t_enter, EPS)) & (t_enter < max_t)


class SceneObject:
    """Classe base para objetos do cenário com transformação 4x4 arbitrária."""
    def __init__(self, name, obj_type, material, model_matrix=None):
        self.name = name
        self.obj_type = obj_type
        self.material = material
        self.visible = True
        self.model_matrix = (
            np.eye(4, dtype=np.float64)
            if model_matrix is None
            else np.asarray(model_matrix, dtype=np.float64).copy()
        )
        self.inv_matrix = np.eye(4, dtype=np.float64)
        self.normal_matrix = np.eye(3, dtype=np.float64)
        self.aabb_min = np.zeros(3, dtype=np.float64)
        self.aabb_max = np.zeros(3, dtype=np.float64)
        self._update_cache()

    def _local_bounds(self):
        return np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])

    def _update_cache(self):
        self.inv_matrix = np.linalg.inv(self.model_matrix)
        self.normal_matrix = self.inv_matrix[:3, :3].T
        lmin, lmax = self._local_bounds()
        corners = np.array([
            [lmin[0], lmin[1], lmin[2]],
            [lmax[0], lmin[1], lmin[2]],
            [lmin[0], lmax[1], lmin[2]],
            [lmax[0], lmax[1], lmin[2]],
            [lmin[0], lmin[1], lmax[2]],
            [lmax[0], lmin[1], lmax[2]],
            [lmin[0], lmax[1], lmax[2]],
            [lmax[0], lmax[1], lmax[2]],
        ], dtype=np.float64)
        w_corners = transform_points(self.model_matrix, corners)
        self.aabb_min = w_corners.min(axis=0)
        self.aabb_max = w_corners.max(axis=0)

    def apply_transform(self, M):
        self.model_matrix = M @ self.model_matrix
        self._update_cache()

    def set_transform(self, M):
        self.model_matrix = np.asarray(M, dtype=np.float64).copy()
        self._update_cache()

    def get_world_center(self):
        return 0.5 * (self.aabb_min + self.aabb_max)

    def is_in_first_octant(self):
        return bool(np.all(self.aabb_min > 0.0))

    def clone(self, new_name):
        raise NotImplementedError

    def intersect_batch(self, ray_o, ray_d, max_t):
        raise NotImplementedError


class Sphere(SceneObject):
    """Esfera canônica unitária centrada na origem: x² + y² + z² = 1."""
    def __init__(self, name, material, model_matrix=None):
        super().__init__(name, "Esfera", material, model_matrix)

    def _local_bounds(self):
        return np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])

    def clone(self, new_name):
        return Sphere(new_name, self.material, self.model_matrix.copy())

    def intersect_batch(self, ray_o, ray_d, max_t):
        n_rays = ray_o.shape[0]
        hit = np.zeros(n_rays, dtype=bool)
        t_out = np.full(n_rays, np.inf, dtype=np.float64)
        normals = np.zeros((n_rays, 3), dtype=np.float64)
        uvs = np.zeros((n_rays, 2), dtype=np.float64)

        cand = intersect_aabb(ray_o, ray_d, self.aabb_min, self.aabb_max, max_t)
        idx = np.nonzero(cand)[0]
        if idx.size == 0:
            return hit, t_out, normals, uvs

        ro = transform_points(self.inv_matrix, ray_o[idx])
        rd = transform_vectors(self.inv_matrix, ray_d[idx])
        mt = max_t[idx]

        a = np.sum(rd * rd, axis=1)
        b = 2.0 * np.sum(ro * rd, axis=1)
        c = np.sum(ro * ro, axis=1) - 1.0
        disc = b * b - 4.0 * a * c

        valid = disc >= 0.0
        if not np.any(valid):
            return hit, t_out, normals, uvs

        sqrt_d = np.sqrt(np.maximum(disc, 0.0))
        inv_2a = 1.0 / (2.0 * np.where(a > 1e-12, a, 1.0))
        t1 = (-b - sqrt_d) * inv_2a
        t2 = (-b + sqrt_d) * inv_2a

        t = np.where((t1 > EPS) & (t1 < mt), t1, np.where((t2 > EPS) & (t2 < mt), t2, np.inf))
        ok = valid & np.isfinite(t)
        if not np.any(ok):
            return hit, t_out, normals, uvs

        hit_idx = idx[ok]
        t_hit = t[ok]
        pl = ro[ok] + t_hit[:, None] * rd[ok]

        nw = normalize(pl @ self.normal_matrix.T)
        u = 0.5 + np.arctan2(pl[:, 2], pl[:, 0]) / (2.0 * np.pi)
        v = 0.5 - np.arcsin(np.clip(pl[:, 1], -1.0, 1.0)) / np.pi

        hit[hit_idx] = True
        t_out[hit_idx] = t_hit
        normals[hit_idx] = nw
        uvs[hit_idx, 0] = u
        uvs[hit_idx, 1] = v
        return hit, t_out, normals, uvs


class Cylinder(SceneObject):
    """Cilindro canônico fechado: raio 1, eixo Y, altura y ∈ [0, 1], tampas em y=0 e y=1."""
    def __init__(self, name, material, model_matrix=None):
        super().__init__(name, "Cilindro", material, model_matrix)

    def _local_bounds(self):
        return np.array([-1.0, 0.0, -1.0]), np.array([1.0, 1.0, 1.0])

    def clone(self, new_name):
        return Cylinder(new_name, self.material, self.model_matrix.copy())

    def intersect_batch(self, ray_o, ray_d, max_t):
        n_rays = ray_o.shape[0]
        hit = np.zeros(n_rays, dtype=bool)
        t_out = np.full(n_rays, np.inf, dtype=np.float64)
        normals = np.zeros((n_rays, 3), dtype=np.float64)
        uvs = np.zeros((n_rays, 2), dtype=np.float64)

        cand = intersect_aabb(ray_o, ray_d, self.aabb_min, self.aabb_max, max_t)
        idx = np.nonzero(cand)[0]
        if idx.size == 0:
            return hit, t_out, normals, uvs

        ro = transform_points(self.inv_matrix, ray_o[idx])
        rd = transform_vectors(self.inv_matrix, ray_d[idx])
        mt = max_t[idx]
        m = idx.size

        best_t = np.full(m, np.inf, dtype=np.float64)
        best_n = np.zeros((m, 3), dtype=np.float64)
        best_uv = np.zeros((m, 2), dtype=np.float64)

        # 1) Superfície lateral: x² + z² = 1, 0 <= y <= 1
        a = rd[:, 0] ** 2 + rd[:, 2] ** 2
        b = 2.0 * (ro[:, 0] * rd[:, 0] + ro[:, 2] * rd[:, 2])
        c = ro[:, 0] ** 2 + ro[:, 2] ** 2 - 1.0
        disc = b * b - 4.0 * a * c
        has_lat = (a > 1e-12) & (disc >= 0.0)

        if np.any(has_lat):
            sqrt_d = np.sqrt(np.maximum(disc, 0.0))
            inv_2a = 1.0 / (2.0 * np.where(a > 1e-12, a, 1.0))
            for root in ((-b - sqrt_d) * inv_2a, (-b + sqrt_d) * inv_2a):
                y_hit = ro[:, 1] + root * rd[:, 1]
                ok = has_lat & (root > EPS) & (root < mt) & (root < best_t) & (y_hit >= 0.0) & (y_hit <= 1.0)
                if np.any(ok):
                    pl = ro[ok] + root[ok, None] * rd[ok]
                    best_t[ok] = root[ok]
                    best_n[ok] = np.column_stack((pl[:, 0], np.zeros_like(pl[:, 0]), pl[:, 2]))
                    best_uv[ok, 0] = 0.5 + np.arctan2(pl[:, 2], pl[:, 0]) / (2.0 * np.pi)
                    best_uv[ok, 1] = pl[:, 1]

        # 2) Tampas inferior (y=0) e superior (y=1)
        has_cap = np.abs(rd[:, 1]) > 1e-12
        if np.any(has_cap):
            inv_dy = 1.0 / np.where(has_cap, rd[:, 1], 1.0)
            for y_cap, ny in ((0.0, -1.0), (1.0, 1.0)):
                tc = (y_cap - ro[:, 1]) * inv_dy
                px = ro[:, 0] + tc * rd[:, 0]
                pz = ro[:, 2] + tc * rd[:, 2]
                ok = has_cap & (tc > EPS) & (tc < mt) & (tc < best_t) & (px * px + pz * pz <= 1.0)
                if np.any(ok):
                    best_t[ok] = tc[ok]
                    best_n[ok] = np.array([0.0, ny, 0.0], dtype=np.float64)
                    best_uv[ok, 0] = 0.5 + 0.5 * px[ok]
                    best_uv[ok, 1] = 0.5 + 0.5 * pz[ok]

        any_ok = np.isfinite(best_t)
        if np.any(any_ok):
            hit_idx = idx[any_ok]
            hit[hit_idx] = True
            t_out[hit_idx] = best_t[any_ok]
            normals[hit_idx] = normalize(best_n[any_ok] @ self.normal_matrix.T)
            uvs[hit_idx] = best_uv[any_ok]
        return hit, t_out, normals, uvs


class Cone(SceneObject):
    """Cone canônico fechado: base raio 1 em y=0, vértice em (0, 1, 0), x² + z² = (1 - y)²."""
    def __init__(self, name, material, model_matrix=None):
        super().__init__(name, "Cone", material, model_matrix)

    def _local_bounds(self):
        return np.array([-1.0, 0.0, -1.0]), np.array([1.0, 1.0, 1.0])

    def clone(self, new_name):
        return Cone(new_name, self.material, self.model_matrix.copy())

    def intersect_batch(self, ray_o, ray_d, max_t):
        n_rays = ray_o.shape[0]
        hit = np.zeros(n_rays, dtype=bool)
        t_out = np.full(n_rays, np.inf, dtype=np.float64)
        normals = np.zeros((n_rays, 3), dtype=np.float64)
        uvs = np.zeros((n_rays, 2), dtype=np.float64)

        cand = intersect_aabb(ray_o, ray_d, self.aabb_min, self.aabb_max, max_t)
        idx = np.nonzero(cand)[0]
        if idx.size == 0:
            return hit, t_out, normals, uvs

        ro = transform_points(self.inv_matrix, ray_o[idx])
        rd = transform_vectors(self.inv_matrix, ray_d[idx])
        mt = max_t[idx]
        m = idx.size

        best_t = np.full(m, np.inf, dtype=np.float64)
        best_n = np.zeros((m, 3), dtype=np.float64)
        best_uv = np.zeros((m, 2), dtype=np.float64)

        # 1) Superfície lateral: x² + z² - (1 - y)² = 0
        k = 1.0 - ro[:, 1]
        a = rd[:, 0] ** 2 + rd[:, 2] ** 2 - rd[:, 1] ** 2
        b = 2.0 * (ro[:, 0] * rd[:, 0] + ro[:, 2] * rd[:, 2] + k * rd[:, 1])
        c = ro[:, 0] ** 2 + ro[:, 2] ** 2 - k * k

        is_quad = np.abs(a) > 1e-12
        disc = b * b - 4.0 * a * c
        has_quad = is_quad & (disc >= 0.0)

        roots = []
        if np.any(has_quad):
            sqrt_d = np.sqrt(np.maximum(disc, 0.0))
            inv_2a = 1.0 / (2.0 * np.where(is_quad, a, 1.0))
            roots.append((has_quad, (-b - sqrt_d) * inv_2a))
            roots.append((has_quad, (-b + sqrt_d) * inv_2a))

        # Caso degenerado (raio paralelo à geratriz do cone: a ≈ 0)
        has_lin = (~is_quad) & (np.abs(b) > 1e-12)
        if np.any(has_lin):
            t_lin = -c / np.where(has_lin, b, 1.0)
            roots.append((has_lin, t_lin))

        for mask_r, root in roots:
            y_hit = ro[:, 1] + root * rd[:, 1]
            ok = mask_r & (root > EPS) & (root < mt) & (root < best_t) & (y_hit >= 0.0) & (y_hit <= 1.0)
            if np.any(ok):
                pl = ro[ok] + root[ok, None] * rd[ok]
                r_xz = np.hypot(pl[:, 0], pl[:, 2])
                nl = np.column_stack((pl[:, 0], r_xz, pl[:, 2]))
                apex = r_xz < 1e-9
                if np.any(apex):
                    nl[apex] = np.array([0.0, 1.0, 0.0])
                best_t[ok] = root[ok]
                best_n[ok] = nl
                best_uv[ok, 0] = 0.5 + np.arctan2(pl[:, 2], pl[:, 0]) / (2.0 * np.pi)
                best_uv[ok, 1] = pl[:, 1]

        # 2) Base circular (y = 0)
        has_base = np.abs(rd[:, 1]) > 1e-12
        if np.any(has_base):
            tb = -ro[:, 1] / np.where(has_base, rd[:, 1], 1.0)
            px = ro[:, 0] + tb * rd[:, 0]
            pz = ro[:, 2] + tb * rd[:, 2]
            ok = has_base & (tb > EPS) & (tb < mt) & (tb < best_t) & (px * px + pz * pz <= 1.0)
            if np.any(ok):
                best_t[ok] = tb[ok]
                best_n[ok] = np.array([0.0, -1.0, 0.0], dtype=np.float64)
                best_uv[ok, 0] = 0.5 + 0.5 * px[ok]
                best_uv[ok, 1] = 0.5 + 0.5 * pz[ok]

        any_ok = np.isfinite(best_t)
        if np.any(any_ok):
            hit_idx = idx[any_ok]
            hit[hit_idx] = True
            t_out[hit_idx] = best_t[any_ok]
            normals[hit_idx] = normalize(best_n[any_ok] @ self.normal_matrix.T)
            uvs[hit_idx] = best_uv[any_ok]
        return hit, t_out, normals, uvs


class Mesh(SceneObject):
    """Malha poligonal triangular com vértices, faces, UVs e interseção Möller–Trumbore."""
    def __init__(self, name, material, vertices, faces, uvs=None, model_matrix=None):
        self.local_vertices = np.asarray(vertices, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        if uvs is None:
            self.local_uvs = np.zeros((len(self.local_vertices), 2), dtype=np.float64)
        else:
            self.local_uvs = np.asarray(uvs, dtype=np.float64)

        self.world_vertices = None
        self.face_normals = None
        self.active_faces = None
        super().__init__(name, "Malha", material, model_matrix)

    def _update_cache(self):
        self.inv_matrix = np.linalg.inv(self.model_matrix)
        self.normal_matrix = self.inv_matrix[:3, :3].T
        self.world_vertices = transform_points(self.model_matrix, self.local_vertices)
        self.aabb_min = self.world_vertices.min(axis=0)
        self.aabb_max = self.world_vertices.max(axis=0)

        # Se det(M) < 0 (espelho/reflexão), inverte orientação das faces para manter normais externas
        det = np.linalg.det(self.model_matrix[:3, :3])
        if det < 0.0:
            self.active_faces = self.faces[:, [0, 2, 1]]
        else:
            self.active_faces = self.faces

        v0 = self.world_vertices[self.active_faces[:, 0]]
        v1 = self.world_vertices[self.active_faces[:, 1]]
        v2 = self.world_vertices[self.active_faces[:, 2]]
        self.face_normals = normalize(np.cross(v1 - v0, v2 - v0))

    def clone(self, new_name):
        return Mesh(
            new_name,
            self.material,
            self.local_vertices.copy(),
            self.faces.copy(),
            self.local_uvs.copy(),
            self.model_matrix.copy(),
        )

    def intersect_batch(self, ray_o, ray_d, max_t):
        n_rays = ray_o.shape[0]
        hit = np.zeros(n_rays, dtype=bool)
        t_out = np.full(n_rays, np.inf, dtype=np.float64)
        normals = np.zeros((n_rays, 3), dtype=np.float64)
        uvs = np.zeros((n_rays, 2), dtype=np.float64)

        cand = intersect_aabb(ray_o, ray_d, self.aabb_min, self.aabb_max, max_t)
        idx = np.nonzero(cand)[0]
        if idx.size == 0:
            return hit, t_out, normals, uvs

        ro = ray_o[idx]
        rd = ray_d[idx]
        mt = max_t[idx]
        m = idx.size

        best_t = np.full(m, np.inf, dtype=np.float64)
        best_n = np.zeros((m, 3), dtype=np.float64)
        best_uv = np.zeros((m, 2), dtype=np.float64)

        verts = self.world_vertices
        faces = self.active_faces
        fnorms = self.face_normals
        luv = self.local_uvs

        for fi in range(len(faces)):
            i0, i1, i2 = faces[fi]
            v0, v1, v2 = verts[i0], verts[i1], verts[i2]
            e1 = v1 - v0
            e2 = v2 - v0

            h = np.cross(rd, e2)
            a = np.einsum("ij,j->i", h, e1)
            valid = np.abs(a) > 1e-9
            if not np.any(valid):
                continue

            f = 1.0 / np.where(valid, a, 1.0)
            s = ro - v0
            u = f * np.einsum("ij,ij->i", s, h)
            valid &= (u >= 0.0) & (u <= 1.0)
            if not np.any(valid):
                continue

            q = np.cross(s, e1)
            v = f * np.einsum("ij,ij->i", rd, q)
            valid &= (v >= 0.0) & (u + v <= 1.0)
            if not np.any(valid):
                continue

            t = f * np.einsum("ij,j->i", q, e2)
            ok = valid & (t > EPS) & (t < mt) & (t < best_t)
            if np.any(ok):
                best_t[ok] = t[ok]
                best_n[ok] = fnorms[fi]
                w0 = 1.0 - u[ok] - v[ok]
                best_uv[ok] = (
                    w0[:, None] * luv[i0]
                    + u[ok, None] * luv[i1]
                    + v[ok, None] * luv[i2]
                )

        any_ok = np.isfinite(best_t)
        if np.any(any_ok):
            hit_idx = idx[any_ok]
            hit[hit_idx] = True
            t_out[hit_idx] = best_t[any_ok]
            normals[hit_idx] = best_n[any_ok]
            uvs[hit_idx] = best_uv[any_ok]
        return hit, t_out, normals, uvs


def create_box_mesh(name, material, model_matrix=None):
    """
    Cria uma malha de paralelepípedo canônico:
    x ∈ [-0.5, 0.5], y ∈ [0.0, 1.0], z ∈ [-0.5, 0.5], com UVs individuais por face.
    """
    vertices = [
        # Frente (+Z)
        [-0.5, 0.0,  0.5], [ 0.5, 0.0,  0.5], [ 0.5, 1.0,  0.5], [-0.5, 1.0,  0.5],
        # Trás (-Z)
        [ 0.5, 0.0, -0.5], [-0.5, 0.0, -0.5], [-0.5, 1.0, -0.5], [ 0.5, 1.0, -0.5],
        # Direita (+X)
        [ 0.5, 0.0,  0.5], [ 0.5, 0.0, -0.5], [ 0.5, 1.0, -0.5], [ 0.5, 1.0,  0.5],
        # Esquerda (-X)
        [-0.5, 0.0, -0.5], [-0.5, 0.0,  0.5], [-0.5, 1.0,  0.5], [-0.5, 1.0, -0.5],
        # Topo (+Y)
        [-0.5, 1.0,  0.5], [ 0.5, 1.0,  0.5], [ 0.5, 1.0, -0.5], [-0.5, 1.0, -0.5],
        # Base (-Y)
        [-0.5, 0.0, -0.5], [ 0.5, 0.0, -0.5], [ 0.5, 0.0,  0.5], [-0.5, 0.0,  0.5],
    ]
    uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]] * 6
    faces = []
    for f in range(6):
        b = f * 4
        faces.append([b, b + 1, b + 2])
        faces.append([b, b + 2, b + 3])
    return Mesh(name, material, vertices, faces, uvs, model_matrix)


def create_obelisk_mesh(name, material, model_matrix=None):
    """
    Cria uma malha de obelisco/monólito facetado (tronco piramidal + ponta piramidal),
    base em y=0, topo em y=1. Ideal para evidenciar transformações geométricas e espelho.
    """
    b = 0.50   # meia-largura da base
    t = 0.24   # meia-largura do ombro
    yh = 0.78  # altura do ombro
    vertices = [
        # Base (0..3)
        [-b, 0.0,  b], [ b, 0.0,  b], [ b, 0.0, -b], [-b, 0.0, -b],
        # Ombro (4..7)
        [-t,  yh,  t], [ t,  yh,  t], [ t,  yh, -t], [-t,  yh, -t],
        # Ápice (8)
        [0.0, 1.0, 0.0],
    ]
    faces = [
        # Base (-Y)
        [0, 3, 2], [0, 2, 1],
        # Faces laterais do tronco
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
        # Pirâmide superior
        [4, 5, 8],
        [5, 6, 8],
        [6, 7, 8],
        [7, 4, 8],
    ]
    uvs = [[0.0, 0.0]] * len(vertices)
    return Mesh(name, material, vertices, faces, uvs, model_matrix)
