from dataclasses import dataclass
from typing import Optional
import numpy as np
from math3d import normalize
from geometry import SceneObject, EPS


@dataclass
class PickResult:
    hit: bool
    obj: Optional[SceneObject] = None
    obj_index: int = -1
    t: float = np.inf
    point: Optional[np.ndarray] = None
    normal: Optional[np.ndarray] = None
    uv: Optional[np.ndarray] = None


class RayCaster:
    def __init__(self, enable_shadows=True):
        self.enable_shadows = enable_shadows

    def _trace_closest(self, scene, ray_o, ray_d):
        n = ray_o.shape[0]
        best_t = np.full(n, np.inf, dtype=np.float64)
        best_idx = np.full(n, -1, dtype=np.int64)
        best_n = np.zeros((n, 3), dtype=np.float64)
        best_uv = np.zeros((n, 2), dtype=np.float64)

        for oi, obj in enumerate(scene.objects):
            if not obj.visible:
                continue
            hit, t_arr, n_arr, uv_arr = obj.intersect_batch(ray_o, ray_d, best_t)
            if np.any(hit):
                closer = hit & (t_arr < best_t)
                if np.any(closer):
                    best_t[closer] = t_arr[closer]
                    best_idx[closer] = oi
                    best_n[closer] = n_arr[closer]
                    best_uv[closer] = uv_arr[closer]

        return best_idx >= 0, best_t, best_idx, best_n, best_uv

    def _trace_shadow(self, scene, ray_o, ray_d, max_dist):
        """Testa se há algum objeto bloqueando a luz entre ray_o e max_dist."""
        n = ray_o.shape[0]
        occluded = np.zeros(n, dtype=bool)
        if not self.enable_shadows or n == 0:
            return occluded

        for obj in scene.objects:
            if not obj.visible:
                continue
            rem = np.nonzero(~occluded)[0]
            if rem.size == 0:
                break
            hit, _, _, _ = obj.intersect_batch(ray_o[rem], ray_d[rem], max_dist[rem])
            if np.any(hit):
                occluded[rem[hit]] = True

        return occluded

    def _sky_background(self, width, height, ray_d, projection):
        """Céu crepuscular astronômico com gradiente suave e estrelas sutis."""
        n = width * height
        if projection == "perspective":
            t = np.clip(ray_d[:, 1] * 1.45 + 0.18, 0.0, 1.0)
        else:
            rows = np.repeat(np.linspace(1.0, 0.0, height), width)
            t = rows

        horizon = np.array([0.82, 0.56, 0.42], dtype=np.float64)
        mid_sky = np.array([0.16, 0.24, 0.44], dtype=np.float64)
        zenith = np.array([0.04, 0.07, 0.18], dtype=np.float64)

        t1 = np.clip(t / 0.42, 0.0, 1.0)[:, None]
        t2 = np.clip((t - 0.42) / 0.58, 0.0, 1.0)[:, None]
        low = horizon * (1.0 - t1) + mid_sky * t1
        bg = np.where((t < 0.42)[:, None], low, mid_sky * (1.0 - t2) + zenith * t2)

        # Estrelas determinísticas na porção superior do céu
        xs = np.tile(np.arange(width, dtype=np.uint32), height)
        ys = np.repeat(np.arange(height, dtype=np.uint32), width)
        h = (xs * np.uint32(374761393) + ys * np.uint32(668265263)) ^ np.uint32(0x5BF03635)
        h = ((h ^ (h >> np.uint32(13))) * np.uint32(1274126177)) & np.uint32(0xFFFFFFFF)
        star_mask = (t > 0.35) & ((h % np.uint32(997)) == 0)
        if np.any(star_mask):
            brightness = (0.45 + 0.55 * ((h[star_mask] % np.uint32(100)) / 100.0)) * np.clip((t[star_mask] - 0.35) / 0.45, 0.0, 1.0)
            bg[star_mask] = np.clip(bg[star_mask] + brightness[:, None] * np.array([0.95, 0.95, 1.0]), 0.0, 1.0)
        return bg

    def render(self, scene, camera, width, height):
        """Renderiza a cena completa por Ray Casting e retorna imagem RGB uint8 (H, W, 3)."""
        ray_o, ray_d = camera.generate_rays(width, height)
        hit_mask, hit_t, hit_idx, hit_n, hit_uv = self._trace_closest(scene, ray_o, ray_d)

        img = self._sky_background(width, height, ray_d, camera.projection)

        if not np.any(hit_mask):
            return (np.clip(img, 0.0, 1.0).reshape(height, width, 3) * 255.0).astype(np.uint8)

        h_o = ray_o[hit_mask]
        h_d = ray_d[hit_mask]
        h_t = hit_t[hit_mask]
        h_idx = hit_idx[hit_mask]
        h_n = hit_n[hit_mask]
        h_uv = hit_uv[hit_mask]

        m = h_t.shape[0]
        h_p = h_o + h_t[:, None] * h_d
        view_dir = -h_d  # ray_d já é unitário

        # Garante orientação coerente da normal em caso de interseção interna
        flip = np.einsum("ij,ij->i", h_n, view_dir) < 0.0
        if np.any(flip):
            h_n = h_n.copy()
            h_n[flip] = -h_n[flip]

        ka = np.zeros((m, 3), dtype=np.float64)
        kd = np.zeros((m, 3), dtype=np.float64)
        ks = np.zeros((m, 3), dtype=np.float64)
        shininess = np.ones(m, dtype=np.float64)
        emissive = np.zeros((m, 3), dtype=np.float64)

        for oi in np.unique(h_idx):
            sel = h_idx == oi
            mat = scene.objects[oi].material
            if mat.texture is not None:
                tex_col = mat.texture.sample(h_uv[sel, 0], h_uv[sel, 1])
                ka[sel] = mat.ka * tex_col
                kd[sel] = mat.kd * tex_col
            else:
                ka[sel] = mat.ka
                kd[sel] = mat.kd
            ks[sel] = mat.ks
            shininess[sel] = mat.shininess
            emissive[sel] = mat.emissive

        # 1) Componente Ambiente + Emissiva
        color = emissive.copy()
        if scene.ambient_light.enabled:
            color += ka * scene.ambient_light.color

        shadow_origin = h_p + h_n * (EPS * 2.0)

        # 2) Luzes Direcionais
        for light in scene.directional_lights:
            if not light.enabled:
                continue
            L_vec = -light.direction
            ndotl = np.einsum("ij,j->i", h_n, L_vec)
            lit = ndotl > 0.0
            if not np.any(lit):
                continue

            lit_idx = np.nonzero(lit)[0]
            L_batch = np.broadcast_to(L_vec, (lit_idx.size, 3))
            max_d = np.full(lit_idx.size, np.inf, dtype=np.float64)
            occ = self._trace_shadow(scene, shadow_origin[lit_idx], L_batch, max_d)
            vis = lit_idx[~occ]
            if vis.size == 0:
                continue

            nl = ndotl[vis][:, None]
            R = 2.0 * nl * h_n[vis] - L_vec
            rdotv = np.maximum(0.0, np.einsum("ij,ij->i", R, view_dir[vis]))
            spec = np.power(rdotv, shininess[vis])[:, None]
            color[vis] += light.color * (kd[vis] * nl + ks[vis] * spec)

        # 3) Luzes Pontuais
        for light in scene.point_lights:
            if not light.enabled:
                continue
            to_light = light.position - h_p
            dist = np.linalg.norm(to_light, axis=1)
            L_dir = to_light / np.where(dist > 1e-12, dist, 1.0)[:, None]
            ndotl = np.einsum("ij,ij->i", h_n, L_dir)
            lit = ndotl > 0.0
            if not np.any(lit):
                continue

            lit_idx = np.nonzero(lit)[0]
            occ = self._trace_shadow(scene, shadow_origin[lit_idx], L_dir[lit_idx], dist[lit_idx] - EPS * 4.0)
            vis = lit_idx[~occ]
            if vis.size == 0:
                continue

            d_vis = dist[vis]
            att = 1.0 / (light.att_c0 + light.att_c1 * d_vis + light.att_c2 * d_vis * d_vis)
            nl = ndotl[vis][:, None]
            R = 2.0 * nl * h_n[vis] - L_dir[vis]
            rdotv = np.maximum(0.0, np.einsum("ij,ij->i", R, view_dir[vis]))
            spec = np.power(rdotv, shininess[vis])[:, None]
            color[vis] += (att[:, None] * light.color) * (kd[vis] * nl + ks[vis] * spec)

        # 4) Luzes Spot
        for light in scene.spot_lights:
            if not light.enabled:
                continue
            to_light = light.position - h_p
            dist = np.linalg.norm(to_light, axis=1)
            L_dir = to_light / np.where(dist > 1e-12, dist, 1.0)[:, None]
            ndotl = np.einsum("ij,ij->i", h_n, L_dir)

            cos_angle = np.einsum("ij,j->i", -L_dir, light.direction)
            cos_cutoff = np.cos(np.radians(light.cutoff_deg))
            lit = (ndotl > 0.0) & (cos_angle >= cos_cutoff)
            if not np.any(lit):
                continue

            lit_idx = np.nonzero(lit)[0]
            occ = self._trace_shadow(scene, shadow_origin[lit_idx], L_dir[lit_idx], dist[lit_idx] - EPS * 4.0)
            vis = lit_idx[~occ]
            if vis.size == 0:
                continue

            d_vis = dist[vis]
            att = 1.0 / (light.att_c0 + light.att_c1 * d_vis + light.att_c2 * d_vis * d_vis)
            # Transição suave próxima à borda do cone + queda exponencial
            spot_factor = np.power(np.maximum(0.0, cos_angle[vis]), light.exponent)
            edge_smooth = np.clip((cos_angle[vis] - cos_cutoff) / max(1e-4, 1.0 - cos_cutoff) * 4.0, 0.0, 1.0)
            intensity = (att * spot_factor * edge_smooth)[:, None] * light.color

            nl = ndotl[vis][:, None]
            R = 2.0 * nl * h_n[vis] - L_dir[vis]
            rdotv = np.maximum(0.0, np.einsum("ij,ij->i", R, view_dir[vis]))
            spec = np.power(rdotv, shininess[vis])[:, None]
            color[vis] += intensity * (kd[vis] * nl + ks[vis] * spec)

        img[hit_mask] = np.clip(color, 0.0, 1.0)
        return (img.reshape(height, width, 3) * 255.0).astype(np.uint8)

    def pick(self, scene, camera, px, py, width, height) -> PickResult:
        """Função de Pick: lança um raio pelo pixel (px, py) e retorna o objeto atingido."""
        ray_o, ray_d = camera.generate_single_ray(px, py, width, height)
        hit_mask, hit_t, hit_idx, hit_n, hit_uv = self._trace_closest(scene, ray_o, ray_d)
        if not hit_mask[0]:
            return PickResult(hit=False)

        oi = int(hit_idx[0])
        t = float(hit_t[0])
        point = ray_o[0] + t * ray_d[0]
        return PickResult(
            hit=True,
            obj=scene.objects[oi],
            obj_index=oi,
            t=t,
            point=point,
            normal=hit_n[0],
            uv=hit_uv[0],
        )
