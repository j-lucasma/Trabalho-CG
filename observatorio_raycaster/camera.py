import numpy as np
from math3d import normalize


class Camera:
    def __init__(
        self,
        eye=(22.8, 11.0, 23.2),
        at=(9.5, 3.8, 9.5),
        up_point=(22.8, 12.0, 23.2),
        d=2.0,
        xmin=-1.1,
        xmax=1.1,
        ymin=-1.1,
        ymax=1.1,
        projection="perspective",
        oblique_angle=45.0,
        oblique_factor=0.5,
    ):
        self.eye = np.asarray(eye, dtype=np.float64)
        self.at = np.asarray(at, dtype=np.float64)
        self.up_point = np.asarray(up_point, dtype=np.float64)
        self.d = float(d)
        self.xmin = float(xmin)
        self.xmax = float(xmax)
        self.ymin = float(ymin)
        self.ymax = float(ymax)
        self.projection = projection  # "perspective", "orthographic", "oblique"
        self.oblique_angle = float(oblique_angle)
        self.oblique_factor = float(oblique_factor)

    def get_basis(self):
        """
        Sistema ortonormal direito da câmera (ic, jc, kc):
          kc = normalize(Eye - At)
          v_up = UpPoint - Eye
          ic = normalize(v_up x kc)
          jc = kc x ic
        """
        kc = normalize(self.eye - self.at)
        if np.linalg.norm(kc) < 1e-12:
            kc = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        v_up = self.up_point - self.eye
        ic = np.cross(v_up, kc)
        if np.linalg.norm(ic) < 1e-9:
            fallback = np.array([0.0, 1.0, 0.0]) if abs(kc[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
            ic = np.cross(fallback, kc)
        ic = normalize(ic)
        jc = np.cross(kc, ic)
        return ic, jc, kc

    def get_fov_degrees(self):
        """Calcula o campo de visão (FOV) horizontal e vertical em graus para perspectiva."""
        if self.d <= 1e-9:
            return 0.0, 0.0
        fov_x = np.degrees(np.arctan(self.xmax / self.d) - np.arctan(self.xmin / self.d))
        fov_y = np.degrees(np.arctan(self.ymax / self.d) - np.arctan(self.ymin / self.d))
        return float(fov_x), float(fov_y)

    def zoom(self, factor, adjust_mode="window"):
        """
        Zoom In (factor < 1 reduz janela / aumenta d) ou Zoom Out (factor > 1).
        """
        if adjust_mode == "focal" and self.projection == "perspective":
            self.d = max(0.2, self.d / factor)
        else:
            cx = 0.5 * (self.xmin + self.xmax)
            cy = 0.5 * (self.ymin + self.ymax)
            hx = max(0.05, 0.5 * (self.xmax - self.xmin) * factor)
            hy = max(0.05, 0.5 * (self.ymax - self.ymin) * factor)
            self.xmin, self.xmax = cx - hx, cx + hx
            self.ymin, self.ymax = cy - hy, cy + hy

    def _window_coords(self, width, height):
        dx = (self.xmax - self.xmin) / width
        dy = (self.ymax - self.ymin) / height
        cols = np.arange(width, dtype=np.float64)
        rows = np.arange(height, dtype=np.float64)
        xc = self.xmin + (cols + 0.5) * dx
        yc = self.ymax - (rows + 0.5) * dy
        gx, gy = np.meshgrid(xc, yc)
        return gx.ravel(), gy.ravel()

    def _rays_from_xy(self, x_arr, y_arr):
        ic, jc, kc = self.get_basis()
        n = x_arr.shape[0]

        if self.projection == "perspective":
            ray_o = np.broadcast_to(self.eye, (n, 3)).copy()
            ray_d = (
                x_arr[:, None] * ic
                + y_arr[:, None] * jc
                - self.d * kc
            )
            ray_d = normalize(ray_d)
        elif self.projection == "orthographic":
            ray_o = self.eye + x_arr[:, None] * ic + y_arr[:, None] * jc
            ray_d = np.broadcast_to(-kc, (n, 3)).copy()
        elif self.projection == "oblique":
            alpha = np.radians(self.oblique_angle)
            L = self.oblique_factor
            ray_o = self.eye + x_arr[:, None] * ic + y_arr[:, None] * jc
            d_vec = normalize(-L * np.cos(alpha) * ic - L * np.sin(alpha) * jc - kc)
            ray_d = np.broadcast_to(d_vec, (n, 3)).copy()
        else:
            raise ValueError(f"Projeção desconhecida: {self.projection}")
        return ray_o, ray_d

    def generate_rays(self, width, height):
        x_arr, y_arr = self._window_coords(width, height)
        return self._rays_from_xy(x_arr, y_arr)

    def generate_single_ray(self, px, py, width, height):
        """Gera um único raio para o pixel (px, py) usado na função de Pick e Arrasto."""
        dx = (self.xmax - self.xmin) / width
        dy = (self.ymax - self.ymin) / height
        xc = np.array([self.xmin + (px + 0.5) * dx], dtype=np.float64)
        yc = np.array([self.ymax - (py + 0.5) * dy], dtype=np.float64)
        return self._rays_from_xy(xc, yc)

    # ------------------------------------------------------------------
    # Projeção 3D -> 2D (usada para Eixos X,Y,Z, Origem (0,0,0) e AABB)
    # ------------------------------------------------------------------
    def _world_to_camera(self, point):
        ic, jc, kc = self.get_basis()
        v = np.asarray(point, dtype=np.float64) - self.eye
        return np.array([np.dot(v, ic), np.dot(v, jc), np.dot(v, kc)], dtype=np.float64)

    def _cam_to_pixel(self, cx, cy, cz, width, height):
        if self.projection == "perspective":
            if cz >= -1e-4:
                return None
            xc = -self.d * cx / cz
            yc = -self.d * cy / cz
        elif self.projection == "orthographic":
            xc = cx
            yc = cy
        elif self.projection == "oblique":
            alpha = np.radians(self.oblique_angle)
            L = self.oblique_factor
            xc = cx - cz * L * np.cos(alpha)
            yc = cy - cz * L * np.sin(alpha)
        else:
            return None

        px = (xc - self.xmin) / (self.xmax - self.xmin) * width - 0.5
        py = (self.ymax - yc) / (self.ymax - self.ymin) * height - 0.5
        return (float(px), float(py))

    def project_point(self, point, width, height):
        """Projeta um ponto 3D do mundo para coordenadas de pixel (px, py)."""
        c = self._world_to_camera(point)
        return self._cam_to_pixel(c[0], c[1], c[2], width, height)

    def project_segment(self, p0, p1, width, height):
        """Projeta um segmento 3D (com recorte no plano próximo em perspectiva)."""
        c0 = self._world_to_camera(p0)
        c1 = self._world_to_camera(p1)

        if self.projection == "perspective":
            near = -0.1
            if c0[2] >= near and c1[2] >= near:
                return None
            if c0[2] >= near:
                t = (near - c0[2]) / (c1[2] - c0[2])
                c0 = c0 + t * (c1 - c0)
            elif c1[2] >= near:
                t = (near - c1[2]) / (c0[2] - c1[2])
                c1 = c1 + t * (c0 - c1)

        pt0 = self._cam_to_pixel(c0[0], c0[1], c0[2], width, height)
        pt1 = self._cam_to_pixel(c1[0], c1[1], c1[2], width, height)
        if pt0 is None or pt1 is None:
            return None
        return pt0, pt1


CAMERA_PRESETS = {
    "Vista Principal (Observatório)": {
        "eye": (22.8, 11.0, 23.2),
        "at": (9.5, 3.8, 9.5),
        "up_point": (22.8, 12.0, 23.2),
        "d": 2.0,
        "xmin": -1.1, "xmax": 1.1, "ymin": -1.1, "ymax": 1.1,
        "projection": "perspective",
        "oblique_angle": 45.0,
        "oblique_factor": 0.5,
        "desc": "Vista em perspectiva 3/4 destacando toda a arquitetura do observatório.",
    },
    "1 Ponto de Fuga": {
        "eye": (10.5, 4.8, 26.5),
        "at": (10.5, 4.8, 10.5),
        "up_point": (10.5, 5.8, 26.5),
        "d": 1.8,
        "xmin": -1.1, "xmax": 1.1, "ymin": -1.1, "ymax": 1.1,
        "projection": "perspective",
        "oblique_angle": 45.0,
        "oblique_factor": 0.5,
        "desc": "Plano de projeção paralelo aos eixos X e Y (visada paralela ao eixo Z).",
    },
    "2 Pontos de Fuga": {
        "eye": (23.8, 5.2, 23.8),
        "at": (9.5, 5.2, 9.5),
        "up_point": (23.8, 6.2, 23.8),
        "d": 1.8,
        "xmin": -1.1, "xmax": 1.1, "ymin": -1.1, "ymax": 1.1,
        "projection": "perspective",
        "oblique_angle": 45.0,
        "oblique_factor": 0.5,
        "desc": "Plano de projeção paralelo apenas ao eixo Y (Eye.y = At.y, ângulo horizontal em XZ).",
    },
    "3 Pontos de Fuga (Plongée)": {
        "eye": (21.5, 16.5, 21.5),
        "at": (9.5, 2.8, 9.5),
        "up_point": (21.5, 17.5, 21.5),
        "d": 1.8,
        "xmin": -1.1, "xmax": 1.1, "ymin": -1.1, "ymax": 1.1,
        "projection": "perspective",
        "oblique_angle": 45.0,
        "oblique_factor": 0.5,
        "desc": "Plano intercepta X, Y e Z (câmera elevada olhando para baixo; verticais convergem para baixo).",
    },
    "3 Pontos de Fuga (Contra-plongée)": {
        "eye": (21.5, 2.1, 21.5),
        "at": (8.5, 6.8, 8.5),
        "up_point": (21.5, 3.1, 21.5),
        "d": 1.6,
        "xmin": -1.1, "xmax": 1.1, "ymin": -1.1, "ymax": 1.1,
        "projection": "perspective",
        "oblique_angle": 45.0,
        "oblique_factor": 0.5,
        "desc": "Plano intercepta X, Y e Z (câmera baixa olhando para cima; verticais convergem para o céu).",
    },
    "Projeção Ortográfica": {
        "eye": (22.0, 14.0, 22.0),
        "at": (10.0, 3.8, 10.0),
        "up_point": (22.0, 15.0, 22.0),
        "d": 2.0,
        "xmin": -11.5, "xmax": 11.5, "ymin": -11.5, "ymax": 11.5,
        "projection": "orthographic",
        "oblique_angle": 45.0,
        "oblique_factor": 0.5,
        "desc": "Raios paralelos perpendiculares ao plano de projeção (sem distorção perspectiva).",
    },
    "Oblíqua Gabinete (45°, L=0.5)": {
        "eye": (10.0, 4.5, 20.5),
        "at": (10.0, 4.5, 10.0),
        "up_point": (10.0, 5.5, 20.5),
        "d": 2.0,
        "xmin": -7.5, "xmax": 15.5, "ymin": -7.5, "ymax": 15.5,
        "projection": "oblique",
        "oblique_angle": 45.0,
        "oblique_factor": 0.5,
        "desc": "Projeção paralela oblíqua Gabinete: profundidade reduzida à metade (L = 0.5).",
    },
    "Oblíqua Cavaleira (45°, L=1.0)": {
        "eye": (10.0, 4.5, 20.5),
        "at": (10.0, 4.5, 10.0),
        "up_point": (10.0, 5.5, 20.5),
        "d": 2.0,
        "xmin": -4.0, "xmax": 22.0, "ymin": -4.0, "ymax": 22.0,
        "projection": "oblique",
        "oblique_angle": 45.0,
        "oblique_factor": 1.0,
        "desc": "Projeção paralela oblíqua Cavaleira: profundidade em verdadeira grandeza (L = 1.0).",
    },
}
