from dataclasses import dataclass, field
from typing import Optional
import numpy as np


class Texture:
    """Classe base para texturas 2D mapeadas por coordenadas (u, v)."""
    def sample(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class MarbleTileTexture(Texture):
    """
    Textura procedural de ladrilhos de mármore em tabuleiro com rejunte e veios.
    Aplicada à malha do piso do pátio do observatório.
    """
    def __init__(self, repeat_u=9.0, repeat_v=9.0):
        self.repeat_u = float(repeat_u)
        self.repeat_v = float(repeat_v)

    def sample(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        su = u * self.repeat_u
        sv = v * self.repeat_v

        iu = np.floor(su).astype(np.int64)
        iv = np.floor(sv).astype(np.int64)
        fu = su - iu
        fv = sv - iv

        # Linhas de rejunte nas bordas de cada ladrilho
        grout_w = 0.035
        is_grout = (fu < grout_w) | (fu > 1.0 - grout_w) | (fv < grout_w) | (fv > 1.0 - grout_w)

        # Alternância tabuleiro (mármore marfim vs ardósia azul-noturno)
        is_light = ((iu + iv) % 2) == 0

        # Veios suaves de mármore
        vein = 0.5 + 0.5 * np.sin(
            (su * 3.8 + sv * 2.4) + 1.4 * np.sin(su * 2.1 - sv * 3.3)
        )
        vein_sharp = np.power(vein, 3.0)

        light_base = np.array([0.88, 0.85, 0.78], dtype=np.float64)
        light_vein = np.array([0.68, 0.65, 0.59], dtype=np.float64)
        dark_base = np.array([0.22, 0.27, 0.36], dtype=np.float64)
        dark_vein = np.array([0.38, 0.44, 0.54], dtype=np.float64)
        grout_col = np.array([0.15, 0.16, 0.19], dtype=np.float64)

        v3 = vein_sharp[:, None]
        col_light = light_base * (1.0 - 0.35 * v3) + light_vein * (0.35 * v3)
        col_dark = dark_base * (1.0 - 0.30 * v3) + dark_vein * (0.30 * v3)

        color = np.where(is_light[:, None], col_light, col_dark)
        color = np.where(is_grout[:, None], grout_col, color)
        return color


class CelestialGlobeTexture(Texture):
    """
    Textura procedural de Globo Celeste / Cartografia Astronômica com
    oceanos profundos, massas continentais douradas, meridianos, paralelos e equador.
    """
    def sample(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        lon = (u - 0.5) * 2.0 * np.pi
        lat = (0.5 - v) * np.pi

        # Continentes/constelações procedurais contínuos na esfera
        cx = np.cos(lat) * np.cos(lon)
        cy = np.sin(lat)
        cz = np.cos(lat) * np.sin(lon)

        pattern = (
            0.55 * np.sin(2.5 * cx + 1.8 * cz) * np.cos(2.2 * cy - 0.6)
            + 0.30 * np.cos(4.8 * cx - 3.4 * cy + 2.7 * cz)
            + 0.15 * np.sin(8.5 * cz + 5.2 * cy)
        )
        is_land = pattern > 0.12

        ocean_deep = np.array([0.08, 0.20, 0.44], dtype=np.float64)
        ocean_shallow = np.array([0.14, 0.34, 0.58], dtype=np.float64)
        land_gold = np.array([0.74, 0.62, 0.36], dtype=np.float64)
        land_high = np.array([0.52, 0.43, 0.25], dtype=np.float64)
        grid_gold = np.array([0.95, 0.84, 0.45], dtype=np.float64)

        t_ocean = np.clip((pattern + 0.5) / 0.62, 0.0, 1.0)[:, None]
        col_ocean = ocean_deep * (1.0 - t_ocean) + ocean_shallow * t_ocean

        t_land = np.clip((pattern - 0.12) / 0.55, 0.0, 1.0)[:, None]
        col_land = land_gold * (1.0 - t_land) + land_high * t_land

        color = np.where(is_land[:, None], col_land, col_ocean)

        # Grade astronômica: paralelos a cada 30° e meridianos a cada 30°
        deg_lat = np.degrees(lat)
        deg_lon = np.degrees(lon)
        is_equator = np.abs(deg_lat) < 2.2
        is_parallel = np.abs(((deg_lat + 15.0) % 30.0) - 15.0) < 1.1
        is_meridian = (np.abs(((deg_lon + 15.0) % 30.0) - 15.0) < 1.3) & (np.abs(deg_lat) < 78.0)

        is_grid = is_equator | is_parallel | is_meridian
        color = np.where(is_grid[:, None], grid_gold, color)
        return color


@dataclass
class Material:
    name: str
    ka: np.ndarray
    kd: np.ndarray
    ks: np.ndarray
    shininess: float
    texture: Optional[Texture] = None
    emissive: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def __post_init__(self):
        self.ka = np.asarray(self.ka, dtype=np.float64)
        self.kd = np.asarray(self.kd, dtype=np.float64)
        self.ks = np.asarray(self.ks, dtype=np.float64)
        self.emissive = np.asarray(self.emissive, dtype=np.float64)


def create_material_library():
    """Biblioteca com 9 materiais distintos (exigência mínima: 4)."""
    return {
        "marmore_piso": Material(
            name="Mármore Ladrilhado (Texturizado)",
            ka=[0.30, 0.30, 0.30],
            kd=[0.85, 0.85, 0.85],
            ks=[0.42, 0.42, 0.45],
            shininess=64.0,
            texture=MarbleTileTexture(repeat_u=9.0, repeat_v=9.0),
        ),
        "globo_celeste": Material(
            name="Globo Celeste (Texturizado)",
            ka=[0.30, 0.30, 0.35],
            kd=[0.88, 0.88, 0.90],
            ks=[0.65, 0.65, 0.70],
            shininess=96.0,
            texture=CelestialGlobeTexture(),
        ),
        "pedra_estuque": Material(
            name="Pedra Calcária / Estuque",
            ka=[0.30, 0.28, 0.25],
            kd=[0.82, 0.77, 0.69],
            ks=[0.12, 0.12, 0.11],
            shininess=14.0,
        ),
        "granito_escuro": Material(
            name="Granito Escuro Polido",
            ka=[0.15, 0.16, 0.18],
            kd=[0.32, 0.34, 0.38],
            ks=[0.50, 0.52, 0.55],
            shininess=55.0,
        ),
        "cobre_cupula": Material(
            name="Cobre Metálico",
            ka=[0.24, 0.13, 0.08],
            kd=[0.72, 0.38, 0.22],
            ks=[0.85, 0.58, 0.40],
            shininess=88.0,
        ),
        "latao_dourado": Material(
            name="Latão / Ouro Polido",
            ka=[0.28, 0.22, 0.08],
            kd=[0.82, 0.66, 0.24],
            ks=[0.95, 0.85, 0.48],
            shininess=110.0,
        ),
        "folhagem_cipreste": Material(
            name="Folhagem Verde-Esmeralda",
            ka=[0.08, 0.20, 0.11],
            kd=[0.14, 0.46, 0.22],
            ks=[0.08, 0.12, 0.08],
            shininess=10.0,
        ),
        "madeira_cedro": Material(
            name="Madeira de Cedro",
            ka=[0.18, 0.11, 0.06],
            kd=[0.46, 0.28, 0.16],
            ks=[0.10, 0.08, 0.06],
            shininess=12.0,
        ),
        "ferro_fundido": Material(
            name="Ferro Fundido",
            ka=[0.08, 0.09, 0.10],
            kd=[0.18, 0.19, 0.22],
            ks=[0.45, 0.48, 0.52],
            shininess=48.0,
        ),
        "vidro_luminoso": Material(
            name="Vidro Fosco Emissivo",
            ka=[0.40, 0.36, 0.22],
            kd=[0.95, 0.88, 0.60],
            ks=[0.60, 0.60, 0.50],
            shininess=40.0,
            emissive=[0.85, 0.72, 0.38],
        ),
        "terracota": Material(
            name="Terracota / Mármore Rosa",
            ka=[0.25, 0.14, 0.12],
            kd=[0.72, 0.36, 0.28],
            ks=[0.38, 0.32, 0.30],
            shininess=42.0,
        ),
    }
