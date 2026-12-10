from dataclasses import dataclass
import numpy as np
from math3d import normalize


@dataclass
class AmbientLight:
    color: np.ndarray
    enabled: bool = True

    def __post_init__(self):
        self.color = np.asarray(self.color, dtype=np.float64)


@dataclass
class PointLight:
    name: str
    position: np.ndarray
    color: np.ndarray
    enabled: bool = True
    att_c0: float = 1.0
    att_c1: float = 0.015
    att_c2: float = 0.0012

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.color = np.asarray(self.color, dtype=np.float64)


@dataclass
class DirectionalLight:
    name: str
    direction: np.ndarray  # Direção para onde os raios de luz viajam
    color: np.ndarray
    enabled: bool = True

    def __post_init__(self):
        self.direction = normalize(self.direction)
        self.color = np.asarray(self.color, dtype=np.float64)


@dataclass
class SpotLight:
    name: str
    position: np.ndarray
    direction: np.ndarray  # Direção central do cone de luz
    color: np.ndarray
    cutoff_deg: float = 32.0
    exponent: float = 6.0
    enabled: bool = True
    att_c0: float = 1.0
    att_c1: float = 0.01
    att_c2: float = 0.0008

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=np.float64)
        self.direction = normalize(self.direction)
        self.color = np.asarray(self.color, dtype=np.float64)
