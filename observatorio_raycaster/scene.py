import numpy as np
from math3d import (
    translation,
    scale,
    rotation_x,
    rotation_y,
    rotation_z,
    rotation_axis_basis_change,
    rotation_axis_quaternion,
    shear,
    reflection_plane,
)
from materials import create_material_library
from geometry import Sphere, Cylinder, Cone, create_box_mesh, create_obelisk_mesh
from lights import AmbientLight, PointLight, DirectionalLight, SpotLight


class Scene:
    def __init__(self):
        self.materials = create_material_library()
        self.objects = []
        self.ambient_light = None
        self.point_lights = []
        self.directional_lights = []
        self.spot_lights = []
        self.build_observatory_scene()

    def build_observatory_scene(self):
        self.objects.clear()
        m = self.materials

        # =====================================================================
        # 1. ARQUITETURA DO PÁTIO (Malhas — definem eixos X, Y, Z p/ pontos de fuga)
        # =====================================================================
        # Piso principal de mármore texturizado: x ∈ [1, 19], y ∈ [0.5, 1.0], z ∈ [1, 19]
        M_piso = translation(10.0, 0.5, 10.0) @ scale(18.0, 0.5, 18.0)
        self.objects.append(create_box_mesh("Piso de Mármore (Texturizado)", m["marmore_piso"], M_piso))

        # Mureta traseira (eixo X): x ∈ [1, 19], y ∈ [1.0, 2.5], z ∈ [1.0, 1.7]
        M_muro_tras = translation(10.0, 1.0, 1.35) @ scale(18.0, 1.5, 0.7)
        self.objects.append(create_box_mesh("Mureta Traseira", m["pedra_estuque"], M_muro_tras))

        # Mureta esquerda (eixo Z): x ∈ [1.0, 1.7], y ∈ [1.0, 2.5], z ∈ [1.7, 19.0]
        M_muro_esq = translation(1.35, 1.0, 10.35) @ scale(0.7, 1.5, 17.3)
        self.objects.append(create_box_mesh("Mureta Esquerda", m["pedra_estuque"], M_muro_esq))

        # Pilares de remate nos cantos das muretas
        for nome, px, pz in [
            ("Pilar de Canto (Fundo-Esq)", 1.4, 1.4),
            ("Pilar de Canto (Fundo-Dir)", 18.5, 1.4),
            ("Pilar de Canto (Frente-Esq)", 1.4, 18.5),
        ]:
            M_pil = translation(px, 1.0, pz) @ scale(0.95, 2.1, 0.95)
            self.objects.append(create_box_mesh(nome, m["granito_escuro"], M_pil))

        # Banco de pedra junto à mureta esquerda
        M_banco_assento = translation(2.7, 1.65, 10.6) @ scale(1.1, 0.22, 3.2)
        self.objects.append(create_box_mesh("Banco de Pedra (Assento)", m["pedra_estuque"], M_banco_assento))
        M_banco_pe1 = translation(2.7, 1.0, 9.4) @ scale(0.9, 0.65, 0.35)
        M_banco_pe2 = translation(2.7, 1.0, 11.8) @ scale(0.9, 0.65, 0.35)
        self.objects.append(create_box_mesh("Banco de Pedra (Pé 1)", m["granito_escuro"], M_banco_pe1))
        self.objects.append(create_box_mesh("Banco de Pedra (Pé 2)", m["granito_escuro"], M_banco_pe2))

        # =====================================================================
        # 2. TORRE DO OBSERVATÓRIO + CÚPULA + LUNETA (Cilindro, Esfera, Cone)
        #    Demonstra: Translação, Escala e Rotação Eixo Arbitrário (Quatérnios)
        # =====================================================================
        # Base cilíndrica da torre em (5.4, 1.0..6.0, 5.4)
        M_torre = translation(5.4, 1.0, 5.4) @ scale(2.2, 5.0, 2.2)
        self.objects.append(Cylinder("Torre do Observatório", m["pedra_estuque"], M_torre))

        # Moldura circular superior da torre
        M_anel_torre = translation(5.4, 5.85, 5.4) @ scale(2.38, 0.28, 2.38)
        self.objects.append(Cylinder("Cornija da Torre", m["granito_escuro"], M_anel_torre))

        # Cúpula esférica de cobre no topo da torre
        M_cupula = translation(5.4, 6.1, 5.4) @ scale(2.22, 2.22, 2.22)
        self.objects.append(Sphere("Cúpula do Observatório", m["cobre_cupula"], M_cupula))

        # Luneta / Telescópio de latão: rotacionada em torno de EIXO ARBITRÁRIO via QUATÉRNIOS
        # Eixo arbitrário (1, 0.2, -1) inclina o tubo apontando para o céu (+X, +Y, +Z)
        R_luneta = rotation_axis_quaternion(axis=[1.0, 0.15, -1.1], angle_deg=52.0)
        M_luneta = translation(6.4, 7.1, 6.4) @ R_luneta @ scale(0.32, 3.1, 0.32)
        self.objects.append(Cylinder("Telescópio (Rot. Quatérnio)", m["latao_dourado"], M_luneta))

        # Para-sol cônico na ponta do telescópio (mesma rotação por quatérnio)
        M_ponta_tel = (
            translation(6.4, 7.1, 6.4)
            @ R_luneta
            @ translation(0.0, 3.55, 0.0)
            @ rotation_x(180.0)
            @ scale(0.46, 0.65, 0.46)
        )
        self.objects.append(Cone("Para-sol do Telescópio", m["cobre_cupula"], M_ponta_tel))

        # =====================================================================
        # 3. MONUMENTO CENTRAL: PEDESTAL + GLOBO CELESTE TEXTURIZADO
        #    Demonstra: Textura Esférica, Rotação Eixo Arbitrário (Mudança de Base)
        # =====================================================================
        # Pedestal em dois degraus (Malhas)
        M_ped_base = translation(10.5, 1.0, 10.5) @ scale(3.6, 0.55, 3.6)
        self.objects.append(create_box_mesh("Pedestal (Base)", m["granito_escuro"], M_ped_base))

        M_ped_corpo = translation(10.5, 1.55, 10.5) @ rotation_y(45.0) @ scale(2.1, 1.75, 2.1)
        self.objects.append(create_box_mesh("Pedestal (Coluna Rot. Y)", m["pedra_estuque"], M_ped_corpo))

        # Suporte metálico do globo (Cilindro)
        M_suporte = translation(10.5, 3.3, 10.5) @ scale(0.45, 0.45, 0.45)
        self.objects.append(Cylinder("Suporte do Globo", m["latao_dourado"], M_suporte))

        # Globo Celeste texturizado com inclinação axial via MUDANÇA DE SISTEMAS DE COORDENADAS
        R_axial = rotation_axis_basis_change(axis=[0.35, 0.15, 0.92], angle_deg=23.5)
        M_globo = translation(10.5, 5.15, 10.5) @ R_axial @ rotation_y(-35.0) @ scale(1.48, 1.48, 1.48)
        self.objects.append(Sphere("Globo Celeste (Textura + Mud. Base)", m["globo_celeste"], M_globo))

        # Anel equatorial de latão ao redor do globo (Cilindro achatado e inclinado)
        M_anel_eq = (
            translation(10.5, 5.15, 10.5)
            @ R_axial
            @ translation(0.0, -0.07, 0.0)
            @ scale(1.98, 0.14, 1.98)
        )
        self.objects.append(Cylinder("Anel Equatorial", m["latao_dourado"], M_anel_eq))

        # =====================================================================
        # 4. RELÓGIO DE SOL COM GNÔMON CISALHADO (+0.5 Cisalhamento)
        # =====================================================================
        # Plinto circular do relógio de sol (Cilindro)
        M_plinto = translation(15.2, 1.0, 5.8) @ scale(1.45, 0.52, 1.45)
        self.objects.append(Cylinder("Base do Relógio de Sol", m["granito_escuro"], M_plinto))

        # Gnômon de latão com CISALHAMENTO explícito (sh_xy = 0.58, sh_zy = 0.25)
        M_gnomon = (
            translation(14.8, 1.52, 5.7)
            @ shear(xy=0.58, zy=0.25)
            @ scale(0.32, 2.05, 0.65)
        )
        self.objects.append(create_box_mesh("Gnômon do Relógio (Cisalhamento)", m["latao_dourado"], M_gnomon))

        # =====================================================================
        # 5. ESCULTURAS ESPELHADAS EM PLANO ARBITRÁRIO (+0.5 Espelho)
        #    Plano diagonal arbitrário: P0 = (10, 1, 10), normal = (1, 0, -1) / sqrt(2)
        # =====================================================================
        plane_p0 = (10.0, 1.0, 10.0)
        plane_n = (1.0, 0.0, -1.0)
        M_espelho = reflection_plane(plane_p0, plane_n)

        # Obelisco Original (inclinado e assimétrico para evidenciar o espelhamento)
        M_obelisco_A = (
            translation(16.2, 1.0, 11.4)
            @ rotation_z(-14.0)
            @ rotation_y(20.0)
            @ scale(1.05, 3.2, 1.05)
        )
        obelisco_A = create_obelisk_mesh("Obelisco Original (Malha)", m["terracota"], M_obelisco_A)
        self.objects.append(obelisco_A)

        # Obelisco Espelhado via matriz de Householder no plano arbitrário x - z = 0
        obelisco_B = obelisco_A.clone("Obelisco Espelhado (Plano Arbitrário)")
        obelisco_B.apply_transform(M_espelho)
        self.objects.append(obelisco_B)

        # Esfera ornamental no topo do Obelisco Original + seu Espelho
        M_esf_A = translation(16.95, 4.35, 11.4) @ scale(0.38, 0.38, 0.38)
        esf_A = Sphere("Esfera Ornamental A", m["latao_dourado"], M_esf_A)
        self.objects.append(esf_A)

        esf_B = esf_A.clone("Esfera Ornamental B (Espelhada)")
        esf_B.apply_transform(M_espelho)
        self.objects.append(esf_B)

        # =====================================================================
        # 6. POSTE-LUMINÁRIA DO PÁTIO (Abriga a Fonte Spot)
        # =====================================================================
        px, pz = 14.1, 14.1
        M_poste_base = translation(px, 1.0, pz) @ scale(0.55, 0.55, 0.55)
        self.objects.append(Cylinder("Base do Poste", m["ferro_fundido"], M_poste_base))

        M_poste_haste = translation(px, 1.55, pz) @ scale(0.14, 5.4, 0.14)
        self.objects.append(Cylinder("Haste do Poste", m["ferro_fundido"], M_poste_haste))

        # Braço inclinado em direção ao monumento central
        R_braco = rotation_axis_quaternion(axis=[1.0, 0.0, -1.0], angle_deg=-55.0)
        M_poste_braco = translation(px, 6.75, pz) @ R_braco @ scale(0.09, 1.45, 0.09)
        self.objects.append(Cylinder("Braço da Luminária", m["ferro_fundido"], M_poste_braco))

        # Lanterna: chapéu cônico + globo de vidro emissivo
        lx, ly, lz = 13.3, 7.25, 13.3
        M_chapeu = translation(lx, ly + 0.15, lz) @ scale(0.62, 0.42, 0.62)
        self.objects.append(Cone("Cúpula da Luminária", m["ferro_fundido"], M_chapeu))

        M_bulbo = translation(lx, ly, lz) @ scale(0.28, 0.28, 0.28)
        self.objects.append(Sphere("Globo Luminoso (Spot)", m["vidro_luminoso"], M_bulbo))

        # =====================================================================
        # 7. JARDIM DO OBSERVATÓRIO: CIPRESTES ESTILIZADOS (Cilindro + Cones)
        # =====================================================================
        for idx, (tx, tz) in enumerate([(3.2, 15.6), (15.6, 3.2)], start=1):
            M_tronco = translation(tx, 1.0, tz) @ scale(0.30, 1.35, 0.30)
            self.objects.append(Cylinder(f"Cipreste {idx} (Tronco)", m["madeira_cedro"], M_tronco))

            M_copa1 = translation(tx, 2.1, tz) @ scale(1.30, 2.0, 1.30)
            M_copa2 = translation(tx, 3.3, tz) @ scale(1.05, 1.85, 1.05)
            M_copa3 = translation(tx, 4.45, tz) @ scale(0.76, 1.65, 0.76)
            self.objects.append(Cone(f"Cipreste {idx} (Copa Inferior)", m["folhagem_cipreste"], M_copa1))
            self.objects.append(Cone(f"Cipreste {idx} (Copa Média)", m["folhagem_cipreste"], M_copa2))
            self.objects.append(Cone(f"Cipreste {idx} (Copa Superior)", m["folhagem_cipreste"], M_copa3))

        # =====================================================================
        # 8. FONTES LUMINOSAS (Ambiente, Direcional, Pontual e Spot)
        # =====================================================================
        self.ambient_light = AmbientLight(color=[0.24, 0.27, 0.36], enabled=True)

        # Sol poente (Direcional) — cria sombras longas e elegantes
        self.directional_lights = [
            DirectionalLight(
                name="Sol Poente (Direcional)",
                direction=[-0.65, -0.58, -0.48],
                color=[0.78, 0.66, 0.52],
                enabled=True,
            )
        ]

        # Luz Pontual quente próxima à fachada da torre/pátio
        self.point_lights = [
            PointLight(
                name="Lanterna do Pátio (Pontual)",
                position=[12.0, 9.5, 4.2],
                color=[0.55, 0.60, 0.72],
                enabled=True,
            )
        ]

        # Luz Spot no poste apontando para o Globo Celeste e pedestal
        spot_pos = np.array([13.2, 6.85, 13.2], dtype=np.float64)
        spot_target = np.array([10.5, 3.6, 10.5], dtype=np.float64)
        self.spot_lights = [
            SpotLight(
                name="Foco do Poste (Spot)",
                position=spot_pos,
                direction=spot_target - spot_pos,
                color=[1.15, 0.94, 0.56],
                cutoff_deg=36.0,
                exponent=4.0,
                enabled=True,
            )
        ]

    def validate_first_octant(self):
        """Verifica se 100% dos objetos estão estritamente no primeiro octante (x, y, z > 0)."""
        violations = []
        min_all = np.array([np.inf, np.inf, np.inf])
        for obj in self.objects:
            min_all = np.minimum(min_all, obj.aabb_min)
            if not obj.is_in_first_octant():
                violations.append((obj.name, obj.aabb_min.copy()))
        return len(violations) == 0, min_all, violations
