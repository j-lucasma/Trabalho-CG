import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np

from camera import Camera, CAMERA_PRESETS
from scene import Scene
from raycaster import RayCaster
from math3d import (
    normalize,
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


def _clip_segment_2d(x0, y0, x1, y1, xmin, ymin, xmax, ymax):
    """Recorte 2D Liang-Barsky para evitar overflow de coordenadas no X11/Tkinter."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


class ObservatoryApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Ray Caster 3D — Pátio do Observatório Astronômico")
        self.geometry("1200x790")
        self.minsize(1040, 700)
        self.configure(bg="#181b22")

        self.scene = Scene()
        self.camera = Camera()
        self.raycaster = RayCaster(enable_shadows=True)

        self.render_size = 550
        self.last_image = None
        self.tk_image = None
        self.img_offset_x = 0
        self.img_offset_y = 0

        # Estado de Pick e Arrasto (Drag & Drop)
        self.selected_obj = None
        self.last_pick_pixel = None
        self.drag_active = False
        self.drag_moved = False
        self.drag_orig_matrix = None
        self.drag_anchor = None
        self.drag_start_px = (0, 0)
        self.drag_last_preview_time = 0.0

        self.show_axes_var = tk.BooleanVar(value=False)
        self.drag_mode_var = tk.StringVar(value="screen")  # "screen", "xz", "y"

        self._setup_styles()
        self._build_ui()
        self._apply_preset("Vista Principal (Observatório)", do_render=False)
        self.after(100, self.render_scene)

    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        bg = "#1e222b"
        fg = "#e6e9f0"
        accent = "#3b82f6"
        field_bg = "#282d39"

        style.configure(".", background=bg, foreground=fg, font=("Segoe UI", 9))
        style.configure("TFrame", background=bg)
        style.configure("TLabel", background=bg, foreground=fg)
        style.configure("TLabelframe", background=bg, foreground="#93c5fd")
        style.configure("TLabelframe.Label", background=bg, foreground="#93c5fd", font=("Segoe UI", 9, "bold"))
        style.configure("TButton", background="#2f3646", foreground=fg, padding=5)
        style.map("TButton", background=[("active", "#3f495e")])
        style.configure("Quick.TButton", background="#273144", foreground="#e2e8f0", padding=(8, 4))
        style.map("Quick.TButton", background=[("active", "#3b82f6")], foreground=[("active", "#ffffff")])
        style.configure("ActiveQuick.TButton", background="#2563eb", foreground="#ffffff", padding=(8, 4), font=("Segoe UI", 9, "bold"))
        style.configure("Accent.TButton", background=accent, foreground="#ffffff", font=("Segoe UI", 9, "bold"))
        style.map("Accent.TButton", background=[("active", "#2563eb")])
        style.configure("TEntry", fieldbackground=field_bg, foreground=fg, insertcolor=fg)
        style.configure("TCombobox", fieldbackground=field_bg, foreground=fg)
        style.configure("TCheckbutton", background=bg, foreground=fg)
        style.configure("TRadiobutton", background=bg, foreground=fg)
        style.configure("TNotebook", background="#181b22")
        style.configure("TNotebook.Tab", background="#262b36", foreground="#cbd5e1", padding=[10, 5])
        style.map("TNotebook.Tab", background=[("selected", "#3b82f6")], foreground=[("selected", "#ffffff")])

    def _build_ui(self):
        # --------------------------------------------------------------
        # Barra superior (Título + Ações globais)
        # --------------------------------------------------------------
        top = ttk.Frame(self, padding=(10, 7))
        top.pack(fill=tk.X)

        ttk.Label(
            top,
            text="Pátio do Observatório — Ray Casting",
            font=("Segoe UI", 12, "bold"),
            foreground="#f8fafc",
        ).pack(side=tk.LEFT)

        ttk.Button(top, text="Salvar Imagem", command=self.save_image).pack(side=tk.RIGHT, padx=4)
        ttk.Button(top, text="Resetar Cena", command=self.reset_scene).pack(side=tk.RIGHT, padx=4)
        ttk.Button(top, text="Validar 1º Octante", command=self.show_octant_validation).pack(side=tk.RIGHT, padx=4)

        self.res_var = tk.StringVar(value="550x550")
        res_cb = ttk.Combobox(
            top,
            textvariable=self.res_var,
            values=["500x500", "550x550", "600x600", "800x800"],
            width=10,
            state="readonly",
        )
        res_cb.pack(side=tk.RIGHT, padx=6)
        res_cb.bind("<<ComboboxSelected>>", self._on_resolution_change)
        ttk.Label(top, text="Resolução:").pack(side=tk.RIGHT)

        ttk.Button(top, text="Renderizar", style="Accent.TButton", command=self.render_scene).pack(side=tk.RIGHT, padx=8)

        # --------------------------------------------------------------
        # Barra rápida de 1 clique: Pontos de Fuga, Projeções e Eixos X,Y,Z
        # --------------------------------------------------------------
        quick_bar = ttk.Frame(self, padding=(10, 4))
        quick_bar.pack(fill=tk.X)

        ttk.Label(quick_bar, text="Vistas rápidas:", foreground="#93c5fd", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 6))

        self.quick_buttons = {}
        quick_specs = [
            ("Principal", "Vista Principal (Observatório)"),
            ("1 Ponto de Fuga", "1 Ponto de Fuga"),
            ("2 Pontos de Fuga", "2 Pontos de Fuga"),
            ("3 Pontos de Fuga", "3 Pontos de Fuga (Plongée)"),
            ("3 PF (Baixa)", "3 Pontos de Fuga (Contra-plongée)"),
            ("Ortográfica", "Projeção Ortográfica"),
            ("Oblíqua", "Oblíqua Gabinete (45°, L=0.5)"),
        ]
        for btn_text, preset_key in quick_specs:
            b = ttk.Button(
                quick_bar,
                text=btn_text,
                style="Quick.TButton",
                command=lambda k=preset_key: self._apply_preset(k, do_render=True),
            )
            b.pack(side=tk.LEFT, padx=2)
            self.quick_buttons[preset_key] = b

        ttk.Separator(quick_bar, orient="vertical").pack(side=tk.LEFT, fill=tk.Y, padx=10)

        ttk.Checkbutton(
            quick_bar,
            text="Mostrar Origem O(0,0,0) e Eixos X, Y, Z",
            variable=self.show_axes_var,
            command=self._draw_overlays,
        ).pack(side=tk.LEFT, padx=4)

        # --------------------------------------------------------------
        # Corpo principal (Viewport à esquerda + Controles à direita)
        # --------------------------------------------------------------
        main = ttk.Frame(self)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))

        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Sub-barra de modo de arrasto (Pick + Drag)
        drag_bar = ttk.Frame(left, padding=(2, 2))
        drag_bar.pack(fill=tk.X)
        ttk.Label(drag_bar, text="Arrastar objeto (Pick + Drag):", foreground="#93c5fd").pack(side=tk.LEFT, padx=(0, 6))
        for lbl, val in [
            ("Plano da Tela", "screen"),
            ("Horizontal (XZ)", "xz"),
            ("Vertical (Y)", "y"),
        ]:
            ttk.Radiobutton(drag_bar, text=lbl, value=val, variable=self.drag_mode_var).pack(side=tk.LEFT, padx=4)
        ttk.Label(drag_bar, text="(Atalhos: Shift = XZ | Ctrl = Y)", foreground="#94a3b8").pack(side=tk.RIGHT, padx=4)

        self.canvas = tk.Canvas(left, bg="#111318", highlightthickness=1, highlightbackground="#334155", cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=(0, 8), pady=(2, 0))
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        self.status_var = tk.StringVar(value="Clique para selecionar (Pick) ou clique e arraste para mover objetos.")
        status_bar = ttk.Label(left, textvariable=self.status_var, foreground="#94a3b8", padding=(4, 4))
        status_bar.pack(fill=tk.X)

        # Painel de abas à direita com rolagem
        right_container = ttk.Frame(main, width=430)
        right_container.pack(side=tk.RIGHT, fill=tk.Y)
        right_container.pack_propagate(False)

        self.notebook = ttk.Notebook(right_container)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_cam = self._make_scrollable_tab("Câmera & Projeção")
        self.tab_lights = self._make_scrollable_tab("Luzes & Sombra")
        self.tab_pick = self._make_scrollable_tab("Pick & Transformações")

        self._build_camera_tab(self.tab_cam)
        self._build_lights_tab(self.tab_lights)
        self._build_pick_tab(self.tab_pick)

    def _make_scrollable_tab(self, title):
        outer = ttk.Frame(self.notebook)
        self.notebook.add(outer, text=title)

        c = tk.Canvas(outer, bg="#1e222b", highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient="vertical", command=c.yview)
        inner = ttk.Frame(c, padding=8)
        inner.bind("<Configure>", lambda e: c.configure(scrollregion=c.bbox("all")))
        c.create_window((0, 0), window=inner, anchor="nw", width=404)
        c.configure(yscrollcommand=sb.set)

        c.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        return inner

    # ------------------------------------------------------------------
    # ABA 1: CÂMERA E PROJEÇÕES
    # ------------------------------------------------------------------
    def _build_camera_tab(self, parent):
        lf_pre = ttk.LabelFrame(parent, text="Presets (Pontos de Fuga e Projeções)", padding=6)
        lf_pre.pack(fill=tk.X, pady=4)

        self.preset_var = tk.StringVar(value="Vista Principal (Observatório)")
        cb = ttk.Combobox(lf_pre, textvariable=self.preset_var, values=list(CAMERA_PRESETS.keys()), state="readonly")
        cb.pack(fill=tk.X, pady=2)
        cb.bind("<<ComboboxSelected>>", lambda e: self._apply_preset(self.preset_var.get(), do_render=True))

        # Botões diretos de 1, 2 e 3 pontos de fuga também dentro da aba
        pf_row = ttk.Frame(lf_pre)
        pf_row.pack(fill=tk.X, pady=(4, 2))
        for txt, key in [
            ("1 Ponto de Fuga", "1 Ponto de Fuga"),
            ("2 Pontos de Fuga", "2 Pontos de Fuga"),
            ("3 Pontos de Fuga", "3 Pontos de Fuga (Plongée)"),
        ]:
            ttk.Button(
                pf_row,
                text=txt,
                command=lambda k=key: self._apply_preset(k, do_render=True),
            ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        self.preset_desc_var = tk.StringVar(value="")
        ttk.Label(lf_pre, textvariable=self.preset_desc_var, wraplength=370, foreground="#cbd5e1").pack(fill=tk.X, pady=2)

        lf_pos = ttk.LabelFrame(parent, text="Especificação da Câmera (Eye, At, Up Point)", padding=6)
        lf_pos.pack(fill=tk.X, pady=4)

        self.cam_entries = {}
        for row_i, (label, key) in enumerate([("Eye (x,y,z):", "eye"), ("At (x,y,z):", "at"), ("Up Point (x,y,z):", "up")]):
            ttk.Label(lf_pos, text=label).grid(row=row_i, column=0, sticky="w", pady=2)
            row_vars = []
            for col_i in range(3):
                v = tk.StringVar()
                ttk.Entry(lf_pos, textvariable=v, width=9).grid(row=row_i, column=col_i + 1, padx=3, pady=2)
                row_vars.append(v)
            self.cam_entries[key] = row_vars

        lf_win = ttk.LabelFrame(parent, text="Distância Focal (d) e Janela de Visão", padding=6)
        lf_win.pack(fill=tk.X, pady=4)

        self.d_var = tk.StringVar()
        self.xmin_var = tk.StringVar()
        self.xmax_var = tk.StringVar()
        self.ymin_var = tk.StringVar()
        self.ymax_var = tk.StringVar()

        ttk.Label(lf_win, text="Distância focal d:").grid(row=0, column=0, sticky="w")
        ttk.Entry(lf_win, textvariable=self.d_var, width=9).grid(row=0, column=1, padx=3, pady=2)
        self.fov_label_var = tk.StringVar(value="FOV: --")
        ttk.Label(lf_win, textvariable=self.fov_label_var, foreground="#93c5fd").grid(row=0, column=2, columnspan=2, sticky="w", padx=4)

        for r, (l1, v1, l2, v2) in enumerate([
            ("xmin:", self.xmin_var, "xmax:", self.xmax_var),
            ("ymin:", self.ymin_var, "ymax:", self.ymax_var),
        ], start=1):
            ttk.Label(lf_win, text=l1).grid(row=r, column=0, sticky="w")
            ttk.Entry(lf_win, textvariable=v1, width=9).grid(row=r, column=1, padx=3, pady=2)
            ttk.Label(lf_win, text=l2).grid(row=r, column=2, sticky="w")
            ttk.Entry(lf_win, textvariable=v2, width=9).grid(row=r, column=3, padx=3, pady=2)

        zoom_row = ttk.Frame(lf_win)
        zoom_row.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(6, 2))
        ttk.Button(zoom_row, text="Zoom In (-FOV)", command=lambda: self._do_zoom(0.75)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(zoom_row, text="Zoom Out (+FOV)", command=lambda: self._do_zoom(1.33)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        lf_proj = ttk.LabelFrame(parent, text="Tipo de Projeção", padding=6)
        lf_proj.pack(fill=tk.X, pady=4)

        self.proj_var = tk.StringVar(value="perspective")
        p_row = ttk.Frame(lf_proj)
        p_row.pack(fill=tk.X)
        for txt, val in [("Perspectiva", "perspective"), ("Ortográfica", "orthographic"), ("Oblíqua", "oblique")]:
            ttk.Radiobutton(p_row, text=txt, value=val, variable=self.proj_var, command=self._on_proj_change).pack(side=tk.LEFT, padx=6)

        obl_row = ttk.Frame(lf_proj)
        obl_row.pack(fill=tk.X, pady=(6, 2))
        ttk.Label(obl_row, text="Ângulo α (°):").pack(side=tk.LEFT)
        self.obl_angle_var = tk.StringVar(value="45.0")
        ttk.Entry(obl_row, textvariable=self.obl_angle_var, width=7).pack(side=tk.LEFT, padx=4)
        ttk.Label(obl_row, text="Fator L:").pack(side=tk.LEFT, padx=(6, 0))
        self.obl_factor_var = tk.StringVar(value="0.5")
        ttk.Entry(obl_row, textvariable=self.obl_factor_var, width=7).pack(side=tk.LEFT, padx=4)

        ttk.Button(parent, text="Aplicar Câmera e Renderizar", style="Accent.TButton", command=self._apply_camera_inputs).pack(fill=tk.X, pady=6)

    # ------------------------------------------------------------------
    # ABA 2: LUZES E SOMBRAS
    # ------------------------------------------------------------------
    def _build_lights_tab(self, parent):
        self.shadow_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(parent, text="Ativar Sombras (Shadow Rays)", variable=self.shadow_var).pack(anchor="w", pady=4)

        lf_amb = ttk.LabelFrame(parent, text="Luz Ambiente", padding=6)
        lf_amb.pack(fill=tk.X, pady=4)
        self.amb_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(lf_amb, text="Ativada", variable=self.amb_on).grid(row=0, column=0, sticky="w")
        self.amb_rgb = self._make_xyz_row(lf_amb, 1, "RGB:", self.scene.ambient_light.color)

        dl = self.scene.directional_lights[0]
        lf_dir = ttk.LabelFrame(parent, text="Luz Direcional (Sol Poente)", padding=6)
        lf_dir.pack(fill=tk.X, pady=4)
        self.dir_on = tk.BooleanVar(value=dl.enabled)
        ttk.Checkbutton(lf_dir, text="Ativada", variable=self.dir_on).grid(row=0, column=0, sticky="w")
        self.dir_vec = self._make_xyz_row(lf_dir, 1, "Direção:", dl.direction)
        self.dir_rgb = self._make_xyz_row(lf_dir, 2, "RGB:", dl.color)

        pl = self.scene.point_lights[0]
        lf_pt = ttk.LabelFrame(parent, text="Luz Pontual (Pátio)", padding=6)
        lf_pt.pack(fill=tk.X, pady=4)
        self.pt_on = tk.BooleanVar(value=pl.enabled)
        ttk.Checkbutton(lf_pt, text="Ativada", variable=self.pt_on).grid(row=0, column=0, sticky="w")
        self.pt_pos = self._make_xyz_row(lf_pt, 1, "Posição:", pl.position)
        self.pt_rgb = self._make_xyz_row(lf_pt, 2, "RGB:", pl.color)

        sl = self.scene.spot_lights[0]
        lf_sp = ttk.LabelFrame(parent, text="Luz Spot (Poste-Luminária)", padding=6)
        lf_sp.pack(fill=tk.X, pady=4)
        self.sp_on = tk.BooleanVar(value=sl.enabled)
        ttk.Checkbutton(lf_sp, text="Ativada", variable=self.sp_on).grid(row=0, column=0, sticky="w")
        self.sp_pos = self._make_xyz_row(lf_sp, 1, "Posição:", sl.position)
        self.sp_dir = self._make_xyz_row(lf_sp, 2, "Direção:", sl.direction)
        self.sp_rgb = self._make_xyz_row(lf_sp, 3, "RGB:", sl.color)

        row_sp = ttk.Frame(lf_sp)
        row_sp.grid(row=4, column=0, columnspan=4, sticky="ew", pady=3)
        ttk.Label(row_sp, text="Abertura (°):").pack(side=tk.LEFT)
        self.sp_cut = tk.StringVar(value=f"{sl.cutoff_deg:.1f}")
        ttk.Entry(row_sp, textvariable=self.sp_cut, width=7).pack(side=tk.LEFT, padx=4)
        ttk.Label(row_sp, text="Expoente:").pack(side=tk.LEFT, padx=(6, 0))
        self.sp_exp = tk.StringVar(value=f"{sl.exponent:.1f}")
        ttk.Entry(row_sp, textvariable=self.sp_exp, width=7).pack(side=tk.LEFT, padx=4)

        ttk.Button(parent, text="Aplicar Luzes e Renderizar", style="Accent.TButton", command=self._apply_lights).pack(fill=tk.X, pady=8)

    def _make_xyz_row(self, parent, row, label, vals):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        out = []
        for i in range(3):
            v = tk.StringVar(value=f"{vals[i]:.2f}")
            ttk.Entry(parent, textvariable=v, width=8).grid(row=row, column=i + 1, padx=3, pady=2)
            out.append(v)
        return out

    # ------------------------------------------------------------------
    # ABA 3: PICK E TRANSFORMAÇÕES
    # ------------------------------------------------------------------
    def _build_pick_tab(self, parent):
        lf_info = ttk.LabelFrame(parent, text="Objeto Selecionado (Clique ou Arraste na Imagem)", padding=6)
        lf_info.pack(fill=tk.X, pady=4)

        self.pick_info_var = tk.StringVar(value="Nenhum objeto selecionado.\nClique ou arraste qualquer objeto na imagem.")
        ttk.Label(lf_info, textvariable=self.pick_info_var, justify=tk.LEFT, wraplength=370).pack(fill=tk.X)

        mat_row = ttk.Frame(lf_info)
        mat_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(mat_row, text="Material:").pack(side=tk.LEFT)
        self.mat_var = tk.StringVar()
        self.mat_cb = ttk.Combobox(mat_row, textvariable=self.mat_var, values=list(self.scene.materials.keys()), state="readonly", width=18)
        self.mat_cb.pack(side=tk.LEFT, padx=4)
        ttk.Button(mat_row, text="Aplicar", command=self._apply_material_to_selected).pack(side=tk.LEFT)

        lf_t = ttk.LabelFrame(parent, text="Translação (tx, ty, tz)", padding=6)
        lf_t.pack(fill=tk.X, pady=3)
        self.tr_vars = self._make_xyz_row(lf_t, 0, "Δ:", [0.5, 0.0, 0.0])
        ttk.Button(lf_t, text="Aplicar Translação", command=self._apply_translation).grid(row=1, column=0, columnspan=4, sticky="ew", pady=(4, 0))

        lf_s = ttk.LabelFrame(parent, text="Escala (sx, sy, sz — no pivô do objeto)", padding=6)
        lf_s.pack(fill=tk.X, pady=3)
        self.sc_vars = self._make_xyz_row(lf_s, 0, "Fator:", [1.2, 1.2, 1.2])
        ttk.Button(lf_s, text="Aplicar Escala", command=self._apply_scale).grid(row=1, column=0, columnspan=4, sticky="ew", pady=(4, 0))

        lf_r = ttk.LabelFrame(parent, text="Rotação em torno de X, Y ou Z", padding=6)
        lf_r.pack(fill=tk.X, pady=3)
        r_row = ttk.Frame(lf_r)
        r_row.pack(fill=tk.X)
        self.rot_axis_var = tk.StringVar(value="Y")
        for ax in ("X", "Y", "Z"):
            ttk.Radiobutton(r_row, text=ax, value=ax, variable=self.rot_axis_var).pack(side=tk.LEFT, padx=4)
        ttk.Label(r_row, text="Ângulo (°):").pack(side=tk.LEFT, padx=(8, 2))
        self.rot_deg_var = tk.StringVar(value="30.0")
        ttk.Entry(r_row, textvariable=self.rot_deg_var, width=7).pack(side=tk.LEFT)
        ttk.Button(lf_r, text="Aplicar Rotação Principal", command=self._apply_rot_xyz).pack(fill=tk.X, pady=(4, 0))

        lf_ra = ttk.LabelFrame(parent, text="Rotação em Eixo Arbitrário", padding=6)
        lf_ra.pack(fill=tk.X, pady=3)
        self.arb_axis = self._make_xyz_row(lf_ra, 0, "Eixo u:", [1.0, 1.0, 0.0])
        row_ra = ttk.Frame(lf_ra)
        row_ra.grid(row=1, column=0, columnspan=4, sticky="ew", pady=3)
        ttk.Label(row_ra, text="Ângulo (°):").pack(side=tk.LEFT)
        self.arb_deg = tk.StringVar(value="35.0")
        ttk.Entry(row_ra, textvariable=self.arb_deg, width=7).pack(side=tk.LEFT, padx=4)
        self.arb_method = tk.StringVar(value="quat")
        ttk.Radiobutton(row_ra, text="Quatérnios", value="quat", variable=self.arb_method).pack(side=tk.LEFT, padx=3)
        ttk.Radiobutton(row_ra, text="Mud. Base", value="basis", variable=self.arb_method).pack(side=tk.LEFT, padx=3)
        ttk.Button(lf_ra, text="Aplicar Rotação Arbitrária", command=self._apply_rot_arb).grid(row=2, column=0, columnspan=4, sticky="ew", pady=(3, 0))

        lf_sh = ttk.LabelFrame(parent, text="Cisalhamento (Shear no pivô do objeto)", padding=6)
        lf_sh.pack(fill=tk.X, pady=3)
        self.sh_xy = tk.StringVar(value="0.35")
        self.sh_xz = tk.StringVar(value="0.0")
        self.sh_yx = tk.StringVar(value="0.0")
        self.sh_yz = tk.StringVar(value="0.0")
        self.sh_zx = tk.StringVar(value="0.0")
        self.sh_zy = tk.StringVar(value="0.0")
        pairs = [("xy:", self.sh_xy), ("xz:", self.sh_xz), ("yx:", self.sh_yx),
                 ("yz:", self.sh_yz), ("zx:", self.sh_zx), ("zy:", self.sh_zy)]
        for i, (lbl, var) in enumerate(pairs):
            r, c = divmod(i, 3)
            ttk.Label(lf_sh, text=lbl).grid(row=r, column=c * 2, sticky="e", padx=2, pady=2)
            ttk.Entry(lf_sh, textvariable=var, width=6).grid(row=r, column=c * 2 + 1, padx=2, pady=2)
        ttk.Button(lf_sh, text="Aplicar Cisalhamento", command=self._apply_shear).grid(row=2, column=0, columnspan=6, sticky="ew", pady=(4, 0))

        lf_mir = ttk.LabelFrame(parent, text="Espelho em Plano Arbitrário (P0, Normal n)", padding=6)
        lf_mir.pack(fill=tk.X, pady=3)
        self.mir_p0 = self._make_xyz_row(lf_mir, 0, "Ponto P0:", [10.0, 1.0, 10.0])
        self.mir_n = self._make_xyz_row(lf_mir, 1, "Normal n:", [1.0, 0.0, -1.0])
        m_btns = ttk.Frame(lf_mir)
        m_btns.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(4, 0))
        ttk.Button(m_btns, text="Espelhar Objeto", command=lambda: self._apply_mirror(duplicate=False)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(m_btns, text="Duplicar Espelhado", command=lambda: self._apply_mirror(duplicate=True)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    # ------------------------------------------------------------------
    # CÂMERA E PRESETS
    # ------------------------------------------------------------------
    def _sync_camera_to_ui(self):
        for key, vec in [("eye", self.camera.eye), ("at", self.camera.at), ("up", self.camera.up_point)]:
            for i in range(3):
                self.cam_entries[key][i].set(f"{vec[i]:.2f}")
        self.d_var.set(f"{self.camera.d:.2f}")
        self.xmin_var.set(f"{self.camera.xmin:.2f}")
        self.xmax_var.set(f"{self.camera.xmax:.2f}")
        self.ymin_var.set(f"{self.camera.ymin:.2f}")
        self.ymax_var.set(f"{self.camera.ymax:.2f}")
        self.proj_var.set(self.camera.projection)
        self.obl_angle_var.set(f"{self.camera.oblique_angle:.1f}")
        self.obl_factor_var.set(f"{self.camera.oblique_factor:.2f}")
        if self.camera.projection == "perspective":
            fx, fy = self.camera.get_fov_degrees()
            self.fov_label_var.set(f"FOV: {fx:.1f}° x {fy:.1f}°")
        else:
            self.fov_label_var.set(f"Projeção: {self.camera.projection}")

    def _highlight_quick_button(self, active_key):
        for k, btn in self.quick_buttons.items():
            btn.configure(style="ActiveQuick.TButton" if k == active_key else "Quick.TButton")

    def _apply_preset(self, name, do_render=True):
        p = CAMERA_PRESETS[name]
        self.preset_var.set(name)
        self.camera.eye = np.array(p["eye"], dtype=np.float64)
        self.camera.at = np.array(p["at"], dtype=np.float64)
        self.camera.up_point = np.array(p["up_point"], dtype=np.float64)
        self.camera.d = p["d"]
        self.camera.xmin = p["xmin"]
        self.camera.xmax = p["xmax"]
        self.camera.ymin = p["ymin"]
        self.camera.ymax = p["ymax"]
        self.camera.projection = p["projection"]
        self.camera.oblique_angle = p["oblique_angle"]
        self.camera.oblique_factor = p["oblique_factor"]
        self.preset_desc_var.set(p["desc"])
        self._highlight_quick_button(name)
        self._sync_camera_to_ui()
        if do_render:
            self.render_scene()

    def _on_proj_change(self):
        proj = self.proj_var.get()
        if proj == "perspective" and (self.camera.xmax - self.camera.xmin) > 8.0:
            self.xmin_var.set("-1.10")
            self.xmax_var.set("1.10")
            self.ymin_var.set("-1.10")
            self.ymax_var.set("1.10")
        elif proj in ("orthographic", "oblique") and (self.camera.xmax - self.camera.xmin) < 5.0:
            self.xmin_var.set("-11.50")
            self.xmax_var.set("11.50")
            self.ymin_var.set("-11.50")
            self.ymax_var.set("11.50")
        self._apply_camera_inputs()

    def _apply_camera_inputs(self):
        try:
            self.camera.eye = np.array([float(v.get()) for v in self.cam_entries["eye"]])
            self.camera.at = np.array([float(v.get()) for v in self.cam_entries["at"]])
            self.camera.up_point = np.array([float(v.get()) for v in self.cam_entries["up"]])
            self.camera.d = max(0.05, float(self.d_var.get()))
            self.camera.xmin = float(self.xmin_var.get())
            self.camera.xmax = float(self.xmax_var.get())
            self.camera.ymin = float(self.ymin_var.get())
            self.camera.ymax = float(self.ymax_var.get())
            self.camera.projection = self.proj_var.get()
            self.camera.oblique_angle = float(self.obl_angle_var.get())
            self.camera.oblique_factor = float(self.obl_factor_var.get())
        except ValueError:
            messagebox.showerror("Entrada inválida", "Verifique os valores numéricos da câmera.")
            return
        self._highlight_quick_button(None)
        self._sync_camera_to_ui()
        self.render_scene()

    def _do_zoom(self, factor):
        self.camera.zoom(factor, adjust_mode="window")
        self._sync_camera_to_ui()
        self.render_scene()

    def _apply_lights(self):
        try:
            self.raycaster.enable_shadows = self.shadow_var.get()
            self.scene.ambient_light.enabled = self.amb_on.get()
            self.scene.ambient_light.color = np.array([float(v.get()) for v in self.amb_rgb])

            dl = self.scene.directional_lights[0]
            dl.enabled = self.dir_on.get()
            dl.direction = normalize([float(v.get()) for v in self.dir_vec])
            dl.color = np.array([float(v.get()) for v in self.dir_rgb])

            pl = self.scene.point_lights[0]
            pl.enabled = self.pt_on.get()
            pl.position = np.array([float(v.get()) for v in self.pt_pos])
            pl.color = np.array([float(v.get()) for v in self.pt_rgb])

            sl = self.scene.spot_lights[0]
            sl.enabled = self.sp_on.get()
            sl.position = np.array([float(v.get()) for v in self.sp_pos])
            sl.direction = normalize([float(v.get()) for v in self.sp_dir])
            sl.color = np.array([float(v.get()) for v in self.sp_rgb])
            sl.cutoff_deg = float(self.sp_cut.get())
            sl.exponent = float(self.sp_exp.get())
        except ValueError:
            messagebox.showerror("Entrada inválida", "Verifique os valores numéricos das luzes.")
            return
        self.render_scene()

    def _on_resolution_change(self, _event=None):
        self.render_size = int(self.res_var.get().split("x")[0])
        self.render_scene()

    # ------------------------------------------------------------------
    # RENDERIZAÇÃO E OVERLAYS DIDÁTICOS (ORIGEM, EIXOS X,Y,Z E AABB)
    # ------------------------------------------------------------------
    def _display_image(self, img_rgb):
        h, w, _ = img_rgb.shape
        ppm_header = f"P6 {w} {h} 255\n".encode("ascii")
        self.tk_image = tk.PhotoImage(data=ppm_header + img_rgb.tobytes())

        self.canvas.delete("all")
        cw = max(self.canvas.winfo_width(), w)
        ch = max(self.canvas.winfo_height(), h)
        self.img_offset_x = max(0, (cw - w) // 2)
        self.img_offset_y = max(0, (ch - h) // 2)
        self.canvas.create_image(self.img_offset_x, self.img_offset_y, anchor="nw", image=self.tk_image, tags="scene_img")
        self._draw_overlays()

    def render_scene(self):
        w = h = self.render_size
        self.status_var.set(f"Renderizando {w}x{h} por Ray Casting...")
        self.update_idletasks()

        t0 = time.perf_counter()
        img = self.raycaster.render(self.scene, self.camera, w, h)
        dt = time.perf_counter() - t0
        self.last_image = img
        self._display_image(img)

        self.status_var.set(
            f"Renderizado {w}x{h} em {dt:.2f}s | Projeção: {self.camera.projection} | "
            f"Clique para Pick ou arraste para mover objetos."
        )

    def _render_fast_preview(self):
        """Renderização rápida em baixa resolução (1/4) escalonada para feedback fluido ao arrastar."""
        w = h = self.render_size
        pw = max(110, w // 4)
        small = self.raycaster.render(self.scene, self.camera, pw, pw)
        idx = (np.arange(w) * pw) // w
        up = small[idx[:, None], idx[None, :]]
        self._display_image(up)

    def _draw_overlays(self):
        """Desenha sobre a imagem: Eixos X,Y,Z + Origem O(0,0,0) e seleção do objeto."""
        self.canvas.delete("overlay")
        if self.last_image is None:
            return
        w = h = self.render_size
        ox, oy = self.img_offset_x, self.img_offset_y

        # 1) Origem O(0,0,0) e Eixos X, Y, Z em coordenadas do mundo
        if self.show_axes_var.get():
            origin = np.array([0.0, 0.0, 0.0])
            axes_spec = [
                ("X", np.array([21.0, 0.0, 0.0]), "#ff4d4f", range(5, 21, 5)),
                ("Y", np.array([0.0, 11.5, 0.0]), "#22c55e", range(2, 11, 2)),
                ("Z", np.array([0.0, 0.0, 21.0]), "#38bdf8", range(5, 21, 5)),
            ]

            for axis_name, end_pt, color, ticks in axes_spec:
                seg = self.camera.project_segment(origin, end_pt, w, h)
                if seg is not None:
                    (x0, y0), (x1, y1) = seg
                    clipped = _clip_segment_2d(x0, y0, x1, y1, 0, 0, w - 1, h - 1)
                    if clipped is not None:
                        cx0, cy0, cx1, cy1 = clipped
                        # Contorno escuro para legibilidade em qualquer fundo
                        self.canvas.create_line(
                            ox + cx0, oy + cy0, ox + cx1, oy + cy1,
                            fill="#090b10", width=5, tags="overlay"
                        )
                        self.canvas.create_line(
                            ox + cx0, oy + cy0, ox + cx1, oy + cy1,
                            fill=color, width=2.5, arrow=tk.LAST, arrowshape=(11, 13, 5), tags="overlay"
                        )
                        # Rótulo do eixo próximo à ponta visível
                        lx = min(max(cx1, 18), w - 22)
                        ly = min(max(cy1, 16), h - 16)
                        self.canvas.create_text(
                            ox + lx + 1, oy + ly - 11, text=f"+{axis_name}",
                            fill="#000000", font=("Segoe UI", 11, "bold"), tags="overlay"
                        )
                        self.canvas.create_text(
                            ox + lx, oy + ly - 12, text=f"+{axis_name}",
                            fill=color, font=("Segoe UI", 11, "bold"), tags="overlay"
                        )

                # Marcações numéricas ao longo de cada eixo
                axis_dir = normalize(end_pt)
                for tv in ticks:
                    pt3d = axis_dir * float(tv)
                    proj = self.camera.project_point(pt3d, w, h)
                    if proj is not None:
                        px, py = proj
                        if 6 <= px <= w - 6 and 6 <= py <= h - 6:
                            self.canvas.create_oval(
                                ox + px - 3, oy + py - 3, ox + px + 3, oy + py + 3,
                                fill=color, outline="#090b10", width=1, tags="overlay"
                            )
                            self.canvas.create_text(
                                ox + px + 11, oy + py - 8, text=str(tv),
                                fill="#000000", font=("Segoe UI", 8, "bold"), tags="overlay"
                            )
                            self.canvas.create_text(
                                ox + px + 10, oy + py - 9, text=str(tv),
                                fill="#f8fafc", font=("Segoe UI", 8, "bold"), tags="overlay"
                            )

            # Ponto Origem O(0, 0, 0)
            p_orig = self.camera.project_point(origin, w, h)
            if p_orig is not None:
                px, py = p_orig
                if 0 <= px < w and 0 <= py < h:
                    self.canvas.create_oval(
                        ox + px - 7, oy + py - 7, ox + px + 7, oy + py + 7,
                        fill="#facc15", outline="#090b10", width=2, tags="overlay"
                    )
                    self.canvas.create_text(
                        ox + px + 1, oy + py + 17, text="O (0, 0, 0)",
                        fill="#000000", font=("Segoe UI", 10, "bold"), tags="overlay"
                    )
                    self.canvas.create_text(
                        ox + px, oy + py + 16, text="O (0, 0, 0)",
                        fill="#facc15", font=("Segoe UI", 10, "bold"), tags="overlay"
                    )

        # 2) Caixa delimitadora 3D (AABB) do objeto selecionado via Pick
        if self.selected_obj is not None:
            bmin = self.selected_obj.aabb_min
            bmax = self.selected_obj.aabb_max
            corners = [
                np.array([bmin[0], bmin[1], bmin[2]]),
                np.array([bmax[0], bmin[1], bmin[2]]),
                np.array([bmax[0], bmax[1], bmin[2]]),
                np.array([bmin[0], bmax[1], bmin[2]]),
                np.array([bmin[0], bmin[1], bmax[2]]),
                np.array([bmax[0], bmin[1], bmax[2]]),
                np.array([bmax[0], bmax[1], bmax[2]]),
                np.array([bmin[0], bmax[1], bmax[2]]),
            ]
            edges = [
                (0, 1), (1, 2), (2, 3), (3, 0),
                (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7),
            ]
            box_color = "#fbbf24" if self.drag_active else "#38bdf8"
            for i0, i1 in edges:
                seg = self.camera.project_segment(corners[i0], corners[i1], w, h)
                if seg is not None:
                    clipped = _clip_segment_2d(seg[0][0], seg[0][1], seg[1][0], seg[1][1], 0, 0, w - 1, h - 1)
                    if clipped is not None:
                        cx0, cy0, cx1, cy1 = clipped
                        self.canvas.create_line(
                            ox + cx0, oy + cy0, ox + cx1, oy + cy1,
                            fill=box_color, width=1.5, dash=(4, 3), tags="overlay"
                        )

    # ------------------------------------------------------------------
    # PICK + ARRASTAR OBJETO (MOUSE PRESS, MOTION, RELEASE)
    # ------------------------------------------------------------------
    def _update_pick_info(self, obj, point=None, normal=None, t=None):
        oct_status = "OK (x,y,z > 0)" if obj.is_in_first_octant() else "FORA DO 1º OCTANTE!"
        c = obj.get_world_center()
        extra = ""
        if point is not None and normal is not None and t is not None:
            extra = (
                f"Ponto Pick: ({point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f}) | t={t:.2f}\n"
                f"Normal: ({normal[0]:.2f}, {normal[1]:.2f}, {normal[2]:.2f})\n"
            )
        self.pick_info_var.set(
            f"Objeto: {obj.name}\n"
            f"Tipo: {obj.obj_type} | Material: {obj.material.name}\n"
            f"Centro 3D: ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f})\n"
            f"{extra}"
            f"1º Octante: {oct_status}"
        )
        for k, mat in self.scene.materials.items():
            if mat is obj.material:
                self.mat_var.set(k)
                break

    def _on_canvas_press(self, event):
        if self.last_image is None:
            return
        w = h = self.render_size
        px = event.x - self.img_offset_x
        py = event.y - self.img_offset_y
        if not (0 <= px < w and 0 <= py < h):
            return

        res = self.raycaster.pick(self.scene, self.camera, px, py, w, h)
        self.drag_active = False
        self.drag_moved = False

        if not res.hit:
            self.selected_obj = None
            self.pick_info_var.set(f"Pixel ({px}, {py}): Fundo / Céu (nenhum objeto atingido).")
            self.status_var.set(f"Pick ({px}, {py}): Céu.")
            self._draw_overlays()
            return

        obj = res.obj
        self.selected_obj = obj
        self.drag_active = True
        self.drag_orig_matrix = obj.model_matrix.copy()
        self.drag_anchor = res.point.copy()
        self.drag_start_px = (px, py)
        self.drag_last_preview_time = 0.0

        self._update_pick_info(obj, res.point, res.normal, res.t)
        self.notebook.select(2)
        self.status_var.set(f"Pick: {obj.name} — segure e arraste para mover.")
        self._draw_overlays()

    def _compute_drag_delta(self, px, py, event_state):
        """Interseca o raio atual do mouse com o plano de arrasto escolhido."""
        w = h = self.render_size
        ro_b, rd_b = self.camera.generate_single_ray(px, py, w, h)
        ro, rd = ro_b[0], rd_b[0]
        p0 = self.drag_anchor

        # Permite sobrescrever o modo rapidamente com Shift (XZ) ou Ctrl (Y)
        mode = self.drag_mode_var.get()
        if event_state & 0x0001:  # Shift
            mode = "xz"
        elif event_state & 0x0004:  # Control
            mode = "y"

        _, _, kc = self.camera.get_basis()

        if mode == "xz":
            plane_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        elif mode == "y":
            horiz = np.array([kc[0], 0.0, kc[2]], dtype=np.float64)
            plane_n = normalize(horiz) if np.linalg.norm(horiz) > 1e-4 else np.array([1.0, 0.0, 0.0])
        else:  # "screen" (plano paralelo à tela)
            plane_n = kc

        denom = float(np.dot(rd, plane_n))
        if abs(denom) < 1e-4:
            return None

        t = float(np.dot(p0 - ro, plane_n) / denom)
        if self.camera.projection == "perspective" and t <= 0.1:
            return None

        p_curr = ro + t * rd
        delta = p_curr - p0

        if mode == "xz":
            delta[1] = 0.0
        elif mode == "y":
            delta[0] = 0.0
            delta[2] = 0.0

        # Limite de segurança para ângulos rasantes
        delta = np.clip(delta, -25.0, 25.0)
        return delta

    def _on_canvas_drag(self, event):
        if not self.drag_active or self.selected_obj is None:
            return
        w = h = self.render_size
        px = min(max(event.x - self.img_offset_x, 0), w - 1)
        py = min(max(event.y - self.img_offset_y, 0), h - 1)

        if not self.drag_moved:
            if abs(px - self.drag_start_px[0]) < 3 and abs(py - self.drag_start_px[1]) < 3:
                return
            self.drag_moved = True
            self.canvas.configure(cursor="fleur")

        delta = self._compute_drag_delta(px, py, event.state)
        if delta is None:
            return

        M_new = translation(delta[0], delta[1], delta[2]) @ self.drag_orig_matrix
        self.selected_obj.set_transform(M_new)
        self._update_pick_info(self.selected_obj)

        now = time.perf_counter()
        if now - self.drag_last_preview_time >= 0.08:
            self.drag_last_preview_time = now
            self._render_fast_preview()
        else:
            self._draw_overlays()

        c = self.selected_obj.get_world_center()
        oct_msg = "1º Octante OK" if self.selected_obj.is_in_first_octant() else "FORA DO 1º OCTANTE!"
        self.status_var.set(
            f"Arrastando '{self.selected_obj.name}' | Δ=({delta[0]:+.2f}, {delta[1]:+.2f}, {delta[2]:+.2f}) | "
            f"Centro=({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) | {oct_msg}"
        )

    def _on_canvas_release(self, _event):
        if not self.drag_active:
            return
        was_moved = self.drag_moved
        self.drag_active = False
        self.drag_moved = False
        self.canvas.configure(cursor="crosshair")

        if was_moved and self.selected_obj is not None:
            self._update_pick_info(self.selected_obj)
            self.render_scene()
            if not self.selected_obj.is_in_first_octant():
                self.status_var.set(
                    f"Aviso: '{self.selected_obj.name}' saiu parcialmente do 1º octante "
                    f"(mín={self.selected_obj.aabb_min.round(2)})."
                )
        else:
            self._draw_overlays()

    # ------------------------------------------------------------------
    # TRANSFORMAÇÕES MANUAIS DA ABA PICK
    # ------------------------------------------------------------------
    def _require_selected(self):
        if self.selected_obj is None:
            messagebox.showinfo("Pick necessário", "Clique primeiro em um objeto na imagem para selecioná-lo.")
            return False
        return True

    def _post_transform(self, label):
        self._update_pick_info(self.selected_obj)
        if not self.selected_obj.is_in_first_octant():
            messagebox.showwarning(
                "Aviso — 1º Octante",
                f"Após '{label}', parte de '{self.selected_obj.name}' saiu do 1º octante "
                f"(AABB mín: {self.selected_obj.aabb_min.round(2)}).",
            )
        self.render_scene()

    def _apply_material_to_selected(self):
        if not self._require_selected():
            return
        key = self.mat_var.get()
        if key in self.scene.materials:
            self.selected_obj.material = self.scene.materials[key]
            self._update_pick_info(self.selected_obj)
            self.render_scene()

    def _apply_translation(self):
        if not self._require_selected():
            return
        tx, ty, tz = [float(v.get()) for v in self.tr_vars]
        self.selected_obj.apply_transform(translation(tx, ty, tz))
        self._post_transform("Translação")

    def _apply_scale(self):
        if not self._require_selected():
            return
        sx, sy, sz = [float(v.get()) for v in self.sc_vars]
        pivot = self.selected_obj.get_world_center()
        self.selected_obj.apply_transform(scale(sx, sy, sz, pivot=pivot))
        self._post_transform("Escala")

    def _apply_rot_xyz(self):
        if not self._require_selected():
            return
        ang = float(self.rot_deg_var.get())
        pivot = self.selected_obj.get_world_center()
        ax = self.rot_axis_var.get()
        fn = {"X": rotation_x, "Y": rotation_y, "Z": rotation_z}[ax]
        self.selected_obj.apply_transform(fn(ang, pivot=pivot))
        self._post_transform(f"Rotação {ax}")

    def _apply_rot_arb(self):
        if not self._require_selected():
            return
        axis = [float(v.get()) for v in self.arb_axis]
        ang = float(self.arb_deg.get())
        pivot = self.selected_obj.get_world_center()
        if self.arb_method.get() == "quat":
            M = rotation_axis_quaternion(axis, ang, pivot=pivot)
            lbl = "Rotação Eixo Arbitrário (Quatérnios)"
        else:
            M = rotation_axis_basis_change(axis, ang, pivot=pivot)
            lbl = "Rotação Eixo Arbitrário (Mudança de Base)"
        self.selected_obj.apply_transform(M)
        self._post_transform(lbl)

    def _apply_shear(self):
        if not self._require_selected():
            return
        pivot = self.selected_obj.get_world_center()
        M = shear(
            xy=float(self.sh_xy.get()),
            xz=float(self.sh_xz.get()),
            yx=float(self.sh_yx.get()),
            yz=float(self.sh_yz.get()),
            zx=float(self.sh_zx.get()),
            zy=float(self.sh_zy.get()),
            pivot=pivot,
        )
        self.selected_obj.apply_transform(M)
        self._post_transform("Cisalhamento")

    def _apply_mirror(self, duplicate=False):
        if not self._require_selected():
            return
        p0 = [float(v.get()) for v in self.mir_p0]
        n = [float(v.get()) for v in self.mir_n]
        M = reflection_plane(p0, n)
        if duplicate:
            novo = self.selected_obj.clone(f"{self.selected_obj.name} (Espelho)")
            novo.apply_transform(M)
            self.scene.objects.append(novo)
            self.selected_obj = novo
        else:
            self.selected_obj.apply_transform(M)
        self._post_transform("Espelho em Plano Arbitrário")

    def show_octant_validation(self):
        ok, min_all, violations = self.scene.validate_first_octant()
        if ok:
            messagebox.showinfo(
                "Validação do 1º Octante",
                f"APROVADO! Todos os {len(self.scene.objects)} objetos estão estritamente no 1º octante (x, y, z > 0).\n\n"
                f"Menor coordenada global (AABB mín):\n"
                f"  x_min = {min_all[0]:.3f} > 0\n"
                f"  y_min = {min_all[1]:.3f} > 0\n"
                f"  z_min = {min_all[2]:.3f} > 0",
            )
        else:
            detalhes = "\n".join(f"- {name}: mín={bmin.round(2)}" for name, bmin in violations)
            messagebox.showwarning("Violação do 1º Octante", f"Objetos fora do 1º octante:\n{detalhes}")

    def reset_scene(self):
        self.scene.build_observatory_scene()
        self.selected_obj = None
        self.pick_info_var.set("Cena restaurada. Clique ou arraste um objeto na imagem.")
        self._apply_preset("Vista Principal (Observatório)", do_render=True)

    def save_image(self):
        if self.last_image is None:
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG (se Pillow instalado)", "*.png"), ("PPM (nativo)", "*.ppm")],
            title="Salvar imagem renderizada",
        )
        if not path:
            return
        if path.lower().endswith(".png"):
            try:
                from PIL import Image
                Image.fromarray(self.last_image).save(path)
                messagebox.showinfo("Salvo", f"Imagem PNG salva em:\n{path}")
                return
            except ImportError:
                path = path[:-4] + ".ppm"

        h, w, _ = self.last_image.shape
        with open(path, "wb") as f:
            f.write(f"P6 {w} {h} 255\n".encode("ascii"))
            f.write(self.last_image.tobytes())
        messagebox.showinfo("Salvo", f"Imagem PPM salva em:\n{path}")


if __name__ == "__main__":
    app = ObservatoryApp()
    app.mainloop()
