import io
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors


# ==============================================================================
# 1. DICIONÁRIO UNIFICADO E GESTÃO EM PANDAS (POO)
# ==============================================================================
PERFIS_EMBARCACOES = {
    "Tanker": {
        "regime": "Deslocamento", "geometria_3d": "deslocamento",
        "cb_medio": 0.85, "lb_ratio": 5.7, "bt_ratio": 2.6,
        "L_sugerido": 330.0, "B_sugerido": 58.0, "T_sugerido": 22.0,
        "vel_max_nos": 16.0, "fator_forma": 1.15
    },
    "Bulker": {
        "regime": "Deslocamento", "geometria_3d": "deslocamento",
        "cb_medio": 0.82, "lb_ratio": 6.4, "bt_ratio": 2.5,
        "L_sugerido": 290.0, "B_sugerido": 45.0, "T_sugerido": 18.0,
        "vel_max_nos": 15.0, "fator_forma": 1.15
    },
    "Container": {
        "regime": "Deslocamento", "geometria_3d": "v_hull",
        "cb_medio": 0.65, "lb_ratio": 6.8, "bt_ratio": 3.7,
        "L_sugerido": 400.0, "B_sugerido": 59.0, "T_sugerido": 16.0,
        "vel_max_nos": 25.0, "fator_forma": 1.12
    },
    "Deslocamento (Genérico)": {
        "regime": "Deslocamento", "geometria_3d": "deslocamento",
        "cb_medio": 0.65, "lb_ratio": 5.5, "bt_ratio": 2.6,
        "L_sugerido": 60.0, "B_sugerido": 10.9, "T_sugerido": 4.2,
        "vel_max_nos": 16.0, "fator_forma": 1.15
    },
    "Semideslocamento": {
        "regime": "Semideslocamento", "geometria_3d": "v_hull",
        "cb_medio": 0.48, "lb_ratio": 4.2, "bt_ratio": 3.5,
        "L_sugerido": 30.0, "B_sugerido": 7.1, "T_sugerido": 2.0,
        "vel_max_nos": 28.0, "fator_forma": 1.08
    },
    "Lancha / Planeio": {
        "regime": "Planeio", "geometria_3d": "v_hull",
        "cb_medio": 0.38, "lb_ratio": 3.4, "bt_ratio": 4.8,
        "L_sugerido": 14.0, "B_sugerido": 4.1, "T_sugerido": 0.85,
        "vel_max_nos": 45.0, "fator_forma": 1.02
    },
    "Catamarã": {
        "regime": "Semideslocamento", "geometria_3d": "catamara",
        "cb_medio": 0.45, "lb_ratio": 3.2, "bt_ratio": 4.5,
        "L_sugerido": 18.0, "B_sugerido": 5.6, "T_sugerido": 1.2,
        "vel_max_nos": 30.0, "fator_forma": 1.05
    }
}


class BancoEmbarcacoes:
    """Gerencia o dicionário de perfis e a persistência em arquivo CSV via Pandas."""

    def __init__(self, caminho_csv: str = "catalogo_embarcacoes.csv"):
        self.caminho_csv = caminho_csv
        if os.path.exists(self.caminho_csv):
            self.df = pd.read_csv(self.caminho_csv, index_col="Tipo")
        else:
            self.df = pd.DataFrame.from_dict(PERFIS_EMBARCACOES, orient="index")
            self.df.index.name = "Tipo"
            self.salvar()

    def salvar(self, df_atualizado: pd.DataFrame = None):
        if df_atualizado is not None:
            self.df = df_atualizado
        self.df.to_csv(self.caminho_csv)

    def obter_perfil(self, tipo: str) -> dict:
        return self.df.loc[tipo].to_dict()

    def listar_tipos(self) -> list:
        return self.df.index.tolist()


# ==============================================================================
# 2. MODELO HIDROSTÁTICO E HIDRODINÂMICO (POO)
# ==============================================================================
class CascoEmbarcacao:
    """Calcula hidrostática, estimativa de dados faltantes e resistência ao avanço."""

    def __init__(
        self,
        tipo_embarcacao: str,
        perfil: dict,
        comprimento: float,
        boca: float = None,
        deslocamento_ton: float = None,
        calado: float = None,
        cb: float = None,
        area_molhada: float = None,
        viscosidade: float = 1.004e-6,
        massa_especifica: float = 1025.0
    ):
        self.tipo_embarcacao = tipo_embarcacao
        self.perfil = perfil
        self.regime = perfil["regime"]
        self.geometria_3d = perfil["geometria_3d"]
        self.comprimento = float(comprimento)
        self.nu = float(viscosidade)
        self.rho = float(massa_especifica)
        self.g = 9.81
        self.campos_estimados = []

        # 1. Boca (B)
        if boca and boca > 0:
            self.boca = float(boca)
        else:
            self.boca = self.comprimento / float(perfil["lb_ratio"])
            self.campos_estimados.append("Boca (B)")

        # 2. Lógica cruzada entre Deslocamento, Calado (T) e Cb
        if deslocamento_ton and deslocamento_ton > 0:
            self.deslocamento_kg = float(deslocamento_ton) * 1000.0
            self.volume = self.deslocamento_kg / self.rho

            if calado and calado > 0 and not (cb and cb > 0):
                self.calado = float(calado)
                self.cb = self.volume / (self.comprimento * self.boca * self.calado)
                self.campos_estimados.append("Coeficiente de Bloco (Cb)")
            elif cb and cb > 0 and not (calado and calado > 0):
                self.cb = float(cb)
                self.calado = self.volume / (self.comprimento * self.boca * self.cb)
                self.campos_estimados.append("Calado (T)")
            elif calado and calado > 0 and cb and cb > 0:
                self.calado = float(calado)
                self.cb = float(cb)
            else:
                self.cb = float(perfil["cb_medio"])
                self.calado = self.volume / (self.comprimento * self.boca * self.cb)
                self.campos_estimados.extend(["Coeficiente de Bloco (Cb)", "Calado (T)"])
        else:
            if cb and cb > 0:
                self.cb = float(cb)
            else:
                self.cb = float(perfil["cb_medio"])
                self.campos_estimados.append("Coeficiente de Bloco (Cb)")

            if calado and calado > 0:
                self.calado = float(calado)
            else:
                self.calado = self.boca / float(perfil["bt_ratio"])
                self.campos_estimados.append("Calado (T)")

            self.volume = self.comprimento * self.boca * self.calado * self.cb
            self.deslocamento_kg = self.volume * self.rho
            self.campos_estimados.append("Deslocamento (Δ)")

        # 3. Área Molhada Estática (S)
        if area_molhada and area_molhada > 0:
            self.area_molhada = float(area_molhada)
        else:
            if self.regime == "Planeio":
                self.area_molhada = 0.85 * self.comprimento * (self.boca + 1.2 * self.calado)
            else:
                self.area_molhada = 1.025 * self.comprimento * (self.cb * self.boca + 1.7 * self.calado)
            self.campos_estimados.append("Área Molhada (S)")

    def calcular_reynolds(self, v_ms: np.ndarray, l_efetivo: np.ndarray) -> np.ndarray:
        return np.maximum((v_ms * l_efetivo) / self.nu, 1e4)

    def calcular_froude(self, v_ms: np.ndarray) -> np.ndarray:
        return v_ms / np.sqrt(self.g * self.comprimento)

    def calcular_resistencias(self, v_max_nos: float, n_pontos: int = 12) -> pd.DataFrame:
        v_nos = np.linspace(2.0, float(v_max_nos), n_pontos)
        v_ms = v_nos * 0.514444
        fn = self.calcular_froude(v_ms)

        if self.regime == "Planeio":
            fator_imersao = np.clip(1.0 - 0.35 * np.maximum(0.0, fn - 0.7), 0.55, 1.0)
        elif self.regime == "Semideslocamento":
            fator_imersao = np.clip(1.0 - 0.15 * np.maximum(0.0, fn - 0.5), 0.80, 1.0)
        else:
            fator_imersao = np.ones_like(fn)

        s_efetiva = self.area_molhada * fator_imersao
        l_efetivo = self.comprimento * np.sqrt(fator_imersao)

        re = self.calcular_reynolds(v_ms, l_efetivo)
        cf = 0.075 / (np.log10(re) - 2.0) ** 2
        rf = 0.5 * self.rho * s_efetiva * (v_ms ** 2) * cf

        if self.regime == "Deslocamento":
            cr = 0.0004 * (self.cb ** 1.5) + 0.14 * (self.cb ** 2) * (fn ** 4)
            rr = 0.5 * self.rho * s_efetiva * (v_ms ** 2) * cr
        elif self.regime == "Semideslocamento":
            cr = 0.0005 + 0.045 * (fn ** 2.6) / (1.0 + 0.8 * (fn ** 2))
            rr = 0.5 * self.rho * s_efetiva * (v_ms ** 2) * cr
        else:
            peso_n = self.deslocamento_kg * self.g
            fator_transicao = np.minimum(1.0, (fn / 0.85) ** 2)
            rr = peso_n * 0.075 * fator_transicao + (0.015 * peso_n * np.exp(-((fn - 0.65) ** 2) / 0.08))

        rt = (rf * float(self.perfil["fator_forma"])) + rr
        pe_kw = (rt * v_ms) / 1000.0

        return pd.DataFrame({
            "Velocidade (nós)": v_nos,
            "Froude (Fn)": fn,
            "Reynolds (Re)": re,
            "Rf (kN)": rf / 1000.0,
            "Rr (kN)": rr / 1000.0,
            "Rt Total (kN)": rt / 1000.0,
            "Potência Efetiva (kW)": pe_kw
        })

    def resumo_dict(self) -> dict:
        return {
            "tipo": self.tipo_embarcacao,
            "regime": self.regime,
            "geometria_3d": self.geometria_3d,
            "L": self.comprimento,
            "B": self.boca,
            "T": self.calado,
            "Cb": self.cb,
            "Volume_m3": self.volume,
            "Deslocamento_t": self.deslocamento_kg / 1000.0,
            "Area_Molhada_m2": self.area_molhada
        }


# ==============================================================================
# 3. GERADOR DE GRÁFICOS E RELATÓRIO PDF (REPORTLAB)
# ==============================================================================
class GeradorRelatorioPDF:
    """Gera figura Matplotlib e relatório PDF completo em memória."""

    @staticmethod
    def criar_figura(casco: CascoEmbarcacao, df_res: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
        v = df_res["Velocidade (nós)"]
        ax.plot(v, df_res["Rt Total (kN)"], marker="o", color="#003366", linewidth=2.2, label="Resistência Total ($R_T$)")
        ax.plot(v, df_res["Rf (kN)"], linestyle="--", color="#0077B6", linewidth=1.6, label="Resistência Friccional ($R_f$)")
        ax.plot(v, df_res["Rr (kN)"], linestyle=":", color="#D9534F", linewidth=1.8, label="Resistência Residual/Ondas ($R_r$)")
        ax.set_title(f"Curvas de Resistência — {casco.tipo_embarcacao} ({casco.regime})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Velocidade (nós)", fontsize=9)
        ax.set_ylabel("Resistência (kN)", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(fontsize=8)
        fig.tight_layout()
        return fig

    @classmethod
    def gerar_pdf_bytes(cls, casco: CascoEmbarcacao, df_res: pd.DataFrame) -> bytes:
        fig = cls.criar_figura(casco, df_res)
        img_buffer = io.BytesIO()
        fig.savefig(img_buffer, format="png", dpi=220)
        plt.close(fig)
        img_buffer.seek(0)

        pdf_buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            pdf_buffer, pagesize=letter,
            rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle("DocTitle", parent=styles["Heading1"], fontSize=17, textColor=colors.HexColor("#003366"), spaceAfter=6)
        subtitle_style = ParagraphStyle("SubTitle", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#005580"), spaceBefore=10, spaceAfter=6)
        body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, spaceAfter=6)
        note_style = ParagraphStyle("Note", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#4B5563"), spaceBefore=4, spaceAfter=8)

        elements = [
            Paragraph(f"Relatório Hidrodinâmico: {casco.tipo_embarcacao}", title_style),
            Paragraph(f"Regime: {casco.regime} | Análise Hidrostática e Resistência ao Avanço (ITTC 1957)", body_style),
            Spacer(1, 6),
            Paragraph("1. Características Principais e Hidrostática", subtitle_style)
        ]

        param_data = [
            ["Embarcação:", casco.tipo_embarcacao, "Comprimento (L):", f"{casco.comprimento:.2f} m"],
            ["Boca (B):", f"{casco.boca:.2f} m", "Calado (T):", f"{casco.calado:.2f} m"],
            ["Coef. de Bloco (Cb):", f"{casco.cb:.3f}", "Deslocamento (Δ):", f"{casco.deslocamento_kg / 1000:.2f} t"],
            ["Área Molhada (S):", f"{casco.area_molhada:.2f} m²", "Volume Submerso (∇):", f"{casco.volume:.2f} m³"],
            ["Massa Específica (ρ):", f"{casco.rho:.1f} kg/m³", "Viscosidade (ν):", f"{casco.nu:.3e} m²/s"]
        ]
        t_params = Table(param_data, colWidths=[125, 140, 135, 130])
        t_params.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F4F6F8")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(t_params)

        if casco.campos_estimados:
            elements.append(Paragraph(
                f"* Parâmetros estimados automaticamente pelo perfil médio: {', '.join(casco.campos_estimados)}.",
                note_style
            ))

        elements.append(Paragraph("2. Curvas de Resistência ao Avanço", subtitle_style))
        elements.append(RLImage(img_buffer, width=460, height=255))
        elements.append(Spacer(1, 8))

        elements.append(Paragraph("3. Tabela de Desempenho Hidrodinâmico", subtitle_style))
        table_data = [["Vel. (nós)", "Froude (Fn)", "Reynolds (Re)", "Rf (kN)", "Rr (kN)", "Rt (kN)", "PE (kW)"]]
        for _, row in df_res.iterrows():
            table_data.append([
                f"{row['Velocidade (nós)']:.1f}",
                f"{row['Froude (Fn)']:.3f}",
                f"{row['Reynolds (Re)']:.2e}",
                f"{row['Rf (kN)']:.2f}",
                f"{row['Rr (kN)']:.2f}",
                f"{row['Rt Total (kN)']:.2f}",
                f"{row['Potência Efetiva (kW)']:.1f}"
            ])

        t_results = Table(table_data, colWidths=[60, 68, 85, 72, 72, 83, 90])
        t_results.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#003366")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        elements.append(t_results)

        doc.build(elements)
        pdf_buffer.seek(0)
        return pdf_buffer.getvalue()


# ==============================================================================
# 4. SIMULADOR 3D INTERATIVO (THREE.JS)
# ==============================================================================
class Simulador3D:
    """Gera o componente HTML/Three.js sincronizado com as dimensões do casco."""

    TEMPLATE_HTML = r"""
    <div style="display: flex; gap: 16px; font-family: Arial, sans-serif; background: #0f172a; color: white; padding: 16px; border-radius: 10px; border: 1px solid #334155;">
        <div style="width: 270px; background: #1e293b; padding: 14px; border-radius: 8px;">
            <h3 style="margin-top:0; color: #38bdf8; font-size: 15px;">Configurador 3D do Casco</h3>

            <label style="font-size: 12px; font-weight: bold;">Geometria 3D:</label><br>
            <select id="tipoCasco" onchange="trocarModeloCasco()" style="width: 100%; padding: 7px; margin: 5px 0 14px 0; background: #0f172a; color: white; border: 1px solid #38bdf8; border-radius: 5px; font-weight: bold;">
                <option value="v_hull" __SEL_V__>1. Casco V (Lancha / Container)</option>
                <option value="deslocamento" __SEL_DESL__>2. Deslocamento (Tanker / Bulker)</option>
                <option value="catamara" __SEL_CAT__>3. Catamarã (Duplo Casco)</option>
            </select>

            <label style="font-size: 12px; font-weight: bold;">Comprimento (L): <span id="valL">__L_INIT__</span> m</label><br>
            <input type="range" id="comprimento" min="__L_MIN__" max="__L_MAX__" step="0.5" value="__L_INIT__" style="width:100%" oninput="atualizar()"><br><br>

            <label style="font-size: 12px; font-weight: bold;">Boca (B): <span id="valB">__B_INIT__</span> m</label><br>
            <input type="range" id="largura" min="__B_MIN__" max="__B_MAX__" step="0.2" value="__B_INIT__" style="width:100%" oninput="atualizar()"><br><br>

            <label style="font-size: 12px; font-weight: bold;">Calado (Ajuste Nível d'Água):</label><br>
            <input type="range" id="calado" min="-1" max="1" step="0.05" value="0" style="width:100%" oninput="atualizar()"><br><br>

            <p style="font-size: 11px; color: #94a3b8; line-height: 1.4;">
                🖱️ <b>Controle 3D:</b> Arraste para girar. Scroll para zoom.
            </p>
        </div>

        <div id="canvas-container" style="flex: 1; height: 430px; border-radius: 8px; overflow: hidden;"></div>
    </div>

    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
    <script>
        const container = document.getElementById('canvas-container');
        const widthInit = container.clientWidth || 620;

        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x0a0f1d);

        const camera = new THREE.PerspectiveCamera(50, widthInit / 430, 0.1, 1000);
        camera.position.set(14, 9, 16);

        const renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setSize(widthInit, 430);
        container.appendChild(renderer.domElement);

        const controls = new THREE.OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;

        scene.add(new THREE.AmbientLight(0xffffff, 0.75));
        const sunLight = new THREE.DirectionalLight(0xffffff, 1.2);
        sunLight.position.set(10, 20, 15);
        scene.add(sunLight);

        const water = new THREE.Mesh(
            new THREE.PlaneGeometry(55, 55),
            new THREE.MeshPhongMaterial({ color: 0x005580, transparent: true, opacity: 0.55, side: THREE.DoubleSide })
        );
        water.rotation.x = -Math.PI / 2;
        scene.add(water);

        const grupoCasco = new THREE.Group();
        scene.add(grupoCasco);

        const materialNaval = new THREE.MeshPhongMaterial({ color: 0xc2410c, shininess: 80 });
        const materialDeck = new THREE.MeshPhongMaterial({ color: 0x334155 });

        function criarCascoV() {
            const shape = new THREE.Shape();
            shape.moveTo(0, 5);
            shape.bezierCurveTo(2, 2.5, 2, -2.5, 1.3, -5);
            shape.lineTo(-1.3, -5);
            shape.bezierCurveTo(-2, -2.5, -2, 2.5, 0, 5);
            const geo = new THREE.ExtrudeGeometry(shape, { depth: 2, bevelEnabled: true, bevelSegments: 5, bevelSize: 0.6, bevelThickness: 1.2 });
            geo.center();
            const mesh = new THREE.Mesh(geo, materialNaval);
            mesh.rotation.x = Math.PI / 2;
            return mesh;
        }

        function criarCascoDeslocamento() {
            const shape = new THREE.Shape();
            shape.moveTo(0, 5);
            shape.bezierCurveTo(3.2, 4, 3.2, -3, 2.8, -5);
            shape.lineTo(-2.8, -5);
            shape.bezierCurveTo(-3.2, -3, -3.2, 4, 0, 5);
            const geo = new THREE.ExtrudeGeometry(shape, { depth: 3, bevelEnabled: true, bevelSegments: 8, bevelSize: 1.0, bevelThickness: 0.8 });
            geo.center();
            const mesh = new THREE.Mesh(geo, materialNaval);
            mesh.rotation.x = Math.PI / 2;
            return mesh;
        }

        function criarCatamara() {
            const catGroup = new THREE.Group();
            const shape = new THREE.Shape();
            shape.moveTo(0, 5);
            shape.bezierCurveTo(0.8, 2.5, 0.8, -2.5, 0.5, -5);
            shape.lineTo(-0.5, -5);
            shape.bezierCurveTo(-0.8, -2.5, -0.8, 2.5, 0, 5);
            const geo = new THREE.ExtrudeGeometry(shape, { depth: 1.8, bevelEnabled: true, bevelSegments: 3, bevelSize: 0.3, bevelThickness: 0.8 });
            geo.center();

            const esq = new THREE.Mesh(geo, materialNaval);
            esq.rotation.x = Math.PI / 2;
            esq.position.x = -2.2;

            const dir = new THREE.Mesh(geo, materialNaval);
            dir.rotation.x = Math.PI / 2;
            dir.position.x = 2.2;

            const deck = new THREE.Mesh(new THREE.BoxGeometry(4.8, 0.3, 7), materialDeck);
            deck.position.y = 0.8;

            catGroup.add(esq, dir, deck);
            return catGroup;
        }

        const L_REF = __L_INIT__;
        const B_REF = __B_INIT__;

        function trocarModeloCasco() {
            while (grupoCasco.children.length > 0) grupoCasco.remove(grupoCasco.children[0]);
            const tipo = document.getElementById('tipoCasco').value;
            if (tipo === 'v_hull') grupoCasco.add(criarCascoV());
            else if (tipo === 'deslocamento') grupoCasco.add(criarCascoDeslocamento());
            else grupoCasco.add(criarCatamara());
            atualizar();
        }

        function atualizar() {
            const comp = parseFloat(document.getElementById('comprimento').value);
            const larg = parseFloat(document.getElementById('largura').value);
            const caladoNorm = parseFloat(document.getElementById('calado').value);

            document.getElementById('valL').innerText = comp.toFixed(1);
            document.getElementById('valB').innerText = larg.toFixed(1);

            const scaleZ = (comp / L_REF) * 1.4;
            const scaleX = (larg / B_REF) * Math.max(0.6, Math.min(1.6, (B_REF / L_REF) * 4.5));
            grupoCasco.scale.set(scaleX, 1.0, scaleZ);
            grupoCasco.position.y = caladoNorm * 1.8;
        }

        window.addEventListener('resize', () => {
            const w = container.clientWidth || 620;
            camera.aspect = w / 430;
            camera.updateProjectionMatrix();
            renderer.setSize(w, 430);
        });

        function animate() {
            requestAnimationFrame(animate);
            controls.update();
            renderer.render(scene, camera);
        }

        trocarModeloCasco();
        animate();
    </script>
    """

    @classmethod
    def gerar_html(cls, resumo_casco: dict) -> str:
        L = max(float(resumo_casco["L"]), 4.0)
        B = max(float(resumo_casco["B"]), 1.5)
        geom = resumo_casco.get("geometria_3d", "v_hull")

        html = cls.TEMPLATE_HTML
        substituicoes = {
            "__SEL_V__": "selected" if geom == "v_hull" else "",
            "__SEL_DESL__": "selected" if geom == "deslocamento" else "",
            "__SEL_CAT__": "selected" if geom == "catamara" else "",
            "__L_INIT__": f"{L:.2f}",
            "__L_MIN__": f"{max(L * 0.7, 4.0):.2f}",
            "__L_MAX__": f"{L * 1.4:.2f}",
            "__B_INIT__": f"{B:.2f}",
            "__B_MIN__": f"{max(B * 0.7, 1.5):.2f}",
            "__B_MAX__": f"{B * 1.4:.2f}",
        }
        for chave, valor in substituicoes.items():
            html = html.replace(chave, valor)
        return html


# ==============================================================================
# 5. INTERFACE STREAMLIT
# ==============================================================================
def main():
    st.set_page_config(page_title="Sistema Naval 3D & Hidrodinâmica", page_icon="🚢", layout="wide")
    st.title("🚢 Sistema Integrado de Engenharia Naval")
    st.caption("Hidrostática, Resistência ao Avanço (ITTC 1957), Base Pandas, Simulador 3D e Relatório PDF")

    banco = BancoEmbarcacoes()

    with st.sidebar:
        st.header("⚙️ Configuração da Embarcação")
        tipo_escolhido = st.selectbox("Tipo de Embarcação", banco.listar_tipos())
        perfil = banco.obter_perfil(tipo_escolhido)

        st.info(f"**Regime:** {perfil['regime']} | **Geometria 3D:** {perfil['geometria_3d']}")

        usar_sugestoes = st.checkbox(
            "Preencher dimensões opcionais com padrão do catálogo",
            value=True,
            help="Desmarque ou deixe em 0.0 para que o sistema estime automaticamente B, T, Cb, Δ e S."
        )

        st.subheader("Dimensões do Casco")
        L = st.number_input(
            f"Comprimento L (m) [Sugerido: {perfil['L_sugerido']}]",
            min_value=1.0, value=float(perfil["L_sugerido"]), step=1.0, key=f"L_{tipo_escolhido}"
        )
        B = st.number_input(
            f"Boca B (m) [Sugerido: {perfil['B_sugerido']} | 0 = estimar]",
            min_value=0.0, value=float(perfil["B_sugerido"]) if usar_sugestoes else 0.0, step=0.5, key=f"B_{tipo_escolhido}_{usar_sugestoes}"
        )
        T = st.number_input(
            f"Calado T (m) [Sugerido: {perfil['T_sugerido']} | 0 = estimar]",
            min_value=0.0, value=float(perfil["T_sugerido"]) if usar_sugestoes else 0.0, step=0.2, key=f"T_{tipo_escolhido}_{usar_sugestoes}"
        )
        cb = st.number_input(
            f"Coeficiente de Bloco Cb [Sugerido: {perfil['cb_medio']} | 0 = estimar]",
            min_value=0.0, max_value=1.0, value=float(perfil["cb_medio"]) if usar_sugestoes else 0.0, step=0.01, key=f"Cb_{tipo_escolhido}_{usar_sugestoes}"
        )
        desloc_ton = st.number_input(
            "Deslocamento Δ (toneladas) [0 = calcular/estimar]",
            min_value=0.0, value=0.0, step=10.0, key=f"D_{tipo_escolhido}"
        )
        area_s = st.number_input(
            "Área Molhada S (m²) [0 = estimar Mumford/Savitsky]",
            min_value=0.0, value=0.0, step=10.0, key=f"S_{tipo_escolhido}"
        )

        with st.expander("🌊 Parâmetros do Fluido e Velocidade"):
            vel_max = st.number_input(
                "Velocidade Máxima (nós)",
                min_value=4.0, value=float(perfil["vel_max_nos"]), step=1.0, key=f"V_{tipo_escolhido}"
            )
            rho = st.number_input("Massa Específica ρ (kg/m³)", value=1025.0, step=1.0)
            nu = st.number_input("Viscosidade Cinemática ν (m²/s)", value=1.004e-6, format="%.3e")

    casco = CascoEmbarcacao(
        tipo_embarcacao=tipo_escolhido,
        perfil=perfil,
        comprimento=L,
        boca=B if B > 0 else None,
        deslocamento_ton=desloc_ton if desloc_ton > 0 else None,
        calado=T if T > 0 else None,
        cb=cb if cb > 0 else None,
        area_molhada=area_s if area_s > 0 else None,
        viscosidade=nu,
        massa_especifica=rho
    )
    df_resultados = casco.calcular_resistencias(v_max_nos=vel_max)

    aba_calc, aba_3d, aba_dados = st.tabs([
        "📊 Hidrostática & Resistência",
        "🧊 Simulador 3D (Three.js)",
        "📁 Base Pandas & Relatório PDF"
    ])

    with aba_calc:
        st.subheader(f"Resumo Hidrostático — {casco.tipo_embarcacao}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Deslocamento (Δ)", f"{casco.deslocamento_kg / 1000:,.2f} t")
        c2.metric("Volume Submerso (∇)", f"{casco.volume:,.2f} m³")
        c3.metric("Área Molhada (S)", f"{casco.area_molhada:,.2f} m²")
        c4.metric("Coef. de Bloco (Cb)", f"{casco.cb:.3f}")

        if casco.campos_estimados:
            st.warning(f"**Estimados automaticamente:** {', '.join(casco.campos_estimados)}")

        col_graf, col_tab = st.columns([1.15, 1.0])
        with col_graf:
            fig = GeradorRelatorioPDF.criar_figura(casco, df_resultados)
            st.pyplot(fig)
            plt.close(fig)

        with col_tab:
            st.dataframe(
                df_resultados.style.format({
                    "Velocidade (nós)": "{:.1f}",
                    "Froude (Fn)": "{:.3f}",
                    "Reynolds (Re)": "{:.2e}",
                    "Rf (kN)": "{:.2f}",
                    "Rr (kN)": "{:.2f}",
                    "Rt Total (kN)": "{:.2f}",
                    "Potência Efetiva (kW)": "{:.1f}"
                }),
                use_container_width=True,
                height=380
            )

    with aba_3d:
        st.subheader("Visualização 3D Interativa")
        html_3d = Simulador3D.gerar_html(casco.resumo_dict())
        components.html(html_3d, height=490, scrolling=False)

    with aba_dados:
        st.subheader("Catálogo Manipulável (Pandas / CSV)")
        df_editado = st.data_editor(banco.df, use_container_width=True)

        col_b1, col_b2, col_b3 = st.columns(3)
        with col_b1:
            if st.button("💾 Salvar alterações no CSV"):
                banco.salvar(df_editado)
                st.success(f"Arquivo '{banco.caminho_csv}' salvo com sucesso!")

        with col_b2:
            csv_res = df_resultados.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Baixar Tabela de Resistência (CSV)",
                data=csv_res,
                file_name=f"resultados_{tipo_escolhido.lower().replace(' ', '_')}.csv",
                mime="text/csv"
            )

        with col_b3:
            pdf_bytes = GeradorRelatorioPDF.gerar_pdf_bytes(casco, df_resultados)
            st.download_button(
                "📄 Gerar e Baixar Relatório PDF",
                data=pdf_bytes,
                file_name=f"Relatorio_{tipo_escolhido.lower().replace(' ', '_')}.pdf",
                mime="application/pdf",
                type="primary"
            )


if __name__ == "__main__":
    main()   
