"""Animação do klfield para apresentações (MP4, 1920 x 1080).

  python presentation/anim_klfield.py                 # português, 25 fps
  python presentation/anim_klfield.py --lang en       # inglês
  python presentation/anim_klfield.py --preview       # 1 quadro a cada 10 (rascunho rápido)
  python presentation/anim_klfield.py --frames        # também salva um PNG por cena

Cenas: (0) título, (1) malha e covariância, (2) problema de Galerkin e custo de Q,
(3) produto livre de matriz Y = QX em blocos (CPU/GPU), (4) Krylov em blocos
(histórico real de convergência), (5) soma modo a modo em 1D e autofunções em 2D, (6) construção das realizações,
(7) problema inverso: o campo SPE10 projetado na base KL, (8) desempenho no servidor.
Todos os campos são calculados com o klfield no caso SPE10 do artigo (220 x 60 células,
l_KL = 0,5); a cena 7 usa a malha 110 x 30 (todos os modos, guardados em cache_inverso.npz);
os números da cena 8 vêm de outputs/server.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import bench_spe10 as spe  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

import klfield as kf  # noqa: E402
from klfield import mesh as km  # noqa: E402
from klfield.backends import CovarianceOperator  # noqa: E402
from klfield.eigensolvers import block_krylov  # noqa: E402

# ----------------------------------------------------------------------------- estilo
INK, MUTED, GRID, BG = "#1f1f1e", "#5f5e58", "#e4e3de", "#ffffff"
BLUE, GREEN, AMBER, VIOLET, PINK, ORANGE = "#2a78d6", "#1baf7a", "#eda100", "#6250d6", "#e87ba4", "#eb6834"
THREADS = [BLUE, GREEN, AMBER, VIOLET]  # uma cor fixa por thread / bloco CUDA
ACCENT = "#b5651d"
CMAP_K, CMAP_PHI, CMAP_C = "viridis", "RdBu_r", "Blues"
W, H, DPI = 16, 9, 120

TXT = {
    "pt": dict(
        title="klfield",
        subtitle="Expansão de Karhunen-Loève escalável em malhas de elementos finitos",
        tag="Python  ·  C++/OpenMP  ·  CUDA  ·  livre de matriz",
        s1="1. Entrada: malha e função de covariância",
        s1a="malha de elementos finitos (P1)",
        s1b=r"$C(\mathbf{x},\mathbf{y}) = \sigma^2\,\rho(\|\mathbf{x}-\mathbf{y}\|/\ell)$",
        s1c="exponencial quadrática · exponencial · Matérn 3/2 e 5/2 · racional quadrática · definida pelo usuário",
        s2="2. Galerkin: problema de autovalores generalizado",
        s2m="M: esparsa (massa)", s2q="Q: densa, n × n",
        s2mem="memória para armazenar Q", s2lap="notebook\n16 GB", s2srv="servidor\n1 TB",
        nodes="nós",
        s3="3. Produto livre de matriz  Y = Q X  (em blocos)",
        s3a=r"$Q_{ij} = C(\mathbf{x}_i,\mathbf{x}_j)$ calculado sob demanda e descartado",
        s3b="CPU: OpenMP, blocos de 32 × 128 que reutilizam X da cache",
        s3c="GPU: CUDA (CuPy/NVRTC), precisão dupla ou mista",
        s3d="memória O(n):  7,1 GB com 10⁶ nós  (Q armazenada: 8 TB)",
        s3t="thread", s3x="X  (b colunas)", s3y="Y",
        s4="4. Krylov em blocos: os autopares convergem em poucos produtos",
        s4a="valores de Ritz  θᵢ", s4b="resíduo relativo", s4x="produtos em bloco  Q X",
        s4c=r"blocos com $b \approx 1{,}5\,n_{KL}$ vetores · Rayleigh-Ritz em $\langle\cdot,\cdot\rangle_M$ · reinício espesso",
        s4d="ARPACK: um vetor por passada sobre os n² pares  →  blocos: todas as colunas de uma vez",
        s4tol="tolerância",
        s5="5. Autopares  (λᵢ, φᵢ):  somando os modos um a um  (1D)",
        s5b="5. Autopares  (λᵢ, φᵢ)  no SPE10  (2D)",
        s5modes=r"autofunções  $\phi_i(x)$", s5term=r"termo  $\eta_i\sqrt{\lambda_i}\,\phi_i(x)$",
        s5sum=r"soma parcial  $\sum_{i=1}^{m}\eta_i\sqrt{\lambda_i}\,\phi_i(x)$", s5ref="referência (100 modos)",
        s5prev="soma anterior", s5lam=r"autovalores  $\lambda_i$", s5var="variância representada",
        s5cov="covariância exponencial, ℓ = 0,3:  cada modo acrescenta uma escala menor",
        s6="6. Realizações:  k = K̄ + Σ ηᵢ √λᵢ φᵢ",
        s6a=r"média $\bar{K}(\mathbf{x})$", s6b=r"$\sum_{i=1}^{m} \eta_i\sqrt{\lambda_i}\,\phi_i(\mathbf{x})$",
        s6c=r"realização $k(\mathbf{x},\theta)$", s6var="variância representada",
        s6new=r"novas amostras de $\eta_i \sim \mathcal{N}(0,1)$: cada uma é um campo diferente",
        s6amp="amplitude ampliada para visualização", s6cut="corte em y = 0,5", s6mean="média",
        s8="7. Problema inverso: o campo SPE10 escrito na base KL",
        s8true=r"SPE10, $\log_{10} k$", s8rec=r"reconstrução com $m$ modos", s8err="erro",
        s8eta=r"$\eta_i = \dfrac{(k - \bar{k},\ \phi_i)_M}{\sqrt{\lambda_i}}$",
        s8E="energia do campo representada", s8m="número de modos  m",
        s8cut="corte em y = 0,5", s8lt="SPE10", s8lr="reconstrução",
        s8msg="energia ≥ {p}%  com  m = {m}:  erro relativo L2 = {e}%",
        s8mesh="malha 110 × 30 (3.441 nós), todos os autopares",
        s7="8. Desempenho: cubo com 10⁶ nós, 20 modos (servidor)",
        s7a="tempo [s]", s7cpu="CPU, 32 threads", s7g64="GPU, precisão dupla", s7gmx="GPU, precisão mista",
        s7mem="memória:  Q armazenada ≈ 8 TB   →   livre de matriz 7,1 GB",
        s7end="klfield  ·  código aberto",
        logk=r"$\log_{10} k$",
    ),
    "en": dict(
        title="klfield",
        subtitle="Scalable Karhunen-Loève expansion on finite element meshes",
        tag="Python  ·  C++/OpenMP  ·  CUDA  ·  matrix-free",
        s1="1. Input: mesh and covariance function",
        s1a="finite element mesh (P1)",
        s1b=r"$C(\mathbf{x},\mathbf{y}) = \sigma^2\,\rho(\|\mathbf{x}-\mathbf{y}\|/\ell)$",
        s1c="squared exponential · exponential · Matérn 3/2 and 5/2 · rational quadratic · user-defined",
        s2="2. Galerkin: generalized eigenvalue problem",
        s2m="M: sparse (mass)", s2q="Q: dense, n × n",
        s2mem="memory to store Q", s2lap="laptop\n16 GB", s2srv="server\n1 TB",
        nodes="nodes",
        s3="3. Matrix-free product  Y = Q X  (blocked)",
        s3a=r"$Q_{ij} = C(\mathbf{x}_i,\mathbf{x}_j)$ computed on the fly and discarded",
        s3b="CPU: OpenMP, 32 × 128 tiles that reuse X from cache",
        s3c="GPU: CUDA (CuPy/NVRTC), double or mixed precision",
        s3d="O(n) memory:  7.1 GB at 10⁶ nodes  (stored Q: 8 TB)",
        s3t="thread", s3x="X  (b columns)", s3y="Y",
        s4="4. Block Krylov: the eigenpairs converge in a few products",
        s4a="Ritz values  θᵢ", s4b="relative residual", s4x="block products  Q X",
        s4c=r"blocks of $b \approx 1.5\,n_{KL}$ vectors · Rayleigh-Ritz in $\langle\cdot,\cdot\rangle_M$ · thick restart",
        s4d="ARPACK: one vector per pass over the n² pairs  →  blocks: all columns at once",
        s4tol="tolerance",
        s5="5. Eigenpairs  (λᵢ, φᵢ):  adding the modes one by one  (1D)",
        s5b="5. Eigenpairs  (λᵢ, φᵢ)  on SPE10  (2D)",
        s5modes=r"eigenfunctions  $\phi_i(x)$", s5term=r"term  $\eta_i\sqrt{\lambda_i}\,\phi_i(x)$",
        s5sum=r"partial sum  $\sum_{i=1}^{m}\eta_i\sqrt{\lambda_i}\,\phi_i(x)$", s5ref="reference (100 modes)",
        s5prev="previous sum", s5lam=r"eigenvalues  $\lambda_i$", s5var="variance captured",
        s5cov="exponential covariance, ℓ = 0.3:  each mode adds a finer scale",
        s6="6. Realizations:  k = K̄ + Σ ηᵢ √λᵢ φᵢ",
        s6a=r"mean $\bar{K}(\mathbf{x})$", s6b=r"$\sum_{i=1}^{m} \eta_i\sqrt{\lambda_i}\,\phi_i(\mathbf{x})$",
        s6c=r"realization $k(\mathbf{x},\theta)$", s6var="variance captured",
        s6new=r"new samples of $\eta_i \sim \mathcal{N}(0,1)$: each one is a different field",
        s6amp="amplitude enlarged for visualization", s6cut="section at y = 0.5", s6mean="mean",
        s8="7. Inverse problem: the SPE10 field written in the KL basis",
        s8true=r"SPE10, $\log_{10} k$", s8rec=r"reconstruction with $m$ modes", s8err="error",
        s8eta=r"$\eta_i = \dfrac{(k - \bar{k},\ \phi_i)_M}{\sqrt{\lambda_i}}$",
        s8E="field energy captured", s8m="number of modes  m",
        s8cut="section at y = 0.5", s8lt="SPE10", s8lr="reconstruction",
        s8msg="energy ≥ {p}%  with  m = {m}:  relative L2 error = {e}%",
        s8mesh="110 × 30 mesh (3,441 nodes), all eigenpairs",
        s7="8. Performance: cube with 10⁶ nodes, 20 modes (server)",
        s7a="time [s]", s7cpu="CPU, 32 threads", s7g64="GPU, double precision", s7gmx="GPU, mixed precision",
        s7mem="memory:  stored Q ≈ 8 TB   →   matrix-free 7.1 GB",
        s7end="klfield  ·  open source",
        logk=r"$\log_{10} k$",
    ),
}

# duração de cada cena [s]
SCENES = [("titulo", 3.5), ("malha", 9.0), ("galerkin", 9.0), ("produto", 13.0), ("krylov", 11.0),
          ("modos1d", 18.0), ("modos", 6.0), ("realizacoes", 18.0), ("inverso", 17.0),
          ("desempenho", 7.5)]
FADE = 0.45


def ease(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def num(x, lang, nd=0):
    s = f"{x:,.{nd}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".") if lang == "pt" else s


# ----------------------------------------------------------------------------- dados
def dados():
    print("calculando os campos com o klfield ...", flush=True)
    cov = kf.from_legacy(spe.SIGMA_KL, spe.L_KL)
    d = {}
    # malha grossa (desenho) e intermediária (covariância)
    d["m_coarse"] = km.rectangle(spe.LX, spe.LY, 44, 12)
    d["m_mid"] = km.rectangle(spe.LX, spe.LY, 110, 30)
    d["op_mid"] = CovarianceOperator(cov, d["m_mid"].points)
    mq = km.rectangle(spe.LX, spe.LY, 55, 15)
    d["M_spy"] = km.mass_matrix(mq)
    d["Q_img"] = CovarianceOperator(cov, mq.points).dense()
    # malha fina: histórico de convergência (8 modos) e expansão com 30 modos
    nx, ny = 220, 60
    m = km.rectangle(spe.LX, spe.LY, nx, ny)
    M = km.mass_matrix(m)
    op = CovarianceOperator(cov, m.points)
    hist = []
    lam8, _, _ = block_krylov(op.matmat, M, 8, callback=lambda p, th, r: hist.append((p, th, r)))
    d["hist"], d["lam8"] = hist, lam8
    kl = kf.solve(m, cov, 30)
    d["lam"], d["var"] = kl.eigenvalues, kl.variance_fraction()
    grid = lambda v: v.reshape(nx + 1, ny + 1).T  # noqa: E731
    d["phi"] = [grid(kl.modes[:, i]) for i in range(30)]
    mean, std_log = spe.spe10_log_mean(nx, ny, os.path.join(ROOT, "data", "spe10", "perm_spe10_1.prm"))
    d["mean"], d["std"] = grid(mean), std_log
    rng = np.random.default_rng(7)
    d["eta"] = rng.normal(0.0, 1.0, (7, 30))
    # amplitude ilustrativa: desvio padrão pontual de ~1 unidade de log10 k
    d["amp"] = 1.3 / np.sqrt(np.mean(sum(kl.eigenvalues[i] * kl.modes[:, i] ** 2 for i in range(30))))
    # caso 1D para mostrar a soma modo a modo
    m1 = km.interval(0.0, 1.0, 500)
    kl1 = kf.solve(m1, kf.Exponential(1.0, length_scale=0.3), 100)
    d["x1"], d["lam1"], d["var1"] = m1.points[:, 0], kl1.eigenvalues, kl1.variance_fraction()
    ph = kl1.modes.copy()
    ph *= np.sign(ph[np.argmax(np.abs(ph), axis=0), np.arange(ph.shape[1])])  # sinal: pico positivo
    d["phi1"] = ph.T
    d["eta1"] = np.random.default_rng(3).normal(0.0, 1.0, 100)
    d["sqrtlam"] = np.sqrt(kl.eigenvalues)
    d.update(inverso())
    print(f"  {len(hist)} iterações do Krylov em blocos, lambda_1 = {kl.eigenvalues[0]:.4f}", flush=True)
    return d


def inverso(nx=110, ny=30, n_modes=1400):
    """Projeta o campo SPE10 (malha 110 x 30) na base KL completa; guarda em cache (eigh leva ~1,5 min)."""
    cache = os.path.join(HERE, "cache_inverso.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    print("  problema inverso: autopares na malha 110 x 30 (eigh) ...", flush=True)
    m = km.rectangle(spe.LX, spe.LY, nx, ny)
    M = km.mass_matrix(m)
    f, _ = spe.spe10_log_mean(nx, ny, os.path.join(ROOT, "data", "spe10", "perm_spe10_1.prm"))
    kl = kf.solve(m, kf.from_legacy(spe.SIGMA_KL, spe.L_KL), m.points.shape[0] - 1, method="eigh")
    fbar = (M @ f).sum() / M.sum()
    c = kl.modes.T @ (M @ (f - fbar))  # (k - k̄, φ_i)_M = η_i √λ_i
    nrm = (f - fbar) @ (M @ (f - fbar))
    E = np.cumsum(c ** 2) / nrm
    out = dict(inv_f=f, inv_fbar=np.array(fbar), inv_c=c[:n_modes], inv_E=E[:n_modes],
               inv_modes=kl.modes[:, :n_modes].astype(np.float32), inv_nx=np.array(nx), inv_ny=np.array(ny))
    np.savez_compressed(cache, **out)
    return out


# ----------------------------------------------------------------------------- utilidades de desenho
def cabecalho(fig, texto):
    fig.text(0.04, 0.93, texto, fontsize=26, color=INK, weight="bold", va="center")
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.895, 0.895], color=GRID, lw=1.5, transform=fig.transFigure))
    fig.text(0.96, 0.03, "klfield", fontsize=12, color=MUTED, ha="right", family="monospace")


def campo(ax, z, cmap, vmin, vmax, alpha=1.0):
    ax.imshow(z, origin="lower", extent=(0, spe.LX, 0, spe.LY), cmap=cmap, vmin=vmin, vmax=vmax,
              interpolation="bilinear", alpha=alpha)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED)
        s.set_linewidth(0.8)


def eixos(ax):
    ax.tick_params(colors=MUTED, labelsize=13)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ax.spines[k].set_color(MUTED)
    ax.grid(True, color=GRID, lw=0.8)


def fade(fig, t, dur):
    a = max(0.0, 1 - t / FADE, 1 - (dur - t) / FADE)
    if a > 0:
        fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, color=BG, alpha=min(a, 1.0), zorder=100))


# ----------------------------------------------------------------------------- cenas
def cena_titulo(fig, t, dur, d, T):
    u = ease(t / 1.2)
    fig.text(0.5, 0.58, T["title"], fontsize=80, color=INK, ha="center", family="monospace", alpha=u)
    fig.text(0.5, 0.45, T["subtitle"], fontsize=28, color=INK, ha="center", alpha=ease((t - 0.5) / 1.2))
    fig.text(0.5, 0.36, T["tag"], fontsize=20, color=MUTED, ha="center", alpha=ease((t - 1.0) / 1.2))


def cena_malha(fig, t, dur, d, T):
    cabecalho(fig, T["s1"])
    ax = fig.add_axes([0.06, 0.30, 0.88, 0.88 * W / H * spe.LY / spe.LX])
    mc = d["m_coarse"]
    # desenho progressivo da malha (por x do baricentro)
    xc = mc.points[mc.cells].mean(axis=1)[:, 0]
    show = xc <= ease(t / 2.2) * spe.LX * 1.02
    if show.any():
        ax.triplot(mc.points[:, 0], mc.points[:, 1], mc.cells[show], color=MUTED, lw=0.6, alpha=0.8)
    # covariância centrada em um ponto que percorre o domínio
    if t > 2.0:
        s = (t - 2.0) / (dur - 2.0)
        x0 = np.array([[0.4 + (spe.LX - 0.8) * (0.5 - 0.5 * np.cos(np.pi * s)), 0.5 + 0.3 * np.sin(3 * np.pi * s)]])
        c = d["op_mid"].cross(x0)[0]
        mm = d["m_mid"]
        ax.tripcolor(mm.points[:, 0], mm.points[:, 1], mm.cells, c, cmap=CMAP_C, shading="gouraud",
                     vmin=0, vmax=c.max(), alpha=0.85 * ease((t - 2.0) / 0.8), zorder=0)
        ax.plot(*x0[0], "o", ms=12, color=ACCENT, mec="white", mew=2, zorder=5)
        ax.text(x0[0, 0], x0[0, 1] + 0.08, r"$\mathbf{x}$", fontsize=20, color=ACCENT, ha="center", zorder=5)
    ax.set_xlim(0, spe.LX)
    ax.set_ylim(0, spe.LY)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.06, 0.26, T["s1a"], fontsize=17, color=MUTED)
    a2 = ease((t - 2.5) / 1.0)
    fig.text(0.5, 0.16, T["s1b"], fontsize=30, color=INK, ha="center", alpha=a2)
    fig.text(0.5, 0.09, T["s1c"], fontsize=16, color=MUTED, ha="center", alpha=ease((t - 3.5) / 1.0))


def cena_galerkin(fig, t, dur, d, T, lang):
    cabecalho(fig, T["s2"])
    fig.text(0.5, 0.80, r"$\mathbf{T}\boldsymbol{\phi}_i = \lambda_i\,\mathbf{M}\boldsymbol{\phi}_i,"
             r"\qquad \mathbf{T} = \mathbf{M}^T\mathbf{Q}\mathbf{M},\qquad Q_{ij} = C(\mathbf{x}_i,\mathbf{x}_j)$",
             fontsize=30, color=INK, ha="center", alpha=ease(t / 1.0))
    # M esparsa
    a1 = ease((t - 0.8) / 1.0)
    ax = fig.add_axes([0.05, 0.14, 0.26, 0.26 * W / H])
    M = d["M_spy"].tocoo()
    ax.plot(M.col, M.row, ",", color=BLUE, alpha=a1)
    ax.set_xlim(0, M.shape[0])
    ax.set_ylim(M.shape[0], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED)
    ax.set_title(T["s2m"], fontsize=18, color=INK, alpha=a1)
    # Q densa, preenchida linha a linha
    ax = fig.add_axes([0.355, 0.14, 0.26, 0.26 * W / H])
    Q = d["Q_img"]
    r = int(ease((t - 1.5) / 3.0) * Q.shape[0])
    img = np.full_like(Q, np.nan)
    img[:r] = Q[:r]
    ax.imshow(img, cmap=CMAP_C, vmin=0, vmax=Q.max(), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED)
    ax.set_title(T["s2q"], fontsize=18, color=INK, alpha=ease((t - 1.5) / 0.8))
    # memória de Q
    ax = fig.add_axes([0.70, 0.14, 0.26, 0.48])
    ns = np.array([896, 13_481, 119_641, 1_000_000])
    mem = ns.astype(float) ** 2 * 8
    k = int(np.clip((t - 4.0) / 1.0, 0, len(ns)))
    lab = [num(n, lang) for n in ns]
    ax.barh(range(k), mem[:k], color=ORANGE, height=0.6)
    for i in range(k):
        txt = (f"{mem[i] / 1e6:.0f} MB" if mem[i] < 1e9 else
               f"{num(mem[i] / 1e9, lang, 1)} GB" if mem[i] < 1e12 else f"{mem[i] / 1e12:.0f} TB")
        ax.text(mem[i] * 1.4, i, txt, va="center", fontsize=15, color=INK)
    for val, name in ((16e9, T["s2lap"]), (1e12, T["s2srv"])):
        if k >= 2:
            ax.axvline(val, color=MUTED, ls="--", lw=1.2)
            ax.text(val, -0.62, name, fontsize=12, color=MUTED, ha="center", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(1e6, 3e14)
    ax.set_ylim(3.9, -0.6)
    ax.set_yticks(range(len(ns)))
    ax.set_yticklabels([f"{x} {T['nodes']}" for x in lab], fontsize=14)
    eixos(ax)
    ax.grid(False)
    ax.set_xlabel("bytes", fontsize=13, color=MUTED)
    ax.set_title(T["s2mem"], fontsize=18, color=INK, pad=48)


def cena_produto(fig, t, dur, d, T):
    cabecalho(fig, T["s3"])
    ax = fig.add_axes([0.03, 0.08, 0.60, 0.78])
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")
    R, C = 8, 12  # blocos de linhas e de pontos
    x0, y0, w, h = 0.02, 0.06, 0.62, 0.80
    tw, th = w / C, h / R
    xs, xw = 0.70, 0.08  # X
    ys, yw = 0.88, 0.08  # Y
    ax.add_patch(Rectangle((x0, y0), w, h, fill=False, ec=MUTED, lw=1.5, ls="--"))
    ax.text(x0 + w / 2, y0 + h + 0.035, "Q  (n × n)", ha="center", fontsize=18, color=MUTED)
    ax.add_patch(Rectangle((xs, y0), xw, h, fc="#f4f3ef", ec=MUTED, lw=1.2))
    ax.text(xs + xw / 2, y0 + h + 0.035, T["s3x"], ha="center", fontsize=16, color=INK)
    ax.text((x0 + w + xs) / 2, y0 + h / 2, "×", ha="center", va="center", fontsize=28, color=INK)
    ax.text((xs + xw + ys) / 2, y0 + h / 2, "=", ha="center", va="center", fontsize=28, color=INK)
    ax.add_patch(Rectangle((ys, y0), yw, h, fc="white", ec=MUTED, lw=1.2))
    ax.text(ys + yw / 2, y0 + h + 0.035, T["s3y"], ha="center", fontsize=16, color=INK)
    for j in range(1, 6):
        for xx, ww in ((xs, xw), (ys, yw)):
            ax.plot([xx + ww * j / 6] * 2, [y0, y0 + h], color=GRID, lw=0.8)
    # 4 threads, cada uma varre uma faixa de linhas; rodadas de 4 faixas
    nthr = len(THREADS)
    rounds = int(np.ceil(R / nthr))
    steps = rounds * C
    tt = (t - 0.8) / (dur - 3.5)
    step = tt * steps
    for r in range(R):
        rnd, thr = divmod(r, nthr)
        done_cols = np.clip(step - rnd * C, 0, C)
        yy = y0 + h - (r + 1) * th
        # Y acumulado
        if done_cols > 0:
            ax.add_patch(Rectangle((ys, yy), yw, th, color=THREADS[thr], alpha=0.15 + 0.6 * done_cols / C, lw=0))
        for c in range(C):
            age = done_cols - c  # >0: bloco já calculado; fração recente = ativo
            if 0 < age <= 1.0:
                ax.add_patch(Rectangle((x0 + c * tw, yy), tw, th, color=THREADS[thr], alpha=0.85, lw=0))
            elif 1.0 < age < 3.0:  # descartado: some aos poucos
                ax.add_patch(Rectangle((x0 + c * tw, yy), tw, th, color=THREADS[thr], alpha=0.85 * (3.0 - age) / 2,
                                       lw=0))
    # bloco de X em uso: o mesmo para todas as threads da rodada (lido da cache)
    cur = step - np.floor(step / C) * C if 0 < step < steps else -1
    if cur >= 0:
        c = int(cur)
        ax.add_patch(Rectangle((xs, y0 + h - (c + 1) * h / C), xw, h / C, color=ACCENT, alpha=0.45, lw=0))
    for i, cor in enumerate(THREADS):
        ax.add_patch(Rectangle((x0 + i * 0.13, 0.0), 0.025, 0.025, color=cor, lw=0))
        ax.text(x0 + i * 0.13 + 0.035, 0.012, f"{T['s3t']} {i}", fontsize=14, color=INK, va="center")
    # texto
    linhas = [(T["s3a"], 0.0), (T["s3b"], 2.0), (T["s3c"], 3.5), (T["s3d"], dur - 3.5)]
    for k, (s, t0) in enumerate(linhas):
        fig.text(0.66, 0.74 - 0.13 * k, s, fontsize=17 if k else 19, color=INK if k != 3 else ACCENT,
                 alpha=ease((t - t0) / 0.8), wrap=True, weight="bold" if k == 3 else "normal")


def cena_krylov(fig, t, dur, d, T, lang):
    cabecalho(fig, T["s4"])
    hist, lam = d["hist"], d["lam8"]
    P = np.array([h[0] for h in hist], float)
    TH = np.array([np.pad(h[1][:8], (0, max(0, 8 - len(h[1]))), constant_values=np.nan) for h in hist])
    RES = np.array([h[2] for h in hist])
    # revela os pontos ao longo do tempo (interpolação entre iterações)
    s = ease((t - 0.8) / (dur - 4.0)) * (len(P) - 1)
    k = int(np.floor(s))
    frac = s - k
    cores = [BLUE, GREEN, AMBER, VIOLET, PINK, ORANGE, "#008300", "#e34948"]

    ax = fig.add_axes([0.07, 0.30, 0.40, 0.52])
    for i in range(8):
        ax.axhline(lam[i], color=cores[i], ls=":", lw=1.2, alpha=0.6)
        xx = list(P[: k + 1])
        yy = list(TH[: k + 1, i])
        if k + 1 < len(P):
            xx.append(P[k] + frac * (P[k + 1] - P[k]))
            yy.append(TH[k, i] + frac * (TH[k + 1, i] - TH[k, i]))
        ax.plot(xx, yy, "-o", color=cores[i], lw=2.2, ms=7, mec="white", mew=1.2)
    ax.set_yscale("log")
    ax.set_xlim(0.7, P[-1] + 0.3)
    ax.set_ylim(np.nanmin(TH[:, :8]) * 0.6, lam[0] * 1.6)
    ax.set_xticks(P)
    ax.set_xlabel(T["s4x"], fontsize=16, color=INK)
    ax.set_title(T["s4a"], fontsize=19, color=INK)
    eixos(ax)

    ax = fig.add_axes([0.56, 0.30, 0.40, 0.52])
    xx = list(P[: k + 1])
    yy = list(RES[: k + 1])
    if k + 1 < len(P):
        xx.append(P[k] + frac * (P[k + 1] - P[k]))
        yy.append(np.exp(np.log(RES[k]) + frac * (np.log(RES[k + 1]) - np.log(RES[k]))))
    ax.axhline(1e-10, color=ORANGE, ls="--", lw=1.5)
    ax.text(P[-1] + 0.25, 1.6e-10, T["s4tol"] + r" $10^{-10}$", ha="right", fontsize=14, color=ORANGE)
    ax.plot(xx, yy, "-o", color=VIOLET, lw=2.4, ms=8, mec="white", mew=1.2)
    ax.set_yscale("log")
    ax.set_xlim(0.7, P[-1] + 0.3)
    ax.set_ylim(min(RES.min(), 1e-10) * 0.2, RES.max() * 5)
    ax.set_xticks(P)
    ax.set_xlabel(T["s4x"], fontsize=16, color=INK)
    ax.set_title(T["s4b"], fontsize=19, color=INK)
    eixos(ax)
    fig.text(0.5, 0.16, T["s4c"], fontsize=19, color=INK, ha="center", alpha=ease((t - 1.5) / 1.0))
    fig.text(0.5, 0.09, T["s4d"], fontsize=17, color=MUTED, ha="center", alpha=ease((t - 3.0) / 1.0))


N_LENTO, N_RAPIDO = 8, 40  # modos mostrados um a um / total na fase acelerada


def cena_modos1d(fig, t, dur, d, T, lang):
    cabecalho(fig, T["s5"])
    x, lam, ph, eta = d["x1"], d["lam1"], d["phi1"], d["eta1"]
    termo = eta[:, None] * np.sqrt(lam)[:, None] * ph  # eta_i sqrt(lambda_i) phi_i
    ref = termo.sum(axis=0)
    t0, passo, t_rap = 0.6, 1.45, 3.2
    t_fim_lento = t0 + N_LENTO * passo
    if t < t_fim_lento:
        s_ = (t - t0) / passo
        i = int(np.clip(np.floor(s_), 0, N_LENTO - 1))  # modo atual (0-based)
        u = s_ - i if t >= t0 else 0.0
        a_soma = ease((u - 0.35) / 0.45)  # o termo é somado depois de aparecer
        m_cheio = i  # termos completamente somados
        rapido = False
    else:
        s_ = ease((t - t_fim_lento) / t_rap)
        i = N_LENTO - 1 + int(round(s_ * (N_RAPIDO - N_LENTO)))
        u, a_soma, m_cheio, rapido = 1.0, 1.0, i, True
    soma_ant = termo[:m_cheio].sum(axis=0) if m_cheio > 0 else np.zeros_like(x)
    soma = soma_ant + (0 if rapido else a_soma * termo[i])
    m_atual = i + 1 if (rapido or a_soma > 0.5) else max(i, 0)

    # coluna esquerda: autofunções empilhadas
    fig.text(0.04, 0.845, T["s5modes"], fontsize=18, color=INK)
    hrow, y_top = 0.083, 0.745
    for j in range(N_LENTO):
        a = 1.0 if (rapido or j < i) else (ease(u / 0.25) if j == i else 0.0)
        if a <= 0:
            continue
        ax = fig.add_axes([0.07, y_top - j * (hrow + 0.008), 0.22, hrow])
        cor = ACCENT if (j == i and not rapido) else BLUE
        ax.plot(x, ph[j], color=cor, lw=2.4 if cor == ACCENT else 1.6, alpha=a)
        ax.axhline(0, color=GRID, lw=0.8)
        ax.set_xlim(0, 1)
        lim = np.abs(ph[:N_LENTO]).max() * 1.1
        ax.set_ylim(-lim, lim)
        ax.axis("off")
        fig.text(0.062, y_top - j * (hrow + 0.008) + hrow / 2, rf"$\phi_{{{j + 1}}}$", fontsize=17,
                 color=cor, ha="right", va="center", alpha=a)
    if rapido:
        fig.text(0.18, 0.075, rf"$\phi_9,\ \ldots,\ \phi_{{{i + 1}}}$", fontsize=20, color=MUTED, ha="center")

    # termo atual
    ylim = np.abs(ref).max() * 1.15
    ax = fig.add_axes([0.37, 0.62, 0.59, 0.17])
    if not rapido and t >= t0:
        a = ease(u / 0.25) * (1 - 0.6 * ease((u - 0.75) / 0.25))
        ax.fill_between(x, 0, termo[i], color=ACCENT, alpha=0.18 * a, lw=0)
        ax.plot(x, termo[i], color=ACCENT, lw=2.6, alpha=a)
        ax.text(1.0, 1.04, rf"$\eta_{{{i + 1}}} = {num(eta[i], lang, 2)},\ \ \lambda_{{{i + 1}}} = "
                rf"{num(lam[i], lang, 4)}$", transform=ax.transAxes, ha="right", fontsize=17, color=INK, alpha=a)
    elif rapido:
        ax.plot(x, termo[i], color=ACCENT, lw=2.0, alpha=0.7)
        ax.text(1.0, 1.04, rf"$i = {i + 1}$", transform=ax.transAxes, ha="right", fontsize=17, color=INK)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlim(0, 1)
    lt = np.abs(termo[:N_LENTO]).max() * 1.15
    ax.set_ylim(-lt, lt)
    ax.set_title(T["s5term"], fontsize=18, color=INK, loc="left")
    ax.set_xticklabels([])
    eixos(ax)

    # soma parcial
    ax = fig.add_axes([0.37, 0.25, 0.59, 0.28])
    ax.plot(x, ref, color=MUTED, lw=1.3, ls="--", alpha=0.7, label=T["s5ref"])
    if not rapido and i > 0:
        ax.plot(x, soma_ant, color=BLUE, lw=1.6, alpha=0.35 * (1 - a_soma) + 0.15, label=T["s5prev"])
    ax.plot(x, soma, color=INK, lw=2.8, label=rf"$m = {m_atual}$")
    if not rapido and 0 < a_soma < 1:  # termo "caindo" sobre a soma
        ax.plot(x, soma_ant + termo[i], color=ACCENT, lw=1.6, alpha=0.6 * (1 - a_soma), ls="-")
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(-ylim, ylim)
    ax.set_title(T["s5sum"], fontsize=18, color=INK, loc="left")
    ax.legend(loc="lower right", fontsize=14, frameon=False, ncol=3)
    eixos(ax)

    # autovalores e variância
    ax = fig.add_axes([0.37, 0.07, 0.36, 0.12])
    nb = N_RAPIDO
    cores = [ACCENT if (j == i and not rapido) else (BLUE if j < m_atual else GRID) for j in range(nb)]
    ax.bar(np.arange(1, nb + 1), lam[:nb], color=cores, width=0.75)
    ax.set_yscale("log")
    ax.set_xlim(0.3, nb + 0.7)
    ax.set_title(T["s5lam"], fontsize=15, color=INK, loc="left", pad=4)
    eixos(ax)
    ax.tick_params(labelsize=11)
    fig.text(0.77, 0.15, rf"$m = {m_atual}$", fontsize=28, color=INK)
    fig.text(0.77, 0.09, f"{T['s5var']}: {num(100 * d['var1'][max(m_atual, 1) - 1], lang, 1)}%",
             fontsize=17, color=MUTED)
    fig.text(0.96, 0.855, T["s5cov"], fontsize=15, color=MUTED, ha="right", alpha=ease((t - 2.0) / 1.0))


def cena_modos(fig, t, dur, d, T, lang):
    cabecalho(fig, T["s5b"])
    wf = 0.205
    hf = wf * W / H * spe.LY / spe.LX
    for i in range(8):
        c, r = i % 4, i // 4
        a = ease((t - 0.3 - 0.3 * i) / 0.5)
        if a <= 0:
            continue
        ax = fig.add_axes([0.05 + c * (wf + 0.025), 0.56 - r * (hf + 0.2), wf, hf])
        z = d["phi"][i]
        m = np.abs(z).max()
        campo(ax, z, CMAP_PHI, -m, m, alpha=a)
        ax.set_title(rf"$\phi_{{{i + 1}}}$,   $\lambda_{{{i + 1}}} = {num(d['lam'][i], lang, 4)}$", fontsize=18,
                     color=INK, alpha=a)


def cena_realizacoes(fig, t, dur, d, T, lang):
    cabecalho(fig, T["s6"])
    t_build, n_amostras = 6.5, 5
    amp = d["amp"] * d["sqrtlam"]  # eta_i -> contribuição do modo i (amplitude ilustrativa)
    if t <= t_build:
        m = max(1, int(np.ceil(ease(t / (t_build - 0.5)) * 30)))
        eta, s_am = d["eta"][0], 0.0
    else:
        m = 30
        s_am = (t - t_build) / (dur - t_build - 0.4) * n_amostras  # passa por n novas amostras
        j = int(min(np.floor(s_am), n_amostras - 1))
        u = s_am - j
        a = ease((u - 0.15) / 0.55) * np.pi / 2  # transição e depois pausa em cada amostra
        eta = np.cos(a) * d["eta"][j] + np.sin(a) * d["eta"][j + 1]  # mantém a distribuição gaussiana
    campo_de = lambda e, mm: sum(e[i] * amp[i] * d["phi"][i] for i in range(mm))  # noqa: E731
    pert = campo_de(eta, m)
    k = d["mean"] + pert
    lo, hi = np.percentile(d["mean"], [0.5, 99.5])
    lo, hi = lo - 1.2, hi + 1.2
    pm = 2.2
    wf = 0.29
    hf = wf * W / H * spe.LY / spe.LX
    y = 0.555
    yc = 0.5  # corte
    for col, (z, cmap, v0, v1, lab) in enumerate([(d["mean"], CMAP_K, lo, hi, T["s6a"]),
                                                   (pert, CMAP_PHI, -pm, pm, T["s6b"]),
                                                   (k, CMAP_K, lo, hi, T["s6c"])]):
        ax = fig.add_axes([0.04 + col * (wf + 0.035), y, wf, hf])
        campo(ax, z, cmap, v0, v1)
        ax.set_title(lab, fontsize=19, color=INK, pad=10)
        if col == 2:
            ax.axhline(yc, color="white", lw=1.6, ls="--")
    for xx, sym in ((0.04 + wf + 0.0175, "+"), (0.04 + 2 * wf + 0.035 + 0.0175, "=")):
        fig.text(xx, y + hf / 2, sym, fontsize=34, color=INK, ha="center", va="center")
    fig.text(0.96, y - 0.035, T["s6amp"], fontsize=12, color=MUTED, ha="right")

    # barras de eta_i sqrt(lambda_i)
    ax = fig.add_axes([0.05, 0.10, 0.27, 0.26])
    v = eta * amp
    vmax = np.abs(d["eta"] * amp).max() * 1.05
    cores = [BLUE if i < m else GRID for i in range(30)]
    ax.bar(np.arange(1, 31), v, color=cores, width=0.75)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlim(0.3, 30.7)
    ax.set_ylim(-vmax, vmax)
    ax.set_xlabel("i", fontsize=15, color=INK)
    ax.set_title(rf"$\eta_i\sqrt{{\lambda_i}}$,   $m = {m}$   ({num(100 * d['var'][m - 1], lang, 1)}%)",
                 fontsize=17, color=INK)
    eixos(ax)

    # corte em y = 0,5: média, realização atual e rastros das amostras anteriores
    ax = fig.add_axes([0.39, 0.10, 0.57, 0.26])
    nx = d["mean"].shape[1]
    xs = np.linspace(0, spe.LX, nx)
    r = int(round(yc / spe.LY * (d["mean"].shape[0] - 1)))
    mean_c = d["mean"][r]
    if t > t_build:
        for jj in range(int(np.floor(s_am)) + 1):  # amostras já visitadas
            ax.plot(xs, mean_c + campo_de(d["eta"][jj], 30)[r], color=BLUE, lw=1.2, alpha=0.25)
    ax.plot(xs, mean_c, color=MUTED, lw=2.0, ls="--", label=T["s6mean"])
    ax.plot(xs, k[r], color=ACCENT, lw=2.6, label=T["s6c"])
    ax.set_xlim(0, spe.LX)
    ax.set_ylim(lo - 1.0, hi + 0.8)
    ax.set_title(T["s6cut"] + "   " + T["logk"], fontsize=17, color=INK, loc="left")
    ax.legend(loc="upper right", fontsize=13, frameon=False, ncol=2)
    eixos(ax)
    if t > t_build:
        fig.text(0.5, 0.425, T["s6new"], fontsize=19, color=ACCENT, ha="center",
                 alpha=ease((t - t_build) / 0.6))


def cena_inverso(fig, t, dur, d, T, lang):
    cabecalho(fig, T["s8"])
    E, c, nx, ny = d["inv_E"], d["inv_c"], int(d["inv_nx"]), int(d["inv_ny"])
    m99, m999 = int(np.searchsorted(E, 0.99)) + 1, int(np.searchsorted(E, 0.999)) + 1
    # m cresce em escala log até 99%, pausa, segue até 99,9%, pausa
    t1, p1, t2 = 7.0, 3.0, 2.5
    if t < 0.8:
        m = 1
    elif t < 0.8 + t1:
        m = int(round(np.exp(ease((t - 0.8) / t1) * np.log(m99))))
    elif t < 0.8 + t1 + p1:
        m = m99
    else:
        u = ease((t - 0.8 - t1 - p1) / t2)
        m = int(round(np.exp(np.log(m99) + u * (np.log(m999) - np.log(m99)))))
    m = max(1, m)
    grid = lambda v: v.reshape(nx + 1, ny + 1).T  # noqa: E731
    f = d["inv_f"]
    rec = d["inv_fbar"] + d["inv_modes"][:, :m].astype(float) @ c[:m]
    F, R = grid(f), grid(rec)
    lo, hi = np.percentile(f, [0.5, 99.5])
    wf = 0.29
    hf = wf * W / H * spe.LY / spe.LX
    y = 0.625
    err = F - R
    for col, (z, cmap, v0, v1, lab) in enumerate([(F, CMAP_K, lo, hi, T["s8true"]),
                                                   (R, CMAP_K, lo, hi, T["s8rec"] + rf"  ($m = {m}$)"),
                                                   (err, CMAP_PHI, -0.6, 0.6, T["s8err"])]):
        ax = fig.add_axes([0.04 + col * (wf + 0.035), y, wf, hf])
        campo(ax, z, cmap, v0, v1)
        ax.set_title(lab, fontsize=18, color=INK, pad=8)
        if col == 0:
            ax.axhline(0.5, color="white", lw=1.4, ls="--")
    fig.text(0.04, 0.53, T["s8eta"], fontsize=22, color=INK, va="center")
    fig.text(0.96, y - 0.035, T["s8mesh"], fontsize=12, color=MUTED, ha="right")

    # energia representada vs m
    ax = fig.add_axes([0.06, 0.09, 0.33, 0.30])
    mm = np.arange(1, len(E) + 1)
    ax.plot(mm, 100 * E, color=GRID, lw=2.0)
    ax.plot(mm[:m], 100 * E[:m], color=BLUE, lw=2.4)
    ax.axhline(99, color=ORANGE, ls="--", lw=1.4)
    ax.text(len(E) * 0.8, 97, "99%", color=ORANGE, fontsize=14, va="top", ha="right")
    ax.plot([m], [100 * E[m - 1]], "o", ms=11, color=ACCENT, mec="white", mew=2)
    ax.set_xscale("log")
    ax.set_xlim(1, len(E))
    ax.set_ylim(0, 102)
    ax.set_xlabel(T["s8m"], fontsize=15, color=INK)
    ax.set_title(T["s8E"] + f":  {num(100 * E[m - 1], lang, 2)}%", fontsize=17, color=INK, loc="left")
    eixos(ax)

    # corte
    ax = fig.add_axes([0.46, 0.09, 0.50, 0.30])
    xs = np.linspace(0, spe.LX, nx + 1)
    r = ny // 2
    ax.plot(xs, F[r], color=INK, lw=2.0, label=T["s8lt"])
    ax.plot(xs, R[r], color=ACCENT, lw=2.2, label=T["s8lr"])
    ax.set_xlim(0, spe.LX)
    ax.set_ylim(lo - 0.3, hi + 0.5)
    ax.set_title(T["s8cut"], fontsize=17, color=INK, loc="left")
    ax.legend(loc="upper right", fontsize=13, frameon=False, ncol=2)
    eixos(ax)

    # mensagem nos patamares
    nrm = np.sqrt(1 - E[m - 1])  # erro relativo L2 da flutuação
    for p, mp, ta in (("99,9" if lang == "pt" else "99.9", m999, 0.8 + t1 + p1 + t2), ("99", m99, 0.8 + t1)):
        if t > ta and m >= mp:
            fig.text(0.62, 0.53, T["s8msg"].format(p=p, m=mp, e=num(100 * nrm, lang, 1)), fontsize=19,
                     color=ACCENT, ha="center", va="center", weight="bold", alpha=ease((t - ta) / 0.5))
            break


def cena_desempenho(fig, t, dur, d, T, lang):
    cabecalho(fig, T["s7"])
    ax = fig.add_axes([0.25, 0.42, 0.62, 0.38])
    nomes = [T["s7cpu"], T["s7g64"], T["s7gmx"]]
    tempos = np.array([2949.0, 136.0, 73.0])
    cores = [GREEN, PINK, VIOLET]
    for i in range(3):
        a = ease((t - 0.3 - 0.8 * i) / 1.0)
        if a <= 0:
            continue
        val = np.exp(np.log(1) + a * np.log(tempos[i]))
        ax.barh(i, val, color=cores[i], height=0.6)
        if a > 0.95:
            ax.text(tempos[i] * 1.15, i, f"{num(tempos[i], lang)} s", va="center", fontsize=20, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1, 2e4)
    ax.set_ylim(2.6, -0.6)
    ax.set_yticks(range(3))
    ax.set_yticklabels(nomes, fontsize=18)
    ax.set_xlabel(T["s7a"], fontsize=16, color=INK)
    eixos(ax)
    ax.grid(False)
    fig.text(0.5, 0.25, T["s7mem"], fontsize=24, color=ACCENT, ha="center", weight="bold",
             alpha=ease((t - 3.0) / 0.8))
    fig.text(0.5, 0.12, T["s7end"], fontsize=26, color=INK, ha="center", family="monospace",
             alpha=ease((t - 4.5) / 0.8))


FUNCS = dict(titulo=cena_titulo, malha=cena_malha, galerkin=cena_galerkin, produto=cena_produto,
             krylov=cena_krylov, modos1d=cena_modos1d, modos=cena_modos, realizacoes=cena_realizacoes,
             inverso=cena_inverso, desempenho=cena_desempenho)
COM_LANG = {"galerkin", "krylov", "modos1d", "modos", "realizacoes", "inverso", "desempenho"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=("pt", "en"), default="pt")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--preview", action="store_true", help="renderiza 1 quadro a cada 10")
    ap.add_argument("--frames", action="store_true", help="salva também um PNG no meio de cada cena")
    ap.add_argument("--only", help="renderiza só esta cena (nome)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    T = TXT[args.lang]
    d = dados()
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm"})
    out = args.out or os.path.join(HERE, f"klfield_animacao_{args.lang}.mp4")
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=BG)
    step = 10 if args.preview else 1
    writer = FFMpegWriter(fps=args.fps / step, codec="libx264", bitrate=-1,
                          extra_args=["-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium"])
    cenas = [(n, du) for n, du in SCENES if not args.only or n == args.only]
    with writer.saving(fig, out, DPI):
        for nome, dur in cenas:
            nf = int(round(dur * args.fps))
            print(f"cena {nome}: {nf // step} quadros", flush=True)
            for f in range(0, nf, step):
                t = f / args.fps
                fig.clf()
                fig.set_facecolor(BG)
                fn = FUNCS[nome]
                fn(fig, t, dur, d, T, args.lang) if nome in COM_LANG else fn(fig, t, dur, d, T)
                fade(fig, t, dur)
                writer.grab_frame(facecolor=BG)
                if args.frames and f == (nf // 2 // step) * step:
                    fig.savefig(os.path.join(HERE, f"quadro_{nome}_{args.lang}.png"), dpi=60, facecolor=BG)
    print("wrote", out)


if __name__ == "__main__":
    main()
