import sys, os.path
import numpy as np
import scipy.sparse.linalg as spla
from scipy.spatial import distance
from scipy import sparse
from math import cos, sin, pi, exp, factorial, sqrt
import chaospy as cp
import seaborn as sns
from ms import mitchell_schaeffer

import time
from tqdm import tqdm
from tqdm import tqdm_gui
import matplotlib as mpl
import matplotlib.pyplot as plt

import os.path
from os import path


# -----------------------------------------------------------------------------

def MassMatrix(p, t):
    """
    Computes the global mass matrix and stores it using a sparse matrix
    """
    npts = np.size(p, 1)
    ntri = np.size(t, 1)
    M = np.zeros((npts, npts))
    for k in range(ntri):
        dofmap = t[:, k]
        x, y = p[0, dofmap], p[1, dofmap]
        area = PolyArea(x, y)
        Me = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) * (area / 12.)
        # assemble local Me to global mass matrix M
        for il in range(3):
            i = dofmap[il]
            for jl in range(3):
                j = dofmap[jl]
                M[i, j] = M[i, j] + Me[il, jl]
    return sparse.csr_matrix(M)


# -----------------------------------------------------------------------------

def StiffnessMatrix(p, t, sigma_l, sigma_t, fibers):
    """
    Computes the global stiffness matrix and stores it using a sparse matrix
    """
    npts = np.size(p, 1)
    ntri = np.size(t, 1)
    K = np.zeros((npts, npts))

    for k in range(ntri):
        dofmap = t[:, k]
        x, y = p[0, dofmap], p[1, dofmap]
        area, b, c = PhiGradient(x, y)

        fib = fibers[k]
        f = fib[0:2]

        D = (sigma_l - sigma_t) * np.outer(f, f.transpose()) + sigma_t * np.identity(2)

        Ke = (D[0, 0] * np.outer(b, b.transpose())
              + D[0, 1] * np.outer(c, b.transpose())
              + D[1, 0] * np.outer(b, c.transpose())
              + D[1, 1] * np.outer(c, c.transpose())) * area

        for il in range(3):
            i = dofmap[il]
            for jl in range(3):
                j = dofmap[jl]
                K[i, j] = K[i, j] + Ke[il, jl]
    return sparse.csr_matrix(K)


# -----------------------------------------------------------------------------

def CovarianceMatrix(meshfile, p, sigma_kl, l_kl):
    arq_cov_mat = meshfile + "_cov.mat"

    # load or compute matrix
    if (path.isfile(arq_cov_mat)):

        print("Covariance matrix exists, loading from file...")
        Q = np.loadtxt(arq_cov_mat)

    else:
        npts = np.size(p, 1)
        Q = np.zeros((npts, npts))

        sigmakl2 = sigma_kl ** 2
        lkl2 = l_kl ** 2

        lpts = range(npts)
        for i in tqdm(lpts, bar_format='{l_bar}{bar:20}{r_bar}{bar:-20b}'):

            # for i in range(npts):
            for j in range(npts):
                if i <= j:
                    p_i = [p[0, i], p[1, i]]
                    p_j = [p[0, j], p[1, j]]
                    Q[i, j] = sigmakl2 * exp(-distance.euclidean(p_i, p_j) / (2 * lkl2))
                else:
                    Q[i, j] = Q[j, i]

    # save file
    np.savetxt(arq_cov_mat, Q)

    return sparse.csr_matrix(Q)


# -----------------------------------------------------------------------------

def KarhunenLoeve(Mass, Q, n_kl):
    auxm = np.dot(Q, Mass)
    tmat = np.dot(np.transpose(Mass), auxm)

    return spla.eigs(tmat, M=Mass, k=n_kl, which="LR")


# -----------------------------------------------------------------------------

def CreateFiber(p, t, FF):
    npts = np.size(p, 1)
    ntri = np.size(t, 1)

    fibers = np.zeros((npts, 3))
    fibersCells = np.zeros((ntri, 3))

    # nodes    (2, npta)
    # elements (3, ntri)
    elements = t
    nodes = p

    centroid = np.zeros((ntri, 3))

    #
    # Calculate the orientation of the fiber
    #
    for k in range(npts):
        xnode = nodes[0, k]
        xhat = xnode / 1
        theta = pi / 3 - 2 * pi / 3 * xhat
        # fx = 0.0 + FF[k]
        # fy = sin(theta) + FF[k]
        # fz = cos(theta) + FF[k]
        fx = 1.0 + FF[k]
        fy = 0.0 + FF[k]
        fz = 0.0 + FF[k]
        #print("old",fx,fy,fz)
        norma = sqrt(fx ** 2 + fy ** 2 + fz ** 2)
        fx = fx / norma
        fy = fy / norma
        fz = fz / norma
        #print("new",fx,fy,fz)
        fibers[k, 0] = fx
        fibers[k, 1] = fy
        fibers[k, 2] = fz
    
    fibersNodes = fibers.copy()

    # Convert glyphs location from nodes to element centroid
    for i in range(ntri):
        n1, n2, n3 = elements[:, i]
        x1 = nodes[0, n1]
        x2 = nodes[0, n2]
        x3 = nodes[0, n3]
        y1 = nodes[1, n1]
        y2 = nodes[1, n2]
        y3 = nodes[1, n3]
        z1 = 0.0
        z2 = 0.0
        z3 = 0.0
        xx = (x1 + x2 + x3) / 3.0
        yy = (y1 + y2 + y3) / 3.0
        zz = (z1 + z2 + z3) / 3.0
        centroid[i] = xx, yy, zz

        # pesos
        alfa = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
        w1 = ((y2 - y3) * (xx - x3) + (x3 - x2) * (yy - y3)) / alfa
        w2 = ((y3 - y1) * (xx - x3) + (x1 - x3) * (yy - y3)) / alfa
        w3 = 1.0 - w1 - w2

        # interpola a componente 1 da fibra
        fx1 = fibers[n1, 0]
        fx2 = fibers[n2, 0]
        fx3 = fibers[n3, 0]
        fxc = w1 * fx1 + w2 * fx2 + w3 * fx3

        # interpola a componente 2
        fy1 = fibers[n1, 1]
        fy2 = fibers[n2, 1]
        fy3 = fibers[n3, 1]
        fyc = w1 * fy1 + w2 * fy2 + w3 * fy3

        # interpola a componente 3
        fz1 = fibers[n1, 2]
        fz2 = fibers[n2, 2]
        fz3 = fibers[n3, 2]
        fzc = w1 * fz1 + w2 * fz2 + w3 * fz3

        norm = sqrt(fxc ** 2 + fyc ** 2 + fzc ** 2)

        fxc = fxc / norm
        fyc = fyc / norm
        fzc = fzc / norm

        fibersCells[i, :] = fxc, fyc, fzc

        # fibers: glyphs on the nodes
        # fibersCells: glyphs on the elements

    return fibersNodes, fibersCells


# -----------------------------------------------------------------------------

def LoadVector(p, t, f):
    """
    Computes global load vector for right-hand side function f(x,y)
    """
    npts = np.size(p, 1)
    ntri = np.size(t, 1)
    b = np.zeros(npts)
    for k in range(ntri):
        dofmap = t[:, k]
        x = p[0, dofmap]
        y = p[1, dofmap]
        area = PolyArea(x, y)
        bk = np.array([[f(x[0], y[0])],
                       [f(x[1], y[1])],
                       [f(x[2], y[2])]]) * (area / 3.0)
        for il in range(3):
            i = dofmap[il]
            b[i] = b[i] + bk[il]
    return b


# -----------------------------------------------------------------------------

def PhiGradient(x, y):
    """
    Compute the gradient of the hat functions
    """
    area = PolyArea(x, y)
    b = np.array([y[1] - y[2], y[2] - y[0], y[0] - y[1]]) * (1. / (2. * area))
    c = np.array([x[2] - x[1], x[0] - x[2], x[1] - x[0]]) * (1. / (2. * area))
    return area, b, c


# -----------------------------------------------------------------------------

def PolyArea(x, y):
    """
    Compute the area of a polygon whose vertices are at the points (x,y).
    Input: x, y : 1D sequences, coordinates of the (non-intersecting) polygon.
    Reference: http://mathworld.wolfram.com/PolygonArea.html
    """
    area = 0.0
    npts = max(len(x), len(y))
    for ii in range(npts):
        area += x[ii] * y[(ii + 1) % npts] - x[(ii + 1) % npts] * y[ii]
    return np.abs(area * 0.5)


# -----------------------------------------------------------------------------

def LoadMesh(basename):
    """
    Read mesh given in triangle format
    """
    pfile = basename + ".pts"
    tfile = basename + ".elem"
    efile = basename + ".edge"

    # nodes
    pts = np.loadtxt(pfile, skiprows=1, comments='#')
    mpt = pts[:, 1:3]

    # elements
    tri = np.loadtxt(tfile, dtype=np.int32, skiprows=1, comments='#')
    tri = tri[:, 0:3]
    # tri[:] = tri[:] - 1


    mpt = mpt.transpose()
    tri = tri.transpose()

    print("Number of nodes: %d" % np.shape(mpt)[1])
    print("Number of elements: %d" % np.shape(tri)[1])

    return mpt, tri


# -----------------------------------------------------------------------------

def SaveVTK(fname, p, t, u):
    """
    Save unstructured mesh (p,t) and scalar field u to a VTK file (fname)
    """
    npts = np.size(p, 1)
    nele = np.size(t, 1)

    f = open(fname, 'w')
    f.write("# vtk DataFile Version 2.0\n")
    f.write('2D Unstructured Grid of Linear Triangles\n')
    f.write('ASCII\n')
    f.write('\n')

    f.write('DATASET UNSTRUCTURED_GRID\n')
    f.write('POINTS %d float\n' % (npts))
    for i in range(npts):
        f.write('%f %f %f\n' % (p[0, i], p[1, i], 0.0))
    f.write('\n')

    f.write('CELLS %d %d\n' % (nele, 4 * nele))
    for i in range(nele):
        f.write('3 %d %d %d\n' % (t[0, i], t[1, i], t[2, i]))
    f.write('\n')

    f.write('CELL_TYPES %d\n' % nele)
    for i in range(nele):
        f.write('5\n')
    f.write('\n')

    f.write('POINT_DATA %d\n' % npts)
    f.write('SCALARS scalar_field float\n')
    f.write('LOOKUP_TABLE default\n')
    for i in range(npts):
        f.write('%f\n' % u[i])
    f.write('\n')
    f.close()


# -----------------------------------------------------------------------------

def SaveVTKglyphs(fname, p, t, u, fibers):
    npts = np.size(p, 1)
    nele = np.size(t, 1)

    f = open(fname, 'w')
    f.write("# vtk DataFile Version 2.0\n")
    f.write('2D Unstructured Grid of Linear Triangles\n')
    f.write('ASCII\n')
    f.write('\n')

    f.write('DATASET UNSTRUCTURED_GRID\n')
    f.write('POINTS %d float\n' % (npts))
    for i in range(npts):
        f.write('%f %f %f\n' % (p[0, i], p[1, i], 0.0))
    f.write('\n')

    f.write('CELLS %d %d\n' % (nele, 4 * nele))
    for i in range(nele):
        f.write('3 %d %d %d\n' % (t[0, i], t[1, i], t[2, i]))
    f.write('\n')

    f.write('CELL_TYPES %d\n' % nele)
    for i in range(nele):
        f.write('5\n')
    f.write('\n')

    f.write('POINT_DATA %d\n' % npts)
    f.write('SCALARS scalar_field float\n')
    f.write('LOOKUP_TABLE default\n')
    for i in range(npts):
        f.write('%f\n' % u[i])
    f.write('\n')

    # f.write(f'CELL_DATA {nele}\n')
    f.write('SCALARS fibers float 3\n')
    f.write('LOOKUP_TABLE default\n')
    for i in range(npts):
        f.write(f'{fibers[i][0]} {fibers[i][1]} {fibers[i][2]}\n')
    f.write('\n')

    f.close()

# -----------------------------------------------------------------------------

def SaveVTKglyphsFibNodes(fname, p, t, u, fibers):
    npts = np.size(p, 1)
    nele = np.size(t, 1)

    f = open(fname, 'w')
    f.write("# vtk DataFile Version 2.0\n")
    f.write('2D Unstructured Grid of Linear Triangles\n')
    f.write('ASCII\n')
    f.write('\n')

    f.write('DATASET UNSTRUCTURED_GRID\n')
    f.write('POINTS %d float\n' % (npts))
    for i in range(npts):
        f.write('%f %f %f\n' % (p[0, i], p[1, i], 0.0))
    f.write('\n')

    f.write('CELLS %d %d\n' % (nele, 4 * nele))
    for i in range(nele):
        f.write('3 %d %d %d\n' % (t[0, i], t[1, i], t[2, i]))
    f.write('\n')

    f.write('CELL_TYPES %d\n' % nele)
    for i in range(nele):
        f.write('5\n')
    f.write('\n')

    f.write('POINT_DATA %d\n' % npts)
    f.write('SCALARS scalar_field float\n')
    f.write('LOOKUP_TABLE default\n')
    for i in range(npts):
        f.write('%f\n' % u[i])
    f.write('\n')

    f.write('SCALARS fibers_nodes float 3\n')
    f.write('LOOKUP_TABLE default\n')
    for i in range(npts):
        f.write(f'{fibers[i][0]} {fibers[i][1]} {fibers[i][2]}\n')
    f.write('\n')

    #f.write(f'CELL_DATA {nele}\n')

    f.close()


# -----------------------------------------------------------------------------

def SaveVTKglyphsFibCells(fname, p, t, u, fibers, fibersNodes):
    npts = np.size(p, 1)
    nele = np.size(t, 1)

    f = open(fname, 'w')
    f.write("# vtk DataFile Version 2.0\n")
    f.write('2D Unstructured Grid of Linear Triangles\n')
    f.write('ASCII\n')
    f.write('\n')

    f.write('DATASET UNSTRUCTURED_GRID\n')
    f.write('POINTS %d float\n' % (npts))
    for i in range(npts):
        f.write('%f %f %f\n' % (p[0, i], p[1, i], 0.0))
    f.write('\n')

    f.write('CELLS %d %d\n' % (nele, 4 * nele))
    for i in range(nele):
        f.write('3 %d %d %d\n' % (t[0, i], t[1, i], t[2, i]))
    f.write('\n')

    f.write('CELL_TYPES %d\n' % nele)
    for i in range(nele):
        f.write('5\n')
    f.write('\n')

    f.write('POINT_DATA %d\n' % npts)
    f.write('SCALARS scalar_field float\n')
    f.write('LOOKUP_TABLE default\n')
    for i in range(npts):
        f.write('%f\n' % u[i])
    f.write('\n')

    # fibras nos nodes
    f.write('SCALARS fibers_nodes float 3\n')
    f.write('LOOKUP_TABLE default\n')
    for i in range(npts):
        f.write(f'{fibersNodes[i][0]} {fibersNodes[i][1]} {fibersNodes[i][2]}\n')
    f.write('\n')

    f.write(f'CELL_DATA {nele}\n')
    f.write('SCALARS fibers float 3\n')
    f.write('LOOKUP_TABLE default\n')
    for i in range(ntri):
        f.write(f'{fibers[i][0]} {fibers[i][1]} {fibers[i][2]}\n')
    f.write('\n')

    f.close()


# -----------------------------------------------------------------------------

def GenerateKLFibers(theta, n_kl, p, lamb, phi):
    npts = np.size(p, 1)
    F = np.zeros(npts)
    # Fbar[:] = np.zeros(npts) # nao faz diferenca na soma
    print(np.shape(phi))
    # print("lambda",lamb)
    # print("theta",theta)
    for i in range(n_kl):
        F[:] = F[:] + theta[i] * sqrt(lamb[i]) * phi[:, i]

    return F


# -----------------------------------------------------------------------------

def SetupKLFibers(meshfile, p, t, n_kl, l_kl, sigma_kl):
    # Matriz de massa e de covariancia
    print("Computing mass and covariance matrix")
    M = MassMatrix(p, t)
    Q = CovarianceMatrix(meshfile, p, sigma_kl, l_kl)

    # eigenvalue problem
    print("Solving eigenvalue problem")
    lamb, phi = KarhunenLoeve(M, Q, n_kl)
    lamb, phi = lamb.real, phi.real

    print(np.shape(lamb))  # eigenvalues:  lamb (nkl)
    print(np.shape(phi))  # eigenvectors: phi (npts, nkl)

    lamb = np.sort(lamb)
    phi = phi[:, lamb.argsort()]

    lamb = np.flip(lamb)
    phi = np.flip(phi)

    # plt.plot(lamb, '-o')
    # plt.semilogy(lamb)
    # plt.title("Autovalores $\lambda$")
    # plt.xlabel("$n_{KL}$")
    # plt.ylabel("Autovalores")
    # plt.savefig(f"Autovalores lambda nkl={n_kl} semilogy.png")

    return M, Q, lamb, phi


# -----------------------------------------------------------------------------

def Monodomain(p, t, M, dt, tt, theta, lamb, phi, cont, n_kl):
    """
    theta: samples
    """
    print(f"Running Monodomain - sample {cont}")

    npts = np.size(p, 1)
    ntri = np.size(t, 1)

    npt = len(p[0])

    # without KL
    FF = np.zeros(npts)
    # fibers = CreateFiber(p, t, FF)

    # with KL
    # FF = GenerateKLFibers(theta[:, cont-1], n_kl, p, lamb, phi)
    #for i in range(npts):
    #    print(FF[i])
    fibersNodes, fibers = CreateFiber(p, t, FF)
    
    #sys.exit(0)
    
    # state variables
    u = np.zeros((npt, 2))
    # initial conditions
    u[:, 0] = 0.0  # potential
    u[:, 1] = 1.0  # state variable

    SaveVTKglyphsFibCells(f'fibers_kl_cells{cont}.vtk', p, t, u[:, 0], fibers, fibersNodes)

    Cm = 1.0  # capacitance in uF/cm^2
    chi = 1400.0  # surface to volume area in cm^{-1}
    dtcmchi = dt / (chi * Cm)

    sigma_l = 0.8
    sigma_t = 4.75

    stim_value = 1.2

    flag_solve = True
    
    if(not flag_solve):
        return 0.0
    else:
        #
        # Solve Monodomain!
        #

        # Cm = theta[n_kl]  # capacitance in uF/cm^2
        # chi = theta[n_kl + 1]  # surface to volume area in cm^{-1}
        # dtcmchi = dt / (chi * Cm)
        # sigma_l = theta[n_kl + 2]
        # sigma_t = theta[n_kl + 3]  # 0.3

        # stimulus parameters
        # stim_value = theta[n_kl + 4]
        xmin, xmax = 0.0, 0.05
        ymin, ymax = 0.0, 0.10

        # assemble FEM matrices
        print("Computing Stiffness matrix")
        # K = StiffnessMatrix(p, t, sigma_l[cont-1], sigma_t[cont-1], fibers)
        # A = sparse.csr_matrix((M + dtcmchi[cont-1] * K))
        K = StiffnessMatrix(p, t, sigma_l, sigma_t, fibers)
        A = sparse.csr_matrix((M + dtcmchi * K))

        # save initial conditions
        # SaveVTK(f'output_{cont}_solution_0.vtk', p, t, u[:, 0])

        f = open(f"cvpoints_{cont}.txt", 'w')
        # loop in time
        for i in range(1, len(tt)):
            time = tt[i]

            # solve ODEs
            for k in range(npt):
                stim = 0.0
                x, y = p[0, k], p[1, k]

                # select region to apply stimulus
                if (time >= 1.0 and time <= 3.0):
                    # plane wave
                    if (x >= xmin and x <= xmax):
                        # stim = stim_value[cont-1]
                        stim = stim_value

                # evaluate rhs
                vars = (u[k, 0], u[k, 1])
                du, dh = mitchell_schaeffer(t, vars, stim)

                # advance in time with explicit Euler method
                u[k, 0] = u[k, 0] + du * dt
                u[k, 1] = u[k, 1] + dh * dt

            # solve parabolic problem
            uu = u[:, 0].copy()

            rhs = M * uu
            uu, info = spla.cg(A, rhs, tol=1.0e-8)

            f.write(f'{i} {uu[422]} {uu[890]} \n')
            if i % 1000 == 0:
                print("Time %f" % (tt[i]))
                name = f"output_{cont}_solution_{i}.vtk"
                # SaveVTK(name, p, t, uu)

            # prepare for next step: copy uu to u
            i += 1
            u[:, 0] = uu[:].copy()

        f.close()

        cv = speedwave(cont, dt)

        return cv


# -----------------------------------------------------------------------------

def speedwave(cont, dt):
    espx = np.abs(p[0, 422] - p[0, 890])

    aa = np.loadtxt(f"cvpoints_{cont}.txt")

    t_stim = aa[:, 0]
    pot1 = aa[:, 1]
    pot2 = aa[:, 2]

    dvmax1 = 0.0
    dvmax2 = 0.0
    for i in range(1, len(t_stim)-1):
        dv1 = pot1[i + 1] - pot1[i]
        if dv1 > dvmax1:
            dvmax1 = dv1
            act_time1 = t_stim[i]

        dv2 = pot2[i + 1] - pot2[i]
        if dv2 > dvmax2:
            dvmax2 = dv2
            act_time2 = t_stim[i]

    espt = np.abs(act_time1 - act_time2) * dt
    cv = espx / espt * 10

    print(f"CV{cont} = {cv}")

    return cv


# -----------------------------------------------------------------------------


if __name__ == "__main__":

    if (len(sys.argv) != 2):
        print("\n Usage: monofem mesh\n")
        sys.exit(1)

    # read mesh (nodes, elements)
    print("Loading mesh")
    mshfile = sys.argv[1]
    p, t = LoadMesh(mshfile)
    npt = len(p[0])

    # print(np.shape(p), np.shape(t))

    npts = np.size(p, 1)
    ntri = np.size(t, 1)

    # time parameters
    ft = 400.0  # final time (in ms)
    dt = 0.2  # ms
    tt = np.arange(0.0, ft + dt, dt)

    # state variables
    u = np.zeros((npt, 2))
    # initial conditions
    u[:, 0] = 0.0  # potential
    u[:, 1] = 1.0  # state variable

    # parameters
    Cm = 1.0  # capacitance in uF/cm^2
    chi = 1400.0  # surface to volume area in cm^{-1}
    dtcmchi = dt / (chi * Cm)

    sigma_l = 4.75
    sigma_t = 0.8

    stim_value = 1.2

    print("Computing covariance matrix")
    n_kl = 16
    l_kl = 0.1  # 0.1 or 0.5 or 1.0 cm
    sigma_kl = 0.5  # 0.1 or 0.25 or 0.5 radians

    M, Q, lamb, phi = SetupKLFibers(mshfile, p, t, n_kl, l_kl, sigma_kl)

    # variaveis aleatorias normais N(0, 0.1) para n_i
    v = 1.0
    dist_kl = cp.J(cp.Normal(0, v))
    for i in range(n_kl - 1):
        dist_kl = cp.J(dist_kl, cp.Normal(0, v))

    pertubation = 1.0
    dist_par = cp.J(
        cp.Uniform(Cm * (1.0 - pertubation), Cm * (1.0 + pertubation)),
        cp.Uniform(chi * (1.0 - pertubation), chi * (1.0 + pertubation)),
        cp.Uniform(sigma_l * (1.0 - pertubation), sigma_l * (1.0 + pertubation)),
        cp.Uniform(sigma_t * (1.0 - pertubation), sigma_t * (1.0 + pertubation)),
        cp.Uniform(stim_value * (1.0 - pertubation), stim_value * (1.0 + pertubation))
    )

    # dist = cp.J(dist_kl, dist_par)
    dist = cp.J(dist_kl)
    nv = len(dist)
    
    print(f"Number of input parameters: {nv}")

    grau = 3
    nk = 2
    ns = int(nk * ((factorial(nv + grau)) / (factorial(nv) * factorial(grau))))

    # samples
    print(f"Number of samples: {ns}")
    samples = dist.sample(ns)
    print(np.shape(samples))

    print("Computing truncated KL expansion")
    Fbar = np.zeros(npts)
    FF = np.zeros((n_kl, npts))

    # saveVTKFib without pertubation
    print("Writing fiber files")
    fibNodes, fibCells = CreateFiber(p, t, Fbar)
    SaveVTKglyphsFibCells('fibers_kl_cells0.vtk', p, t, u[:, 0], fibCells, fibNodes)  # 0 means 'no perturbation' on fibers

    print("Monodomain KL\n\n")

    # KL
    evals = [Monodomain(p, t, M, dt, tt, samples, lamb, phi, i + 1, n_kl) for i in range(ns)]

    print(evals)

    f = open(f"{sigma_kl}{l_kl}evalsCV.txt", 'w')
    f.write(f"{evals}")
    f.close()

# end of program
