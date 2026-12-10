import numpy as np
import chaospy as cp
import scipy.sparse.linalg as spla
from scipy import sparse
from os import path
from math import pi, exp, sqrt
from tools import normalize_vectors
from scipy.spatial import distance
from tqdm import tqdm
from tqdm import tqdm_gui
from dolfin import *
import matplotlib.pyplot as plt
import sys
import scienceplots
plt.style.use(['science', 'notebook', 'no-latex', 'std-colors'])
plt.rcParams['font.family'] = 'Times New Roman'

# -----------------------------------------------------------------------------

def CovarianceMatrix(p, sigma_kl, l_kl):
    npts = np.shape(p)[1]
    arq_cov_mat = f"{sigma_kl}_{l_kl}_{npts}_cov.mat"
    # load or compute matrix
    if (path.isfile(arq_cov_mat)):
        # load covariance matrix
        print("Covariance matrix exists, loading from file...")
        Q = np.loadtxt(arq_cov_mat)
    else:
        # computing covariance matrix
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

    # plot covariance matrix
    plt.figure()
    plt.imshow(Q, cmap='jet', origin='lower')
    plt.colorbar()
    plt.savefig('figs_ENMC/'+'fig_cov_mat.png',dpi=300)

    return sparse.csr_matrix(Q)

# -----------------------------------------------------------------------------

def SolveGenEigenvalueProb(Mass, Q, n_kl):
    """
    Solve the generalized eigenvalue problem:
        T phi_k = lambda_k M phi_k
    Eqs. (15), (16) and (17) from Rodriguez-Cantano (2018) IJNMBE
    Output:
    - eigenvalues:  lamb (nkl)
    - eigenvectors: phi (npts, nkl)  
    """
    # mount and solve gen eigenvalue problem
    auxm = np.dot(Q, Mass)
    Tmat = np.dot(np.transpose(Mass), auxm)
    lamb, phi = spla.eigs(Tmat, M=Mass, k=n_kl, which="LR")
    lamb, phi = lamb.real, phi.real

    #print(np.shape(lamb))    
    #print(np.shape(phi))  



    return lamb, phi

# -----------------------------------------------------------------------------
"""
def GenerateKLFibers(lamb, phi, theta):
    #Evaluate/compute the KL terms 
    #Eq. (13)
    nkl = len(lamb)
    npts = len(phi)
    print(nkl,npts)
    sys.exit(0)
    FKL = np.zeros(npts)
    for i in range(n_kl):
        FKL[:] = FKL[:] + theta[i] * sqrt(lamb[i]) * phi[:,i]
    return FKL
"""
# -----------------------------------------------------------------------------

def ComputeKL(mesh, npoints, n_kl, l_kl, sigma_kl):
    #n_kl = 16
    #l_kl = 0.5  # 0.1 or 0.5 or 1.0 cm
    #sigma_kl = 0.25  

    print(f'KL Expansion: nkl={n_kl} lkl={l_kl} sigmakl={sigma_kl}')

    V = FunctionSpace(mesh, 'Lagrange', 1)
    p = V.tabulate_dof_coordinates()
    print(np.shape(p))
    p = p.transpose()    
    print(np.shape(p))

    # print(p)
    # np.savetxt('my_points_test.txt', p)
    # sys.exit(0)

    # Laplace term
    u = TrialFunction(V)
    v = TestFunction(V)
    a_K = inner(nabla_grad(u), nabla_grad(v))*dx
    # "Mass matrix" term
    a_M = u*v*dx
    # Compute matrices
    M = assemble(a_M)
    K = assemble(a_K)
        
    # M, Q, lamb, phi = SetupKLFibers(mshfile, p, t, n_kl, l_kl, sigma_kl)
    print("Computing Covariance matrix")
    Q = CovarianceMatrix(p, sigma_kl, l_kl)

    # Solve eigenvalue problem
    row,col,val = as_backend_type(M).mat().getValuesCSR()
    M_csr = sparse.csr_matrix((val,col,row))
    
    np.savetxt("mass_mat.txt", M_csr)

    sys.exit(0)
    
    print("Solving eigenvalue problem")
    lamb, phi = SolveGenEigenvalueProb(M_csr, Q, n_kl)
    #lamb, phi = SolveGenEigenvalueProb(M_csr, Q, 128)

    print(np.shape(lamb), np.shape(phi))
    # plot_energy_eigenvalues(npoints, M_csr, Q, l_kl, n_kl, lamb, phi)
    # np.savetxt(f"figs_ENMC/eigenvalues_{n_kl}_{l_kl}.txt", lamb)

    return lamb, phi

# -----------------------------------------------------------------------------

def EvaluateKL(mesh, p_array, eta, n_kl, lamb, phi):
    """
    Evaluates the KL expansion at a given sample (eta)
    Eq.(13): F_{KL} = F_bar + \sum_k eta_k sqrt(lamb_k) phi_k    
    Eq.(10): f = F_{LDRB} + F_{KL}
    where
    - F_bar    -> is zero (without loss of generality)
    - F_{LDRB} -> is the baseline fireld (reference)
    - F_{KL}   -> is the "random perturbation"

    Input: f_array (f_LRDB) 
    Computes: FKL via (eq.13) and then creates a new perturbed field (eq.10)
    Output: new output array f
    """
    #print("Evaluating truncated KL expansion")
    nelems = mesh.num_cells()
    npoints = mesh.num_vertices()

    # converter para os elementos
    VCG1 = FunctionSpace(mesh, "Lagrange", 1)    
    VDG0 = FunctionSpace(mesh, "DG", 0)

    # evaluate expansion on the sample theta (eq. 13)
    PKL = np.zeros(npoints)
    for k in range(n_kl):
        term = eta[k] * sqrt(lamb[k]) * phi[:,k]
        mod = phi[:,k]
        PKL[:] = PKL[:] + term
        # save mode
        #sys.exit(0)
        # TO-DO: talvez tenha que projetar para Elemento e plotar
        modf = Function(VCG1)
        modf.vector().set_local( mod )
        modf_cells = project(modf, VDG0)
        modf_cells_array = modf_cells.vector().get_local()

        # if(k%100==0):
        # plt.figure()
        # plt.imshow(modf_cells_array.reshape((15,55)), cmap='jet') #, origin='lower')
        # plt.colorbar()
        # plt.savefig('figs_ENMC/'+f'fig_mod_flut_{n_kl}_{k}.png',dpi=300)

    # sum pertubation to the field (eq. 10)
    pnew = p_array + PKL

    ptemp = Function(VCG1)
    ptemp.vector().set_local( pnew )
    pnew_cells = project(ptemp, VDG0)
    pnew_cells_array = pnew_cells.vector().get_local()

    #print("KL",p_array)
    #print("KL",pnew_cells_array)

    return pnew_cells, pnew_cells_array


# -----------------------------------------------------------------------------

def plot_energy_eigenvalues(npoints, M_csr, Q, l_kl, n_kl, lamb, phi):
    nG = npoints
    lambG, phiG = SolveGenEigenvalueProb(M_csr, Q, nG)
    energy = []

    for i in range(len(lamb)):
        en = sum(lamb[:i])/sum(lambG)
        energy.append(en)

    np.savetxt(f"figs_ENMC/eigenvalues_energy_{n_kl}_{l_kl}_{nG}.txt", energy)

    plt.clf()
    plt.figure()
    plt.plot(energy)
    plt.xlabel("$k$")
    plt.ylabel("$\Sigma^k_{i=1} \lambda_i$/$\Sigma^n_{i=1} \lambda_i$")
    plt.title(f"Eigenvalues Energy n={nG}")
    plt.tight_layout()
    plt.savefig(f"figs_ENMC/fig_eigenvalues_energy_{n_kl}_{l_kl}_{nG}.png", dpi=300)


# -----------------------------------------------------------------------------

def plot_eigenvalues(lamb, phi, n_kl):
    """
    Plot n_kl eigenvalues (lamb)
    """

    plt.clf()
    plt.semilogy(lamb)
    plt.xlabel("$n_{KL}$")
    plt.ylabel("eigenvalues")
    plt.tight_layout()
    plt.savefig('figs/'+f"fig_eigenvalues_semilogy_{n_kl}.png", dpi=300)

    plt.clf()
    plt.plot(lamb)
    plt.xlabel("$n_{KL}$")
    plt.ylabel("eigenvalues")
    plt.tight_layout()
    plt.savefig('figs/'+f"fig_eigenvalues_{n_kl}.png", dpi=300)


def plot_eigenvalues_comparison():

    plt.clf()
    for l_kl in [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        energy = np.loadtxt(f"figs_ENMC/eigenvalues_energy_50_{l_kl}_824.txt")
        plt.plot(energy, label=l_kl)
    plt.legend(loc='best', fontsize=15, framealpha=0.6, frameon=True)
    plt.grid()
    plt.xlabel("Dimensão", fontsize=20)
    plt.ylabel("Energia", fontsize=20)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.savefig(f"figs_ENMC/fig_eigenvalues_energy_comparison.png", dpi=300)
    plt.savefig(f"figs_ENMC/fig_eigenvalues_energy_comparison.pdf", dpi=300)

    plt.clf()
    for l_kl in [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        lamb = np.loadtxt(f"figs_ENMC/eigenvalues_50_{l_kl}.txt")
        plt.semilogy(lamb, label=l_kl)
    plt.legend(loc='best')
    plt.xlabel("$n_{KL}$")
    plt.ylabel("eigenvalues")
    plt.savefig(f'figs_ENMC/fig_eigenvalues_semilogy_comparison.png', dpi=300)

    plt.clf()
    for l_kl in [0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
        lamb = np.loadtxt(f"figs_ENMC/eigenvalues_50_{l_kl}.txt")
        plt.plot(lamb, label=l_kl)
    plt.legend(loc='best')
    plt.xlabel("$n_{KL}$")
    plt.ylabel("eigenvalues")
    plt.savefig(f'figs_ENMC/fig_eigenvalues_comparison.png', dpi=300)
