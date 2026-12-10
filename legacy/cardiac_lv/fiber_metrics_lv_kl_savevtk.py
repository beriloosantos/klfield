import dolfin as df
from dolfin import *
import pulse
import ldrb
import sys
import numpy as np
import math
import scipy.sparse.linalg as spla
import sys
from scipy.spatial import distance
from scipy import sparse
from math import cos, sin, pi, exp, factorial, sqrt, sinh, cosh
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

#mesh.coordinates()[:, 1], mesh.coordinates()[:, 2] = mesh.coordinates()[:, 2], mesh.coordinates()[:, 1]
#print( 0.033+mesh.coordinates()[:, 1].min() , mesh.coordinates()[:, 1].max() )
#sys.exit(0)

a1 = 0.02 + 0.013   ; c1 = 0.06 + 0.01  # m (principal axes for big)     # epi
a2 = 0.02           ; c2 = 0.06         # m (principal axes for small)   # endo

# -----------------------------------------------------------------------------

class Epicardium(SubDomain): 			
	def inside(self, x, on_boundry):
		return on_boundry

class Endocardium(SubDomain): 			
	def inside(self, x, on_boundry):
		return (x[0]*x[0]+x[2]*x[2] < (a2*a2)*(1.0-(x[1]*x[1])/(c2*c2)) + 1e-7) and on_boundry

class Base(SubDomain): 		
	def inside(self, x, on_boundry):
		return (x[1] > -1e-7) and on_boundry

def Make_SubDomains(mesh):
    #mf = FacetFunction("size_t", mesh)
    markers = {'base': 10, 'lv': 30, 'epi': 40}        
    mf = MeshFunction("size_t", mesh, mesh.topology().dim()-1)
    mf.set_all(0)
    Epicardium().mark(mf, 40)       # Outside
    Endocardium().mark(mf, 30)      # Inside
    Base().mark(mf,10)              # Base
    #plot(mf,interactive=True)
    for facet in facets(mesh):
        mesh.domains().set_marker((facet.index(), mf[facet]), 2)
        #if(mf[facet] == 10):
            #print("base")
        #elif(mf[facet] == 30):
            #print("endo")
            #sys.exit(0)
        #elif(mf[facet] == 40):
            #print("epi")            
            #sys.exit(0)
        #print(facet,mf[facet],facet.index())

    return mf, markers

# -----------------------------------------------------------------------------

def calc_ha(fiber,npts):

    #aux_f  = aux_f.reshape((npoints,3))
    #aux_ec = aux_ec.reshape((npoints,3))

    aux_ha = np.zeros(npts)

    # calc HA
    for i in range(npts):    
  
        ha_scalar = np.arcsin(-fiber[i,0]) * 180 / np.pi

        # armazena HA
        aux_ha[i] = ha_scalar
        #aux_ha[i] = HAA       

    return aux_ha


def calc_MDI(mesh, f_array):

    Tmatrix = []
    MDI_matrix = np.zeros(nelems)
    centroid = []

    # loop nos elementos
    for cell0 in cells(mesh):
        cid_0 = cell0.index()

        cent = Cell(mesh, cell0.index()).midpoint()
        centroid.append(cent)

    for cell0 in cells(mesh):
        # CALCULO DO MDI E HA -----------------------------------------------------------------
        # descobre o id dos elementos vizinhos

        cid_0 = cell0.index()
        
        if cid_0 % 200 == 0:
            print("MDI - ELEMENTO",cell0.index())

        # vizinhos do elemento
        viz = []

        x0, y0, z0 = centroid[cid_0].x(), centroid[cid_0].y(), centroid[cid_0].z()
        v0 = np.array((x0, y0, z0))
        
        for cell1 in cells(mesh):
            cid_1 = cell1.index()
            # print("  ", cell1.index(), cell1.entities(0))

            #v0 = (centroid[cid_0].x(), centroid[cid_0].y(), centroid[cid_0].z())
            v1 = centroid[cid_1].x(), centroid[cid_1].y(), centroid[cid_1].z()

            #x0, y0, z0 = centroid[cid_0].x(), centroid[cid_0].y(), centroid[cid_0].z()
            x1, y1, z1 = centroid[cid_1].x(), centroid[cid_1].y(), centroid[cid_1].z()
            v1 = np.array((x1, y1, z1))

            distancia = np.linalg.norm(v0 - v1)
        
            if(distancia <= raio):
                viz.append( cid_1 )

        # calc MDI
        n = 0 
        T = np.zeros((3, 3))
        for k in viz:
            ei = f_array[k, :]
            T += np.outer(ei, ei)
            n += 1
        T = T/n
        Tmatrix.append(T)
        # print(f"--------- T= {T}")

        # autovalores e autovetores de T (scatter matrix)
        Teigval, Teigvec = spla.eigs(T, k=3, which="LR")
        Teigval = Teigval.real
        Teigvec = Teigvec.real
        t1 = Teigval[0]
        t2 = Teigval[1]
        t3 = Teigval[2]
        tbar = np.mean(Teigval)
        MDI0 = sqrt((t1 - tbar) ** 2 + (t2 - tbar) ** 2 + (t3 - tbar) ** 2) / (sqrt(6) * tbar)
        
        MDI_matrix[cid_0] = MDI0

    return MDI_matrix


# -----------------------------------------------------------------------------

def CovarianceMatrix(p, sigma_kl, l_kl):

    npts = np.shape(p)[1]
    arq_cov_mat = f"{sigma_kl}_{l_kl}_{npts}_cov.mat"
    
    # load or compute matrix
    if (path.isfile(arq_cov_mat)):

       print("Covariance matrix exists, loading from file...")
       Q = np.loadtxt(arq_cov_mat)

    else:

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

def CreateFiber(npts, ntri, FF, f_array):
    # loop nos elementos

    fibers = np.zeros((npts, 3))

    for point0 in vertices(mesh):
  
        pid_0 = point0.index()

        fx = f_array[pid_0, 0] + FF[pid_0]
        fy = f_array[pid_0, 1] + FF[pid_0]
        fz = f_array[pid_0, 2] + FF[pid_0]

        norma = sqrt(fx ** 2 + fy ** 2 + fz ** 2)
        
        fx = fx / norma
        fy = fy / norma
        fz = fz / norma
        
        fibers[pid_0, 0] = fx
        fibers[pid_0, 1] = fy
        fibers[pid_0, 2] = fz

        f_array[pid_0] = fibers[pid_0]

    return f_array

# -----------------------------------------------------------------------------

def GenerateKLFibers(theta, n_kl, npts, lamb, phi):
    F = np.zeros(npts)
    # Fbar[:] = np.zeros(npts) # nao faz diferenca na soma
    print(np.shape(phi))
    # print("lambda",lamb)
    # print("theta",theta)
    for i in range(n_kl):
        F[:] = F[:] + theta[i] * sqrt(lamb[i]) * phi[:, i]

    return F

# -----------------------------------------------------------------------------

def ExecuteKL(f_array, npoints, nelems, theta, cont, n_kl, lamb, phi):

    print("Computing truncated KL expansion")

    FF = GenerateKLFibers(theta[:, cont - 1], n_kl, npoints, lamb, phi)
    
    #for i in range(npoints):
    #    print(FF[i])

    print("Writing fiber files")
    new_f_array_points = CreateFiber(npoints, nelems, FF, f_array)
    
    print(type(new_f_array_points))
    print(np.shape(new_f_array_points))

    # converter para os elementos
    VV = VectorFunctionSpace(mesh, "Lagrange", 1)
    ftemp = Function(VV)
    ftemp.vector().set_local( new_f_array_points.flatten() )

    f_array_cells = project(ftemp, VectorFunctionSpace(mesh, "DG", 0))
    new_f_array_cells = f_array_cells.vector().get_local()
    new_f_array_cells = new_f_array_cells.reshape((nelems,3))

    return new_f_array_cells

# -----------------------------------------------------------------------------

def estimate_focal_point(mesh):
    r"""Compute the focal point based on approximating the
    endocardial surfaces as a ellipsoidal cap.
    .. math::
           focal = \sqrt{ l^2 - s^2}
    Arguments
    ---------
    mesh: `dolfin.mesh`
        The mesh
    Returns
    -------
    focal_point: float
        The focal point
    """

    max_coord = np.max(mesh.coordinates(), 0)
    min_coord = np.min(mesh.coordinates(), 0)

    axis = np.abs(max_coord - min_coord)
    long_axis = np.max(axis)
    short_axis = np.min(axis)

    focal = np.sqrt(long_axis ** 2 - short_axis ** 2)

    return focal

# -----------------------------------------------------------------------------

if __name__ == "__main__":

    ###
    ### Cria Geometria e malha
    ###

    # comm = ldrb.utils.mpi_comm_world()

    # Here we just create a lv mesh. Here you can use yor own mesh instead.
    #geometry = ldrb.create_lv_mesh()

    # default
    #create_lv_mesh(N=13, a_endo=1.5, b_endo=0.5, c_endo=0.5, 
    #                     a_epi=2.0, b_epi=1.0, c_epi=1.0,
    #                     center=(0.0, 0.0, 0.0), base_x=0.0, markers=None)

    # Make fiber field
    #fiber_params = df.Parameters("Fibers")
    #fiber_params.add("fiber_space", "CG_1")
    #fiber_params.add("include_sheets", False)
    #fiber_params.add("fiber_angle_epi", -60)
    #fiber_params.add("fiber_angle_endo", 60)

    #pulse.geometry_utils.generate_fibers(geometry.mesh, fiber_params)

    # The mesh
    #mesh = geometry.mesh
    # The facet function (function with marking for the boundaries)
    #ffun = geometry.ffun
    # A dictionary with keys and values for the markers
    #markers = geometry.markers

    # -----------------------------------------------------------------------------

    ###
    ### Carrega malha do arquivo
    ###

    mesh = Mesh('LV_mesh.xml')
    
    # -----------------------------------------------------------------------------

    # mesh = refine(mesh)
    # FLAGS -----------------------------------------------------------------------
    
    flag_run_kl = True  # Roda ou nao o KL?
    calculate_MDI0 = True # Calula o MDI na amostra sem perturbacao?

    # -----------------------------------------------------------------------------

    # Mark domain and boundaries
    domains = MeshFunction("size_t", mesh, mesh.topology().dim())
    domains.set_all(0)
    boundaries, markers = Make_SubDomains(mesh)    

    # Define new measures associated with the
    # interior domains and exterior boundaries
    dx = Measure("dx", domain=mesh, subdomain_data=domains)
    ds = Measure("ds", domain=mesh, subdomain_data=boundaries)

    # Normais 
    n_mesh = FacetNormal(mesh)

    hmax = mesh.hmax()
    raio = hmax

    # -----------------------------------------------------------------------------

    # Rotacao e translacao para alinhar o eixo longitudinal com x
    mesh.rotate(-90, 2)  
    mesh.translate(Point(-0.023839532867441338, 0.02384394778136975, 0))

    # -----------------------------------------------------------------------------
    
    # Gera fibras

    #markers = None
    #ffun = None 
    ffun = boundaries

    # Decide on the angles you want to use
    angles = dict(alpha_endo_lv=60,  # Fiber angle on the endocardium
                alpha_epi_lv=-60,  # Fiber angle on the epicardium
                beta_endo_lv=0,    # Sheet angle on the endocardium
                beta_epi_lv=0)     # Sheet angle on the epicardium


    # Choose space for the fiber fields  
    fiber_space = "CG_1"     

    # Compute the microstructure
    fiber, sheet, sheet_normal = ldrb.dolfin_ldrb(
        mesh=mesh, fiber_space=fiber_space, ffun=ffun, markers=markers, log_level=10, **angles
    )

    # Store files using a built in xdmf viewer that also works for functions
    # defined in quadrature spaces
    #ldrb.fiber_to_xdmf(fiber, 'fiber_output_file')

    # Calcula base local (circunferencial, radial, longitudinal)
    foc = estimate_focal_point(mesh)    
    e_c, e_r, e_l = pulse.geometry_utils.make_crl_basis(mesh, foc)

    print("saving results")

    #output files and options 
    fileO = XDMFFile(mesh.mpi_comm(), f"outputs/out_lv_ldrb_{raio}.xdmf")
    fileO.parameters['rewrite_function_mesh']= False
    fileO.parameters["functions_share_mesh"] = True
    fileO.parameters["flush_output"] = True

    e_c.rename("e_c","e_c")
    e_r.rename("e_r","e_r")
    e_l.rename("e_l","e_l")
    fiber.rename("fiber","f")
    sheet.rename("sheet","s")
    sheet_normal.rename("sheet_normal","n")

    fileO.write(e_c,0)
    fileO.write(e_r,0)
    fileO.write(e_l,0)
    fileO.write(fiber,0)
    fileO.write(sheet,0)
    fileO.write(sheet_normal,0)

    # -----------------------------------------------------------------------------

    tet_inds = [cell.index() for cell in cells(mesh)]
    facet_inds = [facet.index() for facet in facets(mesh)]
    point_inds = [vert.index() for vert in vertices(mesh)]

    nelems = len(tet_inds)
    npoints = len(point_inds)

    # cria f_array nos pontos
    f_array_points = fiber.vector().get_local()
    f_array_points = f_array_points.reshape((npoints,3))

    # transform fiber from Nodes to Elements (projecao de CG1 para DG0)
    #ee_c = project(e_c, VectorFunctionSpace(mesh, "DG", 0) )
    fe = project(fiber, VectorFunctionSpace(mesh, "DG", 0) )
    se = project(sheet, VectorFunctionSpace(mesh, "DG", 0) )
    ne = project(sheet_normal, VectorFunctionSpace(mesh, "DG", 0) )
    
    # extrai array de tamanho = (Nelems * 3 )
    f_array = fe.vector().get_local()
    s_array = se.vector().get_local()
    n_array = ne.vector().get_local()

    # reshape para matriz de tamanho = (Nelems, 3)
    f_array = f_array.reshape((nelems,3))
    s_array = s_array.reshape((nelems,3))
    n_array = n_array.reshape((nelems,3))

    # cria matriz de array do vetor e_c da base local (circunferencial)
    #vec_e_c = ee_c.vector().get_local()
    #vec_e_c = vec_e_c.reshape((nelems,3))

    # Arrays auxiliares para manipular as fibras e ec (definidos nos Nodes)
    aux_f  = fiber.vector().get_local()        
    aux_ec = e_c.vector().get_local()

    aux_f  = aux_f.reshape((npoints,3))
    aux_ec = aux_ec.reshape((npoints,3))

    aux_ha = np.zeros(npoints)

    """
    # calc HA
    for i in range(npoints):    
        #print('norma f',np.linalg.norm( aux_f[i,:] ))
        #print('norma ec', np.linalg.norm( aux_ec[i,:] ))

        # nao esta em uso
        dot_fec = np.dot(aux_f[i,:] , aux_ec[i,:])       
        HAA = math.acos( dot_fec )
        HAA = HAA * (180.0/math.pi) 

        # OK funcionando    
        ha_scalar = np.arcsin(-aux_f[i,0]) * 180 / np.pi

        # armazena HA
        aux_ha[i] = ha_scalar
        #aux_ha[i] = HAA       
    """

    # USANDO A FUNCAO
    aux_ha = calc_ha(aux_f, npoints)

    # CG1 -> nodes
    # DG0 -> elementos

    # armazena ha
    Vha = FunctionSpace(mesh, "CG", 1)
    ha1 = Function(Vha)
    ha1.vector().set_local(aux_ha)
    ha1.rename("ha_new", "ha_new")        
    fileO.write(ha1,0)
    
    # verifica se estao normalizados: ok
    # normaliza os vetores para garantir (CG1 para DG0 perde um pouco)    
    for i in range(nelems):
        f = f_array[i,:]
        s = s_array[i,:]
        n = n_array[i,:]
        # f = np.array((1,0,0))

        fnorm = np.linalg.norm(f)
        snorm = np.linalg.norm(s)
        nnorm = np.linalg.norm(n)
        #f_array[i,:] = f_array[i,:] / fnorm
        f_array[i,:] = f / fnorm
        s_array[i,:] = s_array[i,:] / snorm
        n_array[i,:] = n_array[i,:] / nnorm
        #print(np.linalg.norm(f),np.linalg.norm(s),np.linalg.norm(n))

    fe.vector().set_local(f_array.flatten())

    if flag_run_kl:

        # ---------------------------------------------------------------------------------------------
        # APPLY KL DISTURBANCE IN F_ARRAY

        # Extract Mass and Sttifness Matrix
        V = FunctionSpace(mesh, 'Lagrange', 1)

        p = V.tabulate_dof_coordinates()
        p = p.transpose()    

        # Laplace term
        u = TrialFunction(V)
        v = TestFunction(V)
        a_K = inner(nabla_grad(u), nabla_grad(v))*dx

        # "Mass matrix" term
        a_M = u*v*dx

        M = assemble(a_M)
        K = assemble(a_K)

        print("Computing covariance matrix")
        n_kl = 16
        l_kl = 0.5  # 0.1 or 0.5 or 1.0 cm
        sigma_kl = 0.25  # 0.1 or 0.25 or 0.5 radians

        print(f'Runnning case lkl={l_kl} sigmakl={sigma_kl}')

        # M, Q, lamb, phi = SetupKLFibers(mshfile, p, t, n_kl, l_kl, sigma_kl)
        print("Computing Covariance matrix")
        Q = CovarianceMatrix(p, sigma_kl, l_kl)

        # eigenvalue problem
        row,col,val = as_backend_type(M).mat().getValuesCSR()
        M_csr = sparse.csr_matrix((val,col,row))
        
        print("Solving eigenvalue problem")
        lamb, phi = KarhunenLoeve(M_csr, Q, n_kl)
        lamb, phi = lamb.real, phi.real

        print(np.shape(lamb))  # eigenvalues:  lamb (nkl)
        print(np.shape(phi))  # eigenvectors: phi (npts, nkl)

        lamb = np.sort(lamb)
        phi = phi[:, lamb.argsort()]

        lamb = np.flip(lamb)
        phi = np.flip(phi)

        # plt.plot(lamb, linewidth=5, color='blue')
        # plt.semilogy(lamb, linewidth=5, color='blue')
        # plt.xlabel("$n_{KL}$", fontsize=15)
        # plt.ylabel("Autovalores", fontsize=15)
        # plt.xticks(fontsize=12)
        # plt.yticks(fontsize=12)
        # plt.savefig(f"Autovalores lambda nkl={n_kl} semilogy.png")
        # plt.show()

        # lamb = 0
        # phi = 0

        # variaveis aleatorias normais N(0, 0.1) para n_i
        v = 1.0

        dist_kl = cp.J(cp.Normal(0, v))
        for i in range(n_kl - 1):
            dist_kl = cp.J(dist_kl, cp.Normal(0, v))

        dist = cp.J(dist_kl)
        nv = len(dist)

        print(f"Number of input parameters: {nv}")

        grau = 3
        nk = 2
        # ns = int(nk * ((factorial(nv + grau)) / (factorial(nv) * factorial(grau))))
        ns = 2

        # samples
        print(f"Number of samples: {ns}")
        samples = dist.sample(ns)
        print(np.shape(samples))

        #print(np.shape(f_array_points))
        
        disturbed_f_arrays = [ExecuteKL(f_array_points, npoints, nelems, samples, i+1, n_kl, lamb, phi) for i in range(ns)]
        disturbed_f_arrays = np.array(disturbed_f_arrays)

        # ---------------------------------------------------------------------------------------------
        # HELICAL ANGLE
        # cartesian_to_prolate_ellipsoidal
        # ---------------------------------------------------------------------------------------------
        # ---------------------------------------------------------------------------------------------
        # CALCULO DO MDI E HA PARA TODAS AS FIBRAS
        # ---------------------------------------------------------------------------------------------

        # CALCULO DO MDI SEM PERTUBAÇÃO ---------------------------------------------------------------

        if calculate_MDI0:

            print("caso SEM perturbacao ------------------------")

            MDI_matrix0 = calc_MDI(mesh, f_array)
            
            Vmdi0 = FunctionSpace(mesh, "DG", 0)
            mdie0 = Function(Vmdi0)
            mdie0.vector().set_local(MDI_matrix0)

            mdie0.rename("mdi_cells_0","mdi")
            fileO.write(mdie0,0)

        # CALCULO DO MDI E HA COM PERTUBAÇÃO ---------------------------------------------------------------

        print("perturbacao")

        for n_array in range(ns):

            print(f"SAMPLE {n_array+1} -------------------------")

            fibers_array = disturbed_f_arrays[n_array, :, :]

            MDI_matrix = calc_MDI(mesh, fibers_array)

            Vmdi = FunctionSpace(mesh, "DG", 0)
            mdie = Function(Vmdi)
            mdie.vector().set_local(MDI_matrix)

            ## calc_ha <<<< aqui

            ha_n = np.zeros(nelems)
            ha_n = calc_ha(fibers_array, nelems)
            
            Vha = FunctionSpace(mesh, "DG", 0)
            han = Function(Vha)
            han.vector().set_local(ha_n)

            #ne = project(sheet_normal, VectorFunctionSpace(mesh, "DG", 0) )
            
            print("num nodes: ", npoints)
            print("num elems: ", nelems)
            print(f_array, np.shape(f_array))

            # fibers_array (nelems,3)

            # Vfa = FunctionSpace(mesh, "DG", 0)
            # fnew = Function(Vfa)
            # fnew.vector().set_local(fibers_array)
            # fnew.rename("ha_new", "ha_new")        

            #fe = project(fiber, VectorFunctionSpace(mesh, "DG", 0) )
        
            fe.rename("fiber_cells","fe")
            #fibers_array.rename(f"fibers_array_{n_array}", f"fe_{n_array}")
            #se.rename("sheet_cells","fe")
            #ne.rename("sheet_normal_cells","fe")
            mdie.rename(f"mdi_cells_{n_array+1}","mdi")
            han.rename(f"ha_{n_array+1}", "han")        

            # fileO.write(fnew,0)
            #fileO.write(fibers_array,0)
            #fileO.write(se,0)
            #fileO.write(ne,0)
            fileO.write(mdie,0)
            fileO.write(ha1,0)
            fileO.write(han,0)

mesh_file = File(f"mesh_{l_kl}_{sigma_kl}.xml")
mesh_file << mesh

            # -----------------------------------------------------------------------------
