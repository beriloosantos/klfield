"""
In this demo we will show how you can generate fibers using the ldrb algorithm
on a LV mesh. In order to run this demo you also need to install mshr if
you haven't already.
To run the demo in serial do

.. code::

    python demo_lv.py

If you want to run the demo in parallel you should first comment out the lines
that don't work in serial. Say you want to run on 4 cpu's, you run the command:

======================================================================================
3. melhorar o calculo do MDI para pegar os VIZINHOS dentro de um raio de algum tamanho
4. fazer um caso de referencia (NORMAL)
5. fazer um caso perturbado (com KL)
6. escrever um TCC =)
======================================================================================

.. code::

    mpirun -n 4 python demo_lv.py
"""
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

def CovarianceMatrix(p, sigma_kl, l_kl):

    arq_cov_mat = f"{sigma_kl}_{l_kl}_cov.mat"

    # load or compute matrix
    if (path.isfile(arq_cov_mat)):

       print("Covariance matrix exists, loading from file...")
       Q = np.loadtxt(arq_cov_mat)

    else:

        npts = np.shape(p)[1]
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


if __name__ == "__main__":

    # comm = ldrb.utils.mpi_comm_world()

    # Here we just create a lv mesh. Here you can use yor own mesh instead.
    geometry = ldrb.create_lv_mesh()

    # Make fiber field
    fiber_params = df.Parameters("Fibers")
    fiber_params.add("fiber_space", "CG_1")
    # fiber_params.add("fiber_space", "Quadrature_4")
    fiber_params.add("include_sheets", False)
    fiber_params.add("fiber_angle_epi", -60)
    fiber_params.add("fiber_angle_endo", 60)

    pulse.geometry_utils.generate_fibers(geometry.mesh, fiber_params)

    # The mesh
    mesh = geometry.mesh
    mesh = Mesh('LV_mesh.xml')
    a1 = 0.02 + 0.013   ; c1 = 0.06 + 0.01  # m (principal axes for big)
    a2 = 0.02           ; c2 = 0.06         # m (principal axes for small)

    # -----------------------------------------------------------------------------

    # Marking boundaries 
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
        numbering = {"BASE": 10,"ENDO": 30,"EPI": 40 }
        mf = MeshFunction("size_t", mesh, mesh.topology().dim()-1)
        mf.set_all(0)
        Epicardium().mark(mf, 40)       # Outside
        Endocardium().mark(mf, 30)      # Inside
        Base().mark(mf,10)              # Base
        #plot(mf,interactive=True)
        for facet in facets(mesh):
            mesh.domains().set_marker((facet.index(), mf[facet]), 2)

        return mf, numbering

    # -----------------------------------------------------------------------------

    # mesh = refine(mesh)

    # -----------------------------------------------------------------------------

    # Define o contorno do dominio
    base = Base() 
    epi  = Epicardium()
    endo = Endocardium()

    # Mark domain and boundaries
    domains = MeshFunction("size_t", mesh, mesh.topology().dim())
    domains.set_all(0)
    boundaries, numbering = Make_SubDomains(mesh)

    # Define new measures associated with the
    # interior domains and exterior boundaries
    dx = Measure("dx", domain=mesh, subdomain_data=domains)
    ds = Measure("ds", domain=mesh, subdomain_data=boundaries)

    # Normais 
    n_mesh = FacetNormal(mesh)

    #print(mesh)
    #print(type(mesh))

    # The facet function (function with marking for the boundaries)
    # ffun = geometry.ffun
    # A dictionary with keys and values for the markers
    # markers = geometry.markers

    # Also if you want to to this demo in parallell you should create the mesh
    # in serial and save it to e.g xml
    # df.File('lv_mesh.xml') << mesh

    # And when you run the code in paralall you should load the mesh from the file.
    # mesh = df.Mesh("lv_mesh.xml")

    # Since the markers are the default markers and the facet function is
    # stored within the mesh itself, you can just set
    markers = None
    ffun = None


    # Decide on the angles you want to use
    angles = dict(
        alpha_endo_lv=60,  # Fiber angle on the endocardium
        alpha_epi_lv=-60,  # Fiber angle on the epicardium
        beta_endo_lv=0,  # Sheet angle on the endocardium
        beta_epi_lv=0,
    )  # Sheet angle on the epicardium

    # Choose space for the fiber fields
    # This is a string on the form {family}_{degree}
    # fiber_space = 'Quadrature_2'
    fiber_space = "Lagrange_1"

    # Compte the microstructure
    fiber, sheet, sheet_normal = ldrb.dolfin_ldrb(
        mesh=mesh, fiber_space=fiber_space, ffun=ffun, markers=markers, **angles
    )

    # fiber.rename('fiber', 'fibers')
    # sheet.rename('sheet', 'fibers')
    # sheet_normal.rename('sheet_normal', 'fibers')
    # import pulse.geometry_utils as utils


    # import numpy as np
    # focal = np.sqrt(1.5**2 - 0.5**2)
    # sfun = utils.mark_strain_regions(mesh, foc=focal)

    # df.File('sfun.pvd') << sfun


    # angles['alpha_endo_lv'] = 0
    # angles['alpha_epi_lv'] = 0
    # circ, _, _ = ldrb.dolfin_ldrb(mesh=mesh,
    #                               fiber_space=fiber_space,
    #                               ffun=ffun,
    #                               markers=markers,
    #                               **angles)
    # circ.rename("circumferential", "local_basis_function")
    # df.File('circ.pvd') << circ

    # angles['alpha_endo_lv'] = -90
    # angles['alpha_epi_lv'] = -90
    # lon, _, _ = ldrb.dolfin_ldrb(mesh=mesh,
    #                              fiber_space=fiber_space,
    #                              ffun=ffun,
    #                              markers=markers,
    #                              **angles)
    # df.File('long.pvd') << lon
    # lon.rename("longitudinal", "local_basis_function")


    # def cross(e1, e2):
    #     e3 = df.Function(e1.function_space())
    #     e1_arr = e1.vector().get_local().reshape((-1, 3))
    #     e2_arr = e2.vector().get_local().reshape((-1, 3))

    #     crosses = []
    #     for c1, c2 in zip(e1_arr, e2_arr):
    #         crosses.extend(np.cross(c1, c2.tolist()))

    #     e3.vector()[:] = np.array(crosses)[:]
    #     return e3


    # rad = cross(circ, lon)
    # df.File('rad.pvd') << rad
    # rad.rename("radial", "local_basis_function")

    # mapper = {'lv': 'ENDO', 'epi': 'EPI', 'rv': 'ENDO_RV', 'base': 'BASE'}
    # m = {mapper[k]: (v, 2) for k, v in markers.items()}

    # utils.save_geometry_to_h5(mesh, 'ellipsoid.h5', markers=m,
    #                           fields=[fiber, sheet, sheet_normal],
    #                           local_basis=[circ, rad, lon])


    print("saving results")

    #hmax = MaxCellEdgeLength(mesh)
    hmax = mesh.hmax()
    raio = hmax

    #output files and options 
    fileO = XDMFFile(mesh.mpi_comm(), f"outputs/out_lv_ldrb_{raio}.xdmf")
    fileO.parameters['rewrite_function_mesh']= False
    fileO.parameters["functions_share_mesh"] = True
    fileO.parameters["flush_output"] = True

    """
    # from IPython import embed; embed()
    # exit()
    # Store the results
    df.File("lv_fiber.xml") << fiber
    df.File("lv_sheet.xml") << sheet
    df.File("lv_sheet_normal.xml") << sheet_normal

    # If you run in paralell you should skip the visualization step and do that in
    # serial in stead. In that case you can read the the functions from the xml
    # Using the following code
    V = ldrb.space_from_string(fiber_space, mesh, dim=3)
    fiber = df.Function(V, "lv_fiber.xml")
    sheet = df.Function(V, "lv_sheet.xml")
    sheet_normal = df.Function(V, "lv_sheet_normal.xml")
    """

    # Store files in XDMF to be visualized in Paraview
    # (These function are not tested in paralell)
    #ldrb.fiber_to_xdmf(fiber, "lv_fiber")
    #ldrb.fiber_to_xdmf(sheet, "lv_sheet")
    #ldrb.fiber_to_xdmf(sheet_normal, "lv_sheet_normal")

    """
    df.File("lv_fiber.pvd") << fiber
    df.File("lv_sheet.pvd") << sheet
    df.File("lv_sheet_normal.pvd") << sheet_normal
    """

    fiber.rename("fiber","f")
    sheet.rename("sheet","s")
    sheet_normal.rename("sheet_normal","n")

    fileO.write(fiber,0)
    fileO.write(sheet,0)
    fileO.write(sheet_normal,0)

    # -----------------------------------------------------------------------------

    #omega = df.BoxMesh(-1, -1, -1, 1, 1, 1, 20, 20, 20)
    #omega.init()
    #omega = mesh
    print("\n\n\nTESTS\n\n\n")

    tet_inds = [cell.index() for cell in cells(mesh)]
    facet_inds = [facet.index() for facet in facets(mesh)]
    point_inds = [vert.index() for vert in vertices(mesh)]

    nelems = len(tet_inds)
    npoints = len(point_inds)

    # cria f_array nos pontos
    f_array_points = fiber.vector().get_local()
    f_array_points = f_array_points.reshape((npoints,3))

    # transform fiber from Nodes to Elements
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
    l_kl = 0.1  # 0.1 or 0.5 or 1.0 cm
    sigma_kl = 0.1  # 0.1 or 0.25 or 0.5 radians

    print(f'RUNNING CASE lkl={l_kl} sigmakl={sigma_kl}')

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
    v = 10.0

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
    # CALCULO DO MDI PARA TODAS AS FIBRAS
    # ---------------------------------------------------------------------------------------------

    # CALCULO DO MDI SEM PERTUBAÇÃO ---------------------------------------------------------------

    calculate_MDI0 = True

    if calculate_MDI0:

        Tmatrix0 = []
        MDI_matrix0 = np.zeros(nelems)
        centroid = []

        # loop nos elementos
        for cell0 in cells(mesh):
            cid_0 = cell0.index()

            cent = Cell(mesh, cell0.index()).midpoint()
            centroid.append(cent)

        for cell0 in cells(mesh):
            # CALCULO DO MDI --------------------------------------------------------------------------
            # descobre o id dos elementos vizinhos

            cid_0 = cell0.index()
            
            if cid_0 % 1000 == 0:
                print("MDI 0 - ELEMENTO",cell0.index())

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
            Tmatrix0.append(T)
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
            
            MDI_matrix0[cid_0] = MDI0


        Vmdi0 = FunctionSpace(mesh, "DG", 0)
        mdie0 = Function(Vmdi0)
        mdie0.vector().set_local(MDI_matrix0)

        mdie0.rename("mdi_cells_0","mdi")
        fileO.write(mdie0,0)


    # CALCULO DO MDI COM PERTUBAÇÃO ---------------------------------------------------------------

    for n_array in range(ns):

        fibers_array = disturbed_f_arrays[n_array, :, :]

        Tmatrix = []
        MDI_matrix = np.zeros(nelems)
        centroid = []

        # loop nos elementos
        for cell0 in cells(mesh):
            cid_0 = cell0.index()

            cent = Cell(mesh, cell0.index()).midpoint()
            centroid.append(cent)

        for cell0 in cells(mesh):
            # CALCULO DO MDI --------------------------------------------------------------------------
            # descobre o id dos elementos vizinhos

            cid_0 = cell0.index()
            
            if cid_0 % 1000 == 0:
                print(f"MDI {n_array+1} ELEMENTO",cell0.index())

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
                ei = fibers_array[k, :]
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
            MDI = sqrt((t1 - tbar) ** 2 + (t2 - tbar) ** 2 + (t3 - tbar) ** 2) / (sqrt(6) * tbar)
            
            MDI_matrix[cid_0] = MDI
                
                # print("MDI=", MDI)
            # print("MDI = ", MDI_matrix)

            # -----------------------------------------------------------------------------------------

        # f,s,n do elemento
        f = fibers_array[cid_0,:]
        #s = s_array[cid,:]
        #n = n_array[cid,:]
        #print( f, s, n )

        '''
        V = VectorFunctionSpace(mesh, "CG", 1)
        u = Function(V)
        #u.vector().set_local(MDI)
        # Vertex based data
        vertex_vector_values = np.zeros(mesh.num_vertices()*2)
        vertex_vector_values[::2] = mesh.coordinates().sum(1)
        vertex_vector_values[1::2] = 2-mesh.coordinates().sum(1)
        vertex_to_dof_map = V.dofmap().vertex_to_dof_map(mesh)

        u.vector().set_local(vertex_vector_values[vertex_to_dof_map])
        '''
        print(np.shape(MDI_matrix))

        Vmdi = FunctionSpace(mesh, "DG", 0)
        mdie = Function(Vmdi)
        mdie.vector().set_local(MDI_matrix)

        #ne = project(sheet_normal, VectorFunctionSpace(mesh, "DG", 0) )

        # extrai array de tamanho = (Nelems * 3 )
        #f_array = fe.vector().get_local()
        #s_array = se.vector().get_local()
        #n_array = ne.vector().get_local()
        #project(MDI_matrix,  )     

        print("num nodes: ", npoints)
        print("num elems: ", nelems)
        print(f_array, np.shape(f_array))

        #df.File("lv_fiber_at_cells.pvd") << fe
        #df.File("lv_sheet_at_cells.pvd") << se
        #df.File("lv_sheet_normal_at_cells.pvd") << ne
        #df.File("lv_MDI.pvd") << mdie

        fe.rename("fiber_cells","fe")
        #fibers_array.rename(f"fibers_array_{n_array}", f"fe_{n_array}")
        se.rename("sheet_cells","fe")
        ne.rename("sheet_normal_cells","fe")
        mdie.rename(f"mdi_cells_{n_array+1}","mdi")

        fileO.write(fe,0)
        #fileO.write(fibers_array,0)
        fileO.write(se,0)
        fileO.write(ne,0)
        fileO.write(mdie,0)

            # -----------------------------------------------------------------------------
