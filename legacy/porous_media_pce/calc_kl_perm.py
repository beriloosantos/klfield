import sys, os
import dolfin as df
import numpy as np
import chaospy as cp
import matplotlib as mpl
import matplotlib.pyplot as plt
from os import path
from dolfin import *
from kl import *
from tools import *
import argparse


# -----------------------------------------------------------------------------

def createmeshs(n_kl, l_kl, sigma_kl, ns, perm_arq):

    d2m2 = 9.869233e-13
    #n_kl = 200
    #n_kl = 16
    #l_kl = 0.5  # 0.1 or 0.5 or 1.0 cm
    #sigma_kl = 0.25  # 0.1 or 0.25 or 0.5 radians
    
    pt0 = Point(0.0,0.0)
    #pt1 = Point(1.00090, 1.0)
    pt1 = Point(3.67,1.0)

    mesh = RectangleMesh.create([pt0,pt1], [220,60], CellType.Type.quadrilateral)    
    #mesh = RectangleMesh.create([pt0,pt1], [60,60], CellType.Type.quadrilateral)

    #pt1 = Point(100.0,40.0)
    #pt1 = Point(25.0,0.40)
    #mesh = RectangleMesh.create([pt0,pt1], [100,40], CellType.Type.quadrilateral)
    #print(mesh)

    hdf = HDF5File(mesh.mpi_comm(), "output.h5", "w")
    hdf.write(mesh, "/mesh")

    elem_inds = [cell.index() for cell in cells(mesh)]
    facet_inds = [facet.index() for facet in facets(mesh)]
    point_inds = [vert.index() for vert in vertices(mesh)]
    nelems = len(elem_inds)
    npoints = len(point_inds)
    print('Number of elements:', nelems)
    print('Number of nodes:', npoints)

    # dados de perm
    d = np.loadtxt(perm_arq)
    # d2 = np.loadtxt("perm_spe10_2.prm")
    # d = np.ones(60*220)
    #d[int(40*100/2):] = 2

    # convert unit and transform to log10
    d = np.log10(d2m2 * d)

    plt.clf()
    plt.hist(d, bins=50, color='blue', alpha=0.5)
    plt.axvline(d.mean(), color='blue', linestyle='dashed', linewidth=1)
    plt.title('Permeability Histogram')
    plt.savefig('figs/'+f'hist_{perm_arq}.pdf', dpi=300)

    print(f'd mean: {np.mean(d)}, d std: {np.std(d)}')
    mu_field_in = np.mean(d)
    dp_field_in = np.std(d)

    # teste
    d = d.reshape((60,220))
    #d = d[:,:60]

    #d = np.ones((60,60))

    # permeability field
    perm = d.flatten()
    #perm = sum(d, [])
    # print(np.shape(d))
    # print(d)
    perm_at_points = np.zeros(npoints)

    V_CG1 = FunctionSpace(mesh, "CG", 1)
    V_DG0 = FunctionSpace(mesh, "DG", 0)
    V_VecDG0 = VectorFunctionSpace(mesh, "DG", 0)

    pp = Function(V_CG1)  # perm at nodes
    pe = Function(V_DG0)  # perm at cells

    pe.vector().set_local(perm)    
    pp = project(pe, V_CG1)
    perm_at_points = pp.vector().get_local()
    #p_array_points = p_array_points.reshape((npoints,2))
    print('Permeability field:', np.shape(d))
    print('Permeabilities:', perm_at_points)

    #output files and options 
    fileO = XDMFFile(mesh.mpi_comm(), f"output_new.xdmf")
    fileO.parameters['rewrite_function_mesh']= False
    fileO.parameters["functions_share_mesh"] = True
    fileO.parameters["flush_output"] = True
    fileO.write(pp,0)

    # ---------------------------------------------------------------------------------------------
    # Karhunen-Loeve Expansion
    # ---------------------------------------------------------------------------------------------

    lamb, phi = ComputeKL(mesh, 5*ns, n_kl, l_kl, sigma_kl) # 5ns -> gambiarra do Berilo
    # plot_eigenvalues(lamb, phi, n_kl)

    for i in range(n_kl):
        plt.figure()
        plt.imshow(phi[i], cmap='jet', origin='lower')
        plt.colorbar()
        plt.tight_layout()
        plt.show()
    sys.exit(0)

    # d1 mean: -11.556020110779055, d1 std: 0.44182149302666196 -> CoV ≃ 4%

    # variaveis aleatorias normais N(0, 0.1) para n_i
    print(f"KL Expansion: dist = N(0, {dp_field_in})")
    
    #v = 1.0 #0.5 * dp_field_in
    
    v = dp_field_in
    
    dist_kl = cp.J(cp.Normal(0, v))

    #dist_kl = cp.J(cp.Normal(0, 0.5*dp_field_in))
    
    for i in range(n_kl-1):
        dist_kl = cp.J(dist_kl, cp.Normal(0, v))
    dist = cp.J(dist_kl)

    print(dist)

    print(f"Number of input parameters: {n_kl}")

    # samples
    print(f"Number of samples: {ns}")
    samples = dist.sample(ns)
    print(np.shape(samples))
    np.savetxt(f"outputs/dists_kl_{l_kl}.txt", samples)

    # evaluate field on some samples
    disturbed_p = []
    disturbed_p_arrays = []

    for i in range(ns):
        # eval KL for sample i
        pnew, pnew_cells = EvaluateKL(mesh, perm_at_points, samples[:,i], n_kl, lamb, phi)
        # append to lists
        disturbed_p.append(pnew)
        disturbed_p_arrays.append(pnew_cells)
        
        #disturbed_p_arrays.append(abs(pnew_cells))
        
        # np.savetxt(f"permSPE_lkl_{l_kl}_{i}.prm", pnew_cells)
    disturbed_p_arrays = np.array(disturbed_p_arrays)


    #
    # plot perm fields
    #

    #perm = d.reshape((60,60))
    perm = d.copy() #220,60

    # print(perm)
    # print(np.shape(perm))
    print('plots')

    a = 'perm_000.png'
    plt.figure()
    plt.imshow(perm, cmap='jet', origin='lower', vmin=-14, vmax=-10)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig('figs/'+a, dpi=300)

    a = 'test_perm_000.png'
    plt.figure()
    plt.imshow(perm, cmap='jet', origin='lower')
    plt.colorbar()
    plt.tight_layout()
    plt.savefig('figs/'+a, dpi=300)

    # print(perm)
    # print(np.shape(perm))
    # print('plots')
    # a = 'test_perm_000.png'
    # plt.figure()
    # #plt.imshow(np.log10(d2m2 * perm), cmap='jet', origin='lower', vmin=-14, vmax=-10)
    # plt.imshow(perm, cmap='jet', origin='lower') #, vmin=-14, vmax=-10)
    # plt.colorbar()
    # plt.savefig('figs/'+a, dpi=300)

    err = []

    for i in range(ns):
        a = 'perm_%03d.png' % int(i+1)
        print(a)
        d = disturbed_p_arrays[i]
        #d = d[:,0]
        d = d.reshape((60,220))
        #d = d.reshape((60,60))
        #d = np.log10(d2m2 * d)
        plt.clf()
        plt.figure()
        plt.imshow(d, cmap='jet', origin='lower', vmin=-14, vmax=-10)
        plt.colorbar()
        plt.tight_layout()
        plt.savefig('figs/'+a, dpi=300)

        # a = 'log_perm_%03d.png' % int(i+1)
        # print(a)
        # d = disturbed_p_arrays[i]
        # #d = d[:,0]
        # d = d.reshape((60,220))
        # #d = d.reshape((60,60))
        # #d = np.log10(d2m2 * d)
        # plt.clf()
        # plt.figure()
        # plt.imshow(np.log10(d2m2 * d), cmap='jet', origin='lower',vmin=-14, vmax=-10)
        # plt.colorbar()
        # plt.savefig('figs/'+a, dpi=300)

        #dif = d - perm.reshape((60,60))
        dif = d - perm.reshape((60,220))

        plt.clf()
        plt.figure()
        plt.imshow(dif, cmap='jet', origin='lower')
        plt.title(f'Norma2: {np.linalg.norm(dif)}')
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(('figs/'+'dif_'+a), dpi=300)

        d = d.flatten()
        plt.clf()
        plt.hist(d, bins=50, color='blue', alpha=0.5)
        plt.axvline(d.mean(), color='blue', linestyle='dashed', linewidth=1)
        plt.title(f'Permeability Histogram - Sample {i+1}')
        plt.savefig('figs/'+f'hist_{perm_arq}_sample_{i+1}.png', dpi=300) # mudar para PDF

        dout = np.power(10,d) / d2m2
        np.savetxt('outputs/'+f'permSPE_lkl_{l_kl}_{i}.prm', dout.T)

    plt.clf()
    plt.figure()
    for i in range(ns):
        d = disturbed_p_arrays[i]
        #d = d.flatten()
        plt.hist(d, bins=50, alpha=0.5)
    plt.title(f'Permeability Histogram - Samples')
    plt.savefig('figs/'+f'hist_{perm_arq}_samples.pdf', dpi=300)


# -----------------------------------------------------------------------------

def writefiles(ns, l_kl):

    for i in range(ns):

        fin = open("input_base_stars.prm", "rt")

        fname = f"input_KL2D_{i}.prm"
        fout = open(fname, "wt")

        for line in fin:
            fout.write(line)

            str_perm = f"""
subsection PorousMedium
  set Permeability (k) [m^2]  = 2.960769800148e-13
  set Permeability field file = outputs/permSPE_lkl_{l_kl}_{i}.prm
  set Porosity                = 0.18
  set Porosity field file     = input/perm_spe10_2.prm*
end"""

        fout.write(str_perm)

        fin.close()
        fout.close()

# -----------------------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('-n',     default=8,                  help='number of terms in the KL expansion (nkl)')
    parser.add_argument('-l',     default=0.5,                 help='characteristic length (lkl)')
    parser.add_argument('-sigma', default=0.5,                 help='sigma KL')
    parser.add_argument('-arq',   default='spe10_layer_36.pbt',  help='field arquive')
    args = parser.parse_args()

    if not os.path.exists('figs'):
        os.mkdir('figs')
        print(f"Directory '{'figs'}' created.")
    else:
        print(f"Directory '{'figs'}' already exists.")

    if not os.path.exists('outputs'):
        os.mkdir('outputs')
        print(f"Directory '{'outputs'}' created.")
    else:
        print(f"Directory '{'outputs'}' already exists.")

    n_kl = int(args.n)
    l_kl = float(args.l)
    sigma_kl = float(args.sigma)
    perm_arq = args.arq
    grau = 3
    nk = 2
    # ns = int(nk * ((factorial(nv + grau)) / (factorial(nv) * factorial(grau))))
    ns = 500

    createmeshs(n_kl, l_kl, sigma_kl, ns, perm_arq)
    #writefiles(ns, l_kl)
