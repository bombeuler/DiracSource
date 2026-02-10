from dolfinx import fem, mesh

from dolfinx.fem import (
    functionspace,
    dirichletbc,
)
from dolfinx.fem import Function
from dolfinx.fem.petsc import (
    assemble_vector,
    assemble_matrix,
    apply_lifting,
)
import dolfinx

from dolfinx.io import gmshio


# from scifem import create_real_functionspace
from scifem import PointSource
from ufl import dx, grad,  inner
from ufl import (
    SpatialCoordinate,
    TestFunction,
    TrialFunction,
    FacetNormal,
)
import ufl

import gmsh

from basix.ufl import element
import basix

import numpy as np

from petsc4py import PETSc
from petsc4py.PETSc import ScalarType

from mpi4py import MPI

# from types import SimpleNamespace

from LabsUtils import *

# from MeshUtils import *


class TableColumn:
    Error = [
        "M",
        "u : L2 Norm",
        "u : L2 Norm - B_1",
        "u : L2 Norm - B_2",
        "sigma : L2 Norm",
        "sigma : L2 Norm - B_1",
        "sigma : L2 Norm - B_2",
        # "sigma : div0 Norm",
    ]
    Rate = [
        "M",
        "u : L2 Rate",
        "u : L2 Rate - B_1",
        "u : L2 Rate - B_2",
        "sigma : L2 Rate",
        "sigma : L2 Rate - B_1",
        "sigma : L2 Rate - B_2",
        # "sigma : div0 Rate",
    ]


# i_list = [2, 3, 4, 5, 6, 7]
i_list = [2, 3, 4, 5, 6]
i_fine = 8
i_base = 2
degree_raise = 3

element_u_family, degree = "Lagrange", 1

ex_id = 3
# file_flag = f"{ex_id} poisson mixed cutoff RT{degree}xDG{degree-1} Lshape"
file_flag = " "


element_u = element(
    element_u_family,
    basix.CellType.triangle,
    degree,
)

element_u_norm = element(
    element_u_family,
    basix.CellType.triangle,
    degree + degree_raise,
)

point_pi = [-1 / 2, 1 / 2]

# EPS = -0.5 + 0.0001


r_x = lambda x: ufl.sqrt(abs((x[0] - point_pi[0]) ** 2 + (x[1] - point_pi[1]) ** 2))
# r_x_p = lambda x: ufl.sqrt(abs((x[0] + 0.1 + 1 / np.sqrt(3)) ** 2 + x[1] ** 2))
# r_x_p = lambda x: ufl.sqrt(abs((x[0] - 2.0 / np.sqrt(3)) ** 2 + (x[1]) ** 2))
r_x_p = lambda x: ufl.sqrt(abs((x[0]) ** 2 + (x[1]) ** 2))

r_x_sq = lambda x: ufl.sqrt(abs((x[0]) ** 2 + x[1] ** 2))

# u_exact = lambda x: -ufl.ln(r_x(x)) / (2 * ufl.pi)

# u_exact = lambda x: ufl.conditional(
#     ufl.lt(r_x(x), 1 / 10),
#     ufl.exp(-0.01 / (0.01 - r_x(x) ** 2)),
#     0,
# )


radius1 = 1 / 6
radius2 = 1 / 10

cutoff1 = lambda x: ufl.conditional(
    ufl.le(r_x(x), radius1),
    0,
    1,
)

cutoff2 = lambda x: ufl.conditional(
    ufl.le(r_x(x), radius2),
    0,
    1,
)

# cutoff1 = lambda x: ufl.conditional(
#     ufl.le(r_x_p(x), radius1),
#     1,
#     0,
# )

# cutoff2 = lambda x: ufl.conditional(
#     ufl.le(r_x_p(x), radius2),
#     1,
#     0,
# )


def r_x_pa(x, y):
    return ufl.sqrt(abs((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2))


table_errors = np.zeros((len(i_list), len(TableColumn.Error)), dtype=np.float64)
table_rates = np.zeros((len(i_list) - 1, len(TableColumn.Rate)), dtype=np.float64)


def poisson_dirac_solver(h_inv, nelement_u, element_u_norm):
    gmsh.initialize()
    if MPI.COMM_WORLD.rank == 0:
        model = lshape(gmsh, h_inv)
        # model = hexagon_from_mat(gmsh, h_inv)

        model = MPI.COMM_WORLD.bcast(model, root=0)
        domain, _, _ = gmshio.model_to_mesh(model, MPI.COMM_WORLD, 0, gdim=2)
        gmsh.finalize()
        MPI.COMM_WORLD.barrier()

    geom_dtype = domain.geometry.x.dtype
    if domain.comm.rank == 0:
        points = np.array(
            [
                [point_pi[0], point_pi[1], 0],
            ],
            dtype=geom_dtype,
        )
    else:
        points = np.zeros((0, 3), dtype=geom_dtype)

    x = SpatialCoordinate(domain)
    n = FacetNormal(domain)
    V_u = functionspace(domain, element_u)
    V_u_norm = functionspace(domain, element_u_norm)

    u_h = Function(V_u)

    f = lambda _: fem.Constant(domain, ScalarType(0.0))

    u = TrialFunction(V_u)
    v = TestFunction(V_u)

    a = inner(grad(u), grad(v)) * dx
    L = inner(f(x), v) * dx

    tdim = domain.topology.dim
    fdim = tdim - 1
    domain.topology.create_connectivity(fdim, tdim)
    boundary_facets = mesh.exterior_facet_indices(domain.topology)
    uD = fem.Constant(domain, ScalarType(0.0))
    dofs = fem.locate_dofs_topological(V_u, fdim, boundary_facets)
    bc = dirichletbc(uD, dofs, V_u)

    a_form = fem.form(a)
    L_form = fem.form(L)
    Amat = assemble_matrix(a_form, bcs=[bc])
    Amat.assemble()

    bvec = assemble_vector(L_form)
    bvec.assemble()
    apply_lifting(bvec, [a_form], [[bc]])
    dolfinx.fem.petsc.set_bc(bvec, [bc])
    bvec.assemble()

    gamma = 1.0
    point_source = PointSource(V_u, points, magnitude=gamma)
    point_source.apply_to_vector(bvec)
    bvec.assemble()

    # Amat_Aa 不用改变
    solver = PETSc.KSP().create(MPI.COMM_WORLD)
    solver.setOperators(Amat)
    solver.setType(PETSc.KSP.Type.PREONLY)
    solver.getPC().setType(PETSc.PC.Type.LU)
    solver.getPC().setFactorSolverType("mumps")
    solver.solve(bvec, u_h.x.petsc_vec)
    u_h.x.scatter_forward()

    # saveFemData(u_h, f"u_h_inv_{h_inv}.mat")

    return u_h, V_u, V_u_norm


def main():
    h_fine = i_base**i_fine
    u_h_f, V_u_fine, V_f_norm = poisson_dirac_solver(h_fine, element_u, element_u_norm)
    saveFemData(u_h_f, f"u_h_lshape_inv_{h_fine}.mat")

    # with dolfinx.io.VTXWriter(
    #     V_u_fine.mesh.comm,
    #         f"u_h_f.bp4",
    #         u_h_f,
    #         engine="BP4",
    #     ) as vtx:
    #         vtx.write(0.0)

    plots(V_u_fine, u_h_f)

    for i_index, ii in enumerate(i_list):
        h_inv = i_base**ii

        u_h, V_u, V_u_norm = poisson_dirac_solver(
            h_inv, element_u, element_u_norm
        )

        if i_index == 0:
            plot_mesh(V_u)
            saveFemData(u_h, f"u_h_lshape_inv_{h_inv}.mat")

        # print(u_h.x.array.shape)
        # plots(V_u, u_h)

        table_errors[i_index, 0] = h_inv

        table_errors[i_index, 1] = errors_caf(
            u_h, u_h_f, V_f_norm, norm_type=NormType.L2
        )
        table_errors[i_index, 2] = errors_caf(
            u_h, u_h_f, V_f_norm, norm_type=NormType.InnerL2, cutoff=cutoff1
        )
        table_errors[i_index, 3] = errors_caf(
            u_h, u_h_f, V_f_norm, norm_type=NormType.InnerL2, cutoff=cutoff2
        )
        table_errors[i_index, 4] = errors_caf(
            u_h, u_h_f, V_f_norm, norm_type=NormType.GradL2
        )
        table_errors[i_index, 5] = errors_caf(
            u_h, u_h_f, V_f_norm, norm_type=NormType.InnerGradL2, cutoff=cutoff1
        )
        table_errors[i_index, 6] = errors_caf(
            u_h, u_h_f, V_f_norm, norm_type=NormType.InnerGradL2, cutoff=cutoff2
        )


    table_errors_pd, table_rates_pd = error_table_postprocess(
        table_errors, table_rates, TableColumn, -1
    )
    print(f"{element_u_family}{degree}")
    print("Lagrange Poisson Errors:")
    print(table_errors_pd)
    print("Lagrange Poisson Rates:")
    print(table_rates_pd)

    # saveErrorsAsLatex(
    #     table_errors_pd,
    #     table_rates_pd,
    #     f"poisson_nonconvex_lagrange_{degree}_local{file_flag}",
    # )


if __name__ == "__main__":
    main()
