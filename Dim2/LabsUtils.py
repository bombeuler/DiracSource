from dolfinx import fem, plot

from dolfinx.fem import Function, Expression, create_interpolation_data
from ufl import dx, grad, div, inner, curl, sqrt
from ufl import SpatialCoordinate, FacetNormal, Measure
import numpy as np
import scipy as sp
import pandas as pd

from mpi4py import MPI

from enum import Enum
import pyvista as pv

import os



def saveErrorsAsLatex(errors_table, rates_table, file_flag=""):
    errors_table.style.format("{:.2e}").to_latex(
        f"./labs_tables/errors_{file_flag}.tex",
        # index=False,
        caption="计算误差",
        position="htb",
        column_format="ccccccc",
    )
    rates_table.style.format("{:.2f}").to_latex(
        f"./labs_tables/rates_{file_flag}.tex",
        # index=False,
        caption="计算收敛阶",
        position="htb",
        column_format="ccccccc",
    )


def saveErrorsAsLatexAppend(
    errors_table,
    rates_table,
    file_flag="",
    file_summary="",
    file_name="./auto_tables/errors_auto.tex",
):
    with open(file_name, "a") as fd:
        fd.writelines([file_summary])
        fd.write(
            errors_table.to_latex(
                index=False,
                caption=f"Errors of {file_flag}",
                position="htb",
                # column_format="ccccccc",
            )
        )
        fd.writelines(["\n"])
        fd.write(
            rates_table.to_latex(
                index=False,
                caption=f"Rates of {file_flag}",
                position="htb",
                # column_format="ccccccc",
            )
        )
        fd.writelines(["\n"])
        fd.writelines(["\n"])
        fd.writelines(["\n"])


def plots(V, uh):
    cells, types, x = plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(cells, types, x)
    grid.point_data["c"] = uh.x.array
    grid.set_active_scalars("c")
    plotter = pv.Plotter(off_screen=False)
    warped = grid.warp_by_scalar()
    # plotter.add_mesh(grid, style="wireframe", color="k")
    plotter.add_mesh(warped)
    # if pv.OFF_SCREEN:
    # plotter.screenshot("uh_poisson.png")
    # else:
    plotter.show_axes_all()
    # setPlotterParameter(plotter,name="bird-xy")
    plotter.view_xy()
    plotter.show()


def plots2u(V, uh1, uh2):
    plotter = pv.Plotter(shape=(1, 2), off_screen=False, window_size=(1600, 800))
    plotter.subplot(0, 0)
    cells, types, x = plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(cells, types, x)
    grid.point_data["uh1"] = uh1.x.array
    grid.set_active_scalars("uh1")
    warped = grid.warp_by_scalar()
    plotter.add_mesh(warped)

    plotter.subplot(0, 1)
    cells, types, x = plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(cells, types, x)
    grid.point_data["uh2"] = uh2.x.array
    grid.set_active_scalars("uh2")
    warped = grid.warp_by_scalar()
    plotter.add_mesh(warped)
    # if pv.OFF_SCREEN:
    # plotter.screenshot("uh_poisson.png")
    # else:
    plotter.show_axes_all()
    # plotter.view_xy()
    plotter.show()


def plots_vec(V, uh):
    plotter = pv.Plotter(off_screen=False)
    cells, types, geometry = plot.vtk_mesh(V)
    values = np.zeros((geometry.shape[0], 3), dtype=np.float64)
    values[:, : len(uh)] = uh.x.array.real.reshape((geometry.shape[0], len(uh)))
    grid = pv.UnstructuredGrid(cells, types, geometry)
    grid.point_data["sigma"] = values
    glyphs = grid.glyph(orient="sigma", scale=True, factor=0.1)
    plotter.add_mesh(grid, style="wireframe", color="k")
    plotter.add_mesh(glyphs)
    plotter.show_axes_all()
    plotter.view_xy()
    plotter.show()


def plot_mesh(V):

    plotter = pv.Plotter(off_screen=False)
    cells, types, geometry = plot.vtk_mesh(V)
    grid = pv.UnstructuredGrid(cells, types, geometry)
    plotter.add_mesh(grid, style="wireframe", color="k")
    plotter.view_xy()
    plotter.add_axes(zlabel="", z_color=[0, 0, 0, 0])
    plotter.show()


class NormType(Enum):
    L2 = 1
    H1 = 2
    Hdiv = 3
    Hcurl = 4
    Hdiv0 = 5
    Hcurl0 = 6
    WeightedL2 = 7
    WeightedGradL2 = 8
    GradL2 = 9
    DxL2 = 10
    DyL2 = 11
    Max0 = 12
    Max1 = 13
    InnerL2 = 14
    InnerH1 = 15
    InnerGradL2 = 16
    InnerH1Exact = 17


class SolutionType(Enum):
    Exact = 1
    Fine = 2


def makeTables(table_data, table_columns):
    error_table = pd.DataFrame(table_data, columns=table_columns)
    return error_table


def errors_max(e_real, eh, V_e, r_power=0):
    domain_n = V_e.mesh
    x = SpatialCoordinate(domain_n)
    comm = V_e.mesh.comm
    # r_x = lambda x: sqrt(abs(x[0] ** 2 + x[1] ** 2))
    # # fine_mesh_cell_map = domain_n.topology.index_map(domain_n.topology.dim)
    # # num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    # # cells = np.arange(num_cells_on_proc, dtype=np.int32)
    # # interpolation_data = create_interpolation_data(V_norm, eh.function_space, cells)
    # r_n = Function(V_e)
    # r_n.interpolate(Expression(r_x(x) ** r_power, V_e.element.interpolation_points()))
    e_r = Function(V_e)
    e_r.interpolate(Expression(e_real(x), V_e.element.interpolation_points()))
    error_max_local = np.max(np.abs((eh.x.array - e_r.x.array)))
    error_max = comm.allreduce(error_max_local, op=MPI.MAX)
    return error_max


def errors_max_local(e_real, eh, V_e, r_power=0, cutoff=1):
    domain_n = V_e.mesh
    x = SpatialCoordinate(domain_n)
    comm = V_e.mesh.comm
    # r_x = lambda x: sqrt(abs(x[0] ** 2 + x[1] ** 2))
    # # fine_mesh_cell_map = domain_n.topology.index_map(domain_n.topology.dim)
    # # num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    # # cells = np.arange(num_cells_on_proc, dtype=np.int32)
    # # interpolation_data = create_interpolation_data(V_norm, eh.function_space, cells)
    # r_n = Function(V_e)
    # r_n.interpolate(Expression(r_x(x) ** r_power, V_e.element.interpolation_points()))
    e_r = Function(V_e)
    e_rh = Function(V_e)
    e_r.interpolate(
        Expression(cutoff(x) * e_real(x), V_e.element.interpolation_points())
    )
    e_rh.interpolate(Expression(cutoff(x) * eh, V_e.element.interpolation_points()))
    e_r.x.array[np.isnan(e_r.x.array)] = 0.0
    e_rh.x.array[np.isnan(e_rh.x.array)] = 0.0
    error_max_local = np.max(np.abs((e_rh.x.array - e_r.x.array)))
    error_max = comm.allreduce(error_max_local, op=MPI.MAX)
    return error_max


def errors_caf_max_local(
    xi_coarse,
    xi_fine,
    V_xi_norm,
    singular_points=[],
    r_power=0,
    cutoff=lambda x: 1,
):

    V_xi_coarse = xi_coarse.function_space
    domain_fine = V_xi_norm.mesh
    comm = domain_fine.comm
    x = SpatialCoordinate(domain_fine)
    r_x = 1.0
    for singular_point in singular_points:
        r_x = r_x * sqrt(
            abs((x[0] - singular_point[0]) ** 2 + (x[1] - singular_point[1]) ** 2)
        )

    # 构建不匹配网格的插值数据
    fine_mesh_cell_map = domain_fine.topology.index_map(domain_fine.topology.dim)
    num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells_interp = np.arange(num_cells_on_proc, dtype=np.int64)
    xi_interpolation_data = create_interpolation_data(
        V_xi_norm, V_xi_coarse, cells_interp
    )

    xi_coarse_n0 = Function(V_xi_norm)
    xi_coarse_n = Function(V_xi_norm)

    xi_coarse_n0.interpolate_nonmatching(
        xi_coarse, cells_interp, interpolation_data=xi_interpolation_data
    )
    xi_coarse_n.interpolate(
        Expression(cutoff(x) * xi_coarse_n0, V_xi_norm.element.interpolation_points())
    )
    xi_coarse_n.x.scatter_forward()

    xi_fine_n0 = Function(V_xi_norm)
    xi_fine_n = Function(V_xi_norm)

    xi_fine_n0.interpolate(xi_fine)
    xi_fine_n.interpolate(
        Expression(cutoff(x) * xi_fine_n0, V_xi_norm.element.interpolation_points())
    )
    xi_fine_n.x.scatter_forward()

    xi_coarse_n.x.array[np.isnan(xi_coarse_n.x.array)] = 0.0
    xi_fine_n.x.array[np.isnan(xi_fine_n.x.array)] = 0.0
    error_max_local = np.max(np.abs((xi_fine_n.x.array - xi_coarse_n.x.array)))
    error_max = comm.allreduce(error_max_local, op=MPI.MAX)

    return error_max


def errors_max1(e_real, eh, V_e, r_power=0):
    domain_n = V_e.mesh
    x = SpatialCoordinate(domain_n)
    comm = V_e.mesh.comm
    # r_x = lambda x: sqrt(abs(x[0] ** 2 + x[1] ** 2))
    # # fine_mesh_cell_map = domain_n.topology.index_map(domain_n.topology.dim)
    # # num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    # # cells = np.arange(num_cells_on_proc, dtype=np.int32)
    # # interpolation_data = create_interpolation_data(V_norm, eh.function_space, cells)
    # r_n = Function(V_e)
    # r_n.interpolate(Expression(r_x(x) ** r_power, V_e.element.interpolation_points()))
    e_r = Function(V_e)
    e_r.interpolate(Expression(e_real(x), V_e.element.interpolation_points()))
    e_h = Function(V_e)
    e_h.interpolate(Expression(grad(eh), V_e.element.interpolation_points()))
    error_max_local = np.max(np.abs((e_h.x.array - e_r.x.array)))
    error_max = comm.allreduce(error_max_local, op=MPI.MAX)
    return error_max


def norms(e_h, V_norm, norm_type=NormType.L2, cutoff=1):
    domain_n = V_norm.mesh
    x = SpatialCoordinate(domain_n)
    comm = V_norm.mesh.comm
    # dx = Measure("dx", domain_n, metadata={"quadrature_degree": 20})

    e_h_n = Function(V_norm)
    e_h_n.interpolate(e_h)
    if norm_type == NormType.L2:
        norm_form = fem.form(inner(e_h_n, e_h_n) * dx)
    elif norm_type == NormType.H1:
        norm_form = fem.form(
            inner(e_h_n, e_h_n) * dx + inner(grad(e_h_n), grad(e_h_n)) * dx
        )
    elif norm_type == NormType.InnerL2:
        norm_form = fem.form(cutoff(x) * inner(e_h_n, e_h_n) * dx)
    elif norm_type == NormType.InnerGradL2:
        norm_form = fem.form(
            cutoff(x) * inner(e_h_n, e_h_n) * dx
            + cutoff(x) * inner(grad(e_h_n), grad(e_h_n)) * dx
        )
    elif norm_type == NormType.GradL2:
        norm_form = fem.form(inner(grad(e_h_n), grad(e_h_n)) * dx)
    elif norm_type == NormType.DxL2:
        norm_form = fem.form(inner(e_h_n.dx(0), e_h_n.dx(0)) * dx)
    elif norm_type == NormType.DyL2:
        norm_form = fem.form(inner(e_h_n.dx(1), e_h_n.dx(1)) * dx)

    norm_local = fem.assemble_scalar(norm_form)
    norm_global = comm.allreduce(norm_local, op=MPI.SUM)
    norm_value = np.sqrt(norm_global)
    return norm_value


def errors_ex(e_real, grad_e_real, eh, V_norm, norm_type=NormType.InnerH1, cutoff=1):
    domain_n = V_norm.mesh
    x = SpatialCoordinate(domain_n)
    comm = V_norm.mesh.comm
    dx = Measure("dx", domain_n)
    # r_x = lambda x: sqrt(abs(x[0] ** 2 + x[1] ** 2))
    # cutoff = ufl.conditional(r_x(x) < 1/2,0,1)
    # fine_mesh_cell_map = domain_n.topology.index_map(domain_n.topology.dim)
    # num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    # cells = np.arange(num_cells_on_proc, dtype=np.int32)
    # interpolation_data = create_interpolation_data(V_norm, eh.function_space, cells)

    eh_n = Function(V_norm)
    eh_n.interpolate(eh)
    # eh_n.interpolate_nonmatching(eh,cells,interpolation_data=interpolation_data)
    if norm_type == NormType.InnerH1:
        error_form = fem.form(
            cutoff(x) * inner(eh_n - e_real(x), eh_n - e_real(x)) * dx
            + cutoff(x)
            * inner(grad(eh_n) - grad_e_real(x), grad(eh_n) - grad_e_real(x))
            * dx
        )

    error_local = fem.assemble_scalar(error_form)
    error_global = comm.allreduce(error_local, op=MPI.SUM)
    error_norm = np.sqrt(error_global)
    return error_norm


def errors(e_real, eh, V_norm, norm_type=NormType.L2, cutoff=1):
    domain_n = V_norm.mesh
    x = SpatialCoordinate(domain_n)
    comm = V_norm.mesh.comm
    # dx = Measure("dx", domain_n, metadata={"quadrature_degree": 20})
    dx = Measure("dx", domain_n)
    # r_x = lambda x: sqrt(abs(x[0] ** 2 + x[1] ** 2))
    # cutoff = ufl.conditional(r_x(x) < 1/2,0,1)
    # fine_mesh_cell_map = domain_n.topology.index_map(domain_n.topology.dim)
    # num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    # cells = np.arange(num_cells_on_proc, dtype=np.int32)
    # interpolation_data = create_interpolation_data(V_norm, eh.function_space, cells)

    eh_n = Function(V_norm)
    eh_n.interpolate(eh)
    # eh_n.interpolate_nonmatching(eh,cells,interpolation_data=interpolation_data)
    if norm_type == NormType.L2:
        error_form = fem.form(inner(eh_n - e_real(x), eh_n - e_real(x)) * dx)
    elif norm_type == NormType.H1:
        error_form = fem.form(
            inner(eh_n - e_real(x), eh_n - e_real(x)) * dx
            + inner(grad(eh_n - e_real(x)), grad(eh_n - e_real(x))) * dx
        )
    elif norm_type == NormType.InnerL2:
        error_form = fem.form(
            cutoff(x) * inner(eh_n - e_real(x), eh_n - e_real(x)) * dx
        )
    elif norm_type == NormType.InnerH1:
        error_form = fem.form(
            cutoff(x) * inner(eh_n - e_real(x), eh_n - e_real(x)) * dx
            + cutoff(x) * inner(grad(eh_n - e_real(x)), grad(eh_n - e_real(x))) * dx
        )
    elif norm_type == NormType.InnerGradL2:
        error_form = fem.form(
            cutoff(x) * inner(grad(eh_n - e_real(x)), grad(eh_n - e_real(x))) * dx
        )
    elif norm_type == NormType.Hdiv:
        error_form = fem.form(
            inner(eh_n - e_real(x), eh_n - e_real(x)) * dx
            + inner(div(eh_n - e_real(x)), div(eh_n - e_real(x))) * dx
        )
    elif norm_type == NormType.Hcurl:
        error_form = fem.form(
            inner(eh_n - e_real(x), eh_n - e_real(x)) * dx
            + inner(curl(eh_n - e_real(x)), curl(eh_n - e_real(x))) * dx
        )
    elif norm_type == NormType.Hdiv0:
        error_form = fem.form(inner(div(eh_n - e_real(x)), div(eh_n - e_real(x))) * dx)
    elif norm_type == NormType.Hcurl0:
        error_form = fem.form(
            inner(curl(eh_n - e_real(x)), curl(eh_n - e_real(x))) * dx
        )
    # elif norm_type == NormType.WeightedL2:
    #     error_form = fem.form(
    #         r_x(x) ** (2 * r_power) * inner(eh_n - e_real(x), eh_n - e_real(x)) * dx
    #     )

    #     # error_form = fem.form(
    #     #              ufl.conditional(ufl.ge(r_x(x),1),1.0,0.0) * inner(eh_n - e_real(x), eh_n - e_real(x)) * dx
    #     #  )
    # elif norm_type == NormType.WeightedGradL2:
    #     error_form = fem.form(
    #         r_x(x) ** (2 * r_power) * inner(grad(eh_n - e_real(x)), grad(eh_n - e_real(x))) * dx
    #     )
    elif norm_type == NormType.GradL2:
        error_form = fem.form(
            inner(grad(eh_n - e_real(x)), grad(eh_n - e_real(x))) * dx
        )
    elif norm_type == NormType.DxL2:
        error_form = fem.form(
            inner(eh_n.dx(0) - e_real(x).dx(0), eh_n.dx(0) - e_real(x).dx(0)) * dx
        )
    elif norm_type == NormType.DyL2:
        error_form = fem.form(
            inner(eh_n.dx(1) - e_real(x).dx(1), eh_n.dx(1) - e_real(x).dx(1)) * dx
        )

    error_local = fem.assemble_scalar(error_form)
    error_global = comm.allreduce(error_local, op=MPI.SUM)
    error_norm = np.sqrt(error_global)
    return error_norm


def errors_with_fine(e_fine, V_fine_norm, eh, norm_type=NormType.L2, r_power=1 / 3):
    V_coarse = eh.function_space
    domain_fine = V_fine_norm.mesh
    comm = domain_fine.comm
    r_x = lambda x: sqrt(abs(x[0] ** 2 + x[1] ** 2))
    x = SpatialCoordinate(domain_fine)

    fine_mesh_cell_map = domain_fine.topology.index_map(domain_fine.topology.dim)
    num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells_interp = np.arange(num_cells_on_proc, dtype=np.int32)
    interpolation_data = create_interpolation_data(V_fine_norm, V_coarse, cells_interp)

    eh_norm = Function(V_fine_norm)
    eh_norm.interpolate_nonmatching(
        eh, cells_interp, interpolation_data=interpolation_data
    )
    eh_norm.x.scatter_forward()

    e_fine_norm = Function(V_fine_norm)
    e_fine_norm.interpolate(e_fine)
    eh_norm.x.scatter_forward()

    E_diffs = Function(V_fine_norm)
    E_diffs.x.array[:] = eh_norm.x.array - e_fine_norm.x.array
    E_diffs.x.scatter_forward()

    # eh_n.interpolate_nonmatching(eh,cells,interpolation_data=interpolation_data)
    if norm_type == NormType.L2:
        error_form = fem.form(inner(E_diffs, E_diffs) * dx)
    elif norm_type == NormType.H1:
        error_form = fem.form(
            inner(E_diffs, E_diffs) * dx + inner(grad(E_diffs), grad(E_diffs)) * dx
        )
    elif norm_type == NormType.Hdiv:
        error_form = fem.form(
            inner(E_diffs, E_diffs) * dx + inner(div(E_diffs), div(E_diffs)) * dx
        )
    elif norm_type == NormType.Hcurl:
        error_form = fem.form(
            inner(E_diffs, E_diffs) * dx + inner(curl(E_diffs), curl(E_diffs)) * dx
        )
    elif norm_type == NormType.Hdiv0:
        error_form = fem.form(inner(div(E_diffs), div(E_diffs)) * dx)
    elif norm_type == NormType.Hcurl0:
        error_form = fem.form(inner(curl(E_diffs), curl(E_diffs)) * dx)
    elif norm_type == NormType.WeightedL2:
        error_form = fem.form(r_x(x) ** (2 * r_power) * inner(E_diffs, E_diffs) * dx)
    elif norm_type == NormType.WeightedGradL2:
        error_form = fem.form(
            r_x(x) ** (2 * r_power) * inner(grad(E_diffs), grad(E_diffs)) * dx
        )

    error_local = fem.assemble_scalar(error_form)
    error_global = comm.allreduce(error_local, op=MPI.SUM)
    error_norm = np.sqrt(error_global)
    return error_norm


def errors_caf(
    xi_coarse,
    xi_fine,
    V_xi_norm,
    singular_points=[],
    norm_type=NormType.L2,
    r_power=0,
    cutoff=lambda x: 1,
):

    V_xi_coarse = xi_coarse.function_space
    domain_fine = V_xi_norm.mesh
    comm = domain_fine.comm
    x = SpatialCoordinate(domain_fine)
    r_x = 1.0
    for singular_point in singular_points:
        r_x = r_x * sqrt(
            abs((x[0] - singular_point[0]) ** 2 + (x[1] - singular_point[1]) ** 2)
        )

    # 构建不匹配网格的插值数据
    fine_mesh_cell_map = domain_fine.topology.index_map(domain_fine.topology.dim)
    num_cells_on_proc = fine_mesh_cell_map.size_local + fine_mesh_cell_map.num_ghosts
    cells_interp = np.arange(num_cells_on_proc, dtype=np.int64)
    xi_interpolation_data = create_interpolation_data(
        V_xi_norm, V_xi_coarse, cells_interp
    )

    xi_coarse_n = Function(V_xi_norm)
    xi_coarse_n.interpolate_nonmatching(
        xi_coarse, cells_interp, interpolation_data=xi_interpolation_data
    )

    xi_fine_n = Function(V_xi_norm)
    xi_fine_n.interpolate(xi_fine)
    xi_fine_n.x.scatter_forward()

    if norm_type == NormType.L2:
        error_form = fem.form(
            inner(xi_coarse_n - xi_fine_n, xi_coarse_n - xi_fine_n) * dx
        )
    elif norm_type == NormType.H1:
        error_form = fem.form(
            inner(xi_coarse_n - xi_fine_n, xi_coarse_n - xi_fine_n) * dx
            + inner(grad(xi_coarse_n - xi_fine_n), grad(xi_coarse_n - xi_fine_n)) * dx
        )
    elif norm_type == NormType.InnerL2:
        error_form = fem.form(
            cutoff(x) * inner(xi_coarse_n - xi_fine_n, xi_coarse_n - xi_fine_n) * dx
        )
    elif norm_type == NormType.InnerGradL2:
        error_form = fem.form(
            cutoff(x)
            * inner(grad(xi_coarse_n - xi_fine_n), grad(xi_coarse_n - xi_fine_n))
            * dx
        )
    elif norm_type == NormType.Hdiv:
        error_form = fem.form(
            inner(xi_coarse_n - xi_fine_n, xi_coarse_n - xi_fine_n) * dx
            + inner(div(xi_coarse_n - xi_fine_n), div(xi_coarse_n - xi_fine_n)) * dx
        )
    elif norm_type == NormType.Hcurl:
        error_form = fem.form(
            inner(xi_coarse_n - xi_fine_n, xi_coarse_n - xi_fine_n) * dx
            + inner(curl(xi_coarse_n - xi_fine_n), curl(xi_coarse_n - xi_fine_n)) * dx
        )
    elif norm_type == NormType.Hdiv0:
        error_form = fem.form(
            inner(div(xi_coarse_n - xi_fine_n), div(xi_coarse_n - xi_fine_n)) * dx
        )
    elif norm_type == NormType.Hcurl0:
        error_form = fem.form(
            inner(curl(xi_coarse_n - xi_fine_n), curl(xi_coarse_n - xi_fine_n)) * dx
        )
    elif norm_type == NormType.WeightedL2:
        error_form = fem.form(
            r_x ** (2 * r_power)
            * inner(xi_coarse_n - xi_fine_n, xi_coarse_n - xi_fine_n)
            * dx
        )
    elif norm_type == NormType.WeightedGradL2:
        error_form = fem.form(
            r_x ** (2 * r_power)
            * inner(grad(xi_coarse_n - xi_fine_n), grad(xi_coarse_n - xi_fine_n))
            * dx
        )
    elif norm_type == NormType.GradL2:
        error_form = fem.form(
            inner(grad(xi_coarse_n - xi_fine_n), grad(xi_coarse_n - xi_fine_n)) * dx
        )

    error_local = fem.assemble_scalar(error_form)
    error_global = comm.allreduce(error_local, op=MPI.SUM)
    error_norm = np.sqrt(error_global)
    return error_norm


def saveFemData(uh, path=""):
    domain = uh.function_space.mesh
    dim = domain.topology.dim
    cells = domain.topology.connectivity(dim, 0)
    points = domain.geometry.x
    u_values = uh.x.array
    cells_var = np.zeros(shape=(len(cells), 3), dtype=np.int64)
    for ii in range(len(cells)):
        cell = cells.links(ii)
        cells_var[ii, :] = cell

    sp.io.savemat(path, {"cells": cells_var, "points": points, "values": u_values})


def hexagon_from_mat(gmsh, n_nodes=1):
    gmsh.option.setNumber("General.Terminal", 0)
    factory = gmsh.model.geo
    lc = 1.0
    p1 = factory.addPoint(-1.0 / np.sqrt(3), 1.0, 0.0, lc)
    p2 = factory.addPoint(1.0 / np.sqrt(3), 1.0, 0.0, lc)
    p3 = factory.addPoint(2.0 / np.sqrt(3), 0.0, 0.0, lc)
    p4 = factory.addPoint(1.0 / np.sqrt(3), -1.0, 0.0, lc)
    p5 = factory.addPoint(-1.0 / np.sqrt(3), -1.0, 0.0, lc)
    p6 = factory.addPoint(-2.0 / (2 * np.sqrt(3)) - 0.1, 0.0, 0.0, lc)
    p7 = factory.addPoint(0.2, 0.0, 0.0, lc)

    l1 = factory.addLine(p1, p2)
    l2 = factory.addLine(p2, p3)
    l3 = factory.addLine(p3, p4)
    l4 = factory.addLine(p4, p5)
    l5 = factory.addLine(p5, p6)
    l6 = factory.addLine(p6, p1)

    cl1 = factory.addCurveLoop([l1, l2, l3, l4, l5, l6])

    s1 = factory.addPlaneSurface([cl1])

    factory.synchronize()
    gmsh.model.addPhysicalGroup(2, [s1], 1)

    p = np.array(
        [
            [-1.0 / np.sqrt(3), 1.0, 0.0],
            [1.0 / np.sqrt(3), 1.0, 0.0],
            [2.0 / np.sqrt(3), 0.0, 0.0],
            [1.0 / np.sqrt(3), -1.0, 0.0],
            [-1.0 / np.sqrt(3), -1.0, 0.0],
            [-2.0 / (2 * np.sqrt(3)) - 0.1, 0.0, 0.0],
            [0.2, 0.0, 0.0],
        ]
    )  # Node 4

    t = np.array(
        [[1, 2, 7], [2, 3, 7], [3, 4, 7], [4, 5, 7], [5, 6, 7], [6, 1, 7]]
    )  # Triangle 1  # Triangle 2

    meshFact = gmsh.model.mesh

    node_tags = np.arange(1, len(p) + 1)
    coords_flat = p.flatten().tolist()

    meshFact.addNodes(
        dim=2,
        tag=s1,  # Associate with the outer surface
        nodeTags=node_tags.tolist(),
        coord=coords_flat,
    )

    # Add custom triangular elements
    element_tags = np.arange(1, len(t) + 1)
    element_node_tags = t.flatten().tolist()

    meshFact.addElements(
        dim=2,
        tag=s1,  # Associate with the outer surface
        elementTypes=[2],  # 2D triangle
        elementTags=[element_tags.tolist()],
        nodeTags=[element_node_tags],
    )

    loop_flag = np.log2(n_nodes)
    while loop_flag > 0:
        # gmsh.fltk.run()
        meshFact.refine()
        loop_flag -= 1

    # gmsh.write("hexagon.msh")

    return gmsh.model


def gmsh_from_mesh(gmsh, Meshs, n_nodes=1):
    gmsh.option.setNumber("General.Terminal", 0)
    factory = gmsh.model.geo
    lc = 0
    p_domain = Meshs.domain()
    p, t = Meshs.matrix()
    for pindex, pdata in enumerate(p_domain):
        factory.addPoint(pdata[0], pdata[1], pdata[2], lc, tag=pindex + 1)
    for pindex, _ in enumerate(p_domain):
        factory.addLine(pindex + 1, (pindex + 1) % len(p_domain) + 1, tag=pindex + 1)

    cl1 = factory.addCurveLoop([i + 1 for i in range(len(p_domain))])
    s1 = factory.addPlaneSurface([cl1])

    factory.synchronize()
    gmsh.model.addPhysicalGroup(2, [s1], 1)

    meshFact = gmsh.model.mesh

    node_tags = np.arange(1, len(p) + 1)
    coords_flat = p.flatten().tolist()

    meshFact.addNodes(
        dim=2,
        tag=s1,  # Associate with the outer surface
        nodeTags=node_tags.tolist(),
        coord=coords_flat,
    )

    # Add custom triangular elements
    element_tags = np.arange(1, len(t) + 1)
    element_node_tags = t.flatten().tolist()

    meshFact.addElements(
        dim=2,
        tag=s1,  # Associate with the outer surface
        elementTypes=[2],  # 2D triangle
        elementTags=[element_tags.tolist()],
        nodeTags=[element_node_tags],
    )
    loop_flag = np.log2(n_nodes)
    while loop_flag > 0:
        meshFact.refine()
        loop_flag -= 1

    return gmsh.model


def lshape(gmsh, n_nodes=1):
    gmsh.option.setNumber("General.Terminal", 0)
    factory = gmsh.model.geo
    lc = 1.0
    p1 = factory.addPoint(-1.0, -1.0, 0.0, lc)
    p2 = factory.addPoint(0.0, -1.0, 0.0, lc)
    p3 = factory.addPoint(0.0, 0.0, 0.0, lc)
    p4 = factory.addPoint(1.0, 0.0, 0.0, lc)
    p5 = factory.addPoint(1.0, 1.0, 0.0, lc)
    p6 = factory.addPoint(0.0, 1.0, 0.0, lc)
    p7 = factory.addPoint(-1.0, 1.0, 0.0, lc)
    p8 = factory.addPoint(-1.0, 0.0, 0.0, lc)

    l1 = factory.addLine(p1, p2)
    l2 = factory.addLine(p2, p3)
    l3 = factory.addLine(p3, p4)
    l4 = factory.addLine(p4, p5)
    l5 = factory.addLine(p5, p6)
    l6 = factory.addLine(p6, p7)
    l7 = factory.addLine(p7, p8)
    l8 = factory.addLine(p8, p1)

    cl1 = factory.addCurveLoop([l1, l2, l3, l4, l5, l6, l7, l8])

    s1 = factory.addPlaneSurface([cl1])

    # dx = 5.
    # num_els_z = 10
    # factory.extrude([(2, s1)], 0., 0., dx,
    #                     numElements=[2*num_els_z-1], recombine=True)

    factory.synchronize()
    gmsh.model.addPhysicalGroup(2, [s1], 1, name="l shape")

    meshFact = gmsh.model.mesh

    # gmsh.option.setNumber("Mesh.Smoothing", 100)
    # gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
    # gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5)
    meshFact.setAlgorithm(2, 1, 3)
    meshFact.generate(2)
    loop_flag = np.log2(n_nodes)
    while loop_flag > 0:
        meshFact.refine()
        loop_flag -= 1

    return gmsh.model


def sharp_rect(gmsh, n_times):
    gmsh.option.setNumber("General.Terminal", 0)
    ABS_PATH = os.path.abspath(os.path.dirname(__file__))
    gmsh.open(os.path.join(ABS_PATH, "./GmshGeo/sharpRect.geo"))

    # gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    # print(gmsh.model.getEntities(2))
    gmsh.model.mesh.generate(2)
    loop_flag = n_times
    while loop_flag > 0:
        gmsh.model.mesh.refine()
        loop_flag -= 1

    return gmsh.model


def error_table_postprocess(table_errors, table_rates, TableColumn, sign=1, dof_para=1):
    table_rates[:, 0] = table_errors[1:, 0]
    error_rates_primary = np.log(
        table_errors[1:, 1:] / table_errors[:-1, 1:]
    ).transpose()
    error_rates_divide = np.full(
        error_rates_primary.shape,
        np.log(table_errors[1:, 0] / table_errors[:-1, 0]) * dof_para,
    )
    table_rates[:, 1:] = sign * (error_rates_primary / error_rates_divide).transpose()

    table_errors_pd = makeTables(table_errors, TableColumn.Error)
    table_rates_pd = makeTables(table_rates, TableColumn.Rate)
    # print(table_errors_pd)
    # print(table_rates_pd)
    return table_errors_pd, table_rates_pd
