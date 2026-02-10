import numpy as np

# 三条参数曲线函数定义（转换为Python）
def curve1(t, x, y, z):
    x[:] = 0.5 + 0.1 * (1 - t) * np.sin(4 * np.pi * t)
    y[:] = 0.5 + 0.1 * (1 - t) * np.cos(4 * np.pi * t)
    z[:] = 0.3 + t

def curve2(t, x, y, z):
    x[:] = 0.5 + 0.1 * (1 - t) * np.cos(4 * np.pi * t)
    y[:] = 0.3 + t
    z[:] = 0.5 + 0.1 * (1 - t) * np.sin(4 * np.pi * t)

def curve3(t, x, y, z):
    x[:] = 0.3 + t
    y[:] = 0.5 + 0.1 * (1 - t) * np.sin(4 * np.pi * t)
    z[:] = 0.5 + 0.1 * (1 - t) * np.cos(4 * np.pi * t)

# 创建VTK对象
import vtk

# 创建一个MultiBlock数据集来存储三条曲线
multi_block = vtk.vtkMultiBlockDataSet()
multi_block.SetNumberOfBlocks(3)

# 每条曲线的配置
curve_configs = [
    (curve1, 400, "Curve1"),
    (curve2, 400, "Curve2"),
    (curve3, 400, "Curve3")
]

for idx, (curve_func, num_points, name) in enumerate(curve_configs):
    # 生成参数t
    t = np.linspace(0, 0.4, num_points)

    # 初始化坐标数组
    x = np.zeros_like(t)
    y = np.zeros_like(t)
    z = np.zeros_like(t)

    # 计算坐标
    curve_func(t, x, y, z)

    # 创建VTK点
    points = vtk.vtkPoints()
    for i in range(len(t)):
        points.InsertNextPoint(x[i], y[i], z[i])

    # 创建PolyLine
    poly_line = vtk.vtkPolyLine()
    poly_line.GetPointIds().SetNumberOfIds(len(t))
    for i in range(len(t)):
        poly_line.GetPointIds().SetId(i, i)

    # 创建CellArray
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(poly_line)

    # 创建PolyData
    poly_data = vtk.vtkPolyData()
    poly_data.SetPoints(points)
    poly_data.SetLines(cells)

    # 添加参数t作为标量数据
    t_array = vtk.vtkDoubleArray()
    t_array.SetName("Parameter_t")
    for val in t:
        t_array.InsertNextValue(val)
    poly_data.GetPointData().AddArray(t_array)

    # 添加曲线索引作为点数据（可选，用于区分曲线）
    idx_array = vtk.vtkIntArray()
    idx_array.SetName("Curve_Index")
    for _ in range(len(t)):
        idx_array.InsertNextValue(idx)
    poly_data.GetPointData().AddArray(idx_array)

    # 设置曲线名称作为场数据
    name_array = vtk.vtkStringArray()
    name_array.SetName("Curve_Name")
    name_array.InsertNextValue(name)
    poly_data.GetFieldData().AddArray(name_array)

    # 将PolyData添加到MultiBlock中
    multi_block.SetBlock(idx, poly_data)

# 设置输出
output.ShallowCopy(multi_block)
