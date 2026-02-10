#include "cmdline.h"
#include <chrono>
#include <cmath>
#include <emmintrin.h>
#include <functional>
#include <getfem/getfem_assembling.h>
#include <getfem/getfem_derivatives.h>
#include <getfem/getfem_export.h>
#include <getfem/getfem_interpolation.h>
#include <getfem/getfem_mesh.h>
#include <getfem/getfem_mesh_fem.h>
#include <getfem/getfem_mesh_im.h>
#include <getfem/getfem_models.h>
#include <getfem/getfem_regular_meshes.h>
#include <gmm/gmm.h>
#include <gmm/gmm_iter.h>
#include <gmm/gmm_solver_cg.h>
#include <gmm/gmm_superlu_interface.h>
#include <iostream>
#include <vector>

// MPI并行化头文件
#ifdef GETFEM_PARA_LEVEL
#if GETFEM_PARA_LEVEL > 0
#include <mpi.h>
#include <getfem/getfem_parallel.h>
#endif
#endif

// Dirac线源求解器（3D版本，支持多条曲线）- MPI并行版本
class DiracSourceSolver3D {
public:
    DiracSourceSolver3D(getfem::mesh& mesh, int degree = 1)
        : mesh_(mesh), mf_(mesh), mim_(mesh), mpi_rank_(0), mpi_size_(1) {
        
        // MPI初始化检查
        int mpi_initialized = 0;
#ifdef GETFEM_PARA_LEVEL
#if GETFEM_PARA_LEVEL > 0
        MPI_Initialized(&mpi_initialized);
        if (mpi_initialized) {
            MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank_);
            MPI_Comm_size(MPI_COMM_WORLD, &mpi_size_);
        }
#endif
#endif
        
        // 设置有限元（3D四面体）- 使用fem_descriptor
        std::string fem_desc;
        if (degree == 1) {
            fem_desc = "FEM_PK(3,1)";  // 3D P1 Lagrange元
        } else if (degree == 2) {
            fem_desc = "FEM_PK(3,2)";  // 3D P2 Lagrange元
        } else {
            fem_desc = "FEM_PK(3," + std::to_string(degree) + ")";
        }
        mf_.set_finite_element(getfem::fem_descriptor(fem_desc));
        
        // 设置积分方法（3D四面体）- 使用int_method_descriptor
        std::string im_desc;
        if (degree == 1) {
            im_desc = "IM_TETRAHEDRON(1)";  // 对于P1元，1阶积分足够
        } else if (degree == 2) {
            im_desc = "IM_TETRAHEDRON(5)";  // 对于P2元，需要更高阶积分
        } else {
            im_desc = "IM_TETRAHEDRON(" + std::to_string(2*degree-1) + ")";
        }
        mim_.set_integration_method(getfem::int_method_descriptor(im_desc));
        
        size_t n_dof = mf_.nb_dof();
        K.resize(n_dof, n_dof);
        F.resize(n_dof, 0.0);
        U.resize(n_dof, 0.0);
        
        if (mpi_rank_ == 0 || !mpi_initialized) {
            std::cout << "  FEM: " << fem_desc << ", IM: " << im_desc 
                      << ", DOFs: " << n_dof;
#ifdef GETFEM_PARA_LEVEL
#if GETFEM_PARA_LEVEL > 0
            if (mpi_initialized) {
                std::cout << " (MPI rank " << mpi_rank_ << "/" << mpi_size_ << ")";
            }
#endif
#endif
            std::cout << std::endl;
        }
    }
    
    // 添加参数曲线源（不带导数，使用数值微分）
    void add_parametric_source(const std::function<void(double, double &, double &, double &)> &curve,
                               const std::function<double(double)> &f_func,
                               double t_start = 0.0,
                               double t_end = 1.0,
                               int n_points = 100)
    {
        parametric_sources_.push_back({curve, nullptr, f_func, t_start, t_end, n_points});
    }

    // 添加参数曲线源（带导数函数）
    void add_parametric_source_with_derivative(
        const std::function<void(double, double&, double&, double&)>& curve,
        const std::function<void(double, double&, double&, double&)>& derivative,
        const std::function<double(double)>& f_func,
        double t_start = 0.0, double t_end = 1.0,
        int n_points = 20) {
        
        parametric_sources_.push_back({curve, derivative, f_func, t_start, t_end, n_points});
    }
    
    // 添加多条曲线
    void add_multiple_sources(const std::vector<std::function<void(double, double&, double&, double&)>>& curves,
                             const std::vector<std::function<double(double)>>& f_funcs,
                             double t_start = 0.0, double t_end = 1.0,
                             int n_points = 20) {
        for (size_t i = 0; i < curves.size(); ++i) {
            add_parametric_source(curves[i], f_funcs[i], t_start, t_end, n_points);
        }
    }

    void add_multiple_sources_with_derivative(
        const std::vector<std::function<void(double, double &, double &, double &)>> &curves,
        const std::vector<std::function<void(double, double &, double &, double &)>> &derivatives,
        const std::vector<std::function<double(double)>> &f_funcs,
        double t_start = 0.0,
        double t_end = 1.0,
        int n_points = 20)
    {
        for (size_t i = 0; i < curves.size(); ++i) {
            add_parametric_source_with_derivative(curves[i],
                                                  derivatives[i],
                                                  f_funcs[i],
                                                  t_start,
                                                  t_end,
                                                  n_points);
        }
    }

    // 装配系统 - MPI并行版本
    void assemble() {
        if (mpi_rank_ == 0) {
            std::cout << "Assembling system..." << std::endl;
        }
        
        // 清空系统
        gmm::clear(K);
        std::fill(F.begin(), F.end(), 0.0);
        
        // 装配刚度矩阵 - 使用并行装配
        if (mpi_rank_ == 0) {
            std::cout << "  Assembling stiffness matrix..." << std::endl;
        }
        std::vector<double> ones(mf_.nb_dof(), 1.0);
        
#ifdef GETFEM_PARA_LEVEL
#if GETFEM_PARA_LEVEL > 1
        // 使用并行装配函数
        getfem::asm_stiffness_matrix_for_laplacian(K, mim_, mf_, mf_, ones);
#else
        getfem::asm_stiffness_matrix_for_laplacian(K, mim_, mf_, mf_, ones);
#endif
#else
        getfem::asm_stiffness_matrix_for_laplacian(K, mim_, mf_, mf_, ones);
#endif
        
        // 装配参数曲线源
        if (mpi_rank_ == 0) {
            std::cout << "  Assembling parametric sources..." << std::endl;
        }
        for (const auto& source : parametric_sources_) {
            assemble_parametric_source(source);
        }
        
        // 应用边界条件
        if (mpi_rank_ == 0) {
            std::cout << "  Applying boundary conditions..." << std::endl;
        }
        apply_dirichlet_bc();
        
        // MPI同步（如果需要）
#ifdef GETFEM_PARA_LEVEL
#if GETFEM_PARA_LEVEL > 0
        MPI_Barrier(MPI_COMM_WORLD);
#endif
#endif
    }
    
    // 求解 - MPI并行版本
    void solve() {
        if (mpi_rank_ == 0) {
            std::cout << "Solving linear system..." << std::endl;
            std::cout << "  Matrix: " << K.nrows() << "x" << K.ncols() << std::endl;
            std::cout << "  Sources: " << parametric_sources_.size() << std::endl;
        }
        
        // 清空解向量
        gmm::clear(U);
        
#ifdef GETFEM_PARA_LEVEL
#if GETFEM_PARA_LEVEL > 1
        // 使用并行MUMPS求解器
        if (mpi_rank_ == 0) {
            std::cout << "  Using parallel MUMPS solver..." << std::endl;
        }
        
        // 创建模型并使用并行求解器
        getfem::model model;
        model.add_fem_variable("u", mf_);
        
        // 添加拉普拉斯项
        model.add_initialized_scalar_data("lambda", 1.0);
        model.add_Laplacian_brick(mim_, "u", "lambda");
        
        // 添加源项（需要特殊处理）
        // 注意：在并行版本中，源项需要在所有进程上一致
        for (size_t i = 0; i < parametric_sources_.size(); ++i) {
            const auto& source = parametric_sources_[i];
            // 这里需要将源项添加到模型中
            // 由于源项是Dirac源，需要特殊处理
        }
        
        // 设置边界条件
        dal::bit_vector fixed_dofs;
        // ... 边界条件设置代码
        
        // 使用并行求解器
        getfem::standard_solve(model);
        
        // 从模型获取解
        U = model.real_variable("u");
        
#else
        // 使用直接求解器（SuperLU）
        if (mpi_rank_ == 0) {
            std::cout << "  Using SuperLU direct solver..." << std::endl;
        }

        double rcond = 0.0;
        // int info = gmm::SuperLU_solve(K, U, F, rcond);
        int info = 1;

        if (info == 0) {
            if (mpi_rank_ == 0) {
                std::cout << "  Solution computed with SuperLU" << std::endl;
                std::cout << "  Reciprocal condition number: " << rcond << std::endl;
            }
        } else {
            if (mpi_rank_ == 0) {
                //     std::cout << "  SuperLU failed with info = " << info << std::endl;
                //     std::cout << "  Falling back to conjugate gradient..." << std::endl;
                std::cout << "  Use conjugate gradient method instead..." << std::endl;
            }
            gmm::iteration iter(1e-10, 0, 10000);
            gmm::identity_matrix P;
            gmm::cg(K, U, F, P, iter);
            if (mpi_rank_ == 0) {
                std::cout << "  Converged in " << iter.get_iteration() << " iterations"
                          << std::endl;
            }
        }
#endif
#else
        // 非并行版本
        if (mpi_rank_ == 0) {
            std::cout << "  Using SuperLU direct solver..." << std::endl;
        }
        
        double rcond = 0.0;
        int info = gmm::SuperLU_solve(K, U, F, rcond);
        
        if (info == 0) {
            if (mpi_rank_ == 0) {
                std::cout << "  Solution computed with SuperLU" << std::endl;
                std::cout << "  Reciprocal condition number: " << rcond << std::endl;
            }
        } else {
            if (mpi_rank_ == 0) {
                std::cout << "  SuperLU failed with info = " << info << std::endl;
                std::cout << "  Falling back to conjugate gradient..." << std::endl;
            }
            gmm::iteration iter(1e-10, 0, 10000);
            gmm::identity_matrix P;
            gmm::cg(K, U, F, P, iter);
            if (mpi_rank_ == 0) {
                std::cout << "  Converged in " << iter.get_iteration() << " iterations" << std::endl;
            }
        }
#endif
    }
    
    // 保存结果
    void save_vtk(const std::string& filename) {
        getfem::vtk_export exp(filename.c_str());
        exp.exporting(mf_);
        exp.write_point_data(mf_, U, "solution");
        if (mpi_rank_ == 0) {
            std::cout << "  Saved to " << filename << std::endl;
        }
    }
    
    const std::vector<double>& solution() const { return U; }
    
    // 获取有限元空间
    const getfem::mesh_fem& get_mesh_fem() const { return mf_; }
    
    // 计算L2误差
    double compute_l2_error(const std::function<double(double, double, double)>& exact) {
        std::vector<double> exact_vec(mf_.nb_dof());
        for (size_t i = 0; i < mf_.nb_dof(); ++i) {
            bgeot::base_node pt = mf_.point_of_basic_dof(i);
            exact_vec[i] = exact(pt[0], pt[1], pt[2]);
        }
        
        double error = getfem::asm_L2_dist(mim_, mf_, U, mf_, exact_vec);
        return error;
    }
    
    // 保存解向量到文件（简化版，用于调试）
    void save_solution(const std::string& filename) {
        if (mpi_rank_ == 0) {
            std::ofstream file(filename);
            if (file) {
                file << U.size() << std::endl;
                for (size_t i = 0; i < U.size(); ++i) {
                    file << U[i] << std::endl;
                }
            }
        }
    }
    
    // 从文件加载解向量
    void load_solution(const std::string& filename) {
        if (mpi_rank_ == 0) {
            std::ifstream file(filename);
            if (file) {
                size_t size;
                file >> size;
                if (size != U.size()) {
                    throw std::runtime_error("Solution size mismatch: expected " + 
                                           std::to_string(U.size()) + 
                                           ", got " + std::to_string(size));
                }
                for (size_t i = 0; i < size; ++i) {
                    file >> U[i];
                }
                // 调试：输出前几个值
                std::cout << "  Loaded solution: size=" << size 
                          << ", first values: " << U[0] << ", " << U[1] 
                          << ", " << U[2] << ", " << U[3] << std::endl;
            } else {
                throw std::runtime_error("Failed to open file: " + filename);
            }
        }
    }
    

    

    
    // 计算每条曲线对解的贡献
    std::vector<double> compute_source_contributions() {
        std::vector<double> contributions(parametric_sources_.size(), 0.0);
        
        // 为每个源单独处理
        for (size_t src_idx = 0; src_idx < parametric_sources_.size(); ++src_idx) {
            const auto& source = parametric_sources_[src_idx];
            double dt = (source.t_end - source.t_start) / source.n_points;
            
            // 存储所有点
            std::vector<bgeot::base_node> points;
            for (int i = 0; i < source.n_points; ++i) {
                double t = source.t_start + (i + 0.5) * dt;
                double x, y, z;
                source.curve(t, x, y, z);
                points.push_back(bgeot::base_node(x, y, z));
            }
            
            // 创建 mesh_trans_inv 对象来分布点
            getfem::mesh_trans_inv mti(mesh_, 1e-12);
            
            // 添加所有点到 mesh_trans_inv
            for (const auto& point : points) {
                mti.add_point(point);
            }
            
            // 分布点到网格上（extrapolation=0 表示只处理内部点）
            mti.distribute(0);
            
            // 处理分布后的点
            dal::bit_vector cvlst = mesh_.convex_index();
            std::vector<size_t> itab;
            
            for (dal::bv_visitor cv(cvlst); !cv.finished(); ++cv) {
                // 获取当前四面体上的点
                mti.points_on_convex(cv, itab);
                if (itab.size() == 0) continue;
                
                // 获取四面体的顶点
                std::vector<size_t> pts_idx = mesh_.ind_points_of_convex(cv);
                
                // 处理当前四面体上的每个点
                for (size_t ipt : itab) {
                    // 获取点在参考坐标中的位置
                    const bgeot::base_node& ref_coord = mti.reference_coords()[ipt];
                    
                    // 对于 P1 有限元，基函数值就是重心坐标
                    // 参考坐标就是重心坐标（对于四面体）
                    std::vector<double> barycentric_coords(4, 0.0);
                    if (ref_coord.size() == 3) {
                        // 四面体的重心坐标：λ0 = 1 - ξ - η - ζ, λ1 = ξ, λ2 = η, λ3 = ζ
                        barycentric_coords[0] = 1.0 - ref_coord[0] - ref_coord[1] - ref_coord[2];
                        barycentric_coords[1] = ref_coord[0];
                        barycentric_coords[2] = ref_coord[1];
                        barycentric_coords[3] = ref_coord[2];
                    }
                    
                    // 获取单元上的局部自由度编号
                    getfem::mesh_fem::ind_dof_ct local_dofs = mf_.ind_basic_dof_of_element(cv);
                    
                    // 计算基函数在参考点处的值
                    if (local_dofs.size() > 0) {
                        getfem::pfem pf = mf_.fem_of_element(cv);
                        bgeot::base_tensor phi;
                        pf->base_value(ref_coord, phi);
                        
                        // 计算贡献（使用解向量U）
                        for (size_t j = 0; j < local_dofs.size(); ++j) {
                            size_t dof_idx = local_dofs[j];
                            if (dof_idx < U.size()) {
                                contributions[src_idx] += std::abs(U[dof_idx]) * phi[j];
                            }
                        }
                    }
                }
            }
        }
        
        return contributions;
    }
    
private:
    struct ParametricSource {
        std::function<void(double, double&, double&, double&)> curve;
        std::function<void(double, double&, double&, double&)> derivative; // 可选的导数函数
        std::function<double(double)> f_func;
        double t_start, t_end;
        int n_points;
    };
    
    getfem::mesh& mesh_;
    getfem::mesh_fem mf_;
    getfem::mesh_im mim_;
    std::vector<ParametricSource> parametric_sources_;
    
    // MPI相关变量
    int mpi_rank_;
    int mpi_size_;
    
    gmm::row_matrix<gmm::rsvector<double>> K;
    std::vector<double> F;
    std::vector<double> U;
    
    // 装配参数曲线源 - 3D版本（改进版：使用重心坐标）
    void assemble_parametric_source(const ParametricSource& source) {
        double dt = (source.t_end - source.t_start) / source.n_points;
        
        // 存储每个点的权重和参数信息
        struct PointInfo {
            bgeot::base_node point;
            double weight;
            double t;
        };
        
        std::vector<PointInfo> point_infos;
        
        // 对于每个曲线点
        for (int i = 0; i < source.n_points; ++i) {
            double t = source.t_start + (i + 0.5) * dt; // 中点积分
            
            // 计算曲线上的点
            double x, y, z;
            source.curve(t, x, y, z);
            bgeot::base_node P(x, y, z);
            
            // 计算曲线导数（用于弧长）
            double dx_dt, dy_dt, dz_dt;
            if (source.derivative) {
                // 使用用户提供的导数函数
                source.derivative(t, dx_dt, dy_dt, dz_dt);
            } else {
                // 数值微分
                double t1 = t - 0.001;
                double t2 = t + 0.001;
                double x1, y1, z1, x2, y2, z2;
                source.curve(t1, x1, y1, z1);
                source.curve(t2, x2, y2, z2);
                
                dx_dt = (x2 - x1) / 0.002;
                dy_dt = (y2 - y1) / 0.002;
                dz_dt = (z2 - z1) / 0.002;
            }
            
            double ds_dt = std::sqrt(dx_dt*dx_dt + dy_dt*dy_dt + dz_dt*dz_dt);
            
            // 积分权重：dt * ds_dt * f(t)
            double weight = dt * ds_dt * source.f_func(t);
            
            // 存储点信息
            point_infos.push_back({P, weight, t});
        }
        
        // 创建 mesh_trans_inv 对象来分布点
        getfem::mesh_trans_inv mti(mesh_, 1e-12);
        
        // 添加所有点到 mesh_trans_inv
        for (const auto& info : point_infos) {
            mti.add_point(info.point);
        }
        
        // 分布点到网格上（extrapolation=1 表示允许边界点）
        mti.distribute(1);
        
        // 处理分布后的点
        dal::bit_vector cvlst = mesh_.convex_index();
        std::vector<size_t> itab;
        
        for (dal::bv_visitor cv(cvlst); !cv.finished(); ++cv) {
            // 获取当前四面体上的点
            mti.points_on_convex(cv, itab);
            if (itab.size() == 0) continue;
            
            // 获取四面体的顶点
            std::vector<size_t> pts_idx = mesh_.ind_points_of_convex(cv);
            
            // 处理当前四面体上的每个点
            for (size_t ipt : itab) {
                // 获取点在参考坐标中的位置
                const bgeot::base_node& ref_coord = mti.reference_coords()[ipt];
                
                // 获取该点的权重信息
                if (ipt >= point_infos.size()) continue;
                const auto& info = point_infos[ipt];
                double weight = info.weight;
                
                // 对于 P1 有限元，基函数值就是重心坐标
                // 参考坐标就是重心坐标（对于四面体）
                std::vector<double> barycentric_coords(4, 0.0);
                if (ref_coord.size() == 3) {
                    // 四面体的重心坐标：λ0 = 1 - ξ - η - ζ, λ1 = ξ, λ2 = η, λ3 = ζ
                    barycentric_coords[0] = 1.0 - ref_coord[0] - ref_coord[1] - ref_coord[2];
                    barycentric_coords[1] = ref_coord[0];
                    barycentric_coords[2] = ref_coord[1];
                    barycentric_coords[3] = ref_coord[2];
                }
                
                // 获取单元上的局部自由度编号
                getfem::mesh_fem::ind_dof_ct local_dofs = mf_.ind_basic_dof_of_element(cv);
                
                // 对于P1元，局部自由度数量等于顶点数量
                // 对于P2元，局部自由度数量更多（包括边中点）
                // 使用有限元基函数在参考点处的值作为权重
                if (local_dofs.size() > 0) {
                    // 获取有限元描述符
                    getfem::pfem pf = mf_.fem_of_element(cv);
                    
                    // 计算基函数在参考点处的值
                    bgeot::base_tensor phi;
                    pf->base_value(ref_coord, phi);
                    
                    // 将权重分配到自由度上
                    for (size_t j = 0; j < local_dofs.size(); ++j) {
                        size_t dof_idx = local_dofs[j];
                        if (dof_idx < F.size()) {
                            F[dof_idx] += weight * phi[j];
                        }
                    }
                }
            }
        }
    }
    
    // 计算点在四面体中的重心坐标
    std::vector<double> compute_barycentric_coords(const bgeot::base_node& A, const bgeot::base_node& B,
                                                  const bgeot::base_node& C, const bgeot::base_node& D,
                                                  const bgeot::base_node& P) {
        std::vector<double> coords(4, 0.0);
        
        // 计算四面体的体积
        auto volume = [](const bgeot::base_node& v1, const bgeot::base_node& v2,
                         const bgeot::base_node& v3, const bgeot::base_node& v4) -> double {
            bgeot::base_node v21 = v2 - v1;
            bgeot::base_node v31 = v3 - v1;
            bgeot::base_node v41 = v4 - v1;
            
            // 计算标量三重积：|(v21 × v31) · v41| / 6
            double cross_x = v21[1]*v31[2] - v21[2]*v31[1];
            double cross_y = v21[2]*v31[0] - v21[0]*v31[2];
            double cross_z = v21[0]*v31[1] - v21[1]*v31[0];
            
            return std::abs(cross_x*v41[0] + cross_y*v41[1] + cross_z*v41[2]) / 6.0;
        };
        
        double V = volume(A, B, C, D);
        
        if (V < 1e-12) {
            return coords; // 退化的四面体
        }
        
        // 计算重心坐标（子四面体体积与总体积之比）
        coords[0] = volume(P, B, C, D) / V;
        coords[1] = volume(A, P, C, D) / V;
        coords[2] = volume(A, B, P, D) / V;
        coords[3] = volume(A, B, C, P) / V;
        
        return coords;
    }
    
    // 简单查找最近节点（回退方法）
    size_t find_nearest_node_simple(double x, double y, double z) {
        size_t nearest = 0;
        double min_dist = 1e10;
        
        for (size_t i = 0; i < mesh_.points().size(); ++i) {
            bgeot::base_node pt = mesh_.points()[i];
            double dist = (pt[0] - x)*(pt[0] - x) + (pt[1] - y)*(pt[1] - y) + (pt[2] - z)*(pt[2] - z);
            if (dist < min_dist) {
                min_dist = dist;
                nearest = i;
            }
        }
        
        return nearest;
    }

    // 查找点对应的自由度（对于P1 Lagrange元）- 保留作为参考
    size_t find_dof_for_point(size_t point_idx) {
        // 对于P1 Lagrange元，每个节点对应一个自由度
        // 我们需要找到这个点对应的自由度索引
        
        bgeot::base_node mesh_pt = mesh_.points()[point_idx];
        
        // 遍历所有自由度
        for (size_t i = 0; i < mf_.nb_dof(); ++i) {
            try {
                bgeot::base_node pt = mf_.point_of_basic_dof(i);
                
                // 检查点是否相同（使用容差）
                double eps = 1e-10;
                if (std::abs(pt[0] - mesh_pt[0]) < eps &&
                    std::abs(pt[1] - mesh_pt[1]) < eps &&
                    std::abs(pt[2] - mesh_pt[2]) < eps) {
                    return i;
                }
            } catch (...) {
                // 如果无法获取点的坐标，继续
                continue;
            }
        }
        
        return size_t(-1); // 未找到
    }
    
    // 应用Dirichlet边界条件（3D立方体）- 支持任意阶有限元
    void apply_dirichlet_bc() {
        dal::bit_vector fixed_dofs;
        double eps = 1e-10;
        
        // 检查所有自由度对应的点是否在边界上
        for (size_t i = 0; i < mf_.nb_dof(); ++i) {
            try {
                bgeot::base_node pt = mf_.point_of_basic_dof(i);
                double x = pt[0];
                double y = pt[1];
                double z = pt[2];
                
                // 检查是否在边界上（使用容差）
                // 单位立方体边界：x=0, x=1, y=0, y=1, z=0, z=1
                if (std::abs(x - 0.0) < eps || std::abs(x - 1.0) < eps ||
                    std::abs(y - 0.0) < eps || std::abs(y - 1.0) < eps ||
                    std::abs(z - 0.0) < eps || std::abs(z - 1.0) < eps) {
                    fixed_dofs.add(i);
                }
            } catch (...) {
                // 如果无法获取点的坐标，跳过这个自由度
                std::cout << i << "点未获取" << std::endl;
                continue;
            }
        }
        
        std::cout << "    Fixed " << fixed_dofs.card() << " boundary DOFs" << std::endl;
        
        // 验证边界条件数量（对于单位立方体，应该有大约6*n^(2/3)个边界点）
        size_t n_dof = mf_.nb_dof();
        size_t expected_boundary = 6 * std::pow(n_dof, 2.0/3.0);
        if (std::abs((int)fixed_dofs.card() - (int)expected_boundary) > 0.2 * expected_boundary) {
            std::cout << "    WARNING: Expected about " << expected_boundary 
                      << " boundary DOFs, got " << fixed_dofs.card() << std::endl;
        }
        
        // 修改矩阵和右端项
        for (dal::bv_visitor dof(fixed_dofs); !dof.finished(); ++dof) {
            gmm::clear(gmm::mat_row(K, dof));
            K(dof, dof) = 1.0;
            F[dof] = 0.0;
        }
    }
};

// 创建3D网格（单位立方体）- 使用标准四面体分解
getfem::mesh create_mesh_3d(int n) {
    getfem::mesh mesh;
    
    // 使用GetFEM内置的规则网格生成函数
    bgeot::pgeometric_trans pgt = bgeot::simplex_geotrans(3, 1);
    std::vector<size_t> nsubdiv = {static_cast<size_t>(n), static_cast<size_t>(n), static_cast<size_t>(n)};
    regular_unit_mesh(mesh, nsubdiv, pgt);
    
    std::cout << "  3D mesh created: " << mesh.points().size() << " points, " 
              << mesh.convex_index().size() << " tetrahedra" << std::endl;
    return mesh;
}

std::vector<int> generatePowerSeriesFrom2(int max_value)
{
    std::vector<int> result;

    if (max_value < 2) {
        return result; // 返回空列表
    }

    int value = 2; // 从2开始
    while (value < max_value) {
        result.push_back(value);
        value *= 2;
    }

    return result;
}

// 测试函数（3D版本）- MPI并行版本
int main(int argc, char *argv[]) {
        // MPI初始化
        int mpi_initialized = 0;
#ifdef GETFEM_PARA_LEVEL
#if GETFEM_PARA_LEVEL > 0
        MPI_Init(&argc, &argv);
        MPI_Initialized(&mpi_initialized);
        
        int mpi_rank = 0, mpi_size = 1;
        if (mpi_initialized) {
            MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
            MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);
        }
        
        if (mpi_rank == 0) {
            std::cout << "Dirac Source Solver 3D with Multiple Parametric Curves - MPI Parallel Version" << std::endl;
            std::cout << "=====================================================" << std::endl;
            std::cout << "  MPI processes: " << mpi_size << std::endl;
        }
#else
        std::cout << "Dirac Source Solver 3D with Multiple Parametric Curves" << std::endl;
        std::cout << "=====================================================" << std::endl;
#endif
#else
        std::cout << "Dirac Source Solver 3D with Multiple Parametric Curves" << std::endl;
        std::cout << "=====================================================" << std::endl;
#endif

        {
            int local_mpi_rank = 0;
#ifdef GETFEM_PARA_LEVEL
#if GETFEM_PARA_LEVEL > 0
            if (mpi_initialized) {
                MPI_Comm_rank(MPI_COMM_WORLD, &local_mpi_rank);
            }
#endif
#endif
            
            std::cout << "\nTest 4: 3D Convergence analysis" << std::endl;
            
            // 配置参数 - 可以通过命令行参数控制
            bool recompute_fine = true;      // 是否重新计算细网格解
            bool save_results = true;        // 是否保存结果
            bool load_fine_solution = false; // 是否加载已保存的细网格

            int scale_factor = 1000;

            // std::vector<int> mesh_sizes = {2, 4, 8, 16, 32};
            std::vector<double> radii = {0.3, 0.4};

            cmdline::parser cmd_parser;
            cmd_parser.add<int>("degree", 'd', "P degree", false, 1);
            cmd_parser.add<int>("n-fine", 'n', "fine mesh n", false, 64);
            cmd_parser.set_program_name("dirac_3d");
            cmd_parser.add("load", 'l', "Load Data");
            cmd_parser.add("recompute", 'r', "recompute data");
            cmd_parser.add("no-save", 0, "don't save data");

            bool ok = cmd_parser.parse(argc, argv);

            if (!ok) {
                std::cerr << cmd_parser.error() << std::endl << cmd_parser.usage();
                return 0;
            }

            int p_degree = cmd_parser.get<int>("degree");
            int fine_n = cmd_parser.get<int>("n-fine"); // 改为P2有限元

            std::vector<int> mesh_sizes = generatePowerSeriesFrom2(fine_n);

            // bool load_fine_solution = cmd_parser.get<bool>("load", 'l', "load data", false, false);
            // bool recompute_fine = cmd_parser.get<bool>("recompute",
            //                                            'r',
            //                                            "recompute data",
            //                                            false,
            //                                            true);
            // bool save_results = cmd_parser.get<bool>("save", 's', "save data", false, true);

            if (load_fine_solution) {
                recompute_fine = false;
            }

            if (cmd_parser.exist("load")) {
                load_fine_solution = true;
                recompute_fine = false;
            } else if (cmd_parser.exist("recompute")) {
                recompute_fine = true;
                load_fine_solution = false;
            } else if (cmd_parser.exist("no-save")) {
                save_results = false;
            }

            std::cout << "  Configuration: ";
            if (load_fine_solution) std::cout << "LOAD existing solution, ";
            if (recompute_fine) std::cout << "RECOMPUTE solution, ";
            if (save_results) std::cout << "SAVE results";
            std::cout << "Mesh sizes: {";

            for (int num : mesh_sizes)
                std::cout << num << ", ";
            std::cout << "}" << std::endl;

            // // 简单的直线源（定义在外面以便重用）
            // auto line_curve = [](double t, double &x, double &y, double &z) {
            //     x = 0.5;
            //     y = 0.5;
            //     z = 0.25 + t * 0.5;
            // };
            auto curve1 = [](double t, double &x, double &y, double &z) {
                x = 0.5 + 0.1 * (1 - t) * std::sin(4 * M_PI * t);
                y = 0.5 + 0.1 * (1 - t) * std::cos(4 * M_PI * t);
                z = 0.3 + t;
            };
            auto curve2 = [](double t, double &x, double &y, double &z) {
                x = 0.5 + 0.1 * (1 - t) * std::cos(4 * M_PI * t);
                y = 0.3 + t;
                z = 0.5 + 0.1 * (1 - t) * std::sin(4 * M_PI * t);
            };
            auto curve3 = [](double t, double &x, double &y, double &z) {
                x = 0.3 + t;
                y = 0.5 + 0.1 * (1 - t) * std::sin(4 * M_PI * t);
                z = 0.5 + 0.1 * (1 - t) * std::cos(4 * M_PI * t);
            };
            auto curve1_derv = [](double t, double &x, double &y, double &z) {
                x = -0.1 * std::sin(4 * M_PI * t) + 0.4 * M_PI * (1 - t) * std::cos(4 * M_PI * t);
                y = -0.1 * std::cos(4 * M_PI * t) - 0.4 * M_PI * (1 - t) * std::sin(4 * M_PI * t);
                z = 1;
            };
            auto curve2_derv = [](double t, double &x, double &y, double &z) {
                x = -0.1 * std::cos(4 * M_PI * t) - 0.4 * M_PI * (1 - t) * std::sin(4 * M_PI * t);
                y = 1;
                z = -0.1 * std::sin(4 * M_PI * t) + 0.4 * M_PI * (1 - t) * std::cos(4 * M_PI * t);
            };
            auto curve3_derv = [](double t, double &x, double &y, double &z) {
                x = 1;
                y = -0.1 * std::sin(4 * M_PI * t) + 0.4 * M_PI * (1 - t) * std::cos(4 * M_PI * t);
                z = 0.1 * std::cos(4 * M_PI * t) - 0.4 * M_PI * (1 - t) * std::sin(4 * M_PI * t);
            };

            std::vector<std::function<void(double, double &, double &, double &)>> curves = {curve1,
                                                                                             curve2,
                                                                                             curve3};
            std::vector<std::function<void(double, double &, double &, double &)>> curve_dervs
                = {curve1_derv, curve2_derv, curve3_derv};

            std::vector<std::function<double(double)>> strengths = {[](double t) { return 1.6; },
                                                                    [](double t) { return 0.8; },
                                                                    [](double t) { return 1.2; }};

            std::cout << "  Computing reference solution on " << fine_n << "^3 mesh..."
                      << std::endl;
            getfem::mesh fine_mesh = create_mesh_3d(fine_n);
            DiracSourceSolver3D fine_solver(fine_mesh, p_degree);
            
            const std::vector<double>* U_fine_ptr = nullptr;
            const getfem::mesh_fem* mf_fine_ptr = nullptr;
            
            // 检查是否加载已保存的解
            std::string fine_solution_file = "fine_solution_" + std::to_string(fine_n) + ".bin";
            if (load_fine_solution && std::ifstream(fine_solution_file).good()) {
                std::cout << "  Loading saved fine solution from " << fine_solution_file << std::endl;
                try {
                    fine_solver.load_solution(fine_solution_file);
                    U_fine_ptr = &fine_solver.solution();
                    mf_fine_ptr = &fine_solver.get_mesh_fem();
                    std::cout << "  Fine solution loaded successfully" << std::endl;
                    recompute_fine = false;
                } catch (const std::exception &e) {
                    std::cout << "  Failed to load fine solution: " << e.what() << std::endl;
                    recompute_fine = true;
                }
            }
            
            if (recompute_fine) {
                // 简单的直线源

                // fine_solver.add_parametric_source(
                //     line_curve, [](double t) { return 1.0; }, 0.0, 1.0, fine_n * 1000 * p_degree);
                fine_solver.add_multiple_sources_with_derivative(curves,
                                                                 curve_dervs,
                                                                 strengths,
                                                                 0.0,
                                                                 0.4,
                                                                 fine_n * scale_factor * p_degree);

                fine_solver.assemble();
                fine_solver.solve();
                U_fine_ptr = &fine_solver.solution();
                mf_fine_ptr = &fine_solver.get_mesh_fem();
                
                std::cout << "  Reference solution computed" << std::endl;
                
                // 保存细网格解
                if (save_results) {
                    std::cout << "  Saving fine solution to " << fine_solution_file << std::endl;
                    fine_solver.save_solution(fine_solution_file);
                }
            }
            
            // 确保有有效的指针
            if (!U_fine_ptr || !mf_fine_ptr) {
                throw std::runtime_error("Failed to get fine solution");
            }
            const auto& U_fine_ref = *U_fine_ptr;
            const auto& mf_fine_ref = *mf_fine_ptr;
            
            // 测试不同粗网格（只包含比细网格更粗的网格）
            std::vector<double> l2_errors;
            std::vector<double> h1_errors;
            std::vector<double> hs;
            std::vector<std::vector<double>> coarse_solutions;
            std::vector<getfem::mesh> coarse_meshes;
            std::vector<std::vector<double>> all_l2_errors_by_radius(radii.size());
            std::vector<std::vector<double>> all_h1_errors_by_radius(radii.size());
            
            for (int n : mesh_sizes) {
                std::cout << "  Mesh: " << n << "^3" << std::endl;
                getfem::mesh mesh = create_mesh_3d(n);
                DiracSourceSolver3D solver(mesh, p_degree);

                // solver.add_parametric_source(
                //     line_curve, [](double t) { return 1.0; }, 0.0, 1.0, n * 1000 * p_degree);
                solver.add_multiple_sources_with_derivative(curves,
                                                            curve_dervs,
                                                            strengths,
                                                            0.0,
                                                            0.4,
                                                            fine_n * scale_factor * p_degree);

                solver.assemble();
                solver.solve();
                const auto& U_coarse = solver.solution();
                
                // 保存解和网格
                coarse_solutions.push_back(U_coarse);
                coarse_meshes.push_back(mesh);

                // // 保存当前网格的解用于可视化
                // solver.save_vtk("test_3d_convergence_n" + std::to_string(n) + ".vtk");

                // 使用getfem插值和范数计算误差
                // 将粗网格解插值到细网格上
                getfem::mesh_fem mf_fine(fine_mesh);
                mf_fine.set_finite_element(getfem::fem_descriptor("FEM_PK(3," + std::to_string(p_degree) + ")"));
                
                std::vector<double> U_coarse_interp(mf_fine.nb_dof(), 0.0);
                getfem::interpolation(solver.get_mesh_fem(), mf_fine, U_coarse, U_coarse_interp, p_degree);
                
                // 将细网格解也放到相同的有限元空间中
                std::vector<double> U_fine_vec(mf_fine.nb_dof(), 0.0);
                getfem::interpolation(fine_solver.get_mesh_fem(), mf_fine, U_fine_ref, U_fine_vec, p_degree);
                
                // 计算整体L2和H1误差
                getfem::mesh_im mim_fine(fine_mesh);
                std::string im_desc_fine;
                if (p_degree == 1) {
                    im_desc_fine = "IM_TETRAHEDRON(5)";
                } else if (p_degree == 2) {
                    im_desc_fine = "IM_TETRAHEDRON(5)";
                } else {
                    im_desc_fine = "IM_TETRAHEDRON(" + std::to_string(2*p_degree-1) + ")";
                }
                mim_fine.set_integration_method(getfem::int_method_descriptor(im_desc_fine));
                
                double l2_error = getfem::asm_L2_dist(mim_fine, mf_fine, U_coarse_interp, mf_fine, U_fine_vec);
                double h1_error = getfem::asm_H1_semi_dist(mim_fine, mf_fine, U_coarse_interp, mf_fine, U_fine_vec);
                
                // 计算多个排除半径的L2和H1误差
                std::vector<double> l2_errors_by_radius(radii.size(), 0.0);
                std::vector<double> h1_errors_by_radius(radii.size(), 0.0);
                
                for (size_t r_idx = 0; r_idx < radii.size(); ++r_idx) {
                    double radius = radii[r_idx];
                    
                    // 创建特征函数：在排除半径外为1，在内为0
                    getfem::mesh_fem mf_chi(fine_mesh);
                    mf_chi.set_finite_element(getfem::fem_descriptor("FEM_PK(3," + std::to_string(p_degree) + ")"));
                    std::vector<double> CHI(mf_chi.nb_dof(), 1.0);
                    
                    // 标记排除半径内的自由度
                    for (size_t i = 0; i < mf_chi.nb_dof(); ++i) {
                        bgeot::base_node pt = mf_chi.point_of_basic_dof(i);
                        double x = pt[0];
                        double y = pt[1];
                        double z = pt[2];
                        
                        // 计算点到直线的最短距离
                        // 直线从(0.5, 0.5, 0.25)到(0.5, 0.5, 0.75)
                        double dx = x - 0.5;
                        double dy = y - 0.5;
                        double dz = z - 0.5;
                        // double dist_xy = sqrt(dx*dx + dy*dy);

                        // 计算点在直线方向上的投影
                        // double z_line_start = 0.25;
                        // double z_line_end = 0.75;
                        // double line_length = 0.5;

                        // 计算参数t：点在直线上的投影
                        // double t_proj = (z - z_line_start) / line_length;

                        // double dist_z;
                        // if (t_proj < 0) {
                        //     // 点在起点之前
                        //     dist_z = z_line_start - z;
                        // } else if (t_proj > 1) {
                        //     // 点在终点之后
                        //     dist_z = z - z_line_end;
                        // } else {
                        //     // 点在线段内部，z方向距离为0
                        //     dist_z = 0;
                        // }

                        // 点到直线的最短距离
                        // double dist = sqrt(dist_xy*dist_xy + dist_z*dist_z);
                        double dist = sqrt(dx * dx + dy * dy + dz * dz);

                        bool in_exclusion = (dist < radius);

                        if (in_exclusion) {
                            CHI[i] = 0.0;
                        }
                    }
                    
                    // 将特征函数插值到相同的有限元空间
                    std::vector<double> CHI_interp(mf_fine.nb_dof(), 0.0);
                    getfem::interpolation(mf_chi, mf_fine, CHI, CHI_interp, p_degree);
                    
                    // 使用asm_L2_dist和asm_H1_semi_dist计算排除区域后的误差
                    // 创建排除区域后的解：CHI_interp * U_coarse_interp 和 CHI_interp * U_fine_vec
                    std::vector<double> U_coarse_excluded(mf_fine.nb_dof(), 0.0);
                    std::vector<double> U_fine_excluded(mf_fine.nb_dof(), 0.0);
                    for (size_t i = 0; i < mf_fine.nb_dof(); ++i) {
                        U_coarse_excluded[i] = CHI_interp[i] * U_coarse_interp[i];
                        U_fine_excluded[i] = CHI_interp[i] * U_fine_vec[i];
                    }
                    
                    l2_errors_by_radius[r_idx] = getfem::asm_L2_dist(mim_fine, mf_fine, U_coarse_excluded, mf_fine, U_fine_excluded);
                    h1_errors_by_radius[r_idx] = getfem::asm_H1_semi_dist(mim_fine, mf_fine, U_coarse_excluded, mf_fine, U_fine_excluded);
                }
                
                l2_errors.push_back(l2_error);
                h1_errors.push_back(h1_error);
                hs.push_back(1.0 / n);
                
                // 保存所有半径的误差
                for (size_t r_idx = 0; r_idx < radii.size(); ++r_idx) {
                    all_l2_errors_by_radius[r_idx].push_back(l2_errors_by_radius[r_idx]);
                    all_h1_errors_by_radius[r_idx].push_back(h1_errors_by_radius[r_idx]);
                }
                

                
                std::cout << "    L2 error: " << l2_error << std::endl;
                std::cout << "    H1 semi-norm error: " << h1_error << std::endl;
                std::cout << "    Errors for different radii:" << std::endl;
                for (size_t r_idx = 0; r_idx < radii.size(); ++r_idx) {
                    std::cout << "      radius=" << radii[r_idx] << ": L2=" << l2_errors_by_radius[r_idx] 
                              << ", H1=" << h1_errors_by_radius[r_idx] << std::endl;
                }
            }
            
            // 计算整体收敛阶
            std::cout << "\nOverall convergence rates (relative to fine mesh):" << std::endl;
            std::cout << "\nL2 convergence rates:" << std::endl;
            for (size_t i = 1; i < l2_errors.size(); ++i) {
                double rate = std::log(l2_errors[i-1] / l2_errors[i]) / std::log(hs[i-1] / hs[i]);
                std::cout << "  h = " << hs[i] << ", L2 error = " << l2_errors[i] 
                          << ", rate = " << rate << std::endl;
            }
            std::cout << "\nH1 semi-norm convergence rates:" << std::endl;
            for (size_t i = 1; i < h1_errors.size(); ++i) {
                double rate = std::log(h1_errors[i-1] / h1_errors[i]) / std::log(hs[i-1] / hs[i]);
                std::cout << "  h = " << hs[i] << ", H1 error = " << h1_errors[i] 
                          << ", rate = " << rate << std::endl;
            }
            
            // 计算所有半径的收敛阶
            std::cout << "\nConvergence rates for all exclusion radii:" << std::endl;
            for (size_t r_idx = 0; r_idx < radii.size(); ++r_idx) {
                std::cout << "\n  Radius = " << radii[r_idx] << ":" << std::endl;
                const auto& radius_l2_errors = all_l2_errors_by_radius[r_idx];
                const auto& radius_h1_errors = all_h1_errors_by_radius[r_idx];
                
                if (radius_l2_errors.size() > 1) {
                    std::cout << "    L2 convergence rates:" << std::endl;
                    for (size_t i = 1; i < radius_l2_errors.size(); ++i) {
                        double rate = std::log(radius_l2_errors[i-1] / radius_l2_errors[i]) / std::log(hs[i-1] / hs[i]);
                        std::cout << "      h = " << hs[i] << ", L2 error = " << radius_l2_errors[i] 
                                  << ", rate = " << rate << std::endl;
                    }
                }
                
                if (radius_h1_errors.size() > 1) {
                    std::cout << "    H1 convergence rates:" << std::endl;
                    for (size_t i = 1; i < radius_h1_errors.size(); ++i) {
                        double rate = std::log(radius_h1_errors[i-1] / radius_h1_errors[i]) / std::log(hs[i-1] / hs[i]);
                        std::cout << "      h = " << hs[i] << ", H1 error = " << radius_h1_errors[i] 
                                  << ", rate = " << rate << std::endl;
                    }
                }
            }
            
            // 保存收敛阶结果到文本文件
            if (save_results) {
                std::string results_file = "convergence_results.txt";
                std::cout << "\nSaving convergence results to " << results_file << std::endl;
                
                std::ofstream out(results_file);
                if (out.is_open()) {
                    out << "=== 3D Dirac Source Convergence Analysis Results ===\n\n";
                    out << "Fine mesh size: " << fine_n << "^3\n";
                    out << "Coarse mesh sizes:";
                    for (int n : mesh_sizes) out << " " << n << "^3";
                    out << "\n";
                    out << "Exclusion radii:";
                    for (double r : radii) out << " " << r;
                    out << "\n\n";
                    
                    out << "=== Global Convergence Rates ===\n";
                    out << "L2 convergence rates:\n";
                    for (size_t i = 1; i < l2_errors.size(); ++i) {
                        double rate = std::log(l2_errors[i-1] / l2_errors[i]) / std::log(hs[i-1] / hs[i]);
                        out << "  h = " << hs[i] << ", L2 error = " << l2_errors[i] 
                            << ", rate = " << rate << "\n";
                    }
                    
                    out << "\nH1 semi-norm convergence rates:\n";
                    for (size_t i = 1; i < h1_errors.size(); ++i) {
                        double rate = std::log(h1_errors[i-1] / h1_errors[i]) / std::log(hs[i-1] / hs[i]);
                        out << "  h = " << hs[i] << ", H1 error = " << h1_errors[i] 
                            << ", rate = " << rate << "\n";
                    }
                    
                    out << "\n=== Convergence Rates for All Exclusion Radii ===\n";
                    for (size_t r_idx = 0; r_idx < radii.size(); ++r_idx) {
                        out << "\nRadius = " << radii[r_idx] << ":\n";
                        const auto& radius_l2_errors = all_l2_errors_by_radius[r_idx];
                        const auto& radius_h1_errors = all_h1_errors_by_radius[r_idx];
                        
                        if (radius_l2_errors.size() > 1) {
                            out << "  L2 convergence rates:\n";
                            for (size_t i = 1; i < radius_l2_errors.size(); ++i) {
                                double rate = std::log(radius_l2_errors[i-1] / radius_l2_errors[i]) / std::log(hs[i-1] / hs[i]);
                                out << "    h = " << hs[i] << ", L2 error = " << radius_l2_errors[i] 
                                    << ", rate = " << rate << "\n";
                            }
                        }
                        
                        if (radius_h1_errors.size() > 1) {
                            out << "  H1 convergence rates:\n";
                            for (size_t i = 1; i < radius_h1_errors.size(); ++i) {
                                double rate = std::log(radius_h1_errors[i-1] / radius_h1_errors[i]) / std::log(hs[i-1] / hs[i]);
                                out << "    h = " << hs[i] << ", H1 error = " << radius_h1_errors[i] 
                                    << ", rate = " << rate << "\n";
                            }
                        }
                    }
                    
                    out << "\n=== Raw Error Data ===\n";
                    out << "Mesh sizes:";
                    for (int n : mesh_sizes) out << " " << n;
                    out << "\n";
                    
                    out << "Global L2 errors:";
                    for (double err : l2_errors) out << " " << err;
                    out << "\n";
                    
                    out << "Global H1 errors:";
                    for (double err : h1_errors) out << " " << err;
                    out << "\n";
                    
                    out << "Mesh spacing h:";
                    for (double h : hs) out << " " << h;
                    out << "\n";
                    
                    for (size_t r_idx = 0; r_idx < radii.size(); ++r_idx) {
                        out << "\nRadius " << radii[r_idx] << " L2 errors:";
                        for (double err : all_l2_errors_by_radius[r_idx]) out << " " << err;
                        out << "\nRadius " << radii[r_idx] << " H1 errors:";
                        for (double err : all_h1_errors_by_radius[r_idx]) out << " " << err;
                    }
                    
                    out.close();
                    std::cout << "  Results saved to " << results_file << std::endl;
                } else {
                    std::cout << "  Failed to open results file for writing" << std::endl;
                }
            }
            

            
            // 保存最细的解用于可视化
            std::cout << "\nSaving finest solution for visualization..." << std::endl;
            fine_solver.save_vtk("test_3d_convergence_fine.vtk");

            // // 保存最粗的解用于对比
            if (!coarse_solutions.empty()) {
                DiracSourceSolver3D(coarse_meshes[0], p_degree)
                    .save_vtk("test_3d_convergence_coarse.vtk");
            }
        }
        
        
        return 0;
}
