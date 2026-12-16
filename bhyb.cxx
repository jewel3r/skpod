#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <mpi.h>
#include <omp.h>

using namespace std;

const int K = 20;
const double pi = acos(-1.0);

int main(int argc, char** argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 3) {
        if (rank == 0) {
            cout << "Invalid number of arguments.\n"
                 << "Expected 2 but got " << argc - 1 << '\n';
        }
        MPI_Finalize();
        return 0;
    }

    double L;
    if (string(argv[2]) == "1") {
        L = 1.0;
    } else if (string(argv[2]) == "pi") {
        L = pi;
    } else {
        if (rank == 0) {
            cout << "Invalid value of the second argument.\n"
                 << "Expected either \"1\" or \"pi\" but got " << argv[2] << '\n';
        }
        MPI_Finalize();
        return 0;
    }

    int N;
    try {
        N = stoi(argv[1]);
    } catch (const exception& e) {
        if (rank == 0) {
            cout << "Invalid value of the first argument.\n"
                 << "Expected integer number but got " << argv[1] << '\n';
        }
        MPI_Finalize();
        return 0;
    }

    if (N <= 0) {
        if (rank == 0) {
            cout << "Number of segments expected to be positive but got " << argv[1] << '\n';
        }
        MPI_Finalize();
        return 0;
    }

    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);

    if (dims[0] > N + 1 || dims[1] > N || dims[2] > N + 1) {
        if (rank == 0) {
            cout << "Error: Number of processes (" << size
                 << ") cannot exceed number of grid points (" << N + 1 << ").\n";
        }
        MPI_Finalize();
        return 0;
    }

    double t_init_start = MPI_Wtime();

    int periods[3] = {0, 1, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 1, &cart_comm);
    MPI_Comm_rank(cart_comm, &rank);

    int coords[3];
    MPI_Cart_coords(cart_comm, rank, 3, coords);

    int nbr_xm, nbr_xp, nbr_ym, nbr_yp, nbr_zm, nbr_zp;
    MPI_Cart_shift(cart_comm, 0, 1, &nbr_xm, &nbr_xp);
    MPI_Cart_shift(cart_comm, 1, 1, &nbr_ym, &nbr_yp);
    MPI_Cart_shift(cart_comm, 2, 1, &nbr_zm, &nbr_zp);

    double step = L / N;
    double tau = 0.5 * step / sqrt(3.0);

    int base_x = (N + 1) / dims[0], rem_x = (N + 1) % dims[0];
    int i_start = coords[0] * base_x + min(coords[0], rem_x);
    int local_nx = base_x + (coords[0] < rem_x ? 1 : 0);

    int base_y = N / dims[1], rem_y = N % dims[1];
    int j_start = coords[1] * base_y + min(coords[1], rem_y);
    int local_ny = base_y + (coords[1] < rem_y ? 1 : 0);

    int base_z = (N + 1) / dims[2], rem_z = (N + 1) % dims[2];
    int k_start = coords[2] * base_z + min(coords[2], rem_z);
    int local_nz = base_z + (coords[2] < rem_z ? 1 : 0);

    int dim_x = local_nx + 2;
    int dim_y = local_ny + 2;
    int dim_z = local_nz + 2;

    auto idx = [dim_y, dim_z](int local_i, int local_j, int local_k) {
        return (local_i * dim_y + local_j) * dim_z + local_k;
    };

    auto u_analytical = [L](double x, double y, double z, double t) {
        double a = pi * sqrt(14.0 / (L * L));
        return sin(pi * x / L) * sin(2.0 * pi * y / L) * sin(3.0 * pi * z / L) * cos(a * t);
    };

    int total_local_points = dim_x * dim_y * dim_z;
    vector<double> u_prev(total_local_points, 0.0);
    vector<double> u_curr(total_local_points, 0.0);
    vector<double> u_next(total_local_points, 0.0);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int local_i = 1; local_i <= local_nx; ++local_i) {
        for (int local_j = 1; local_j <= local_ny; ++local_j) {
            int global_i = i_start + local_i - 1;
            int global_j = j_start + local_j - 1;
            for (int local_k = 1; local_k <= local_nz; ++local_k) {
                int global_k = k_start + local_k - 1;
                u_prev[idx(local_i, local_j, local_k)] = u_analytical(global_i * step, global_j * step, global_k * step, 0.0);
                u_curr[idx(local_i, local_j, local_k)] = u_analytical(global_i * step, global_j * step, global_k * step, tau);
            }
        }
    }

    int sz_x = local_ny * local_nz;
    int sz_y = local_nx * local_nz;
    int sz_z = local_nx * local_ny;
    vector<double> s_xm(sz_x), s_xp(sz_x), r_xm(sz_x), r_xp(sz_x);
    vector<double> s_ym(sz_y), s_yp(sz_y), r_ym(sz_y), r_yp(sz_y);
    vector<double> s_zm(sz_z), s_zp(sz_z), r_zm(sz_z), r_zp(sz_z);

    const double step2 = step * step;
    const double tau2 = tau * tau;

    int li_start = (i_start == 0 ? 2 : 1);
    int li_end   = (i_start + local_nx - 1 == N ? local_nx - 1 : local_nx);
    int lk_start = (k_start == 0 ? 2 : 1);
    int lk_end   = (k_start + local_nz - 1 == N ? local_nz - 1 : local_nz);

    MPI_Barrier(cart_comm);
    double start_time = MPI_Wtime();

    double comm_time = 0.0;
    double comp_time = 0.0;

    for (int step_num = 1; step_num < K; ++step_num) {
        double tc0 = MPI_Wtime();

        if (nbr_xm != MPI_PROC_NULL)
            for (int lj = 1; lj <= local_ny; ++lj)
                for (int lk = 1; lk <= local_nz; ++lk)
                    s_xm[(lj - 1) * local_nz + (lk - 1)] = u_curr[idx(1, lj, lk)];
        if (nbr_xp != MPI_PROC_NULL)
            for (int lj = 1; lj <= local_ny; ++lj)
                for (int lk = 1; lk <= local_nz; ++lk)
                    s_xp[(lj - 1) * local_nz + (lk - 1)] = u_curr[idx(local_nx, lj, lk)];

        if (nbr_ym != MPI_PROC_NULL)
            for (int li = 1; li <= local_nx; ++li)
                for (int lk = 1; lk <= local_nz; ++lk)
                    s_ym[(li - 1) * local_nz + (lk - 1)] = u_curr[idx(li, 1, lk)];
        if (nbr_yp != MPI_PROC_NULL)
            for (int li = 1; li <= local_nx; ++li)
                for (int lk = 1; lk <= local_nz; ++lk)
                    s_yp[(li - 1) * local_nz + (lk - 1)] = u_curr[idx(li, local_ny, lk)];

        if (nbr_zm != MPI_PROC_NULL)
            for (int li = 1; li <= local_nx; ++li)
                for (int lj = 1; lj <= local_ny; ++lj)
                    s_zm[(li - 1) * local_ny + (lj - 1)] = u_curr[idx(li, lj, 1)];
        if (nbr_zp != MPI_PROC_NULL)
            for (int li = 1; li <= local_nx; ++li)
                for (int lj = 1; lj <= local_ny; ++lj)
                    s_zp[(li - 1) * local_ny + (lj - 1)] = u_curr[idx(li, lj, local_nz)];

        MPI_Request reqs[12];
        int num_reqs = 0;

        if (nbr_xm != MPI_PROC_NULL) {
            MPI_Irecv(r_xm.data(), sz_x, MPI_DOUBLE, nbr_xm, 0, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(s_xm.data(), sz_x, MPI_DOUBLE, nbr_xm, 1, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_xp != MPI_PROC_NULL) {
            MPI_Irecv(r_xp.data(), sz_x, MPI_DOUBLE, nbr_xp, 1, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(s_xp.data(), sz_x, MPI_DOUBLE, nbr_xp, 0, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_ym != MPI_PROC_NULL) {
            MPI_Irecv(r_ym.data(), sz_y, MPI_DOUBLE, nbr_ym, 2, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(s_ym.data(), sz_y, MPI_DOUBLE, nbr_ym, 3, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_yp != MPI_PROC_NULL) {
            MPI_Irecv(r_yp.data(), sz_y, MPI_DOUBLE, nbr_yp, 3, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(s_yp.data(), sz_y, MPI_DOUBLE, nbr_yp, 2, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_zm != MPI_PROC_NULL) {
            MPI_Irecv(r_zm.data(), sz_z, MPI_DOUBLE, nbr_zm, 4, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(s_zm.data(), sz_z, MPI_DOUBLE, nbr_zm, 5, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_zp != MPI_PROC_NULL) {
            MPI_Irecv(r_zp.data(), sz_z, MPI_DOUBLE, nbr_zp, 5, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(s_zp.data(), sz_z, MPI_DOUBLE, nbr_zp, 4, cart_comm, &reqs[num_reqs++]);
        }

        MPI_Waitall(num_reqs, reqs, MPI_STATUSES_IGNORE);

        if (nbr_xm != MPI_PROC_NULL)
            for (int lj = 1; lj <= local_ny; ++lj)
                for (int lk = 1; lk <= local_nz; ++lk)
                    u_curr[idx(0, lj, lk)] = r_xm[(lj - 1) * local_nz + (lk - 1)];
        if (nbr_xp != MPI_PROC_NULL)
            for (int lj = 1; lj <= local_ny; ++lj)
                for (int lk = 1; lk <= local_nz; ++lk)
                    u_curr[idx(local_nx + 1, lj, lk)] = r_xp[(lj - 1) * local_nz + (lk - 1)];

        if (nbr_ym != MPI_PROC_NULL)
            for (int li = 1; li <= local_nx; ++li)
                for (int lk = 1; lk <= local_nz; ++lk)
                    u_curr[idx(li, 0, lk)] = r_ym[(li - 1) * local_nz + (lk - 1)];
        if (nbr_yp != MPI_PROC_NULL)
            for (int li = 1; li <= local_nx; ++li)
                for (int lk = 1; lk <= local_nz; ++lk)
                    u_curr[idx(li, local_ny + 1, lk)] = r_yp[(li - 1) * local_nz + (lk - 1)];

        if (nbr_zm != MPI_PROC_NULL)
            for (int li = 1; li <= local_nx; ++li)
                for (int lj = 1; lj <= local_ny; ++lj)
                    u_curr[idx(li, lj, 0)] = r_zm[(li - 1) * local_ny + (lj - 1)];
        if (nbr_zp != MPI_PROC_NULL)
            for (int li = 1; li <= local_nx; ++li)
                for (int lj = 1; lj <= local_ny; ++lj)
                    u_curr[idx(li, lj, local_nz + 1)] = r_zp[(li - 1) * local_ny + (lj - 1)];

        double tc1 = MPI_Wtime();
        comm_time += (tc1 - tc0);

        #pragma omp parallel for collapse(2) schedule(static)
        for (int li = li_start; li <= li_end; ++li) {
            for (int lj = 1; lj <= local_ny; ++lj) {
                for (int lk = lk_start; lk <= lk_end; ++lk) {
                    double d2x = (u_curr[idx(li + 1, lj, lk)] - 2.0 * u_curr[idx(li, lj, lk)] + u_curr[idx(li - 1, lj, lk)]) / step2;
                    double d2y = (u_curr[idx(li, lj + 1, lk)] - 2.0 * u_curr[idx(li, lj, lk)] + u_curr[idx(li, lj - 1, lk)]) / step2;
                    double d2z = (u_curr[idx(li, lj, lk + 1)] - 2.0 * u_curr[idx(li, lj, lk)] + u_curr[idx(li, lj, lk - 1)]) / step2;
                    double lapl = d2x + d2y + d2z;

                    u_next[idx(li, lj, lk)] = 2.0 * u_curr[idx(li, lj, lk)] - u_prev[idx(li, lj, lk)] + tau2 * lapl;
                }
            }
        }

        swap(u_prev, u_curr);
        swap(u_curr, u_next);

        comp_time += (MPI_Wtime() - tc1);
    }

    double end_time = MPI_Wtime();

    double T = K * tau;
    double local_err = 0.0;

    #pragma omp parallel for collapse(2) schedule(static) reduction(max:local_err)
    for (int local_i = 1; local_i <= local_nx; ++local_i) {
        for (int local_j = 1; local_j <= local_ny; ++local_j) {
            int global_i = i_start + local_i - 1;
            int global_j = j_start + local_j - 1;
            for (int local_k = 1; local_k <= local_nz; ++local_k) {
                int global_k = k_start + local_k - 1;
                double diff = abs(u_analytical(global_i * step, global_j * step, global_k * step, T) - u_curr[idx(local_i, local_j, local_k)]);
                local_err = max(local_err, diff);
            }
        }
    }

    double global_err = 0.0;
    MPI_Reduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    double t_err_end = MPI_Wtime();

    vector<double>().swap(u_prev);
    vector<double>().swap(u_curr);
    vector<double>().swap(u_next);
    MPI_Comm_free(&cart_comm);
    double t_fin_end = MPI_Wtime();

    double init_time = start_time - t_init_start;
    double elapsed   = end_time - start_time;
    double err_time  = t_err_end - end_time;
    double fin_time  = t_fin_end - t_err_end;

    double max_init, max_elapsed, max_comp, max_comm, max_err_t, max_fin;
    MPI_Reduce(&init_time, &max_init,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&elapsed,   &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp_time, &max_comp,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_time, &max_comm,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&err_time,  &max_err_t,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&fin_time,  &max_fin,     1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        cout << "Error = " << scientific << global_err << '\n';
        cout << "Elapsed time = " << fixed << setprecision(3) << max_elapsed << " seconds\n";
        cout << "Init time = " << fixed << setprecision(6) << max_init << " seconds\n";
        cout << "Compute time = " << max_comp << " seconds\n";
        cout << "Comm time = " << max_comm << " seconds\n";
        cout << "Error time = " << max_err_t << " seconds\n";
        cout << "Finalize time = " << max_fin << " seconds\n";
    }

    MPI_Finalize();
    return 0;
}