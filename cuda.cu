#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <mpi.h>
#include <cuda_runtime.h>

using namespace std;

const int K = 20;
const double pi_host = acos(-1.0);

#define CUDA_CHECK(call) do {                                             \
    cudaError_t err = call;                                               \
    if (err != cudaSuccess) {                                             \
        cerr << "CUDA error at " << __FILE__ << ":" << __LINE__           \
             << " -> " << cudaGetErrorString(err) << '\n';                \
        MPI_Abort(MPI_COMM_WORLD, 1);                                     \
    }                                                                     \
} while (0)

__global__ void init_kernel(
    double* __restrict__ u_prev,
    double* __restrict__ u_curr,
    int local_nx, int local_ny, int local_nz,
    int dim_y, int dim_z,
    int i_start, int j_start, int k_start,
    double step, double L, double a, double tau, double pi_val)
{
    int lk = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int lj = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int li = blockIdx.z * blockDim.z + threadIdx.z + 1;
    if (li > local_nx || lj > local_ny || lk > local_nz) return;

    double x = (i_start + li - 1) * step;
    double y = (j_start + lj - 1) * step;
    double z = (k_start + lk - 1) * step;
    double spatial = sin(pi_val * x / L) * sin(2.0 * pi_val * y / L) * sin(3.0 * pi_val * z / L);

    int id = (li * dim_y + lj) * dim_z + lk;
    u_prev[id] = spatial;
    u_curr[id] = spatial * cos(a * tau);
}

__global__ void step_kernel(
    const double* __restrict__ u_prev,
    const double* __restrict__ u_curr,
    double* __restrict__ u_next,
    int li_start, int li_end,
    int local_ny,
    int lk_start, int lk_end,
    int dim_y, int dim_z,
    double coeff)
{
    int lk = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int lj = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int li = blockIdx.z * blockDim.z + threadIdx.z + 1;

    if (li < li_start || li > li_end || lj > local_ny || lk < lk_start || lk > lk_end) return;

    int id = (li * dim_y + lj) * dim_z + lk;
    int sy = dim_z;
    int sx = dim_y * dim_z;

    double c = u_curr[id];
    double sum_nbrs = u_curr[id + sx] + u_curr[id - sx]
                    + u_curr[id + sy] + u_curr[id - sy]
                    + u_curr[id + 1]  + u_curr[id - 1];

    u_next[id] = 2.0 * c - u_prev[id] + coeff * (sum_nbrs - 6.0 * c);
}

__global__ void pack_x_kernel(const double* __restrict__ u, double* __restrict__ buf, int li, int local_ny, int local_nz, int dim_y, int dim_z)
{
    int lk = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int lj = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (lj > local_ny || lk > local_nz) return;
    buf[(lj - 1) * local_nz + (lk - 1)] = u[(li * dim_y + lj) * dim_z + lk];
}

__global__ void unpack_x_kernel(double* __restrict__ u, const double* __restrict__ buf, int li, int local_ny, int local_nz, int dim_y, int dim_z)
{
    int lk = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int lj = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (lj > local_ny || lk > local_nz) return;
    u[(li * dim_y + lj) * dim_z + lk] = buf[(lj - 1) * local_nz + (lk - 1)];
}

__global__ void pack_y_kernel(const double* __restrict__ u, double* __restrict__ buf, int lj, int local_nx, int local_nz, int dim_y, int dim_z)
{
    int lk = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int li = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (li > local_nx || lk > local_nz) return;
    buf[(li - 1) * local_nz + (lk - 1)] = u[(li * dim_y + lj) * dim_z + lk];
}

__global__ void unpack_y_kernel(double* __restrict__ u, const double* __restrict__ buf, int lj, int local_nx, int local_nz, int dim_y, int dim_z)
{
    int lk = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int li = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (li > local_nx || lk > local_nz) return;
    u[(li * dim_y + lj) * dim_z + lk] = buf[(li - 1) * local_nz + (lk - 1)];
}

__global__ void pack_z_kernel(const double* __restrict__ u, double* __restrict__ buf, int lk, int local_nx, int local_ny, int dim_y, int dim_z)
{
    int lj = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int li = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (li > local_nx || lj > local_ny) return;
    buf[(li - 1) * local_ny + (lj - 1)] = u[(li * dim_y + lj) * dim_z + lk];
}

__global__ void unpack_z_kernel(double* __restrict__ u, const double* __restrict__ buf, int lk, int local_nx, int local_ny, int dim_y, int dim_z)
{
    int lj = blockIdx.x * blockDim.x + threadIdx.x + 1;
    int li = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (li > local_nx || lj > local_ny) return;
    u[(li * dim_y + lj) * dim_z + lk] = buf[(li - 1) * local_ny + (lj - 1)];
}

__global__ void error_stage1_kernel(
    const double* __restrict__ u_curr,
    double* __restrict__ d_stage1,
    int local_nx, int local_ny, int local_nz,
    int dim_y, int dim_z,
    int i_start, int j_start, int k_start,
    double step, double L, double a, double T, double pi_val)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;
    int n_pts = local_nx * local_ny * local_nz;
    int plane = local_ny * local_nz;

    double my_max = 0.0;
    for (int idx_lin = tid; idx_lin < n_pts; idx_lin += total_threads) {
        int li = idx_lin / plane + 1;
        int rem = idx_lin % plane;
        int lj = rem / local_nz + 1;
        int lk = rem % local_nz + 1;

        double x = (i_start + li - 1) * step;
        double y = (j_start + lj - 1) * step;
        double z = (k_start + lk - 1) * step;
        double u_ex = sin(pi_val * x / L) * sin(2.0 * pi_val * y / L) * sin(3.0 * pi_val * z / L) * cos(a * T);
        double diff = fabs(u_ex - u_curr[(li * dim_y + lj) * dim_z + lk]);
        if (diff > my_max) my_max = diff;
    }
    d_stage1[tid] = my_max;
}

__global__ void error_stage2_kernel(const double* __restrict__ d_stage1, double* __restrict__ d_stage2, int n1)
{
    int tid = threadIdx.x;
    double my_max = 0.0;
    for (int i = tid; i < n1; i += blockDim.x) {
        double v = d_stage1[i];
        if (v > my_max) my_max = v;
    }
    d_stage2[tid] = my_max;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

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
        L = pi_host;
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

    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    int local_rank = 0;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);

    int num_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    CUDA_CHECK(cudaSetDevice(local_rank % num_gpus));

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
    double a = pi_host * sqrt(14.0 / (L * L));
    double coeff = (tau * tau) / (step * step);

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
    int total_local_points = dim_x * dim_y * dim_z;

    double *d_u_prev = nullptr, *d_u_curr = nullptr, *d_u_next = nullptr;
    CUDA_CHECK(cudaMalloc(&d_u_prev, total_local_points * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_u_curr, total_local_points * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_u_next, total_local_points * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_u_prev, 0, total_local_points * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_u_curr, 0, total_local_points * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_u_next, 0, total_local_points * sizeof(double)));

    dim3 block3d(32, 4, 2);
    dim3 grid3d((local_nz + block3d.x - 1) / block3d.x,
                (local_ny + block3d.y - 1) / block3d.y,
                (local_nx + block3d.z - 1) / block3d.z);

    init_kernel<<<grid3d, block3d>>>(
        d_u_prev, d_u_curr, local_nx, local_ny, local_nz,
        dim_y, dim_z, i_start, j_start, k_start,
        step, L, a, tau, pi_host);
    CUDA_CHECK(cudaGetLastError());

    int sz_x = local_ny * local_nz;
    int sz_y = local_nx * local_nz;
    int sz_z = local_nx * local_ny;

    double *d_s_xm = nullptr, *d_s_xp = nullptr, *d_r_xm = nullptr, *d_r_xp = nullptr;
    double *d_s_ym = nullptr, *d_s_yp = nullptr, *d_r_ym = nullptr, *d_r_yp = nullptr;
    double *d_s_zm = nullptr, *d_s_zp = nullptr, *d_r_zm = nullptr, *d_r_zp = nullptr;

    if (nbr_xm != MPI_PROC_NULL) { CUDA_CHECK(cudaMalloc(&d_s_xm, sz_x * sizeof(double))); CUDA_CHECK(cudaMalloc(&d_r_xm, sz_x * sizeof(double))); }
    if (nbr_xp != MPI_PROC_NULL) { CUDA_CHECK(cudaMalloc(&d_s_xp, sz_x * sizeof(double))); CUDA_CHECK(cudaMalloc(&d_r_xp, sz_x * sizeof(double))); }
    if (nbr_ym != MPI_PROC_NULL) { CUDA_CHECK(cudaMalloc(&d_s_ym, sz_y * sizeof(double))); CUDA_CHECK(cudaMalloc(&d_r_ym, sz_y * sizeof(double))); }
    if (nbr_yp != MPI_PROC_NULL) { CUDA_CHECK(cudaMalloc(&d_s_yp, sz_y * sizeof(double))); CUDA_CHECK(cudaMalloc(&d_r_yp, sz_y * sizeof(double))); }
    if (nbr_zm != MPI_PROC_NULL) { CUDA_CHECK(cudaMalloc(&d_s_zm, sz_z * sizeof(double))); CUDA_CHECK(cudaMalloc(&d_r_zm, sz_z * sizeof(double))); }
    if (nbr_zp != MPI_PROC_NULL) { CUDA_CHECK(cudaMalloc(&d_s_zp, sz_z * sizeof(double))); CUDA_CHECK(cudaMalloc(&d_r_zp, sz_z * sizeof(double))); }

    vector<double> h_s_xm(sz_x), h_s_xp(sz_x), h_r_xm(sz_x), h_r_xp(sz_x);
    vector<double> h_s_ym(sz_y), h_s_yp(sz_y), h_r_ym(sz_y), h_r_yp(sz_y);
    vector<double> h_s_zm(sz_z), h_s_zp(sz_z), h_r_zm(sz_z), h_r_zp(sz_z);

    int li_start = (i_start == 0 ? 2 : 1);
    int li_end   = (i_start + local_nx - 1 == N ? local_nx - 1 : local_nx);
    int lk_start = (k_start == 0 ? 2 : 1);
    int lk_end   = (k_start + local_nz - 1 == N ? local_nz - 1 : local_nz);

    dim3 block2d(32, 8);
    dim3 grid_x((local_nz + 31) / 32, (local_ny + 7) / 8);
    dim3 grid_y((local_nz + 31) / 32, (local_nx + 7) / 8);
    dim3 grid_z((local_ny + 31) / 32, (local_nx + 7) / 8);

    CUDA_CHECK(cudaDeviceSynchronize());
    MPI_Barrier(cart_comm);
    double start_time = MPI_Wtime();

    double comp_time = 0.0, copy_time = 0.0, comm_time = 0.0;

    for (int step_num = 1; step_num < K; ++step_num) {
        double t0 = MPI_Wtime();
        if (nbr_xm != MPI_PROC_NULL) pack_x_kernel<<<grid_x, block2d>>>(d_u_curr, d_s_xm, 1,        local_ny, local_nz, dim_y, dim_z);
        if (nbr_xp != MPI_PROC_NULL) pack_x_kernel<<<grid_x, block2d>>>(d_u_curr, d_s_xp, local_nx, local_ny, local_nz, dim_y, dim_z);
        if (nbr_ym != MPI_PROC_NULL) pack_y_kernel<<<grid_y, block2d>>>(d_u_curr, d_s_ym, 1,        local_nx, local_nz, dim_y, dim_z);
        if (nbr_yp != MPI_PROC_NULL) pack_y_kernel<<<grid_y, block2d>>>(d_u_curr, d_s_yp, local_ny, local_nx, local_nz, dim_y, dim_z);
        if (nbr_zm != MPI_PROC_NULL) pack_z_kernel<<<grid_z, block2d>>>(d_u_curr, d_s_zm, 1,        local_nx, local_ny, dim_y, dim_z);
        if (nbr_zp != MPI_PROC_NULL) pack_z_kernel<<<grid_z, block2d>>>(d_u_curr, d_s_zp, local_nz, local_nx, local_ny, dim_y, dim_z);
        CUDA_CHECK(cudaDeviceSynchronize());
        double t1 = MPI_Wtime();
        comp_time += (t1 - t0);

        if (nbr_xm != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_s_xm.data(), d_s_xm, sz_x * sizeof(double), cudaMemcpyDeviceToHost));
        if (nbr_xp != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_s_xp.data(), d_s_xp, sz_x * sizeof(double), cudaMemcpyDeviceToHost));
        if (nbr_ym != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_s_ym.data(), d_s_ym, sz_y * sizeof(double), cudaMemcpyDeviceToHost));
        if (nbr_yp != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_s_yp.data(), d_s_yp, sz_y * sizeof(double), cudaMemcpyDeviceToHost));
        if (nbr_zm != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_s_zm.data(), d_s_zm, sz_z * sizeof(double), cudaMemcpyDeviceToHost));
        if (nbr_zp != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(h_s_zp.data(), d_s_zp, sz_z * sizeof(double), cudaMemcpyDeviceToHost));
        double t2 = MPI_Wtime();
        copy_time += (t2 - t1);

        MPI_Request reqs[12];
        int num_reqs = 0;
        if (nbr_xm != MPI_PROC_NULL) {
            MPI_Irecv(h_r_xm.data(), sz_x, MPI_DOUBLE, nbr_xm, 0, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(h_s_xm.data(), sz_x, MPI_DOUBLE, nbr_xm, 1, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_xp != MPI_PROC_NULL) {
            MPI_Irecv(h_r_xp.data(), sz_x, MPI_DOUBLE, nbr_xp, 1, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(h_s_xp.data(), sz_x, MPI_DOUBLE, nbr_xp, 0, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_ym != MPI_PROC_NULL) {
            MPI_Irecv(h_r_ym.data(), sz_y, MPI_DOUBLE, nbr_ym, 2, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(h_s_ym.data(), sz_y, MPI_DOUBLE, nbr_ym, 3, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_yp != MPI_PROC_NULL) {
            MPI_Irecv(h_r_yp.data(), sz_y, MPI_DOUBLE, nbr_yp, 3, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(h_s_yp.data(), sz_y, MPI_DOUBLE, nbr_yp, 2, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_zm != MPI_PROC_NULL) {
            MPI_Irecv(h_r_zm.data(), sz_z, MPI_DOUBLE, nbr_zm, 4, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(h_s_zm.data(), sz_z, MPI_DOUBLE, nbr_zm, 5, cart_comm, &reqs[num_reqs++]);
        }
        if (nbr_zp != MPI_PROC_NULL) {
            MPI_Irecv(h_r_zp.data(), sz_z, MPI_DOUBLE, nbr_zp, 5, cart_comm, &reqs[num_reqs++]);
            MPI_Isend(h_s_zp.data(), sz_z, MPI_DOUBLE, nbr_zp, 4, cart_comm, &reqs[num_reqs++]);
        }
        MPI_Waitall(num_reqs, reqs, MPI_STATUSES_IGNORE);
        double t3 = MPI_Wtime();
        comm_time += (t3 - t2);

        if (nbr_xm != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_r_xm, h_r_xm.data(), sz_x * sizeof(double), cudaMemcpyHostToDevice));
        if (nbr_xp != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_r_xp, h_r_xp.data(), sz_x * sizeof(double), cudaMemcpyHostToDevice));
        if (nbr_ym != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_r_ym, h_r_ym.data(), sz_y * sizeof(double), cudaMemcpyHostToDevice));
        if (nbr_yp != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_r_yp, h_r_yp.data(), sz_y * sizeof(double), cudaMemcpyHostToDevice));
        if (nbr_zm != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_r_zm, h_r_zm.data(), sz_z * sizeof(double), cudaMemcpyHostToDevice));
        if (nbr_zp != MPI_PROC_NULL) CUDA_CHECK(cudaMemcpy(d_r_zp, h_r_zp.data(), sz_z * sizeof(double), cudaMemcpyHostToDevice));
        double t4 = MPI_Wtime();
        copy_time += (t4 - t3);

        if (nbr_xm != MPI_PROC_NULL) unpack_x_kernel<<<grid_x, block2d>>>(d_u_curr, d_r_xm, 0,            local_ny, local_nz, dim_y, dim_z);
        if (nbr_xp != MPI_PROC_NULL) unpack_x_kernel<<<grid_x, block2d>>>(d_u_curr, d_r_xp, local_nx + 1, local_ny, local_nz, dim_y, dim_z);
        if (nbr_ym != MPI_PROC_NULL) unpack_y_kernel<<<grid_y, block2d>>>(d_u_curr, d_r_ym, 0,            local_nx, local_nz, dim_y, dim_z);
        if (nbr_yp != MPI_PROC_NULL) unpack_y_kernel<<<grid_y, block2d>>>(d_u_curr, d_r_yp, local_ny + 1, local_nx, local_nz, dim_y, dim_z);
        if (nbr_zm != MPI_PROC_NULL) unpack_z_kernel<<<grid_z, block2d>>>(d_u_curr, d_r_zm, 0,            local_nx, local_ny, dim_y, dim_z);
        if (nbr_zp != MPI_PROC_NULL) unpack_z_kernel<<<grid_z, block2d>>>(d_u_curr, d_r_zp, local_nz + 1, local_nx, local_ny, dim_y, dim_z);

        step_kernel<<<grid3d, block3d>>>(
            d_u_prev, d_u_curr, d_u_next,
            li_start, li_end, local_ny, lk_start, lk_end,
            dim_y, dim_z, coeff);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        swap(d_u_prev, d_u_curr);
        swap(d_u_curr, d_u_next);

        comp_time += (MPI_Wtime() - t4);
    }

    double end_time = MPI_Wtime();

    const int red_blocks = 256, red_threads = 256;
    const int n1 = red_blocks * red_threads;
    double *d_stage1 = nullptr, *d_stage2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_stage1, n1 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_stage2, red_threads * sizeof(double)));

    double T = K * tau;
    error_stage1_kernel<<<red_blocks, red_threads>>>(
        d_u_curr, d_stage1, local_nx, local_ny, local_nz,
        dim_y, dim_z, i_start, j_start, k_start,
        step, L, a, T, pi_host);
    error_stage2_kernel<<<1, red_threads>>>(d_stage1, d_stage2, n1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    double t_err_kern_end = MPI_Wtime();

    vector<double> h_stage2(red_threads);
    CUDA_CHECK(cudaMemcpy(h_stage2.data(), d_stage2, red_threads * sizeof(double), cudaMemcpyDeviceToHost));
    copy_time += (MPI_Wtime() - t_err_kern_end);

    double local_err = 0.0;
    for (int i = 0; i < red_threads; ++i) local_err = max(local_err, h_stage2[i]);

    double global_err = 0.0;
    MPI_Reduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
    double t_err_end = MPI_Wtime();

    CUDA_CHECK(cudaFree(d_stage1));
    CUDA_CHECK(cudaFree(d_stage2));
    CUDA_CHECK(cudaFree(d_u_prev));
    CUDA_CHECK(cudaFree(d_u_curr));
    CUDA_CHECK(cudaFree(d_u_next));
    if (d_s_xm) { cudaFree(d_s_xm); cudaFree(d_r_xm); }
    if (d_s_xp) { cudaFree(d_s_xp); cudaFree(d_r_xp); }
    if (d_s_ym) { cudaFree(d_s_ym); cudaFree(d_r_ym); }
    if (d_s_yp) { cudaFree(d_s_yp); cudaFree(d_r_yp); }
    if (d_s_zm) { cudaFree(d_s_zm); cudaFree(d_r_zm); }
    if (d_s_zp) { cudaFree(d_s_zp); cudaFree(d_r_zp); }
    MPI_Comm_free(&cart_comm);
    double t_fin_end = MPI_Wtime();

    double init_time = start_time - t_init_start;
    double elapsed   = end_time - start_time;
    double err_time  = t_err_end - end_time;
    double fin_time  = t_fin_end - t_err_end;

    double max_init, max_elapsed, max_comp, max_copy, max_comm, max_err_t, max_fin;
    MPI_Reduce(&init_time, &max_init,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&elapsed,   &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comp_time, &max_comp,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&copy_time, &max_copy,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&comm_time, &max_comm,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&err_time,  &max_err_t,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&fin_time,  &max_fin,     1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        cout << "Error = " << scientific << global_err << '\n';
        cout << "Elapsed time = " << fixed << setprecision(3) << max_elapsed << " seconds\n";
        cout << "Init time = " << fixed << setprecision(6) << max_init << " seconds\n";
        cout << "Compute time = " << max_comp << " seconds\n";
        cout << "H2D/D2H copy time = " << max_copy << " seconds\n";
        cout << "Comm time = " << max_comm << " seconds\n";
        cout << "Error time = " << max_err_t << " seconds\n";
        cout << "Finalize time = " << max_fin << " seconds\n";
    }

    MPI_Finalize();
    return 0;
}