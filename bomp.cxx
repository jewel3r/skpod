#include <bits/stdc++.h>
#include <omp.h>

using namespace std;

const int K = 20;
const double pi = acos(-1.0);

int main(int argc, char** argv)
{
    /**
        u = sin(pix/lx)*sin(2piy/ly)*sin(3piz/lz)*cos(a*t), a=pi*sqrt(1/lx^2+4/ly^2+9/lz^2)
        lx=ly=lz=1
        lx=ly=lz=pi

        0<=x<=lx
        0<=y<=ly
        0<=z<=lz

        d2u/dt2=du
        u(t=0)=phi(x,y,z)
        du/dt(t=0)=0

        u(0,y,z,t)=u(lx,y,z,t)=0
        u(x,0,z,t)=u(x,ly,z,t), uy(x,0,z,t)=uy(x,ly,z,t)
        u(x,y,0,t)=u(x,y,lz,t)=0
    */
    if (argc != 4) {
        cout << "Invalid number of arguments.\n"
             << "Expected 3 but got " << argc - 1 << '\n';
        return 0;
    }

    double L;
    if (string(argv[2]) == "1") {
        L = 1;
    }
    else if (string(argv[2]) == "pi") {
        L = pi;
    }
    else {
        cout << "Invalid value of the second argument.\n"
             << "Expected either \"1\" or \"pi\" but got " << argv[2] << '\n';
        return 0;
    }

    int N;
    try {
        N = stoi(argv[1]);
    }
    catch (const exception& e) {
        cout << "Invalid value of the first argument.\n"
             << "Expected integer number but got " << argv[1] << '\n';
        return 0;
    }
    if (N <= 0) {
        cout << "Number of segments expected to be positive but got " << argv[1] << '\n';
        return 0;
    }

    int num_threads;
    try {
        num_threads = std::stoi(argv[3]);
    }
    catch (const exception& e) {
        cout << "Invalid value of the third argument.\n"
             << "Expected integer number but got " << argv[3] << '\n';
        return 0;
    }
    if (num_threads <= 0) {
        cout << "Number of threads expected to be positive but got " << argv[3] << '\n';
        return 0;
    }

    omp_set_num_threads(num_threads);

    auto t_init_start = chrono::high_resolution_clock::now();

    double step = L / N;
    double tau = 0.5 * step / sqrt(3.0);

    int dim = N + 1;
    int total_points = dim * dim * dim;

    auto idx = [dim](int i, int j, int k) {
        return (i * dim + j) * dim + k;
    };

    auto u_analytical = [L](double x, double y, double z, double t) {
        double a = pi * sqrt(14 / L / L);
        return sin(pi * x / L) * sin(2 * pi * y / L) * sin(3 * pi * z / L) * cos(a * t);
    };

    vector<double> u_prev(total_points), u_curr(total_points), u_next(total_points);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i <= N; ++i) {
        for (int j = 0; j <= N; ++j) {
            for (int k = 0; k <= N; ++k) {
                u_prev[idx(i, j, k)] = u_analytical(i * step, j * step, k * step, 0.0);
                u_curr[idx(i, j, k)] = u_analytical(i * step, j * step, k * step, tau);
            }
        }
    }

    auto start_time = chrono::high_resolution_clock::now();

    const double step2 = step * step,
                 tau2 = tau * tau;
    for (int step_num = 1; step_num < K; ++step_num) {
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 1; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                int j_prev = (j ? j - 1 : N - 1),
                    j_next = (j == N - 1 ? 0 : j + 1);
                for (int k = 1; k < N; ++k) {
                    double d2x = (u_curr[idx(i + 1, j, k)] - 2.0 * u_curr[idx(i, j, k)] + u_curr[idx(i - 1, j, k)]) / step2,
                           d2y = (u_curr[idx(i, j_next, k)] - 2.0 * u_curr[idx(i, j, k)] + u_curr[idx(i, j_prev, k)]) / step2,
                           d2z = (u_curr[idx(i, j, k + 1)] - 2.0 * u_curr[idx(i, j, k)] + u_curr[idx(i, j, k - 1)]) / step2,
                           lapl = d2x + d2y + d2z;
                    u_next[idx(i, j, k)] = 2.0 * u_curr[idx(i, j, k)] - u_prev[idx(i, j, k)] + tau2 * lapl;
                }
            }
        }
        for (int i = 0; i <= N; ++i) {
            for (int k = 0; k <= N; ++k) {
                u_next[idx(i, N, k)] = u_next[idx(i, 0, k)];
            }
        }
        swap(u_prev, u_curr);
        swap(u_curr, u_next);
    }

    auto end_time = chrono::high_resolution_clock::now();

    double T = K * tau;
    double err = 0.0;

    #pragma omp parallel for collapse(2) schedule(static) reduction(max:err)
    for (int i = 0; i <= N; ++i) {
        for (int j = 0; j <= N; ++j) {
            for (int k = 0; k <= N; ++k) {
                err = max(err, abs(u_analytical(i * step, j * step, k * step, T) - u_curr[idx(i, j, k)]));
            }
        }
    }

    auto t_err_end = chrono::high_resolution_clock::now();

    vector<double>().swap(u_prev);
    vector<double>().swap(u_curr);
    vector<double>().swap(u_next);

    auto t_fin_end = chrono::high_resolution_clock::now();

    chrono::duration<double> init_time = start_time - t_init_start;
    chrono::duration<double> comp_time = end_time - start_time;
    chrono::duration<double> err_time  = t_err_end - end_time;
    chrono::duration<double> fin_time  = t_fin_end - t_err_end;

    cout << "Error = " << scientific << err << '\n';
    cout << "Elapsed time = " << fixed << setprecision(3) << comp_time.count() << " seconds\n";
    cout << "Init time = " << fixed << setprecision(6) << init_time.count() << " seconds\n";
    cout << "Compute time = " << comp_time.count() << " seconds\n";
    cout << "Error time = " << err_time.count() << " seconds\n";
    cout << "Finalize time = " << fin_time.count() << " seconds\n";

    return 0;
}