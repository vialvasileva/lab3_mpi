#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;

static int count(int n, int p, int r) { return n / p + (r < n % p); }
static int start(int n, int p, int r) { return r * (n / p) + min(r, n % p); }

static void dirichlet(int n, int rank, int size, double tolerance, int limit, double boundary) {
    if (n < size || tolerance <= 0 || limit < 1) throw invalid_argument("N must be at least the number of processes; tolerance and iteration limit must be positive");
    int rows = count(n, size, rank), first = start(n, size, rank), width = n + 2;
    vector<double> current((rows + 2) * width, boundary), next(current.size(), boundary);
    double h = 1.0 / (n + 1), h2 = h * h, pi = acos(-1.0);
    MPI_Barrier(MPI_COMM_WORLD); double t = MPI_Wtime();
    int iterations = 0; double delta = 0;
    for (int step = 0; step < limit; ++step) {
        if (rank > 0) MPI_Sendrecv(current.data() + width, width, MPI_DOUBLE, rank - 1, 1,
                                    current.data(), width, MPI_DOUBLE, rank - 1, 2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        if (rank + 1 < size) MPI_Sendrecv(current.data() + rows * width, width, MPI_DOUBLE, rank + 1, 2,
                                         current.data() + (rows + 1) * width, width, MPI_DOUBLE, rank + 1, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        double local_delta = 0;
        for (int i = 1; i <= rows; ++i) for (int j = 1; j <= n; ++j) {
            int z = i * width + j;
            double f = -2 * pi * pi * sin(pi * (first + i) * h) * sin(pi * j * h);
            next[z] = 0.25 * (current[z - width] + current[z + width] + current[z - 1] + current[z + 1] - h2 * f);
            local_delta = max(local_delta, abs(next[z] - current[z]));
        }
        MPI_Allreduce(&local_delta, &delta, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        swap(current, next); iterations = step + 1;
        if (delta < tolerance) break;
    }
    double elapsed = MPI_Wtime() - t, max_time;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    double local_error = 0;
    for (int i = 1; i <= rows; ++i) for (int j = 1; j <= n; ++j)
        local_error = max(local_error, abs(current[i * width + j] - boundary - sin(pi * (first + i) * h) * sin(pi * j * h)));
    double error; MPI_Reduce(&local_error, &error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) cout << "dirichlet," << n << ',' << size << ',' << max_time << ',' << error << ',' << iterations << ',' << delta << '\n';
    if (delta >= tolerance) throw runtime_error("iteration limit reached");
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        cout << setprecision(10);
        if (argc < 2 || argc > 5) throw invalid_argument("usage: dirichlet N [tolerance] [max_iterations] [boundary]");
        dirichlet(stoi(argv[1]), rank, size, argc > 2 ? stod(argv[2]) : 1e-5, argc > 3 ? stoi(argv[3]) : 100000, argc > 4 ? stod(argv[4]) : 0.0);
    } catch (const exception& e) { if (rank == 0) cerr << e.what() << '\n'; MPI_Abort(MPI_COMM_WORLD, 1); }
    MPI_Finalize();
}
