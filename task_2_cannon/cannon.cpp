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

static double a(int i, int j) { return i == j ? 2.0 : 1.0 / (1.0 + abs(i - j)); }
static double b(int i, int j) { return i == j ? 1.0 : 0.1 / (1.0 + abs(i - j)); }

static void cannon(int n, int rank, int size) {
    int q = int(sqrt(size));
    if (n < 1 || q * q != size || n % q) throw invalid_argument("Cannon requires positive N, a square process count and N divisible by its square root");
    int block = n / q, coords[2] = {rank / q, rank % q}, dims[2] = {q, q}, periods[2] = {1, 1};
    MPI_Comm grid; MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
    int row = coords[0], col = coords[1];
    MPI_Barrier(grid); double t = MPI_Wtime();
    vector<double> aa(block * block), bb(block * block), cc(block * block, 0.0);
    int ak = (col + row) % q, bk = (row + col) % q;
    for (int i = 0; i < block; ++i) for (int j = 0; j < block; ++j) {
        aa[i * block + j] = a(row * block + i, ak * block + j);
        bb[i * block + j] = b(bk * block + i, col * block + j);
    }
    int left, right, up, down;
    MPI_Cart_shift(grid, 1, -1, &right, &left);
    MPI_Cart_shift(grid, 0, -1, &down, &up);
    for (int step = 0; step < q; ++step) {
        for (int i = 0; i < block; ++i) for (int k = 0; k < block; ++k) {
            double value = aa[i * block + k];
            for (int j = 0; j < block; ++j) cc[i * block + j] += value * bb[k * block + j];
        }
        if (step + 1 < q) {
            MPI_Sendrecv_replace(aa.data(), block * block, MPI_DOUBLE, left, 1, right, 1, grid, MPI_STATUS_IGNORE);
            MPI_Sendrecv_replace(bb.data(), block * block, MPI_DOUBLE, up, 2, down, 2, grid, MPI_STATUS_IGNORE);
        }
    }
    double elapsed = MPI_Wtime() - t, max_time;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, grid);
    double local_error = 0;
    for (int i = 0; i < block; ++i) for (int j = 0; j < block; ++j) {
        double expected = 0;
        for (int k = 0; k < n; ++k) expected += a(row * block + i, k) * b(k, col * block + j);
        local_error = max(local_error, abs(cc[i * block + j] - expected));
    }
    double error; MPI_Reduce(&local_error, &error, 1, MPI_DOUBLE, MPI_MAX, 0, grid);
    if (rank == 0) cout << "cannon," << n << ',' << size << ',' << max_time << ',' << error << '\n';
    MPI_Comm_free(&grid);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        cout << setprecision(10);
        if (argc != 2) throw invalid_argument("usage: cannon N");
        cannon(stoi(argv[1]), rank, size);
    } catch (const exception& e) { if (rank == 0) cerr << e.what() << '\n'; MPI_Abort(MPI_COMM_WORLD, 1); }
    MPI_Finalize();
}
