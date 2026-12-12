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
static double x(int j) { return 1.0 + (j % 7) * 0.1; }
static int count(int n, int p, int r) { return n / p + (r < n % p); }
static int start(int n, int p, int r) { return r * (n / p) + min(r, n % p); }

static void matvec(const string& method, int n, int rank, int size) {
    if (n < 1) throw invalid_argument("N must be positive");
    vector<double> y(n, 0.0);
    MPI_Barrier(MPI_COMM_WORLD);
    double t = MPI_Wtime();
    if (method == "rows") {
        int first = start(n, size, rank), rows = count(n, size, rank);
        vector<double> local(rows);
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < n; ++j) local[i] += a(first + i, j) * x(j);
        vector<int> counts(size), offsets(size);
        for (int r = 0; r < size; ++r) { counts[r] = count(n, size, r); offsets[r] = start(n, size, r); }
        MPI_Gatherv(local.data(), rows, MPI_DOUBLE, y.data(), counts.data(), offsets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    } else if (method == "cols") {
        int first = start(n, size, rank), cols = count(n, size, rank);
        vector<double> local(n, 0.0);
        for (int i = 0; i < n; ++i)
            for (int j = first; j < first + cols; ++j) local[i] += a(i, j) * x(j);
        MPI_Reduce(local.data(), y.data(), n, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    } else if (method == "blocks") {
        int dims[2] = {0, 0}; MPI_Dims_create(size, 2, dims);
        int periods[2] = {0, 0}; MPI_Comm grid;
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &grid);
        int coords[2]; MPI_Cart_coords(grid, rank, 2, coords);
        int row = coords[0], col = coords[1];
        int first_row = start(n, dims[0], row), rows = count(n, dims[0], row);
        int first_col = start(n, dims[1], col), cols = count(n, dims[1], col);
        vector<double> local(rows, 0.0), reduced(rows, 0.0);
        for (int i = 0; i < rows; ++i)
            for (int j = first_col; j < first_col + cols; ++j) local[i] += a(first_row + i, j) * x(j);
        MPI_Comm row_comm; MPI_Comm_split(grid, row, col, &row_comm);
        MPI_Reduce(local.data(), reduced.data(), rows, MPI_DOUBLE, MPI_SUM, 0, row_comm);
        if (col == 0) {
            if (rank == 0) copy(reduced.begin(), reduced.end(), y.begin() + first_row);
            else MPI_Send(reduced.data(), rows, MPI_DOUBLE, 0, row, MPI_COMM_WORLD);
        }
        if (rank == 0) for (int r = 1; r < dims[0]; ++r) {
            int c[2] = {r, 0}, source; MPI_Cart_rank(grid, c, &source);
            MPI_Recv(y.data() + start(n, dims[0], r), count(n, dims[0], r), MPI_DOUBLE, source, r, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        MPI_Comm_free(&row_comm); MPI_Comm_free(&grid);
    } else throw invalid_argument("method must be rows, cols or blocks");
    double elapsed = MPI_Wtime() - t, max_time;
    MPI_Reduce(&elapsed, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        double error = 0;
        for (int i = 0; i < n; ++i) {
            double expected = 0;
            for (int j = 0; j < n; ++j) expected += a(i, j) * x(j);
            error = max(error, abs(y[i] - expected));
        }
        cout << method << ',' << n << ',' << size << ',' << max_time << ',' << error << '\n';
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        cout << setprecision(10);
        if (argc != 3) throw invalid_argument("usage: matvec METHOD N");
        matvec(argv[1], stoi(argv[2]), rank, size);
    } catch (const exception& e) { if (rank == 0) cerr << e.what() << '\n'; MPI_Abort(MPI_COMM_WORLD, 1); }
    MPI_Finalize();
}
