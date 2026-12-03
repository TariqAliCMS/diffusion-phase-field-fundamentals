/*
 * Allen-Cahn (non-conserved) and Cahn-Hilliard (conserved) phase-field models,
 * Fourier spectral in space, semi-implicit in time, periodic boundaries, 1D or 2D.
 *
 * Free energy   F = Int [ f(c) + kappa |grad c|^2 ] dV,   f(c) = W c^2 (1-c)^2
 *   mu = dF/dc = f'(c) - 2 kappa lap(c),   f'(c) = 2 W c (1-c)(1-2c)
 *
 *   Allen-Cahn     dc/dt = -L mu
 *     c^(k, n+1) = [ c^ - L dt f'^ ] / (1 + 2 L kappa k^2 dt)
 *   Cahn-Hilliard  dc/dt = M lap(mu)
 *     c^(k, n+1) = [ c^ - M k^2 dt f'^ ] / (1 + 2 M kappa k^4 dt)
 *
 * The nonlinear term f' is explicit, the stiff gradient term implicit.
 *
 * usage: phasefield <ac|ch> <init> <nx> <ny> <dx> <dt> <nsteps> <nout> <outdir> [param]
 *   init   step     two flat interfaces at x = L/4, 3L/4      (ny = 1 for 1D)
 *          circle   disk of radius <param> (c = 1 inside)
 *          random   c = <param> + 0.001 * uniform(-1, 1)       (default param 0.5)
 *          mode     c = 0.5 + 1e-4 cos(2 pi m x / L), m = <param>
 * Writes <outdir>/c_<step>.bin (nx*ny doubles, row-major [i][j]) every nout steps
 * and <outdir>/info.txt with the run parameters.
 * Parameters W = kappa = L = M = 1, as in the original codes.
 */
#include <complex.h>
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double W = 1.0, KAPPA = 1.0, MOB = 1.0;

static void dump(const char *dir, long step, const double *c, int n)
{
    char fn[512];
    snprintf(fn, sizeof fn, "%s/c_%08ld.bin", dir, step);
    FILE *f = fopen(fn, "wb");
    if (!f) { perror(fn); exit(1); }
    fwrite(c, sizeof(double), n, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc < 10) {
        fprintf(stderr, "usage: %s <ac|ch> <step|circle|random|mode> <nx> <ny> <dx> <dt> "
                        "<nsteps> <nout> <outdir> [param]\n", argv[0]);
        return 1;
    }
    int ch_model = strcmp(argv[1], "ch") == 0;
    if (!ch_model && strcmp(argv[1], "ac") != 0) { fprintf(stderr, "model must be ac or ch\n"); return 1; }
    const char *init = argv[2];
    int nx = atoi(argv[3]), ny = atoi(argv[4]);
    double dx = atof(argv[5]), dt = atof(argv[6]);
    long nsteps = atol(argv[7]), nout = atol(argv[8]);
    const char *dir = argv[9];
    double param = argc > 10 ? atof(argv[10]) : 0.5;
    int n = nx * ny;
    double Lx = nx * dx, Ly = ny * dx;

    double *c = malloc(n * sizeof *c), *k2 = malloc(n * sizeof *k2);
    fftw_complex *ch = fftw_malloc(n * sizeof *ch), *gh = fftw_malloc(n * sizeof *gh);
    fftw_plan pc = fftw_plan_dft_2d(nx, ny, ch, ch, FFTW_FORWARD, FFTW_MEASURE);
    fftw_plan pg = fftw_plan_dft_2d(nx, ny, gh, gh, FFTW_FORWARD, FFTW_MEASURE);
    fftw_plan pb = fftw_plan_dft_2d(nx, ny, ch, ch, FFTW_BACKWARD, FFTW_MEASURE);

    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++) {
            double kx = 2.0 * M_PI * (i <= nx / 2 ? i : i - nx) / Lx;
            double ky = 2.0 * M_PI * (j <= ny / 2 ? j : j - ny) / Ly;
            k2[i * ny + j] = kx * kx + ky * ky;
        }

    srand(12345);
    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++) {
            double x = i * dx, y = j * dx, v;
            if (strcmp(init, "step") == 0)
                v = (x >= 0.25 * Lx && x < 0.75 * Lx) ? 1.0 : 0.0;
            else if (strcmp(init, "circle") == 0)
                v = hypot(x - 0.5 * Lx, y - 0.5 * Ly) <= param ? 1.0 : 0.0;
            else if (strcmp(init, "random") == 0)
                v = param + 1.0e-3 * (2.0 * rand() / (double) RAND_MAX - 1.0);
            else if (strcmp(init, "mode") == 0)
                v = 0.5 + 1.0e-4 * cos(2.0 * M_PI * param * x / Lx);
            else { fprintf(stderr, "unknown init %s\n", init); return 1; }
            c[i * ny + j] = v;
        }

    char fn[512];
    snprintf(fn, sizeof fn, "%s/info.txt", dir);
    FILE *fi = fopen(fn, "w");
    if (!fi) { perror(fn); return 1; }
    fprintf(fi, "model %s\ninit %s\nnx %d\nny %d\ndx %g\ndt %g\nnsteps %ld\nnout %ld\n"
                "param %g\nW %g\nkappa %g\nmobility %g\n",
            argv[1], init, nx, ny, dx, dt, nsteps, nout, param, W, KAPPA, MOB);
    fclose(fi);
    dump(dir, 0, c, n);

    for (long s = 1; s <= nsteps; s++) {
        for (int i = 0; i < n; i++) {
            double v = c[i];
            ch[i] = v;
            gh[i] = 2.0 * W * v * (1.0 - v) * (1.0 - 2.0 * v);
        }
        fftw_execute(pc);
        fftw_execute(pg);
        for (int i = 0; i < n; i++) {
            if (ch_model)
                ch[i] = (ch[i] - MOB * k2[i] * dt * gh[i]) / (1.0 + 2.0 * MOB * KAPPA * k2[i] * k2[i] * dt);
            else
                ch[i] = (ch[i] - MOB * dt * gh[i]) / (1.0 + 2.0 * MOB * KAPPA * k2[i] * dt);
        }
        fftw_execute(pb);
        for (int i = 0; i < n; i++) c[i] = creal(ch[i]) / n;
        if (s % nout == 0) dump(dir, s, c, n);
    }

    fftw_destroy_plan(pc); fftw_destroy_plan(pg); fftw_destroy_plan(pb);
    fftw_free(ch); fftw_free(gh); free(c); free(k2);
    return 0;
}
