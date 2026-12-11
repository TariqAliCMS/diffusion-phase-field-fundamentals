#include <complex.h>
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double KAPPA_C = 1.0, KAPPA_P = 1.0, MOB = 1.0, LKIN = 1.0;

static void dump(const char *dir, const char *tag, long step, const double *a, int n)
{
    char fn[512];
    snprintf(fn, sizeof fn, "%s/%s_%08ld.bin", dir, tag, step);
    FILE *f = fopen(fn, "wb");
    if (!f) { perror(fn); exit(1); }
    fwrite(a, sizeof(double), n, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc < 11) {
        fprintf(stderr, "usage: %s <slab|circle|random> <nx> <ny> <dx> <dt> <nsteps> <nout> <outdir> "
                        "<r0|noise> <c_matrix|c_mean>\n", argv[0]);
        return 1;
    }
    const char *init = argv[1];
    int nx = atoi(argv[2]), ny = atoi(argv[3]);
    double dx = atof(argv[4]), dt = atof(argv[5]);
    long nsteps = atol(argv[6]), nout = atol(argv[7]);
    const char *dir = argv[8];
    double r0 = atof(argv[9]), cm = atof(argv[10]);
    int n = nx * ny;
    double Lx = nx * dx, Ly = ny * dx;

    double *c = malloc(n * sizeof *c), *p = malloc(n * sizeof *p), *k2 = malloc(n * sizeof *k2);
    fftw_complex *ch = fftw_malloc(n * sizeof *ch), *ph = fftw_malloc(n * sizeof *ph);
    fftw_complex *fc = fftw_malloc(n * sizeof *fc), *fp = fftw_malloc(n * sizeof *fp);
    fftw_plan f1 = fftw_plan_dft_2d(nx, ny, ch, ch, FFTW_FORWARD, FFTW_MEASURE);
    fftw_plan f2 = fftw_plan_dft_2d(nx, ny, ph, ph, FFTW_FORWARD, FFTW_MEASURE);
    fftw_plan f3 = fftw_plan_dft_2d(nx, ny, fc, fc, FFTW_FORWARD, FFTW_MEASURE);
    fftw_plan f4 = fftw_plan_dft_2d(nx, ny, fp, fp, FFTW_FORWARD, FFTW_MEASURE);
    fftw_plan b1 = fftw_plan_dft_2d(nx, ny, ch, ch, FFTW_BACKWARD, FFTW_MEASURE);
    fftw_plan b2 = fftw_plan_dft_2d(nx, ny, ph, ph, FFTW_BACKWARD, FFTW_MEASURE);

    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++) {
            double kx = 2.0 * M_PI * (i <= nx / 2 ? i : i - nx) / Lx;
            double ky = 2.0 * M_PI * (j <= ny / 2 ? j : j - ny) / Ly;
            k2[i * ny + j] = kx * kx + ky * ky;
        }

    srand(12345);
    for (int i = 0; i < nx; i++)
        for (int j = 0; j < ny; j++) {
            double x = (i + 0.5) * dx - 0.5 * Lx, y = (j + 0.5) * dx - 0.5 * Ly;
            int in;
            if (strcmp(init, "random") == 0) {
                c[i * ny + j] = cm + r0 * (2.0 * rand() / (double) RAND_MAX - 1.0);
                p[i * ny + j] = rand() / (double) RAND_MAX;
                continue;
            }
            if (strcmp(init, "slab") == 0) in = fabs(x) < r0;
            else if (strcmp(init, "circle") == 0) in = hypot(x, y) < r0;
            else { fprintf(stderr, "unknown init %s\n", init); return 1; }
            p[i * ny + j] = in ? 1.0 : 0.0;
            c[i * ny + j] = in ? 1.0 : cm;
        }

    char fn[512];
    snprintf(fn, sizeof fn, "%s/info.txt", dir);
    FILE *fi = fopen(fn, "w");
    if (!fi) { perror(fn); return 1; }
    fprintf(fi, "init %s\nnx %d\nny %d\ndx %g\ndt %g\nnsteps %ld\nnout %ld\nr0 %g\nc_matrix %g\n"
                "kappa_c %g\nkappa_phi %g\nmobility %g\nL %g\n",
            init, nx, ny, dx, dt, nsteps, nout, r0, cm, KAPPA_C, KAPPA_P, MOB, LKIN);
    fclose(fi);
    dump(dir, "c", 0, c, n);
    dump(dir, "p", 0, p, n);

    for (long s = 1; s <= nsteps; s++) {
        for (int i = 0; i < n; i++) {
            double cv = c[i], pv = p[i];
            double h = pv * pv * pv * (10.0 - 15.0 * pv + 6.0 * pv * pv);
            double hp = 30.0 * pv * pv * (1.0 - pv) * (1.0 - pv);
            ch[i] = cv;
            ph[i] = pv;
            fc[i] = 2.0 * cv * (1.0 - h) - 2.0 * (1.0 - cv) * h;
            fp[i] = hp * ((1.0 - cv) * (1.0 - cv) - cv * cv) + 2.0 * pv * (1.0 - pv) * (1.0 - 2.0 * pv);
        }
        fftw_execute(f1); fftw_execute(f2); fftw_execute(f3); fftw_execute(f4);
        for (int i = 0; i < n; i++) {
            ch[i] = (ch[i] - MOB * k2[i] * dt * fc[i]) / (1.0 + 2.0 * MOB * KAPPA_C * k2[i] * k2[i] * dt);
            ph[i] = (ph[i] - LKIN * dt * fp[i]) / (1.0 + 2.0 * LKIN * KAPPA_P * k2[i] * dt);
        }
        fftw_execute(b1); fftw_execute(b2);
        for (int i = 0; i < n; i++) { c[i] = creal(ch[i]) / n; p[i] = creal(ph[i]) / n; }
        if (s % nout == 0) { dump(dir, "c", s, c, n); dump(dir, "p", s, p, n); }
    }

    fftw_destroy_plan(f1); fftw_destroy_plan(f2); fftw_destroy_plan(f3);
    fftw_destroy_plan(f4); fftw_destroy_plan(b1); fftw_destroy_plan(b2);
    fftw_free(ch); fftw_free(ph); fftw_free(fc); fftw_free(fp);
    free(c); free(p); free(k2);
    return 0;
}
