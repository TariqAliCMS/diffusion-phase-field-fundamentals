/*
 * 1D diffusion  dc/dt = D d2c/dx2  with four time-stepping methods.
 *
 *   explicit  forward Euler + central differences (FTCS); stable for alpha <= 1/2
 *   implicit  backward Euler (BTCS), tridiagonal (Thomas) solve; unconditionally stable
 *   cn        Crank-Nicolson, second order in time
 *   spectral  Fourier spectral in space, backward Euler in time (periodic only)
 *
 * Problems (each has an exact solution):
 *   carburize  c(0,t) = 1, c(x,0) = 0, zero flux at x = L
 *              exact (semi-infinite): c = erfc(x / (2 sqrt(D t)))
 *   sine       periodic, c(x,0) = c0 + A sin(2 pi m x / L)
 *              exact: c = c0 + A sin(2 pi m x / L) exp(-D k^2 t),  k = 2 pi m / L
 *
 * usage: diffusion1d <method> <problem> <nx> <dx> <dt> <t_end> <D> [out_file]
 * prints:  method problem nx dx dt alpha t_end max_abs_error
 * out_file (optional): columns  x  c_numerical  c_exact
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <complex.h>
#include <fftw3.h>

static const double C0 = 0.5, AMP = 0.5;
static const int MODE = 2;

static double exact(const char *prob, double x, double t, double D, double L)
{
    if (strcmp(prob, "carburize") == 0)
        return t > 0 ? erfc(x / (2.0 * sqrt(D * t))) : (x == 0.0);
    double k = 2.0 * M_PI * MODE / L;
    return C0 + AMP * sin(k * x) * exp(-D * k * k * t);
}

/* Thomas algorithm: a[i] c[i-1] + b[i] c[i] + e[i] c[i+1] = d[i]; d overwritten by solution */
static void thomas(int n, const double *a, const double *b, const double *e, double *d, double *w)
{
    double *bp = w;
    bp[0] = b[0];
    for (int i = 1; i < n; i++) {
        double m = a[i] / bp[i - 1];
        bp[i] = b[i] - m * e[i - 1];
        d[i] -= m * d[i - 1];
    }
    d[n - 1] /= bp[n - 1];
    for (int i = n - 2; i >= 0; i--) d[i] = (d[i] - e[i] * d[i + 1]) / bp[i];
}

/* cyclic tridiagonal with constant coefficients (periodic BCs), Sherman-Morrison */
static void thomas_cyclic(int n, double lo, double di, double up, double *d, double *ws)
{
    double *a = ws, *b = ws + n, *e = ws + 2 * n, *u = ws + 3 * n, *w = ws + 4 * n;
    double gamma = -di, alpha_c = up, beta_c = lo;   /* corner entries: A[0][n-1]=lo, A[n-1][0]=up */
    for (int i = 0; i < n; i++) { a[i] = lo; b[i] = di; e[i] = up; }
    b[0] = di - gamma;
    b[n - 1] = di - alpha_c * beta_c / gamma;
    for (int i = 0; i < n; i++) u[i] = 0.0;
    u[0] = gamma; u[n - 1] = alpha_c;
    thomas(n, a, b, e, d, w);
    thomas(n, a, b, e, u, w);
    double fact = (d[0] + beta_c * d[n - 1] / gamma) / (1.0 + u[0] + beta_c * u[n - 1] / gamma);
    for (int i = 0; i < n; i++) d[i] -= fact * u[i];
}

int main(int argc, char **argv)
{
    if (argc < 8) {
        fprintf(stderr, "usage: %s <explicit|implicit|cn|spectral> <carburize|sine> "
                        "<nx> <dx> <dt> <t_end> <D> [out_file]\n", argv[0]);
        return 1;
    }
    const char *method = argv[1], *prob = argv[2];
    int nx = atoi(argv[3]);
    double dx = atof(argv[4]), dt = atof(argv[5]), tend = atof(argv[6]), D = atof(argv[7]);
    int periodic = strcmp(prob, "sine") == 0;
    if (!periodic && strcmp(prob, "carburize") != 0) { fprintf(stderr, "unknown problem\n"); return 1; }
    if (strcmp(method, "spectral") == 0 && !periodic) {
        fprintf(stderr, "spectral method needs a periodic problem (sine)\n"); return 1;
    }
    double L = periodic ? nx * dx : (nx - 1) * dx;
    double alpha = D * dt / (dx * dx);
    long nsteps = lround(tend / dt);

    double *c = malloc(nx * sizeof *c), *cn = malloc(nx * sizeof *cn);
    double *a = malloc(nx * sizeof *a), *b = malloc(nx * sizeof *b), *e = malloc(nx * sizeof *e);
    double *ws = malloc(5 * nx * sizeof *ws);
    for (int i = 0; i < nx; i++) c[i] = exact(prob, i * dx, 0.0, D, L);

    fftw_complex *ch = NULL; fftw_plan pf = NULL, pb = NULL;
    if (strcmp(method, "spectral") == 0) {
        ch = fftw_malloc(nx * sizeof *ch);
        pf = fftw_plan_dft_1d(nx, ch, ch, FFTW_FORWARD, FFTW_ESTIMATE);
        pb = fftw_plan_dft_1d(nx, ch, ch, FFTW_BACKWARD, FFTW_ESTIMATE);
    }

    for (long s = 0; s < nsteps; s++) {
        if (strcmp(method, "explicit") == 0) {
            for (int i = 0; i < nx; i++) {
                int im = i - 1, ip = i + 1;
                if (periodic) { im = (im + nx) % nx; ip %= nx; }
                else if (i == 0) { cn[0] = 1.0; continue; }
                else if (i == nx - 1) ip = nx - 2;               /* zero flux: mirror */
                cn[i] = c[i] + alpha * (c[im] - 2.0 * c[i] + c[ip]);
            }
            double *t = c; c = cn; cn = t;
        } else if (strcmp(method, "implicit") == 0 || strcmp(method, "cn") == 0) {
            double th = strcmp(method, "cn") == 0 ? 0.5 : 1.0;   /* implicit weight */
            /* right-hand side: c + (1-th) alpha lap(c) */
            for (int i = 0; i < nx; i++) {
                int im = i - 1, ip = i + 1;
                if (periodic) { im = (im + nx) % nx; ip %= nx; }
                else if (i == 0) { cn[0] = 1.0; continue; }
                else if (i == nx - 1) { im = nx - 2; ip = nx - 2; }
                cn[i] = c[i] + (1.0 - th) * alpha * (c[im] - 2.0 * c[i] + c[ip]);
            }
            if (periodic) {
                thomas_cyclic(nx, -th * alpha, 1.0 + 2.0 * th * alpha, -th * alpha, cn, ws);
            } else {
                for (int i = 0; i < nx; i++) { a[i] = -th * alpha; b[i] = 1.0 + 2.0 * th * alpha; e[i] = -th * alpha; }
                a[0] = 0.0; b[0] = 1.0; e[0] = 0.0;               /* Dirichlet c = 1 */
                a[nx - 1] = -2.0 * th * alpha; e[nx - 1] = 0.0;   /* zero flux */
                thomas(nx, a, b, e, cn, ws);
            }
            double *t = c; c = cn; cn = t;
        } else if (strcmp(method, "spectral") == 0) {
            for (int i = 0; i < nx; i++) ch[i] = c[i];
            fftw_execute(pf);
            double dk = 2.0 * M_PI / L;
            for (int i = 0; i < nx; i++) {
                double k = (i <= nx / 2 ? i : i - nx) * dk;
                ch[i] /= (1.0 + D * k * k * dt);
            }
            fftw_execute(pb);
            for (int i = 0; i < nx; i++) c[i] = creal(ch[i]) / nx;
        } else {
            fprintf(stderr, "unknown method %s\n", method); return 1;
        }
    }

    double t = nsteps * dt, err = 0.0;
    FILE *fo = argc > 8 ? fopen(argv[8], "w") : NULL;
    for (int i = 0; i < nx; i++) {
        double ex = exact(prob, i * dx, t, D, L), d = fabs(c[i] - ex);
        if (!isfinite(c[i])) d = INFINITY;
        if (d > err) err = d;
        if (fo) fprintf(fo, "%.6e %.10e %.10e\n", i * dx, c[i], ex);
    }
    if (fo) fclose(fo);
    printf("%s %s %d %g %g %.4f %g %.6e\n", method, prob, nx, dx, dt, alpha, t, err);

    if (ch) { fftw_destroy_plan(pf); fftw_destroy_plan(pb); fftw_free(ch); }
    free(c); free(cn); free(a); free(b); free(e); free(ws);
    return 0;
}
