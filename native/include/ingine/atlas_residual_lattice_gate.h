/*
 * atlas_residual_lattice_gate.h — Pure C99, Zero-Dependency Native-1x Full-Nyquist
 * Residual Lattice Witness Gate (W10-22E v2)
 * ================================================================================
 * Direct native C99 port of Atlas3DSS/visual-diphthongs@d7357cfa7e19 (W10-22E v2.1)
 * (visual_diphthongs/residual_lattice_gate.py) with exact arbitrary-size 2D FFT
 * (Cooley-Tukey radix-2 + Bluestein chirp-z), matching numpy.fft.fft2 to < 1e-10.
 *
 * Verified S=0 invariants:
 *   1. Operates strictly on intervention residual Delta_x = T(x) - x_base (Toggle-OFF = 0.0).
 *   2. Native 1x pixel resolution ONLY; smooth Hann window ONLY (zero pixel-space masking).
 *   3. Full 2D Nyquist corner r in [0.10, 0.715] + exact self-conjugate P[0, 0] (when H,W even).
 *   4. Companion z_axial catches 1D horizontal/vertical scanline banding.
 *
 * S=0 Hardening (atlas-ingine-core):
 *   - Exact fy -> -fy reflection for BOTH even and odd H:
 *       y_flip = (H % 2 == 0) ? ((H - y) % H) : (H - 1 - y)   (0.0 freq error on odd H=63).
 *   - Nyquist corner P[0,0] only applied when both H and W are even.
 *   - Joint [0,1] vs [0,255] normalization across BOTH img_out and img_base (no 255x mismatch).
 *   - Strict fail-closed rejection (rc = -1) on NULL ptrs, H < 16 / W < 16, bad channels/config,
 *     or any non-finite (NaN / Inf) input sample.
 *
 * Compile check: cc -std=c99 -O3 -Wall -Wextra -Werror -pedantic ... -lm
 */

#ifndef ATLAS_RESIDUAL_LATTICE_GATE_H
#define ATLAS_RESIDUAL_LATTICE_GATE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ATLAS_RLG_PI 3.14159265358979323846

typedef struct {
    int enabled;         /* 0 => exact Toggle-OFF = 0.0, pass_gate = 1, zero FFT work */
    double z4_max;       /* Default: 25.0 */
    double z_axial_max;  /* Default: 600.0 */
    int n_rings;         /* Default: 24 */
} AtlasResidualLatticeConfig;

typedef struct {
    int enabled;
    double z_4fold;
    double z_axial;
    double nyquist_corner_z;
    int pass_gate;
    double toggle_off_exact_diff;
} AtlasResidualLatticeResult;

static inline AtlasResidualLatticeConfig atlas_rlg_default_config(void) {
    AtlasResidualLatticeConfig cfg;
    cfg.enabled = 1;
    cfg.z4_max = 25.0;
    cfg.z_axial_max = 600.0;
    cfg.n_rings = 24;
    return cfg;
}

static inline int atlas_rlg_cmp_f64(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static inline double atlas_rlg_median(double *buf, size_t n) {
    if (n == 0u) return 0.0;
    qsort(buf, n, sizeof(double), atlas_rlg_cmp_f64);
    if ((n & 1u) != 0u) {
        return buf[n / 2u];
    }
    return 0.5 * (buf[n / 2u - 1u] + buf[n / 2u]);
}

static inline int atlas_rlg_is_pow2(int n) {
    return (n > 0) && ((n & (n - 1)) == 0);
}

static inline int atlas_rlg_next_pow2(int n) {
    int m = 1;
    while (m < n) m <<= 1;
    return m;
}

/* In-place iterative radix-2 Cooley-Tukey FFT (sign = -1 forward, +1 inverse unscaled). */
static inline void atlas_rlg_fft_pow2(double *re, double *im, int n, int sign) {
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = (double)sign * 2.0 * ATLAS_RLG_PI / (double)len;
        double wlen_re = cos(ang);
        double wlen_im = sin(ang);
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            double w_re = 1.0;
            double w_im = 0.0;
            for (int j = 0; j < half; ++j) {
                int u = i + j;
                int v = u + half;
                double vr = re[v] * w_re - im[v] * w_im;
                double vi = re[v] * w_im + im[v] * w_re;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                double nw_re = w_re * wlen_re - w_im * wlen_im;
                double nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re;
                w_im = nw_im;
            }
        }
    }
    if (sign > 0) {
        double inv = 1.0 / (double)n;
        for (int i = 0; i < n; ++i) {
            re[i] *= inv;
            im[i] *= inv;
        }
    }
}

/* Reusable 1D Bluestein plan for arbitrary length N (or direct radix-2 when pow2). */
typedef struct {
    int n;
    int m;
    int is_pow2;
    double *chirp_re;
    double *chirp_im;
    double *b_fft_re;
    double *b_fft_im;
    double *work_re;
    double *work_im;
} AtlasRlgFft1DPlan;

static inline void atlas_rlg_plan_free(AtlasRlgFft1DPlan *p) {
    if (!p) return;
    free(p->chirp_re);
    free(p->chirp_im);
    free(p->b_fft_re);
    free(p->b_fft_im);
    free(p->work_re);
    free(p->work_im);
    p->chirp_re = NULL;
    p->chirp_im = NULL;
    p->b_fft_re = NULL;
    p->b_fft_im = NULL;
    p->work_re = NULL;
    p->work_im = NULL;
}

static inline int atlas_rlg_plan_init(AtlasRlgFft1DPlan *p, int n) {
    p->n = n;
    p->is_pow2 = atlas_rlg_is_pow2(n);
    p->m = p->is_pow2 ? n : atlas_rlg_next_pow2(2 * n - 1);
    p->chirp_re = NULL;
    p->chirp_im = NULL;
    p->b_fft_re = NULL;
    p->b_fft_im = NULL;
    p->work_re = NULL;
    p->work_im = NULL;
    if (p->is_pow2) {
        return 0;
    }
    p->chirp_re = (double *)malloc((size_t)n * sizeof(double));
    p->chirp_im = (double *)malloc((size_t)n * sizeof(double));
    p->b_fft_re = (double *)calloc((size_t)p->m, sizeof(double));
    p->b_fft_im = (double *)calloc((size_t)p->m, sizeof(double));
    p->work_re = (double *)malloc((size_t)p->m * sizeof(double));
    p->work_im = (double *)malloc((size_t)p->m * sizeof(double));
    if (!p->chirp_re || !p->chirp_im || !p->b_fft_re || !p->b_fft_im ||
        !p->work_re || !p->work_im) {
        atlas_rlg_plan_free(p);
        return -2;
    }
    uint64_t two_n = (uint64_t)2u * (uint64_t)n;
    for (int k = 0; k < n; ++k) {
        uint64_t rem = ((uint64_t)k * (uint64_t)k) % two_n;
        double ang = -ATLAS_RLG_PI * (double)rem / (double)n;
        double cr = cos(ang);
        double ci = sin(ang);
        p->chirp_re[k] = cr;
        p->chirp_im[k] = ci;
        p->b_fft_re[k] = cr;
        p->b_fft_im[k] = -ci;
        if (k > 0) {
            p->b_fft_re[p->m - k] = cr;
            p->b_fft_im[p->m - k] = -ci;
        }
    }
    atlas_rlg_fft_pow2(p->b_fft_re, p->b_fft_im, p->m, -1);
    return 0;
}

static inline void atlas_rlg_fft1d_exec(AtlasRlgFft1DPlan *p, double *re, double *im) {
    if (p->is_pow2) {
        atlas_rlg_fft_pow2(re, im, p->n, -1);
        return;
    }
    int n = p->n;
    int m = p->m;
    for (int k = 0; k < n; ++k) {
        double xr = re[k], xi = im[k];
        double cr = p->chirp_re[k], ci = p->chirp_im[k];
        p->work_re[k] = xr * cr - xi * ci;
        p->work_im[k] = xr * ci + xi * cr;
    }
    for (int k = n; k < m; ++k) {
        p->work_re[k] = 0.0;
        p->work_im[k] = 0.0;
    }
    atlas_rlg_fft_pow2(p->work_re, p->work_im, m, -1);
    for (int k = 0; k < m; ++k) {
        double ar = p->work_re[k], ai = p->work_im[k];
        double br = p->b_fft_re[k], bi = p->b_fft_im[k];
        p->work_re[k] = ar * br - ai * bi;
        p->work_im[k] = ar * bi + ai * br;
    }
    atlas_rlg_fft_pow2(p->work_re, p->work_im, m, +1);
    for (int k = 0; k < n; ++k) {
        double ar = p->work_re[k], ai = p->work_im[k];
        double cr = p->chirp_re[k], ci = p->chirp_im[k];
        re[k] = ar * cr - ai * ci;
        im[k] = ar * ci + ai * cr;
    }
}

/* Exact reflection fy -> -fy on fftshifted frequency grid for both even and odd H. */
static inline int atlas_rlg_fftshift_flip_y(int y, int H) {
    return ((H & 1) == 0) ? ((H - y) % H) : (H - 1 - y);
}

/*
 * Evaluate Native-1x Full-Nyquist Residual Lattice Witness Gate on row-major FP64 images.
 *   img_out, img_base: height * width * channels doubles (channels = 1 luma or 3 RGB HWC).
 * Returns:
 *   0  on success (Toggle-OFF or active evaluation),
 *  -1  on invalid arguments / non-finite input (fail closed: out->pass_gate = 0),
 *  -2  on allocation failure (fail closed: out->pass_gate = 0).
 */
static inline int atlas_residual_lattice_gate_f64(
    const double *img_out,
    const double *img_base,
    int height,
    int width,
    int channels,
    const AtlasResidualLatticeConfig *cfg,
    AtlasResidualLatticeResult *out
) {
    if (!out) {
        return -1;
    }
    out->enabled = 0;
    out->z_4fold = 0.0;
    out->z_axial = 0.0;
    out->nyquist_corner_z = 0.0;
    out->pass_gate = 0;
    out->toggle_off_exact_diff = 0.0;

    if (!cfg || !img_out || !img_base) {
        return -1;
    }
    if (!cfg->enabled) {
        out->enabled = 0;
        out->pass_gate = 1;
        out->toggle_off_exact_diff = 0.0;
        return 0;
    }
    if (height < 16 || width < 16 || height > 4096 || width > 4096 ||
        (channels != 1 && channels != 3) ||
        cfg->n_rings <= 0 || cfg->n_rings > 128 ||
        !isfinite(cfg->z4_max) || cfg->z4_max <= 0.0 ||
        !isfinite(cfg->z_axial_max) || cfg->z_axial_max <= 0.0) {
        return -1;
    }

    size_t npix = (size_t)height * (size_t)width;
    double *y_out = (double *)malloc(npix * sizeof(double));
    double *y_base = (double *)malloc(npix * sizeof(double));
    if (!y_out || !y_base) {
        free(y_out);
        free(y_base);
        return -2;
    }

    double joint_max_abs = 0.0;
    for (size_t i = 0; i < npix; ++i) {
        double vo, vb;
        if (channels == 1) {
            vo = img_out[i];
            vb = img_base[i];
            if (!isfinite(vo) || !isfinite(vb)) {
                free(y_out);
                free(y_base);
                return -1;
            }
        } else {
            size_t base = i * 3u;
            double o0 = img_out[base + 0u], o1 = img_out[base + 1u], o2 = img_out[base + 2u];
            double b0 = img_base[base + 0u], b1 = img_base[base + 1u], b2 = img_base[base + 2u];
            if (!isfinite(o0) || !isfinite(o1) || !isfinite(o2) ||
                !isfinite(b0) || !isfinite(b1) || !isfinite(b2)) {
                free(y_out);
                free(y_base);
                return -1;
            }
            vo = 0.299 * o0 + 0.587 * o1 + 0.114 * o2;
            vb = 0.299 * b0 + 0.587 * b1 + 0.114 * b2;
        }
        y_out[i] = vo;
        y_base[i] = vb;
        double ao = fabs(vo);
        double ab = fabs(vb);
        if (ao > joint_max_abs) joint_max_abs = ao;
        if (ab > joint_max_abs) joint_max_abs = ab;
    }

    double scale = (joint_max_abs > 2.0) ? (1.0 / 255.0) : 1.0;
    double max_res_abs = 0.0;
    double mean_res = 0.0;
    for (size_t i = 0; i < npix; ++i) {
        double r = (y_out[i] - y_base[i]) * scale;
        y_out[i] = r;
        double ar = fabs(r);
        if (ar > max_res_abs) max_res_abs = ar;
        mean_res += r;
    }
    free(y_base);
    y_base = NULL;

    if (max_res_abs < 1e-12) {
        free(y_out);
        out->enabled = 1;
        out->z_4fold = 0.0;
        out->z_axial = 0.0;
        out->nyquist_corner_z = 0.0;
        out->pass_gate = 1;
        out->toggle_off_exact_diff = 0.0;
        return 0;
    }
    mean_res /= (double)npix;

    double *win_y = (double *)malloc((size_t)height * sizeof(double));
    double *win_x = (double *)malloc((size_t)width * sizeof(double));
    double *re = (double *)malloc(npix * sizeof(double));
    double *im = (double *)calloc(npix, sizeof(double));
    double *col_re = (double *)malloc((size_t)height * sizeof(double));
    double *col_im = (double *)malloc((size_t)height * sizeof(double));
    double *P = (double *)malloc(npix * sizeof(double));
    double *W2 = (double *)calloc(npix, sizeof(double));
    double *Wax = (double *)calloc(npix, sizeof(double));
    double *med_scratch = (double *)malloc(npix * sizeof(double));
    AtlasRlgFft1DPlan plan_w = {0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL};
    AtlasRlgFft1DPlan plan_h = {0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL};

    if (!win_y || !win_x || !re || !im || !col_re || !col_im ||
        !P || !W2 || !Wax || !med_scratch ||
        atlas_rlg_plan_init(&plan_w, width) != 0 ||
        atlas_rlg_plan_init(&plan_h, height) != 0) {
        atlas_rlg_plan_free(&plan_w);
        atlas_rlg_plan_free(&plan_h);
        free(win_y); free(win_x); free(re); free(im);
        free(col_re); free(col_im); free(P); free(W2); free(Wax); free(med_scratch);
        free(y_out);
        return -2;
    }

    /* Exact NumPy symmetric Hann window: 0.5 - 0.5*cos(2*pi*i/(N-1)) */
    for (int y = 0; y < height; ++y) {
        win_y[y] = 0.5 - 0.5 * cos(2.0 * ATLAS_RLG_PI * (double)y / (double)(height - 1));
    }
    for (int x = 0; x < width; ++x) {
        win_x[x] = 0.5 - 0.5 * cos(2.0 * ATLAS_RLG_PI * (double)x / (double)(width - 1));
    }
    for (int y = 0; y < height; ++y) {
        double wy = win_y[y];
        size_t row = (size_t)y * (size_t)width;
        for (int x = 0; x < width; ++x) {
            re[row + (size_t)x] = (y_out[row + (size_t)x] - mean_res) * wy * win_x[x];
        }
    }
    free(y_out);
    y_out = NULL;

    /* 2D separable FFT: rows then columns */
    for (int y = 0; y < height; ++y) {
        size_t row = (size_t)y * (size_t)width;
        atlas_rlg_fft1d_exec(&plan_w, re + row, im + row);
    }
    for (int x = 0; x < width; ++x) {
        for (int y = 0; y < height; ++y) {
            size_t idx = (size_t)y * (size_t)width + (size_t)x;
            col_re[y] = re[idx];
            col_im[y] = im[idx];
        }
        atlas_rlg_fft1d_exec(&plan_h, col_re, col_im);
        for (int y = 0; y < height; ++y) {
            size_t idx = (size_t)y * (size_t)width + (size_t)x;
            re[idx] = col_re[y];
            im[idx] = col_im[y];
        }
    }

    /* Power spectrum with exact fftshift: shifted[(k + N/2) % N] = raw[k] */
    int sy = height / 2;
    int sx = width / 2;
    for (int y = 0; y < height; ++y) {
        int dy = (y + sy) % height;
        size_t src_row = (size_t)y * (size_t)width;
        size_t dst_row = (size_t)dy * (size_t)width;
        for (int x = 0; x < width; ++x) {
            int dx = (x + sx) % width;
            double vr = re[src_row + (size_t)x];
            double vi = im[src_row + (size_t)x];
            P[dst_row + (size_t)dx] = vr * vr + vi * vi;
        }
    }

    /* Precompute shifted frequencies & radial distances */
    double *fy_arr = win_y; /* reuse height-length buffer */
    double *fx_arr = win_x; /* reuse width-length buffer */
    for (int y = 0; y < height; ++y) {
        fy_arr[y] = ((double)y - (double)(height / 2)) / (double)height;
    }
    for (int x = 0; x < width; ++x) {
        fx_arr[x] = ((double)x - (double)(width / 2)) / (double)width;
    }

    int n_rings = cfg->n_rings;
    double r_lo_all = 0.10;
    double r_hi_all = 0.715;
    double r_step = (r_hi_all - r_lo_all) / (double)n_rings;

    for (int k = 0; k < n_rings; ++k) {
        double r0 = r_lo_all + (double)k * r_step;
        double r1 = (k + 1 == n_rings) ? r_hi_all : (r_lo_all + (double)(k + 1) * r_step);
        size_t cnt_r2 = 0u;
        for (int y = 0; y < height; ++y) {
            double fy = fy_arr[y];
            double afy = fabs(fy);
            if (afy < 0.04) continue;
            double fy2 = fy * fy;
            size_t row = (size_t)y * (size_t)width;
            for (int x = 0; x < width; ++x) {
                double fx = fx_arr[x];
                if (fabs(fx) < 0.04) continue;
                double rad = sqrt(fx * fx + fy2);
                if (rad >= r0 && rad < r1) {
                    med_scratch[cnt_r2++] = P[row + (size_t)x];
                }
            }
        }
        if (cnt_r2 >= 8u) {
            double med = atlas_rlg_median(med_scratch, cnt_r2) + 1e-18;
            double inv_med = 1.0 / med;
            for (int y = 0; y < height; ++y) {
                double fy = fy_arr[y];
                double afy = fabs(fy);
                double fy2 = fy * fy;
                size_t row = (size_t)y * (size_t)width;
                for (int x = 0; x < width; ++x) {
                    double fx = fx_arr[x];
                    double afx = fabs(fx);
                    double rad = sqrt(fx * fx + fy2);
                    if (rad >= r0 && rad < r1) {
                        if (afx >= 0.04 && afy >= 0.04) {
                            W2[row + (size_t)x] = P[row + (size_t)x] * inv_med;
                        } else if (afx < 0.015 || afy < 0.015) {
                            Wax[row + (size_t)x] = P[row + (size_t)x] * inv_med;
                        }
                    }
                }
            }
        }
    }

    /* 4-fold lattice symmetry min(W2(u, v), W2(u, -v)) with exact even/odd reflection */
    double max_w4 = 0.0;
    double max_wax = 0.0;
    for (int y = 0; y < height; ++y) {
        int yf = atlas_rlg_fftshift_flip_y(y, height);
        size_t row = (size_t)y * (size_t)width;
        size_t row_f = (size_t)yf * (size_t)width;
        for (int x = 0; x < width; ++x) {
            double a = W2[row + (size_t)x];
            double b = W2[row_f + (size_t)x];
            double m = (a < b) ? a : b;
            if (m > max_w4) max_w4 = m;
            double ax = Wax[row + (size_t)x];
            if (ax > max_wax) max_wax = ax;
        }
    }

    /* Exact self-conjugate Nyquist corner (-0.5, -0.5) at (0, 0) when BOTH H & W are even */
    double nyq_corner_z = 0.0;
    if (((height & 1) == 0) && ((width & 1) == 0)) {
        size_t cnt_outer = 0u;
        for (int y = 0; y < height; ++y) {
            double fy = fy_arr[y];
            if (fabs(fy) < 0.04) continue;
            double fy2 = fy * fy;
            size_t row = (size_t)y * (size_t)width;
            for (int x = 0; x < width; ++x) {
                double fx = fx_arr[x];
                if (fabs(fx) < 0.04) continue;
                double rad = sqrt(fx * fx + fy2);
                if (rad >= 0.38 && rad <= 0.52) {
                    med_scratch[cnt_outer++] = P[row + (size_t)x];
                }
            }
        }
        if (cnt_outer > 0u) {
            double outer_med = atlas_rlg_median(med_scratch, cnt_outer) + 1e-18;
            nyq_corner_z = P[0] / outer_med;
        }
    }

    double z4 = (max_w4 > nyq_corner_z) ? max_w4 : nyq_corner_z;
    out->enabled = 1;
    out->z_4fold = z4;
    out->z_axial = max_wax;
    out->nyquist_corner_z = nyq_corner_z;
    out->pass_gate = (z4 <= cfg->z4_max && max_wax <= cfg->z_axial_max) ? 1 : 0;
    out->toggle_off_exact_diff = 0.0;

    atlas_rlg_plan_free(&plan_w);
    atlas_rlg_plan_free(&plan_h);
    free(win_y); free(win_x); free(re); free(im);
    free(col_re); free(col_im); free(P); free(W2); free(Wax); free(med_scratch);
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* ATLAS_RESIDUAL_LATTICE_GATE_H */
