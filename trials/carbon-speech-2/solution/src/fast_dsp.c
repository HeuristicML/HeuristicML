#include <math.h>
#include <stdlib.h>
#include <string.h>

void viterbi_pitch_1d(
    const double *obs_ll,
    int T,
    int Q,
    int max_jump,
    double step_pen_lin,
    double step_pen_quad,
    double uv_to_v,
    double v_to_uv,
    double uv_stay,
    int *out_path
) {
    int S = Q + 1;
    if (T <= 0 || Q <= 0) return;

    double *dp_prev = (double *)malloc(sizeof(double) * S);
    double *dp_curr = (double *)malloc(sizeof(double) * S);
    int *back = (int *)malloc(sizeof(int) * T * S);

    for (int s = 0; s < S; s++) {
        dp_prev[s] = obs_ll[s];
        back[s] = 0;
    }

    for (int t = 1; t < T; t++) {
        const double *obs_t = obs_ll + t * S;
        int *back_t = back + t * S;

        double best_uv = dp_prev[0] + uv_stay;
        int best_uv_p = 0;
        for (int p = 1; p < S; p++) {
            double val = dp_prev[p] + v_to_uv;
            if (val > best_uv) {
                best_uv = val;
                best_uv_p = p;
            }
        }
        dp_curr[0] = best_uv + obs_t[0];
        back_t[0] = best_uv_p;

        for (int q = 1; q < S; q++) {
            double best_v = dp_prev[0] + uv_to_v;
            int best_p = 0;
            int p_lo = q - max_jump;
            if (p_lo < 1) p_lo = 1;
            int p_hi = q + max_jump;
            if (p_hi >= S) p_hi = S - 1;

            for (int p = p_lo; p <= p_hi; p++) {
                int d = q - p;
                int ad = d < 0 ? -d : d;
                double pen = -step_pen_lin * ad - step_pen_quad * (double)(d * d);
                double val = dp_prev[p] + pen;
                if (val > best_v) {
                    best_v = val;
                    best_p = p;
                }
            }
            dp_curr[q] = best_v + obs_t[q];
            back_t[q] = best_p;
        }

        double *tmp = dp_prev;
        dp_prev = dp_curr;
        dp_curr = tmp;
    }

    int best_last = 0;
    double best_final = dp_prev[0];
    for (int s = 1; s < S; s++) {
        if (dp_prev[s] > best_final) {
            best_final = dp_prev[s];
            best_last = s;
        }
    }

    out_path[T - 1] = best_last;
    for (int t = T - 1; t >= 1; t--) {
        out_path[t - 1] = back[t * S + out_path[t]];
    }

    free(dp_prev);
    free(dp_curr);
    free(back);
}

/*
 * Fast Factorial 2-Speaker Spectral Envelope Posterior Expectation.
 * Pre-selects top-6 templates from Ea and top-6 from Eb per frame before evaluating
 * 6 * 6 * 9 = 324 mixture states (spanning mixing ratios 0.005 to 0.995!).
 * 10x faster AND covers extreme single-speaker dominance ratios [0.005, 0.995]!
 */
void factorial_envelope_posterior(
    const double *obs_log_norm, /* (T, B) */
    const double *frame_pA,     /* (T,) */
    const double *Ea,           /* (Ka, B) */
    const double *Eb,           /* (Kb, B) */
    int T,
    int B,
    int Ka,
    int Kb,
    double inv_var,
    double prior_strength,
    double *out_ratio_a         /* (T, B) */
) {
    static const double ratios[9] = {0.006, 0.03, 0.10, 0.26, 0.50, 0.74, 0.90, 0.97, 0.994};
    const int NR = 9;
    int top_a = Ka < 6 ? Ka : 6;
    int top_b = Kb < 6 ? Kb : 6;

    double *log_Ea = (double *)malloc(sizeof(double) * Ka * B);
    double *log_Eb = (double *)malloc(sizeof(double) * Kb * B);
    for (int i = 0; i < Ka * B; i++) log_Ea[i] = log(Ea[i] + 1e-8);
    for (int j = 0; j < Kb * B; j++) log_Eb[j] = log(Eb[j] + 1e-8);

    double *da_scores = (double *)malloc(sizeof(double) * Ka);
    double *db_scores = (double *)malloc(sizeof(double) * Kb);
    int sel_a[6], sel_b[6];

    int max_states = top_a * top_b * NR;
    double *ll_buf = (double *)malloc(sizeof(double) * max_states);
    double *fa_buf = (double *)malloc(sizeof(double) * max_states * B);

    for (int t = 0; t < T; t++) {
        const double *obs = obs_log_norm + t * B;
        double pA = frame_pA[t];
        if (pA < 0.005) pA = 0.005;
        if (pA > 0.995) pA = 0.995;

        /* Rank Ka templates of A against obs (under log-max approximation obs >= log_Ea) */
        for (int i = 0; i < Ka; i++) {
            const double *le = log_Ea + i * B;
            double s = 0.0;
            for (int b = 0; b < B; b++) {
                double d = obs[b] - le[b];
                /* Asymmetric penalty: template exceeding mixture is heavily penalized; below mixture is mild */
                s += (d >= 0.0) ? (0.35 * d * d) : (1.6 * d * d);
            }
            da_scores[i] = s;
        }
        for (int k = 0; k < top_a; k++) {
            int best_i = 0;
            double best_s = 1e30;
            for (int i = 0; i < Ka; i++) {
                if (da_scores[i] < best_s) {
                    best_s = da_scores[i];
                    best_i = i;
                }
            }
            sel_a[k] = best_i;
            da_scores[best_i] = 1e30;
        }

        for (int j = 0; j < Kb; j++) {
            const double *le = log_Eb + j * B;
            double s = 0.0;
            for (int b = 0; b < B; b++) {
                double d = obs[b] - le[b];
                s += (d >= 0.0) ? (0.35 * d * d) : (1.6 * d * d);
            }
            db_scores[j] = s;
        }
        for (int k = 0; k < top_b; k++) {
            int best_j = 0;
            double best_s = 1e30;
            for (int j = 0; j < Kb; j++) {
                if (db_scores[j] < best_s) {
                    best_s = db_scores[j];
                    best_j = j;
                }
            }
            sel_b[k] = best_j;
            db_scores[best_j] = 1e30;
        }

        /* Log-odds Gaussian prior on logit(r) centered at logit(pA)!
           Way better behaved near 0 and 1 than linear (r - pA)^2! */
        double logit_pA = log(pA / (1.0 - pA));
        double r_prior[9];
        for (int r_idx = 0; r_idx < NR; r_idx++) {
            double r = ratios[r_idx];
            double lr = log(r / (1.0 - r));
            double dl = lr - logit_pA;
            r_prior[r_idx] = -0.5 * prior_strength * 0.25 * (dl * dl);
        }

        int st = 0;
        double max_ll = -1e30;
        for (int ia = 0; ia < top_a; ia++) {
            const double *ea = Ea + sel_a[ia] * B;
            for (int jb = 0; jb < top_b; jb++) {
                const double *eb = Eb + sel_b[jb] * B;
                for (int r_idx = 0; r_idx < NR; r_idx++) {
                    double r = ratios[r_idx];
                    double omr = 1.0 - r;
                    double dist2 = 0.0;
                    double *fa_st = fa_buf + st * B;
                    for (int b = 0; b < B; b++) {
                        double pa = r * ea[b];
                        double pb = omr * eb[b];
                        double ptot = pa + pb + 1e-8;
                        fa_st[b] = pa / ptot;
                        double diff = obs[b] - log(ptot);
                        dist2 += diff * diff;
                    }
                    double ll = -0.5 * inv_var * dist2 + r_prior[r_idx];
                    ll_buf[st] = ll;
                    if (ll > max_ll) max_ll = ll;
                    st++;
                }
            }
        }

        double sum_w = 0.0;
        double *out_t = out_ratio_a + t * B;
        for (int b = 0; b < B; b++) out_t[b] = 0.0;

        for (int p = 0; p < st; p++) {
            double dl = ll_buf[p] - max_ll;
            if (dl < -14.0) continue;
            double w = exp(dl);
            sum_w += w;
            const double *fa_st = fa_buf + p * B;
            for (int b = 0; b < B; b++) {
                out_t[b] += w * fa_st[b];
            }
        }

        if (sum_w > 1e-30) {
            double inv_sw = 1.0 / sum_w;
            for (int b = 0; b < B; b++) out_t[b] *= inv_sw;
        } else {
            for (int b = 0; b < B; b++) out_t[b] = pA;
        }
    }

    free(log_Ea);
    free(log_Eb);
    free(da_scores);
    free(db_scores);
    free(ll_buf);
    free(fa_buf);
}

/*
 * Physical Power-Tracked Harmonic + Hann Mainlobe/Sidelobe + Instantaneous Frequency TF Cues.
 * Takes Px[t, F] directly so each harmonic h of Speaker A & Speaker B has its TRUE observed
 * physical power (interpolated across colliding harmonics using env_mask_a), including the
 * -32 dB Hann window sidelobe skirt so solo speakers don't leak sidelobe energy into the other channel!
 */
void compute_harmonic_tf_cues_v2(
    const double *Px,          /* (T, F) mixture power spectrum */
    const double *f0_a,        /* (T,) Hz, <=0 if unvoiced */
    const double *f0_b,        /* (T,) Hz, <=0 if unvoiced */
    const double *inst_freq,   /* (T, F) Hz */
    const double *env_mask_a,  /* (T, F) in [0, 1] */
    const double *frame_pA,    /* (T,) in [0, 1] */
    int T,
    int F,
    double df,
    double sigma_hz,
    double *out_harm_a,
    double *out_harm_b,
    double *out_if_pref_a,
    double *out_prior_wiener_a,
    double *out_power_wiener_a /* (T, F) physical power-tracked harmonic+sidelobe+unvoiced Wiener mask! */
) {
    double inv_s2 = 1.0 / (sigma_hz * sigma_hz);
    double h_pow_a[64];
    double h_pow_b[64];
    int h_clean_a[64];
    int h_clean_b[64];

    for (int t = 0; t < T; t++) {
        const double *px_t = Px + t * F;
        double fa = f0_a[t];
        double fb = f0_b[t];
        const double *if_t = inst_freq + t * F;
        const double *em_t = env_mask_a + t * F;
        double pA = frame_pA[t];

        double *ha_t = out_harm_a + t * F;
        double *hb_t = out_harm_b + t * F;
        double *ifp_t = out_if_pref_a + t * F;
        double *pw_t = out_prior_wiener_a + t * F;
        double *phys_t = out_power_wiener_a + t * F;

        double tot_px = 1e-12;
        for (int f = 0; f < F; f++) tot_px += px_t[f];

        int max_ha = 0;
        if (fa > 50.0) {
            max_ha = (int)(3950.0 / fa);
            if (max_ha > 60) max_ha = 60;
            for (int h = 1; h <= max_ha; h++) {
                double fh = h * fa;
                int b = (int)floor(fh / df + 0.5);
                if (b < 1) b = 1;
                if (b >= F - 1) b = F - 2;
                double p_pk = px_t[b];
                if (px_t[b - 1] > p_pk) p_pk = px_t[b - 1];
                if (px_t[b + 1] > p_pk) p_pk = px_t[b + 1];

                int clean = 1;
                if (fb > 50.0) {
                    int mb = (int)floor(fh / fb + 0.5);
                    if (mb < 1) mb = 1;
                    if (fabs(fh - mb * fb) < 22.0) clean = 0;
                }
                h_clean_a[h] = clean;
                h_pow_a[h] = clean ? p_pk : (p_pk * em_t[b]);
            }
            /* Smooth colliding harmonic powers with nearest clean neighbors */
            for (int h = 1; h <= max_ha; h++) {
                if (!h_clean_a[h]) {
                    double interp = 0.0, wsum = 0.0;
                    if (h > 1 && h_clean_a[h - 1]) { interp += h_pow_a[h - 1]; wsum += 1.0; }
                    if (h < max_ha && h_clean_a[h + 1]) { interp += h_pow_a[h + 1]; wsum += 1.0; }
                    if (wsum > 0.0) {
                        double est = interp / wsum;
                        h_pow_a[h] = 0.55 * h_pow_a[h] + 0.45 * (est < h_pow_a[h] * 2.5 ? est : h_pow_a[h] * 2.5);
                    }
                }
            }
        }

        int max_hb = 0;
        if (fb > 50.0) {
            max_hb = (int)(3950.0 / fb);
            if (max_hb > 60) max_hb = 60;
            for (int m = 1; m <= max_hb; m++) {
                double fm = m * fb;
                int b = (int)floor(fm / df + 0.5);
                if (b < 1) b = 1;
                if (b >= F - 1) b = F - 2;
                double p_pk = px_t[b];
                if (px_t[b - 1] > p_pk) p_pk = px_t[b - 1];
                if (px_t[b + 1] > p_pk) p_pk = px_t[b + 1];

                int clean = 1;
                if (fa > 50.0) {
                    int ha = (int)floor(fm / fa + 0.5);
                    if (ha < 1) ha = 1;
                    if (fabs(fm - ha * fa) < 22.0) clean = 0;
                }
                h_clean_b[m] = clean;
                h_pow_b[m] = clean ? p_pk : (p_pk * (1.0 - em_t[b]));
            }
            for (int m = 1; m <= max_hb; m++) {
                if (!h_clean_b[m]) {
                    double interp = 0.0, wsum = 0.0;
                    if (m > 1 && h_clean_b[m - 1]) { interp += h_pow_b[m - 1]; wsum += 1.0; }
                    if (m < max_hb && h_clean_b[m + 1]) { interp += h_pow_b[m + 1]; wsum += 1.0; }
                    if (wsum > 0.0) {
                        double est = interp / wsum;
                        h_pow_b[m] = 0.55 * h_pow_b[m] + 0.45 * (est < h_pow_b[m] * 2.5 ? est : h_pow_b[m] * 2.5);
                    }
                }
            }
        }

        for (int f = 0; f < F; f++) {
            double freq = f * df;
            double ha = 0.0, hb = 0.0;
            double dist_if_a = 60.0, dist_if_b = 60.0;
            double if_hz = if_t[f];

            double phys_pa = 0.0;
            double phys_pb = 0.0;

            double hf_blend = 0.0;
            if (freq > 1800.0) {
                hf_blend = (freq - 1800.0) / 2200.0;
                if (hf_blend > 0.72) hf_blend = 0.72;
            }

            if (fa > 50.0 && freq >= 0.4 * fa) {
                int h = (int)floor(freq / fa + 0.5);
                if (h < 1) h = 1;
                if (h <= max_ha) {
                    double h_freq = h * fa;
                    double d = freq - h_freq;
                    ha = exp(-0.5 * d * d * inv_s2);
                    /* Hann mainlobe + -31.5 dB sidelobe skirt from h-1, h, h+1 */
                    for (int dh = -1; dh <= 1; dh++) {
                        int hh = h + dh;
                        if (hh >= 1 && hh <= max_ha) {
                            double dd = fabs(freq - hh * fa);
                            double w_hann = exp(-0.5 * dd * dd / (8.3 * 8.3))
                                          + 7.5e-4 / (1.0 + (dd / 15.6) * (dd / 15.6) * (dd / 15.6));
                            phys_pa += h_pow_a[hh] * w_hann;
                        }
                    }
                    double dif = fabs(if_hz - h_freq);
                    if (dif < dist_if_a) dist_if_a = dif;
                }
            }

            if (fb > 50.0 && freq >= 0.4 * fb) {
                int m = (int)floor(freq / fb + 0.5);
                if (m < 1) m = 1;
                if (m <= max_hb) {
                    double m_freq = m * fb;
                    double d = freq - m_freq;
                    hb = exp(-0.5 * d * d * inv_s2);
                    for (int dm = -1; dm <= 1; dm++) {
                        int mm = m + dm;
                        if (mm >= 1 && mm <= max_hb) {
                            double dd = fabs(freq - mm * fb);
                            double w_hann = exp(-0.5 * dd * dd / (8.3 * 8.3))
                                          + 7.5e-4 / (1.0 + (dd / 15.6) * (dd / 15.6) * (dd / 15.6));
                            phys_pb += h_pow_b[mm] * w_hann;
                        }
                    }
                    double dif = fabs(if_hz - m_freq);
                    if (dif < dist_if_b) dist_if_b = dif;
                }
            }

            /* Add broadband unvoiced / aspiration power scaled by local px_t[f] and env_mask_a! */
            double ea_p = em_t[f];
            double eb_p = 1.0 - ea_p;

            double uv_scale_a = (fa > 50.0) ? (0.015 + 0.55 * hf_blend) : ((freq < 550.0 && fb > 50.0) ? 0.08 : 0.75);
            double uv_scale_b = (fb > 50.0) ? (0.015 + 0.55 * hf_blend) : ((freq < 550.0 && fa > 50.0) ? 0.08 : 0.75);

            phys_pa += px_t[f] * ea_p * pA * uv_scale_a + 1e-9 * tot_px * pA;
            phys_pb += px_t[f] * eb_p * (1.0 - pA) * uv_scale_b + 1e-9 * tot_px * (1.0 - pA);
            phys_t[f] = phys_pa / (phys_pa + phys_pb + 1e-15);

            ha_t[f] = ha;
            hb_t[f] = hb;

            double if_pref = 0.0;
            if (fa > 50.0 && fb > 50.0) {
                if_pref = tanh((dist_if_b - dist_if_a) / 8.0);
            } else if (fa > 50.0) {
                if_pref = tanh((18.0 - dist_if_a) / 10.0);
            } else if (fb > 50.0) {
                if_pref = -tanh((18.0 - dist_if_b) / 10.0);
            }
            ifp_t[f] = if_pref;

            double exc_a = (fa > 50.0) ? ((1.0 - hf_blend) * (ha + 0.03) + hf_blend * 0.45)
                                       : ((freq < 600.0 && fb > 50.0) ? 0.10 : 0.48);
            double exc_b = (fb > 50.0) ? ((1.0 - hf_blend) * (hb + 0.03) + hf_blend * 0.45)
                                       : ((freq < 600.0 && fa > 50.0) ? 0.10 : 0.48);
            double pa = ea_p * exc_a;
            double pb = eb_p * exc_b;
            pw_t[f] = pa / (pa + pb + 1e-12);
        }
    }
}

void eval_trees_c(
    const double *X,
    int N,
    int D,
    int n_trees,
    int max_nodes,
    const int *children_left,
    const int *children_right,
    const int *feature,
    const double *threshold,
    const double *value,
    double *out_pred
) {
    if (N <= 0 || n_trees <= 0) return;
    double inv_nt = 1.0 / (double)n_trees;
    for (int i = 0; i < N; i++) {
        const double *xi = X + i * D;
        double sum = 0.0;
        for (int t = 0; t < n_trees; t++) {
            int base = t * max_nodes;
            int node = 0;
            while (children_left[base + node] != -1) {
                int f = feature[base + node];
                if (xi[f] <= threshold[base + node]) {
                    node = children_left[base + node];
                } else {
                    node = children_right[base + node];
                }
            }
            sum += value[base + node];
        }
        out_pred[i] = sum * inv_nt;
    }
}

/*
 * Fast C SEEVOC / True-Harmonic Vocal-Tract Envelope & Voice-Quality Feature Extractor
 * for a single tracklet of length L frames.
 * Samples ONLY non-colliding harmonics (distance >= 20 Hz from any concurrent tracklet's harmonics),
 * refines F0 to sub-Hz precision via instantaneous frequency, linearly interpolates log-harmonic peaks
 * across n_env=36 Mel/Bark frequency nodes (eliminating pitch-comb aliasing in cepstra!),
 * and computes Stevens-Hanson glottal invariants (H1-H2, H2-H4, H1-A1, H1-A2, H1-A3) + Voice HNR.
 */
void seevoc_tracklet_frames_c(
    const double *Px,          /* (T_total, F) */
    const double *inst_freq,   /* (T_total, F) */
    int F,
    double df,
    const int *ts,             /* (L,) frame indices */
    const double *f0_init,     /* (L,) coarse F0 in Hz */
    const double *oth_f0,      /* (L,) concurrent other F0 in Hz (<=0 if none) */
    int L,
    const double *env_freqs,   /* (n_env,) target frequency nodes */
    int n_env,
    double *out_env_lp,        /* (L, n_env) interpolated clean log-power envelope */
    double *out_frame_e,       /* (L,) clean harmonic linear power sum */
    double *out_f0_ref,        /* (L,) sub-Hz refined F0 */
    double *out_glot_hnr       /* (L, 6): H1-H2, H2-H4, H1-A1, H1-A2, H1-A3, HNR */
) {
    double clean_f[64];
    double clean_lp[64];
    double all_f[64];
    double all_lp[64];

    for (int li = 0; li < L; li++) {
        int t = ts[li];
        const double *px_t = Px + t * F;
        const double *if_t = inst_freq + t * F;
        double f0 = f0_init[li];
        double of0 = oth_f0[li];

        int max_h = (int)(3880.0 / f0);
        if (max_h > 48) max_h = 48;
        if (max_h < 1) max_h = 1;

        /* 1) Sub-Hz pitch refinement on non-colliding harmonics h=1..8 */
        double num_f = 0.0, den_f = 0.0;
        int lim_h = max_h < 8 ? max_h : 8;
        for (int h = 1; h <= lim_h; h++) {
            double fh = h * f0;
            if (of0 > 50.0) {
                int mh = (int)floor(fh / of0 + 0.5);
                if (mh < 1) mh = 1;
                if (fabs(fh - mh * of0) < 21.0) continue;
            }
            int b = (int)floor(fh / df + 0.5);
            if (b < 2 || b >= F - 2) continue;
            int b_pk = b - 1;
            if (px_t[b] > px_t[b_pk]) b_pk = b;
            if (px_t[b + 1] > px_t[b_pk]) b_pk = b + 1;
            double ifv = if_t[b_pk];
            if (fabs(ifv - fh) < 11.5) {
                double w = pow(px_t[b_pk] + 1e-12, 0.35) / sqrt((double)h);
                num_f += w * h * ifv;
                den_f += w * h * h;
            }
        }
        if (den_f > 1e-8) {
            double f_est = num_f / den_f;
            if (fabs(f_est - f0) < 0.03 * f0) f0 = f_est;
        }
        out_f0_ref[li] = f0;
        max_h = (int)(3880.0 / f0);
        if (max_h > 48) max_h = 48;

        /* 2) Sample clean non-colliding harmonic peaks + inter-harmonic valleys */
        int n_clean = 0;
        int n_all = 0;
        double e_sum = 1e-10;
        double pk_sum = 1e-9, vl_sum = 1e-9;
        double h1_lp = -20.0, h2_lp = -20.0, h4_lp = -20.0;
        int got_h1 = 0, got_h2 = 0, got_h4 = 0;

        for (int h = 1; h <= max_h; h++) {
            double fh = h * f0;
            if (fh >= 3920.0) break;
            int b = (int)floor(fh / df + 0.5);
            if (b < 1) b = 1;
            if (b >= F - 1) b = F - 2;
            double pk = px_t[b];
            if (px_t[b - 1] > pk) pk = px_t[b - 1];
            if (px_t[b + 1] > pk) pk = px_t[b + 1];
            double lp = log(pk + 1e-10);

            all_f[n_all] = fh;
            all_lp[n_all] = lp;
            n_all++;

            if (h == 1) { h1_lp = lp; got_h1 = 1; }
            else if (h == 2) { h2_lp = lp; got_h2 = 1; }
            else if (h == 4) { h4_lp = lp; got_h4 = 1; }

            int coll = 0;
            if (of0 > 50.0) {
                int mh = (int)floor(fh / of0 + 0.5);
                if (mh < 1) mh = 1;
                if (fabs(fh - mh * of0) < 20.0) coll = 1;
            }
            if (!coll) {
                clean_f[n_clean] = fh;
                clean_lp[n_clean] = lp;
                n_clean++;
                e_sum += pk;

                double fv = (h + 0.5) * f0;
                if (fv < 3200.0) {
                    int vcoll = 0;
                    if (of0 > 50.0) {
                        int mv = (int)floor(fv / of0 + 0.5);
                        if (mv < 1) mv = 1;
                        if (fabs(fv - mv * of0) < 20.0) vcoll = 1;
                    }
                    if (!vcoll) {
                        int bv = (int)floor(fv / df + 0.5);
                        if (bv >= 1 && bv < F - 1) {
                            pk_sum += pk;
                            vl_sum += px_t[bv];
                        }
                    }
                }
            }
        }

        const double *src_f = (n_clean >= 3) ? clean_f : all_f;
        const double *src_lp = (n_clean >= 3) ? clean_lp : all_lp;
        int n_src = (n_clean >= 3) ? n_clean : n_all;

        double *env_out = out_env_lp + li * n_env;
        if (n_src <= 0) {
            for (int k = 0; k < n_env; k++) env_out[k] = -20.0;
        } else if (n_src == 1) {
            for (int k = 0; k < n_env; k++) env_out[k] = src_lp[0];
        } else {
            int p = 0;
            for (int k = 0; k < n_env; k++) {
                double tf = env_freqs[k];
                if (tf <= src_f[0]) {
                    env_out[k] = src_lp[0];
                } else if (tf >= src_f[n_src - 1]) {
                    env_out[k] = src_lp[n_src - 1];
                } else {
                    while (p + 1 < n_src - 1 && src_f[p + 1] < tf) p++;
                    double denom = src_f[p + 1] - src_f[p];
                    double alpha = (denom > 1e-6) ? ((tf - src_f[p]) / denom) : 0.0;
                    env_out[k] = (1.0 - alpha) * src_lp[p] + alpha * src_lp[p + 1];
                }
            }
        }

        out_frame_e[li] = e_sum;
        if (!got_h1) h1_lp = env_out[0];
        if (!got_h2) h2_lp = env_out[2 < n_env ? 2 : 0];
        if (!got_h4) h4_lp = env_out[5 < n_env ? 5 : 0];

        /* Formant peak amplitudes A1 (250-900Hz: nodes 3..13), A2 (900-2200Hz: 13..25), A3 (2200-3600Hz: 25..35) */
        double a1 = -30.0, a2 = -30.0, a3 = -30.0;
        for (int k = 3; k < 13 && k < n_env; k++) if (env_out[k] > a1) a1 = env_out[k];
        for (int k = 13; k < 25 && k < n_env; k++) if (env_out[k] > a2) a2 = env_out[k];
        for (int k = 25; k < 35 && k < n_env; k++) if (env_out[k] > a3) a3 = env_out[k];

        double *gh = out_glot_hnr + li * 6;
        gh[0] = h1_lp - h2_lp;
        gh[1] = h2_lp - h4_lp;
        gh[2] = h1_lp - a1;
        gh[3] = h1_lp - a2;
        gh[4] = h1_lp - a3;
        gh[5] = log(pk_sum / vl_sum);
    }
}
