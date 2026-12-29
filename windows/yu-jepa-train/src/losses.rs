//! Prediction loss + Epps-Pulley SIGReg anti-collapse loss (LeJEPA / AbdelStark/lewm-rs RFC 0003).

use crate::nn::{Mat, SeededRng};

pub const DEFAULT_SIGREG_NUM_PROJ: usize = 128;
pub const DEFAULT_SIGREG_KNOTS: usize = 17;
pub const DEFAULT_SIGREG_T_MAX: f32 = 3.0;

/// Combined Cosine + scaled MSE prediction loss on L2-normalized vectors:
/// `L_pred = mean_n (1 - dot(z_pred[n], z_post[n]))` (equals `0.5 * ||z_pred - z_post||^2` on unit sphere).
pub fn cosine_pred_loss_and_grad(z_pred: &Mat, z_post: &Mat) -> (f32, Mat) {
    assert_eq!((z_pred.rows, z_pred.cols), (z_post.rows, z_post.cols));
    let n = z_pred.rows.max(1) as f32;
    let mut total = 0.0f32;
    let mut grad = Mat::zeros(z_pred.rows, z_pred.cols);
    for r in 0..z_pred.rows {
        let p = z_pred.row(r);
        let t = z_post.row(r);
        let dot: f32 = p.iter().zip(t).map(|(&a, &b)| a * b).sum();
        total += 1.0 - dot;
        let gr = grad.row_mut(r);
        for c in 0..z_pred.cols {
            gr[c] = -t[c] / n;
        }
    }
    (total / n, grad)
}

/// Epps-Pulley Sketched Isotropic Gaussian Regularization (`SIGReg`, RFC 0003).
///
/// Penalizes discrepancy between the empirical characteristic function of random 1D unit
/// projections of latent embeddings `Z: [N, D]` and the standard normal CF `phi(t) = exp(-t^2 / 2)`,
/// integrated on `[0, t_max]` via trapezoidal quadrature weighted by a Gaussian window `phi(t)`.
#[derive(Debug, Clone)]
pub struct SigRegLoss {
    pub num_proj: usize,
    pub knots: usize,
    pub t_max: f32,
    pub t_grid: Vec<f32>,
    pub phi: Vec<f32>,
    pub weights: Vec<f32>, // window(t) * trap(t)
}

impl SigRegLoss {
    pub fn new(num_proj: usize, knots: usize, t_max: f32) -> Self {
        let num_proj = num_proj.max(4);
        let knots = knots.max(2);
        let t_max = t_max.max(0.5);
        let dt = t_max / ((knots - 1) as f32);

        let mut t_grid = Vec::with_capacity(knots);
        let mut phi = Vec::with_capacity(knots);
        let mut weights = Vec::with_capacity(knots);

        for j in 0..knots {
            let t = (j as f32) * dt;
            let p = (-0.5 * t * t).exp();
            let trap = if j == 0 || j + 1 == knots { 0.5 * dt } else { dt };
            t_grid.push(t);
            phi.push(p);
            weights.push(p * trap);
        }

        Self {
            num_proj,
            knots,
            t_max,
            t_grid,
            phi,
            weights,
        }
    }

    /// Sample random unit-norm projection directions `P: [num_proj, dim]`.
    pub fn sample_projection(&self, dim: usize, rng: &mut SeededRng) -> Mat {
        let mut p = Mat::zeros(self.num_proj, dim);
        for k in 0..self.num_proj {
            let row = p.row_mut(k);
            loop {
                let mut sq = 0.0f32;
                for v in row.iter_mut() {
                    let g = rng.next_normal();
                    *v = g;
                    sq += g * g;
                }
                let norm = sq.sqrt();
                if norm > 1e-6 {
                    for v in row.iter_mut() {
                        *v /= norm;
                    }
                    break;
                }
            }
        }
        p
    }

    pub fn loss_and_grad(&self, z: &Mat, rng: &mut SeededRng) -> (f32, Mat) {
        let proj = self.sample_projection(z.cols, rng);
        self.loss_and_grad_with_projection(z, &proj)
    }

    /// Exact forward + analytical backward pass for `L_sigreg(Z; P)`.
    pub fn loss_and_grad_with_projection(&self, z: &Mat, proj: &Mat) -> (f32, Mat) {
        let n = z.rows;
        let d = z.cols;
        let k_count = proj.rows;
        assert_eq!(proj.cols, d);
        if n == 0 || k_count == 0 {
            return (0.0, Mat::zeros(n, d));
        }

        // u = Z @ P^T  -> shape [N, K]
        let mut u = Mat::zeros(n, k_count);
        for i in 0..n {
            let zr = z.row(i);
            let ur = u.row_mut(i);
            for (k, uk) in ur.iter_mut().enumerate().take(k_count) {
                let pr = proj.row(k);
                let mut acc = 0.0f32;
                for c in 0..d {
                    acc += zr[c] * pr[c];
                }
                *uk = acc;
            }
        }

        let inv_n = 1.0 / (n as f32);
        let inv_k = 1.0 / (k_count as f32);
        let mut total_loss = 0.0f32;
        let mut grad_u = Mat::zeros(n, k_count);

        for k in 0..k_count {
            for j in 0..self.knots {
                let t = self.t_grid[j];
                let w = self.weights[j];
                let phi_j = self.phi[j];

                let mut sum_cos = 0.0f32;
                let mut sum_sin = 0.0f32;
                for i in 0..n {
                    let arg = t * u.data[i * k_count + k];
                    let (s, c) = arg.sin_cos();
                    sum_cos += c;
                    sum_sin += s;
                }
                let mean_cos = sum_cos * inv_n;
                let mean_sin = sum_sin * inv_n;
                let rc = mean_cos - phi_j;
                let rs = mean_sin;

                total_loss += w * (rc * rc + rs * rs);

                if t != 0.0 {
                    let coeff = 2.0 * w * t * inv_n * inv_k;
                    for i in 0..n {
                        let arg = t * u.data[i * k_count + k];
                        let (s, c) = arg.sin_cos();
                        grad_u.data[i * k_count + k] += coeff * (-rc * s + rs * c);
                    }
                }
            }
        }

        // grad_z = grad_u @ P  -> shape [N, D]
        let mut grad_z = Mat::zeros(n, d);
        for i in 0..n {
            let gur = grad_u.row(i);
            let gzr = grad_z.row_mut(i);
            for (k, &g) in gur.iter().enumerate().take(k_count) {
                let pr = proj.row(k);
                for c in 0..d {
                    gzr[c] += g * pr[c];
                }
            }
        }

        (total_loss * inv_k, grad_z)
    }
}

/// Average per-dimension standard deviation (diagnostic for representation collapse).
pub fn mean_feature_std(z: &Mat) -> f32 {
    if z.rows < 2 || z.cols == 0 {
        return 0.0;
    }
    let n = z.rows as f32;
    let mut sum_std = 0.0f32;
    for c in 0..z.cols {
        let mut mean = 0.0f32;
        for r in 0..z.rows {
            mean += z.data[r * z.cols + c];
        }
        mean /= n;
        let mut var = 0.0f32;
        for r in 0..z.rows {
            let diff = z.data[r * z.cols + c] - mean;
            var += diff * diff;
        }
        sum_std += (var / n).sqrt();
    }
    sum_std / (z.cols as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigreg_is_low_for_isotropic_gaussian_and_high_for_collapsed_vectors() {
        let mut rng = SeededRng::new(2026);
        let sigreg = SigRegLoss::new(64, 17, 3.0);

        let gauss = Mat::from_vec(128, 32, (0..128 * 32).map(|_| rng.next_normal()).collect());
        let (l_gauss, _) = sigreg.loss_and_grad(&gauss, &mut rng);

        // Collapsed representation: every sample identical constant vector
        let collapsed = Mat::from_vec(128, 32, vec![0.25; 128 * 32]);
        let (l_coll, _) = sigreg.loss_and_grad(&collapsed, &mut rng);

        assert!(l_gauss < 0.03, "expected near-zero SIGReg for N(0,I), got {l_gauss}");
        assert!(
            l_coll > l_gauss * 10.0,
            "expected strong collapse penalty: l_coll={l_coll}, l_gauss={l_gauss}"
        );
    }
}
