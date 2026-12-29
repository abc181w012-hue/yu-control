//! Minimal deterministic RNG, dense 2D matrix ops, and analytical backward passes.

use std::f32::consts::PI;

/// Deterministic SplitMix64-backed PRNG (zero external crate overhead, cross-platform identical).
#[derive(Debug, Clone)]
pub struct SeededRng {
    state: u64,
    spare_normal: Option<f32>,
}

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
            spare_normal: None,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        ((bits as f32) + 0.5) / ((1u32 << 24) as f32)
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    pub fn next_normal(&mut self) -> f32 {
        if let Some(v) = self.spare_normal.take() {
            return v;
        }
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

/// Dense row-major 2D matrix `[rows, cols]`.
#[derive(Debug, Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(
            rows * cols,
            data.len(),
            "Mat shape [{rows}, {cols}] mismatch with len {}",
            data.len()
        );
        Self { rows, cols, data }
    }

    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        let s = r * self.cols;
        &self.data[s..s + self.cols]
    }

    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        let s = r * self.cols;
        &mut self.data[s..s + self.cols]
    }

    pub fn add(&self, other: &Mat) -> Mat {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        let data = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(&a, &b)| a + b)
            .collect();
        Mat {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    pub fn add_assign(&mut self, other: &Mat) {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        for (a, &b) in self.data.iter_mut().zip(&other.data) {
            *a += b;
        }
    }
}

/// Trainable linear layer `Y = X @ W^T + b` with `W: [out_dim, in_dim]`, `b: [out_dim]`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub grad_weight: Vec<f32>,
    pub grad_bias: Vec<f32>,
}

impl Linear {
    /// Xavier/Glorot-like normal initialization (scaled by `scale`).
    pub fn init_normal(in_dim: usize, out_dim: usize, rng: &mut SeededRng, scale: f32) -> Self {
        let std = scale * (2.0 / (in_dim + out_dim) as f32).sqrt();
        let weight = (0..out_dim * in_dim)
            .map(|_| rng.next_normal() * std)
            .collect();
        Self {
            in_dim,
            out_dim,
            weight,
            bias: vec![0.0; out_dim],
            grad_weight: vec![0.0; out_dim * in_dim],
            grad_bias: vec![0.0; out_dim],
        }
    }

    /// Strict zero initialization (required by RFC 0002 AdaLN-Zero).
    pub fn init_zeros(in_dim: usize, out_dim: usize) -> Self {
        Self {
            in_dim,
            out_dim,
            weight: vec![0.0; out_dim * in_dim],
            bias: vec![0.0; out_dim],
            grad_weight: vec![0.0; out_dim * in_dim],
            grad_bias: vec![0.0; out_dim],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_weight.fill(0.0);
        self.grad_bias.fill(0.0);
    }

    pub fn forward(&self, x: &Mat) -> Mat {
        assert_eq!(x.cols, self.in_dim);
        let b = x.rows;
        let mut out = Mat::zeros(b, self.out_dim);
        for n in 0..b {
            let xr = x.row(n);
            let yr = out.row_mut(n);
            for o in 0..self.out_dim {
                let wr = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = self.bias[o];
                for i in 0..self.in_dim {
                    acc += xr[i] * wr[i];
                }
                yr[o] = acc;
            }
        }
        out
    }

    /// Accumulate parameter gradients and return `dX`.
    pub fn backward(&mut self, x: &Mat, grad_out: &Mat) -> Mat {
        assert_eq!(x.rows, grad_out.rows);
        assert_eq!(x.cols, self.in_dim);
        assert_eq!(grad_out.cols, self.out_dim);
        let b = x.rows;
        let mut grad_x = Mat::zeros(b, self.in_dim);

        for n in 0..b {
            let xr = x.row(n);
            let gor = grad_out.row(n);
            let gxr = grad_x.row_mut(n);
            for o in 0..self.out_dim {
                let g = gor[o];
                self.grad_bias[o] += g;
                let w_off = o * self.in_dim;
                let wr = &self.weight[w_off..w_off + self.in_dim];
                let gwr = &mut self.grad_weight[w_off..w_off + self.in_dim];
                for i in 0..self.in_dim {
                    gwr[i] += g * xr[i];
                    gxr[i] += g * wr[i];
                }
            }
        }
        grad_x
    }
}

/// Affine-free LayerNorm (`eps = 1e-6`, matching `lewm-rs` `AffineFreeLayerNorm`).
#[derive(Debug, Clone)]
pub struct LayerNormCache {
    pub x_hat: Mat,
    pub inv_std: Vec<f32>,
}

pub fn layer_norm_forward(x: &Mat, eps: f32) -> (Mat, LayerNormCache) {
    let mut out = Mat::zeros(x.rows, x.cols);
    let mut inv_std = vec![0.0; x.rows];
    let d = x.cols as f32;
    for (r, istd_slot) in inv_std.iter_mut().enumerate().take(x.rows) {
        let xr = x.row(r);
        let mean = xr.iter().copied().sum::<f32>() / d;
        let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d;
        let istd = 1.0 / (var + eps).sqrt();
        *istd_slot = istd;
        let yr = out.row_mut(r);
        for c in 0..x.cols {
            yr[c] = (xr[c] - mean) * istd;
        }
    }
    (
        out.clone(),
        LayerNormCache {
            x_hat: out,
            inv_std,
        },
    )
}

pub fn layer_norm_backward(cache: &LayerNormCache, grad_out: &Mat) -> Mat {
    let mut gx = Mat::zeros(grad_out.rows, grad_out.cols);
    let d = grad_out.cols as f32;
    for r in 0..grad_out.rows {
        let go = grad_out.row(r);
        let xh = cache.x_hat.row(r);
        let istd = cache.inv_std[r];
        let sum_go: f32 = go.iter().copied().sum();
        let sum_go_xh: f32 = go.iter().zip(xh).map(|(&g, &x)| g * x).sum();
        let gxr = gx.row_mut(r);
        for c in 0..grad_out.cols {
            gxr[c] = (istd / d) * (d * go[c] - sum_go - xh[c] * sum_go_xh);
        }
    }
    gx
}

#[inline]
pub fn silu_scalar(x: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-x).exp());
    x * sig
}

#[inline]
pub fn silu_grad_scalar(x: f32) -> f32 {
    let sig = 1.0 / (1.0 + (-x).exp());
    sig * (1.0 + x * (1.0 - sig))
}

pub fn silu_forward(x: &Mat) -> Mat {
    Mat::from_vec(
        x.rows,
        x.cols,
        x.data.iter().map(|&v| silu_scalar(v)).collect(),
    )
}

pub fn silu_backward(x: &Mat, grad_out: &Mat) -> Mat {
    Mat::from_vec(
        x.rows,
        x.cols,
        x.data
            .iter()
            .zip(&grad_out.data)
            .map(|(&v, &g)| g * silu_grad_scalar(v))
            .collect(),
    )
}

/// Tanh-approximation GELU (matches PyTorch `F.gelu(..., approximate='tanh')` closely and smooth everywhere).
const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_C: f32 = 0.044_715;

#[inline]
pub fn gelu_scalar(x: f32) -> f32 {
    let u = SQRT_2_OVER_PI * (x + GELU_C * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

#[inline]
pub fn gelu_grad_scalar(x: f32) -> f32 {
    let x2 = x * x;
    let u = SQRT_2_OVER_PI * (x + GELU_C * x2 * x);
    let th = u.tanh();
    let sech2 = 1.0 - th * th;
    let du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_C * x2);
    0.5 * (1.0 + th) + 0.5 * x * sech2 * du
}

pub fn gelu_forward(x: &Mat) -> Mat {
    Mat::from_vec(
        x.rows,
        x.cols,
        x.data.iter().map(|&v| gelu_scalar(v)).collect(),
    )
}

pub fn gelu_backward(x: &Mat, grad_out: &Mat) -> Mat {
    Mat::from_vec(
        x.rows,
        x.cols,
        x.data
            .iter()
            .zip(&grad_out.data)
            .map(|(&v, &g)| g * gelu_grad_scalar(v))
            .collect(),
    )
}

/// Row-wise L2 normalization `y = x / max(||x||_2, eps)`.
#[derive(Debug, Clone)]
pub struct L2NormCache {
    pub y: Mat,
    pub inv_norm: Vec<f32>,
}

pub fn l2_normalize_forward(x: &Mat, eps: f32) -> (Mat, L2NormCache) {
    let mut y = Mat::zeros(x.rows, x.cols);
    let mut inv_norm = vec![0.0; x.rows];
    for (r, inv_slot) in inv_norm.iter_mut().enumerate().take(x.rows) {
        let xr = x.row(r);
        let norm = xr.iter().map(|&v| v * v).sum::<f32>().sqrt().max(eps);
        let inv = 1.0 / norm;
        *inv_slot = inv;
        let yr = y.row_mut(r);
        for c in 0..x.cols {
            yr[c] = xr[c] * inv;
        }
    }
    (y.clone(), L2NormCache { y, inv_norm })
}

pub fn l2_normalize_backward(cache: &L2NormCache, grad_out: &Mat) -> Mat {
    let mut gx = Mat::zeros(grad_out.rows, grad_out.cols);
    for r in 0..grad_out.rows {
        let go = grad_out.row(r);
        let yr = cache.y.row(r);
        let inv = cache.inv_norm[r];
        let dot: f32 = go.iter().zip(yr).map(|(&g, &y)| g * y).sum();
        let gxr = gx.row_mut(r);
        for c in 0..grad_out.cols {
            gxr[c] = inv * (go[c] - yr[c] * dot);
        }
    }
    gx
}

pub fn l2_normalize_slice(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-8);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

pub fn cosine_distance_slices(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let dot: f32 = a.iter().zip(b).map(|(&x, &y)| x * y).sum();
    (1.0 - dot).clamp(0.0, 2.0)
}
