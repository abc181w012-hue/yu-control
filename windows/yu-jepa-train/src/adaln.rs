//! AdaLN-Zero action-conditioned residual JEPA predictor (modeled on AbdelStark/lewm-rs RFC 0002).
//!
//! Architecture:
//!   cond  = ActionEmbed(a_t): Linear(action_dim -> hidden_dim) + SiLU + Linear(hidden_dim -> hidden_dim)
//!   h_0   = InProj(z_t):      Linear(embed_dim -> hidden_dim)
//!   for block in blocks (2× AdaLNZeroBlock):
//!       (shift, scale, gate) = ZeroInitLinear(SiLU(cond))   // 3 * hidden_dim, starts at exact 0
//!       h_mod = AffineFreeLayerNorm(h) * (1 + scale) + shift
//!       h     = h + gate * MLP(h_mod)                       // Linear -> GELU -> Linear
//!   z_raw = z_t + OutProj(AffineFreeLayerNorm(h_L))
//!   z_pred = L2Normalize(z_raw)
//!   z_sigreg = SigRegProj(h_L)                              // unnormalized latent head regularized by SIGReg

use crate::nn::{
    gelu_backward, gelu_forward, l2_normalize_backward, l2_normalize_forward, layer_norm_backward,
    layer_norm_forward, silu_backward, silu_forward, L2NormCache, LayerNormCache, Linear, Mat,
    SeededRng,
};
use serde::{Deserialize, Serialize};

pub const LN_EPS: f32 = 1e-6;
pub const L2_EPS: f32 = 1e-8;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictorConfig {
    pub embed_dim: usize,
    pub action_dim: usize,
    pub hidden_dim: usize,
    pub mlp_dim: usize,
    pub num_blocks: usize,
    pub sigreg_dim: usize,
}

impl Default for PredictorConfig {
    fn default() -> Self {
        Self {
            embed_dim: 384,
            action_dim: crate::action::ACTION_DIM,
            hidden_dim: 256,
            mlp_dim: 384,
            num_blocks: 2,
            sigreg_dim: 128,
        }
    }
}

/// One AdaLN-Zero residual MLP block (zero-initialized modulation projection).
#[derive(Debug, Clone)]
pub struct AdaLNZeroBlock {
    pub hidden_dim: usize,
    /// Maps `SiLU(cond) [B, hidden_dim]` -> `[shift, scale, gate] [B, 3 * hidden_dim]`, zero-initialized.
    pub adaln: Linear,
    pub mlp_fc1: Linear,
    pub mlp_fc2: Linear,
}

pub struct AdaLNBlockCache {
    pub cond_in: Mat,
    pub cond_silu: Mat,
    pub ln_cache: LayerNormCache,
    pub shift: Mat,
    pub scale: Mat,
    pub gate: Mat,
    pub mod_h: Mat,
    pub fc1_pre: Mat,
    pub fc1_act: Mat,
    pub mlp_out: Mat,
}

impl AdaLNZeroBlock {
    pub fn init(hidden_dim: usize, mlp_dim: usize, rng: &mut SeededRng) -> Self {
        Self {
            hidden_dim,
            adaln: Linear::init_zeros(hidden_dim, 3 * hidden_dim),
            mlp_fc1: Linear::init_normal(hidden_dim, mlp_dim, rng, 1.0),
            mlp_fc2: Linear::init_normal(mlp_dim, hidden_dim, rng, 0.5),
        }
    }

    pub fn zero_grad(&mut self) {
        self.adaln.zero_grad();
        self.mlp_fc1.zero_grad();
        self.mlp_fc2.zero_grad();
    }

    pub fn forward(&self, h: &Mat, cond: &Mat) -> (Mat, AdaLNBlockCache) {
        let b = h.rows;
        let d = self.hidden_dim;
        let cond_silu = silu_forward(cond);
        let mod_all = self.adaln.forward(&cond_silu); // [B, 3*D]

        let mut shift = Mat::zeros(b, d);
        let mut scale = Mat::zeros(b, d);
        let mut gate = Mat::zeros(b, d);
        for r in 0..b {
            let src = mod_all.row(r);
            shift.row_mut(r).copy_from_slice(&src[0..d]);
            scale.row_mut(r).copy_from_slice(&src[d..2 * d]);
            gate.row_mut(r).copy_from_slice(&src[2 * d..3 * d]);
        }

        let (norm_h, ln_cache) = layer_norm_forward(h, LN_EPS);
        let mut mod_h = Mat::zeros(b, d);
        for i in 0..mod_h.data.len() {
            mod_h.data[i] = norm_h.data[i] * (1.0 + scale.data[i]) + shift.data[i];
        }

        let fc1_pre = self.mlp_fc1.forward(&mod_h);
        let fc1_act = gelu_forward(&fc1_pre);
        let mlp_out = self.mlp_fc2.forward(&fc1_act);

        let mut out = Mat::zeros(b, d);
        for i in 0..out.data.len() {
            out.data[i] = h.data[i] + gate.data[i] * mlp_out.data[i];
        }

        let cache = AdaLNBlockCache {
            cond_in: cond.clone(),
            cond_silu,
            ln_cache,
            shift,
            scale,
            gate,
            mod_h,
            fc1_pre,
            fc1_act,
            mlp_out,
        };
        (out, cache)
    }

    /// Returns `(grad_h, grad_cond)`.
    pub fn backward(&mut self, cache: &AdaLNBlockCache, grad_out: &Mat) -> (Mat, Mat) {
        let b = grad_out.rows;
        let d = self.hidden_dim;

        // out = h + gate * mlp_out
        let mut grad_h = grad_out.clone();
        let mut grad_gate = Mat::zeros(b, d);
        let mut grad_mlp_out = Mat::zeros(b, d);
        for i in 0..grad_out.data.len() {
            grad_gate.data[i] = grad_out.data[i] * cache.mlp_out.data[i];
            grad_mlp_out.data[i] = grad_out.data[i] * cache.gate.data[i];
        }

        let grad_fc1_act = self.mlp_fc2.backward(&cache.fc1_act, &grad_mlp_out);
        let grad_fc1_pre = gelu_backward(&cache.fc1_pre, &grad_fc1_act);
        let grad_mod_h = self.mlp_fc1.backward(&cache.mod_h, &grad_fc1_pre);

        // mod_h = norm_h * (1 + scale) + shift
        let mut grad_norm_h = Mat::zeros(b, d);
        let mut grad_scale = Mat::zeros(b, d);
        let grad_shift = grad_mod_h.clone();
        for i in 0..grad_mod_h.data.len() {
            grad_norm_h.data[i] = grad_mod_h.data[i] * (1.0 + cache.scale.data[i]);
            grad_scale.data[i] = grad_mod_h.data[i] * cache.ln_cache.x_hat.data[i];
        }

        let grad_h_from_ln = layer_norm_backward(&cache.ln_cache, &grad_norm_h);
        grad_h.add_assign(&grad_h_from_ln);

        let mut grad_mod_all = Mat::zeros(b, 3 * d);
        for r in 0..b {
            let dst = grad_mod_all.row_mut(r);
            dst[0..d].copy_from_slice(grad_shift.row(r));
            dst[d..2 * d].copy_from_slice(grad_scale.row(r));
            dst[2 * d..3 * d].copy_from_slice(grad_gate.row(r));
        }

        let grad_cond_silu = self.adaln.backward(&cache.cond_silu, &grad_mod_all);
        let grad_cond = silu_backward(&cache.cond_in, &grad_cond_silu);
        (grad_h, grad_cond)
    }
}

/// Complete Action-Conditioned AdaLN-Zero JEPA Predictor.
#[derive(Debug, Clone)]
pub struct AdaLNJepaPredictor {
    pub cfg: PredictorConfig,
    pub in_proj: Linear,
    pub act_fc1: Linear,
    pub act_fc2: Linear,
    pub blocks: Vec<AdaLNZeroBlock>,
    pub out_proj: Linear,
    /// Auxiliary projector to Gaussianized space for SIGReg regularization (not needed at inference).
    pub sigreg_proj: Linear,
}

pub struct ForwardCache {
    pub z_pre: Mat,
    pub a_in: Mat,
    pub act_h1_pre: Mat,
    pub act_h1_act: Mat,
    pub cond: Mat,
    pub block_caches: Vec<AdaLNBlockCache>,
    pub h_final: Mat,
    pub final_ln: LayerNormCache,
    pub l2_cache: L2NormCache,
}

pub struct ForwardOutput {
    pub z_pred: Mat,
    pub z_sigreg: Mat,
    pub cache: ForwardCache,
}

impl AdaLNJepaPredictor {
    pub fn init(cfg: PredictorConfig, seed: u64) -> Self {
        let mut rng = SeededRng::new(seed);
        let in_proj = Linear::init_normal(cfg.embed_dim, cfg.hidden_dim, &mut rng, 1.0);
        let act_fc1 = Linear::init_normal(cfg.action_dim, cfg.hidden_dim, &mut rng, 1.0);
        let act_fc2 = Linear::init_normal(cfg.hidden_dim, cfg.hidden_dim, &mut rng, 1.0);
        let mut blocks = Vec::with_capacity(cfg.num_blocks);
        for _ in 0..cfg.num_blocks {
            blocks.push(AdaLNZeroBlock::init(cfg.hidden_dim, cfg.mlp_dim, &mut rng));
        }
        let out_proj = Linear::init_normal(cfg.hidden_dim, cfg.embed_dim, &mut rng, 0.2);
        let sigreg_proj = Linear::init_normal(cfg.hidden_dim, cfg.sigreg_dim, &mut rng, 1.0);
        Self {
            cfg,
            in_proj,
            act_fc1,
            act_fc2,
            blocks,
            out_proj,
            sigreg_proj,
        }
    }

    pub fn param_count(&self) -> usize {
        self.all_linears()
            .iter()
            .map(|l| l.weight.len() + l.bias.len())
            .sum()
    }

    pub fn all_linears(&self) -> Vec<&Linear> {
        let mut out = vec![&self.in_proj, &self.act_fc1, &self.act_fc2];
        for blk in &self.blocks {
            out.push(&blk.adaln);
            out.push(&blk.mlp_fc1);
            out.push(&blk.mlp_fc2);
        }
        out.push(&self.out_proj);
        out.push(&self.sigreg_proj);
        out
    }

    pub fn all_linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut out = vec![&mut self.in_proj, &mut self.act_fc1, &mut self.act_fc2];
        for blk in &mut self.blocks {
            out.push(&mut blk.adaln);
            out.push(&mut blk.mlp_fc1);
            out.push(&mut blk.mlp_fc2);
        }
        out.push(&mut self.out_proj);
        out.push(&mut self.sigreg_proj);
        out
    }

    pub fn zero_grad(&mut self) {
        for l in self.all_linears_mut() {
            l.zero_grad();
        }
    }

    pub fn forward(&self, z_pre: &Mat, action_vec: &Mat) -> ForwardOutput {
        let act_h1_pre = self.act_fc1.forward(action_vec);
        let act_h1_act = silu_forward(&act_h1_pre);
        let cond = self.act_fc2.forward(&act_h1_act);

        let mut h = self.in_proj.forward(z_pre);
        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let (next_h, c) = blk.forward(&h, &cond);
            h = next_h;
            block_caches.push(c);
        }
        let h_final = h;
        let (h_norm, final_ln) = layer_norm_forward(&h_final, LN_EPS);
        let delta = self.out_proj.forward(&h_norm);
        let z_raw = z_pre.add(&delta);
        let (z_pred, l2_cache) = l2_normalize_forward(&z_raw, L2_EPS);
        let z_sigreg = self.sigreg_proj.forward(&h_final);

        ForwardOutput {
            z_pred,
            z_sigreg,
            cache: ForwardCache {
                z_pre: z_pre.clone(),
                a_in: action_vec.clone(),
                act_h1_pre,
                act_h1_act,
                cond,
                block_caches,
                h_final,
                final_ln,
                l2_cache,
            },
        }
    }

    /// Inference-only fast path (skips cache allocation and SIGReg projector).
    pub fn infer_one(&self, z_pre: &[f32], action_vec: &[f32]) -> Vec<f32> {
        let z_mat = Mat::from_vec(1, self.cfg.embed_dim, z_pre.to_vec());
        let a_mat = Mat::from_vec(1, self.cfg.action_dim, action_vec.to_vec());
        let act_h1 = silu_forward(&self.act_fc1.forward(&a_mat));
        let cond = self.act_fc2.forward(&act_h1);

        let mut h = self.in_proj.forward(&z_mat);
        for blk in &self.blocks {
            let (next_h, _) = blk.forward(&h, &cond);
            h = next_h;
        }
        let (h_norm, _) = layer_norm_forward(&h, LN_EPS);
        let delta = self.out_proj.forward(&h_norm);
        let z_raw = z_mat.add(&delta);
        let (z_pred, _) = l2_normalize_forward(&z_raw, L2_EPS);
        z_pred.data
    }

    /// Backpropagate gradients from both `z_pred` and `z_sigreg` into all model parameters.
    pub fn backward(&mut self, cache: &ForwardCache, grad_z_pred: &Mat, grad_z_sigreg: Option<&Mat>) {
        let grad_z_raw = l2_normalize_backward(&cache.l2_cache, grad_z_pred);
        let grad_h_norm = self.out_proj.backward(&cache.final_ln.x_hat, &grad_z_raw);
        let mut grad_h = layer_norm_backward(&cache.final_ln, &grad_h_norm);

        if let Some(gs) = grad_z_sigreg {
            let grad_h_sig = self.sigreg_proj.backward(&cache.h_final, gs);
            grad_h.add_assign(&grad_h_sig);
        }

        let mut grad_cond = Mat::zeros(cache.cond.rows, cache.cond.cols);
        for (blk, blk_cache) in self.blocks.iter_mut().rev().zip(cache.block_caches.iter().rev()) {
            let (gh, gc) = blk.backward(blk_cache, &grad_h);
            grad_h = gh;
            grad_cond.add_assign(&gc);
        }

        let _grad_z_in = self.in_proj.backward(&cache.z_pre, &grad_h);
        let grad_act_h1_act = self.act_fc2.backward(&cache.act_h1_act, &grad_cond);
        let grad_act_h1_pre = silu_backward(&cache.act_h1_pre, &grad_act_h1_act);
        let _grad_a = self.act_fc1.backward(&cache.a_in, &grad_act_h1_pre);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::losses::{cosine_pred_loss_and_grad, SigRegLoss};

    #[test]
    fn adaln_zero_starts_as_exact_identity_residual() {
        let mut rng = SeededRng::new(7);
        let blk = AdaLNZeroBlock::init(16, 24, &mut rng);
        let h = Mat::from_vec(2, 16, (0..32).map(|i| (i as f32) * 0.1 - 1.0).collect());
        let cond = Mat::from_vec(2, 16, vec![1.0; 32]);
        let (out, _) = blk.forward(&h, &cond);
        for (&a, &b) in h.data.iter().zip(&out.data) {
            assert!((a - b).abs() < 1e-6, "expected identity start, got {a} vs {b}");
        }
    }

    #[test]
    fn finite_difference_gradient_check_passes_for_adaln_and_sigreg() {
        let cfg = PredictorConfig {
            embed_dim: 8,
            action_dim: 4,
            hidden_dim: 6,
            mlp_dim: 8,
            num_blocks: 1,
            sigreg_dim: 6,
        };
        let mut model = AdaLNJepaPredictor::init(cfg, 42);
        // Perturb AdaLN weights slightly away from zero so all branches carry non-zero gradient
        let mut rng = SeededRng::new(99);
        for w in &mut model.blocks[0].adaln.weight {
            *w = rng.next_normal() * 0.15;
        }
        for b in &mut model.blocks[0].adaln.bias {
            *b = rng.next_normal() * 0.05;
        }

        let z_pre = Mat::from_vec(4, 8, (0..32).map(|_| rng.next_normal()).collect());
        let (z_pre, _) = l2_normalize_forward(&z_pre, L2_EPS);
        let z_post = Mat::from_vec(4, 8, (0..32).map(|_| rng.next_normal()).collect());
        let (z_post, _) = l2_normalize_forward(&z_post, L2_EPS);
        let act = Mat::from_vec(4, 4, (0..16).map(|_| rng.next_normal()).collect());

        let sigreg = SigRegLoss::new(16, 9, 3.0);
        let proj = sigreg.sample_projection(6, &mut rng);
        let lambda_sig = 0.25f32;

        let eval_loss = |m: &AdaLNJepaPredictor| -> f32 {
            let out = m.forward(&z_pre, &act);
            let (l_pred, _) = cosine_pred_loss_and_grad(&out.z_pred, &z_post);
            let (l_sig, _) = sigreg.loss_and_grad_with_projection(&out.z_sigreg, &proj);
            l_pred + lambda_sig * l_sig
        };

        model.zero_grad();
        let out = model.forward(&z_pre, &act);
        let (_, g_pred) = cosine_pred_loss_and_grad(&out.z_pred, &z_post);
        let (_, mut g_sig) = sigreg.loss_and_grad_with_projection(&out.z_sigreg, &proj);
        for v in &mut g_sig.data {
            *v *= lambda_sig;
        }
        model.backward(&out.cache, &g_pred, Some(&g_sig));

        let eps = 2e-3f32;
        // Spot-check the largest-magnitude weight gradient in each key layer to avoid f32 cancellation noise
        let layer_checks: [(&str, usize); 7] = [
            ("in_proj", 0),
            ("act_fc1", 1),
            ("act_fc2", 2),
            ("adaln", 3),
            ("mlp_fc1", 4),
            ("out_proj", 6),
            ("sigreg_proj", 7),
        ];
        for (name, layer_idx) in layer_checks {
            let (param_idx, analytic) = model.all_linears()[layer_idx]
                .grad_weight
                .iter()
                .copied()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .expect("non-empty weights");
            assert!(analytic.abs() > 1e-4, "expected non-trivial grad on {name}");
            let orig = model.all_linears()[layer_idx].weight[param_idx];

            model.all_linears_mut()[layer_idx].weight[param_idx] = orig + eps;
            let lp = eval_loss(&model);
            model.all_linears_mut()[layer_idx].weight[param_idx] = orig - eps;
            let lm = eval_loss(&model);
            model.all_linears_mut()[layer_idx].weight[param_idx] = orig;

            let numeric = (lp - lm) / (2.0 * eps);
            let diff = (analytic - numeric).abs();
            let scale = analytic.abs().max(numeric.abs()).max(5e-3);
            assert!(
                diff / scale < 2e-2,
                "grad mismatch on {name}[{param_idx}]: analytic={analytic}, numeric={numeric}"
            );
        }
    }
}
