//! AdamW optimizer with decoupled weight decay, global L2 gradient clipping, and cosine LR schedule.

use std::f32::consts::PI;

use crate::adaln::AdaLNJepaPredictor;

#[derive(Debug, Clone)]
pub struct AdamWConfig {
    pub lr: f32,
    pub min_lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 2.5e-3,
            min_lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-3,
            grad_clip_norm: 1.0,
            warmup_steps: 10,
            total_steps: 120,
        }
    }
}

#[derive(Debug, Clone)]
struct ParamMoment {
    mw: Vec<f32>,
    vw: Vec<f32>,
    mb: Vec<f32>,
    vb: Vec<f32>,
}

pub struct AdamW {
    pub cfg: AdamWConfig,
    pub step_count: usize,
    moments: Vec<ParamMoment>,
}

impl AdamW {
    pub fn new(model: &AdaLNJepaPredictor, cfg: AdamWConfig) -> Self {
        let moments = model
            .all_linears()
            .into_iter()
            .map(|l| ParamMoment {
                mw: vec![0.0; l.weight.len()],
                vw: vec![0.0; l.weight.len()],
                mb: vec![0.0; l.bias.len()],
                vb: vec![0.0; l.bias.len()],
            })
            .collect();
        Self {
            cfg,
            step_count: 0,
            moments,
        }
    }

    pub fn current_lr(&self) -> f32 {
        let s = self.step_count;
        if self.cfg.warmup_steps > 0 && s < self.cfg.warmup_steps {
            return self.cfg.lr * ((s + 1) as f32 / self.cfg.warmup_steps as f32);
        }
        let decay_steps = self.cfg.total_steps.saturating_sub(self.cfg.warmup_steps).max(1);
        let prog = ((s.saturating_sub(self.cfg.warmup_steps)) as f32 / decay_steps as f32).clamp(0.0, 1.0);
        self.cfg.min_lr + 0.5 * (self.cfg.lr - self.cfg.min_lr) * (1.0 + (PI * prog).cos())
    }

    /// Clip global L2 gradient norm and apply one AdamW update step. Returns `(grad_norm, lr)`.
    pub fn step(&mut self, model: &mut AdaLNJepaPredictor) -> (f32, f32) {
        let mut sq_norm = 0.0f32;
        for l in model.all_linears() {
            for &g in &l.grad_weight {
                sq_norm += g * g;
            }
            for &g in &l.grad_bias {
                sq_norm += g * g;
            }
        }
        let grad_norm = sq_norm.sqrt();
        let clip_scale = if self.cfg.grad_clip_norm > 0.0 && grad_norm > self.cfg.grad_clip_norm {
            self.cfg.grad_clip_norm / (grad_norm + 1e-8)
        } else {
            1.0
        };

        let lr = self.current_lr();
        self.step_count += 1;
        let t = self.step_count as i32;
        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);
        let eps = self.cfg.eps;
        let wd = self.cfg.weight_decay;

        for (l, mom) in model.all_linears_mut().into_iter().zip(self.moments.iter_mut()) {
            for i in 0..l.weight.len() {
                let g = l.grad_weight[i] * clip_scale;
                mom.mw[i] = b1 * mom.mw[i] + (1.0 - b1) * g;
                mom.vw[i] = b2 * mom.vw[i] + (1.0 - b2) * g * g;
                let m_hat = mom.mw[i] / bc1;
                let v_hat = mom.vw[i] / bc2;
                // Decoupled weight decay on weights only (never on biases)
                l.weight[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * l.weight[i]);
            }
            for i in 0..l.bias.len() {
                let g = l.grad_bias[i] * clip_scale;
                mom.mb[i] = b1 * mom.mb[i] + (1.0 - b1) * g;
                mom.vb[i] = b2 * mom.vb[i] + (1.0 - b2) * g * g;
                let m_hat = mom.mb[i] / bc1;
                let v_hat = mom.vb[i] / bc2;
                l.bias[i] -= lr * (m_hat / (v_hat.sqrt() + eps));
            }
        }
        (grad_norm, lr)
    }
}
