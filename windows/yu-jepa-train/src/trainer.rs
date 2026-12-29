//! End-to-end pure-Rust Mini-JEPA trainer (mini-batch AdamW + AdaLN-Zero + Epps-Pulley SIGReg).

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use serde::Serialize;

use crate::adaln::{AdaLNJepaPredictor, PredictorConfig};
use crate::losses::{cosine_pred_loss_and_grad, mean_feature_std, SigRegLoss};
use crate::nn::{cosine_distance_slices, Mat, SeededRng};
use crate::npz::TransitionSample;
use crate::optim::{AdamW, AdamWConfig};
use crate::weights::{save_safetensors, JepaRuntime};

#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub model: PredictorConfig,
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub lambda_sigreg: f32,
    pub sigreg_num_proj: usize,
    pub sigreg_knots: usize,
    pub sigreg_t_max: f32,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            model: PredictorConfig::default(),
            epochs: 60,
            batch_size: 32,
            lr: 2.5e-3,
            min_lr: 1e-4,
            weight_decay: 1e-3,
            grad_clip_norm: 1.0,
            lambda_sigreg: 0.05,
            sigreg_num_proj: 128,
            sigreg_knots: 17,
            sigreg_t_max: 3.0,
            seed: 202612,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TrainReport {
    pub total_samples: usize,
    pub real_samples: usize,
    pub synthetic_samples: usize,
    pub train_samples: usize,
    pub val_samples: usize,
    pub param_count: usize,
    pub epochs: usize,
    pub elapsed_secs: f32,
    pub init_pred_loss: f32,
    pub final_pred_loss: f32,
    pub final_sigreg_loss: f32,
    pub final_latent_std: f32,
    pub val_normal_surprise: f32,
    pub val_anomalous_surprise: f32,
    pub separation_margin: f32,
    pub output_path: String,
    pub weights_size_kb: f32,
    pub cpu_infer_ms: f32,
}

fn stack_batch(samples: &[&TransitionSample], embed_dim: usize, action_dim: usize) -> (Mat, Mat, Mat) {
    let b = samples.len();
    let mut z_pre = Vec::with_capacity(b * embed_dim);
    let mut z_post = Vec::with_capacity(b * embed_dim);
    let mut act = Vec::with_capacity(b * action_dim);
    for s in samples {
        z_pre.extend_from_slice(&s.z_pre);
        z_post.extend_from_slice(&s.z_post);
        act.extend_from_slice(&s.action_vec[..action_dim]);
    }
    (
        Mat::from_vec(b, embed_dim, z_pre),
        Mat::from_vec(b, action_dim, act),
        Mat::from_vec(b, embed_dim, z_post),
    )
}

pub fn train_and_export(
    dataset: &[TransitionSample],
    output_path: &Path,
    cfg: &TrainConfig,
    verbose: bool,
) -> Result<TrainReport, String> {
    if dataset.len() < 8 {
        return Err(format!(
            "need at least 8 transition samples to train, got {}",
            dataset.len()
        ));
    }

    let t_start = Instant::now();
    let mut rng = SeededRng::new(cfg.seed);
    let mut indices: Vec<usize> = (0..dataset.len()).collect();
    rng.shuffle(&mut indices);

    let val_count = ((dataset.len() as f32) * 0.15).round().max(2.0) as usize;
    let train_count = dataset.len().saturating_sub(val_count).max(4);
    let train_idx = &indices[..train_count];
    let val_idx = &indices[train_count..];

    let real_samples = dataset.iter().filter(|s| s.is_real).count();
    let synthetic_samples = dataset.len() - real_samples;

    let mut model = AdaLNJepaPredictor::init(cfg.model.clone(), cfg.seed);
    let sigreg = SigRegLoss::new(cfg.sigreg_num_proj, cfg.sigreg_knots, cfg.sigreg_t_max);

    let batch_size = cfg.batch_size.clamp(4, train_count);
    let steps_per_epoch = train_count.div_ceil(batch_size);
    let total_steps = cfg.epochs * steps_per_epoch;

    let mut opt = AdamW::new(
        &model,
        AdamWConfig {
            lr: cfg.lr,
            min_lr: cfg.min_lr,
            weight_decay: cfg.weight_decay,
            grad_clip_norm: cfg.grad_clip_norm,
            warmup_steps: (total_steps / 10).clamp(1, 20),
            total_steps,
            ..AdamWConfig::default()
        },
    );

    let mut init_pred_loss = 0.0f32;
    let mut final_pred_loss = 0.0f32;
    let mut final_sigreg_loss = 0.0f32;
    let mut final_latent_std = 0.0f32;

    let mut epoch_order = train_idx.to_vec();
    for epoch in 0..cfg.epochs {
        rng.shuffle(&mut epoch_order);
        let mut ep_pred = 0.0f32;
        let mut ep_sig = 0.0f32;
        let mut ep_std = 0.0f32;
        let mut ep_batches = 0usize;

        for chunk in epoch_order.chunks(batch_size) {
            if chunk.len() < 2 {
                continue;
            }
            let batch_refs: Vec<&TransitionSample> = chunk.iter().map(|&i| &dataset[i]).collect();
            let (z_pre, act, z_post) =
                stack_batch(&batch_refs, cfg.model.embed_dim, cfg.model.action_dim);

            model.zero_grad();
            let out = model.forward(&z_pre, &act);
            let (l_pred, g_pred) = cosine_pred_loss_and_grad(&out.z_pred, &z_post);

            let (l_sig, g_sig_opt) = if cfg.lambda_sigreg > 0.0 {
                let (ls, mut gs) = sigreg.loss_and_grad(&out.z_sigreg, &mut rng);
                for v in &mut gs.data {
                    *v *= cfg.lambda_sigreg;
                }
                (ls, Some(gs))
            } else {
                (0.0, None)
            };

            model.backward(&out.cache, &g_pred, g_sig_opt.as_ref());
            let _ = opt.step(&mut model);

            ep_pred += l_pred;
            ep_sig += l_sig;
            ep_std += mean_feature_std(&out.z_sigreg);
            ep_batches += 1;
        }

        if ep_batches > 0 {
            let avg_p = ep_pred / ep_batches as f32;
            let avg_s = ep_sig / ep_batches as f32;
            let avg_std = ep_std / ep_batches as f32;
            if epoch == 0 {
                init_pred_loss = avg_p;
            }
            final_pred_loss = avg_p;
            final_sigreg_loss = avg_s;
            final_latent_std = avg_std;
            if verbose && (epoch == 0 || (epoch + 1) % 10 == 0 || epoch + 1 == cfg.epochs) {
                eprintln!(
                    "[epoch {:3}/{:3}] pred_loss={:.5} sigreg={:.5} std={:.3} lr={:.5}",
                    epoch + 1,
                    cfg.epochs,
                    avg_p,
                    avg_s,
                    avg_std,
                    opt.current_lr()
                );
            }
        }
    }

    // Validation: normal transition surprise vs rolled-target anomalous surprise
    let val_refs: Vec<&TransitionSample> = val_idx.iter().map(|&i| &dataset[i]).collect();
    let mut normal_sum = 0.0f32;
    let mut anom_sum = 0.0f32;
    let v_len = val_refs.len();
    for (i, s) in val_refs.iter().enumerate() {
        let pred = model.infer_one(&s.z_pre, &s.action_vec);
        normal_sum += cosine_distance_slices(&pred, &s.z_post);
        let rolled = val_refs[(i + 1) % v_len];
        anom_sum += cosine_distance_slices(&pred, &rolled.z_post);
    }
    let val_normal_surprise = normal_sum / (v_len.max(1) as f32);
    let val_anomalous_surprise = anom_sum / (v_len.max(1) as f32);
    let separation_margin = val_anomalous_surprise - val_normal_surprise;

    let mut meta = BTreeMap::new();
    meta.insert("epochs".into(), cfg.epochs.to_string());
    meta.insert("samples".into(), dataset.len().to_string());
    meta.insert("real_samples".into(), real_samples.to_string());
    meta.insert("val_normal_surprise".into(), format!("{val_normal_surprise:.4}"));
    meta.insert("separation_margin".into(), format!("{separation_margin:.4}"));

    let byte_size = save_safetensors(&model, output_path, false, Some(&meta))?;

    // Verify zero-dependency reload + measure single-step CPU inference latency (average over 20 runs)
    let rt = JepaRuntime::load(output_path, 0.35)?;
    let sample0 = &dataset[val_idx[0]];
    let t_inf = Instant::now();
    let iters = 20usize;
    for _ in 0..iters {
        let _ = rt.compute_surprise(&sample0.z_pre, &sample0.action, &sample0.z_post, 1280.0, 720.0);
    }
    let cpu_infer_ms = (t_inf.elapsed().as_secs_f32() * 1000.0) / (iters as f32);

    Ok(TrainReport {
        total_samples: dataset.len(),
        real_samples,
        synthetic_samples,
        train_samples: train_count,
        val_samples: v_len,
        param_count: model.param_count(),
        epochs: cfg.epochs,
        elapsed_secs: (t_start.elapsed().as_secs_f32() * 100.0).round() / 100.0,
        init_pred_loss: (init_pred_loss * 100_000.0).round() / 100_000.0,
        final_pred_loss: (final_pred_loss * 100_000.0).round() / 100_000.0,
        final_sigreg_loss: (final_sigreg_loss * 100_000.0).round() / 100_000.0,
        final_latent_std: (final_latent_std * 1000.0).round() / 1000.0,
        val_normal_surprise: (val_normal_surprise * 10_000.0).round() / 10_000.0,
        val_anomalous_surprise: (val_anomalous_surprise * 10_000.0).round() / 10_000.0,
        separation_margin: (separation_margin * 10_000.0).round() / 10_000.0,
        output_path: output_path.display().to_string(),
        weights_size_kb: ((byte_size as f32 / 1024.0) * 10.0).round() / 10.0,
        cpu_infer_ms: (cpu_infer_ms * 1000.0).round() / 1000.0,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct PromotionReport {
    pub total_samples: usize,
    pub train_samples: usize,
    pub holdout_samples: usize,
    pub identity_val_loss: f32,
    pub old_model_val_loss: Option<f32>,
    pub new_model_val_loss: f32,
    pub promoted: bool,
    pub reason: String,
    pub backup_path: Option<String>,
    pub output_path: String,
}

fn eval_model_on_slice(model: &AdaLNJepaPredictor, slice: &[TransitionSample], action_dim: usize) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for s in slice {
        let z_pred = model.infer_one(&s.z_pre, &s.action_vec[..action_dim]);
        sum += cosine_distance_slices(&z_pred, &s.z_post);
    }
    sum / (slice.len() as f32)
}

fn eval_identity_on_slice(slice: &[TransitionSample]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for s in slice {
        sum += cosine_distance_slices(&s.z_pre, &s.z_post);
    }
    sum / (slice.len() as f32)
}

/// Chronological 85/15 train-and-promote gate:
/// Holds out the latest 15% of trajectories (never seen during training), evaluates
/// New Model vs Old Model vs Identity ("screen unchanged") baseline, and promotes
/// ONLY when New Model beats both Identity and Old Model (backing up the old weights first).
pub fn train_and_promote_chronological(
    dataset: &[TransitionSample],
    output_path: &Path,
    cfg: &TrainConfig,
    verbose: bool,
) -> Result<PromotionReport, String> {
    if dataset.len() < 16 {
        return Err(format!(
            "need at least 16 chronological samples, got {}",
            dataset.len()
        ));
    }

    let holdout_count = ((dataset.len() as f32) * 0.15).round().max(4.0) as usize;
    let split = dataset.len().saturating_sub(holdout_count).max(8);
    let train_slice = &dataset[..split];
    let holdout_slice = &dataset[split..];

    let staging_path = output_path.with_extension("staging.safetensors");
    let _ = train_and_export(train_slice, &staging_path, cfg, verbose)?;

    let (new_model, _) = crate::weights::load_safetensors(&staging_path)?;
    let identity_val = eval_identity_on_slice(holdout_slice);
    let new_val = eval_model_on_slice(&new_model, holdout_slice, cfg.model.action_dim);

    let old_val = if output_path.is_file() {
        crate::weights::load_safetensors(output_path)
            .ok()
            .filter(|(m, _)| {
                m.cfg.embed_dim == cfg.model.embed_dim && m.cfg.action_dim == cfg.model.action_dim
            })
            .map(|(m, _)| eval_model_on_slice(&m, holdout_slice, m.cfg.action_dim))
    } else {
        None
    };

    let beats_identity = new_val < identity_val;
    let beats_old = old_val.map(|ov| new_val < ov).unwrap_or(true);
    let promoted = beats_identity && beats_old;

    let mut backup_path_str: Option<String> = None;
    let reason = if promoted {
        if output_path.is_file() {
            let bak = output_path.with_file_name("latent_predictor_v3.backup.safetensors");
            std::fs::copy(output_path, &bak)
                .map_err(|e| format!("failed to backup old v3 weights: {e}"))?;
            backup_path_str = Some(bak.display().to_string());
        }
        std::fs::rename(&staging_path, output_path).or_else(|_| {
            std::fs::copy(&staging_path, output_path)?;
            std::fs::remove_file(&staging_path)
        }).map_err(|e| format!("failed to promote staging weights: {e}"))?;
        format!(
            "PROMOTED: new ({new_val:.5}) beat identity ({identity_val:.5}) and old ({})",
            old_val
                .map(|v| format!("{v:.5}"))
                .unwrap_or_else(|| "none".into())
        )
    } else {
        let _ = std::fs::remove_file(&staging_path);
        if !beats_identity {
            format!("REJECTED: new ({new_val:.5}) did not beat identity baseline ({identity_val:.5})")
        } else {
            format!(
                "REJECTED: new ({new_val:.5}) did not beat old model ({:.5})",
                old_val.unwrap_or(0.0)
            )
        }
    };

    Ok(PromotionReport {
        total_samples: dataset.len(),
        train_samples: train_slice.len(),
        holdout_samples: holdout_slice.len(),
        identity_val_loss: (identity_val * 100_000.0).round() / 100_000.0,
        old_model_val_loss: old_val.map(|v| (v * 100_000.0).round() / 100_000.0),
        new_model_val_loss: (new_val * 100_000.0).round() / 100_000.0,
        promoted,
        reason,
        backup_path: backup_path_str,
        output_path: output_path.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npz::augment_dataset_if_needed;

    #[test]
    fn chronological_promotion_gate_checks_identity_and_old_model() {
        let cfg = TrainConfig {
            model: PredictorConfig {
                embed_dim: 32,
                action_dim: crate::action::ACTION_DIM,
                hidden_dim: 32,
                mlp_dim: 48,
                num_blocks: 2,
                sigreg_dim: 16,
            },
            epochs: 70,
            batch_size: 16,
            lr: 4e-3,
            lambda_sigreg: 0.02,
            sigreg_num_proj: 32,
            ..TrainConfig::default()
        };
        let ds = augment_dataset_if_needed(Vec::new(), 140, 32, 999);
        let out = std::env::temp_dir().join("yu_jepa_chrono_gate_test.safetensors");
        let _ = std::fs::remove_file(&out);
        let rep = train_and_promote_chronological(&ds, &out, &cfg, false)
            .expect("chronological train should succeed");
        assert_eq!(rep.train_samples + rep.holdout_samples, 140);
        assert!(rep.promoted, "first trained model should beat identity: {:?}", rep);
        assert!(rep.new_model_val_loss < rep.identity_val_loss);
        assert!(out.is_file());
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(out.with_file_name("latent_predictor_v3.backup.safetensors"));
    }

    #[test]
    fn pure_rust_training_converges_and_separates_anomalies() {
        let cfg = TrainConfig {
            model: PredictorConfig {
                embed_dim: 32,
                action_dim: crate::action::ACTION_DIM,
                hidden_dim: 32,
                mlp_dim: 48,
                num_blocks: 2,
                sigreg_dim: 16,
            },
            epochs: 40,
            batch_size: 16,
            lr: 4e-3,
            lambda_sigreg: 0.05,
            sigreg_num_proj: 32,
            ..TrainConfig::default()
        };
        let ds = augment_dataset_if_needed(Vec::new(), 96, 32, 777);
        let out = std::env::temp_dir().join("yu_jepa_train_smoke.safetensors");
        let report = train_and_export(&ds, &out, &cfg, false).expect("train should succeed");

        assert!(
            report.final_pred_loss < report.init_pred_loss,
            "pred loss must drop: init={} final={}",
            report.init_pred_loss,
            report.final_pred_loss
        );
        assert!(
            report.separation_margin > 0.3,
            "expected clear separation margin, got {}",
            report.separation_margin
        );
        assert!(report.final_latent_std > 0.2, "latent should stay non-collapsed");
        let _ = std::fs::remove_file(&out);
    }
}
