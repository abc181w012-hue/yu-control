//! CLI entrypoint for `yu-jepa-train`: pure-Rust Mini-JEPA training, evaluation, and inspection.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use yu_jepa_train::adaln::PredictorConfig;
use yu_jepa_train::npz::{
    augment_dataset_if_needed, default_trajectories_dir, load_real_trajectories,
    load_real_trajectories_with_space,
};
use yu_jepa_train::trainer::{train_and_export, train_and_promote_chronological, TrainConfig};
use yu_jepa_train::weights::{load_safetensors, JepaRuntime};

fn default_out_path() -> PathBuf {
    let home = env::var("USERPROFILE")
        .or_else(|_| env::var("HOME"))
        .unwrap_or_else(|_| ".".into());
    PathBuf::from(home)
        .join(".yu-control")
        .join("models")
        .join("latent_predictor_v3.safetensors")
}

fn print_usage() {
    eprintln!(
        "yu-jepa-train — Pure-Rust Mini-JEPA Trainer (AdaLN-Zero + SIGReg + AdamW + SafeTensors)\n\
         \n\
         Usage:\n\
           yu-jepa-train train [--trajectories DIR] [--out FILE] [--epochs N] [--batch N]\n\
                               [--lr FLOAT] [--lambda-sigreg FLOAT] [--hidden N] [--blocks N]\n\
                               [--min-samples N] [--no-augment] [--include-non-gui] [--quiet]\n\
           yu-jepa-train inspect <FILE.safetensors>\n\
           yu-jepa-train eval <FILE.safetensors> [--trajectories DIR] [--threshold FLOAT]\n"
    );
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || has_flag(&args, "--help") || has_flag(&args, "-h") {
        print_usage();
        return ExitCode::SUCCESS;
    }

    match args[1].as_str() {
        "train" => {
            let traj_dir = arg_val(&args, "--trajectories")
                .map(PathBuf::from)
                .unwrap_or_else(default_trajectories_dir);
            let use_patch = arg_val(&args, "--feature-space")
                .map(|s| s.eq_ignore_ascii_case("patch"))
                .unwrap_or(false);
            let out_path = arg_val(&args, "--out")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    if use_patch {
                        default_out_path().with_file_name("latent_patch_predictor_v3.safetensors")
                    } else {
                        default_out_path()
                    }
                });
            let epochs = arg_val(&args, "--epochs")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(60);
            let batch_size = arg_val(&args, "--batch")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(32);
            let lr = arg_val(&args, "--lr")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(2.5e-3);
            let lambda_sigreg = arg_val(&args, "--lambda-sigreg")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.05);
            let hidden_dim = arg_val(&args, "--hidden")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);
            let num_blocks = arg_val(&args, "--blocks")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2);
            let min_samples = arg_val(&args, "--min-samples")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(256);
            let no_augment = has_flag(&args, "--no-augment");
            let chrono_promote = has_flag(&args, "--chronological-promote");
            let filter_non_gui = !has_flag(&args, "--include-non-gui");
            let verbose = !has_flag(&args, "--quiet");

            let embed_dim = 384usize;
            let (real, skipped_non_gui) = load_real_trajectories_with_space(
                &traj_dir,
                embed_dim,
                1280.0,
                720.0,
                filter_non_gui,
                use_patch,
            );
            if verbose {
                eprintln!(
                    "[data] loaded {} real GUI transitions from {} (filtered {} non-GUI records)",
                    real.len(),
                    traj_dir.display(),
                    skipped_non_gui
                );
            }
            let dataset = if no_augment {
                real
            } else {
                augment_dataset_if_needed(real, min_samples, embed_dim, 202612)
            };

            let cfg = TrainConfig {
                model: PredictorConfig {
                    embed_dim,
                    hidden_dim,
                    mlp_dim: (hidden_dim * 3) / 2,
                    num_blocks,
                    ..PredictorConfig::default()
                },
                epochs,
                batch_size,
                lr,
                lambda_sigreg,
                ..TrainConfig::default()
            };

            if chrono_promote {
                match train_and_promote_chronological(&dataset, &out_path, &cfg, verbose) {
                    Ok(report) => {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&report).unwrap_or_default()
                        );
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("ERROR: {err}");
                        ExitCode::FAILURE
                    }
                }
            } else {
                match train_and_export(&dataset, &out_path, &cfg, verbose) {
                    Ok(report) => {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&report).unwrap_or_default()
                        );
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("ERROR: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
        }
        "inspect" => {
            let Some(path_str) = args.get(2) else {
                eprintln!("Usage: yu-jepa-train inspect <FILE.safetensors>");
                return ExitCode::FAILURE;
            };
            match load_safetensors(&PathBuf::from(path_str)) {
                Ok((model, meta)) => {
                    let info = serde_json::json!({
                        "config": model.cfg,
                        "param_count": model.param_count(),
                        "metadata": meta,
                    });
                    println!("{}", serde_json::to_string_pretty(&info).unwrap_or_default());
                    ExitCode::SUCCESS
                }
                Err(err) => {
                    eprintln!("ERROR: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        "eval" => {
            let Some(path_str) = args.get(2) else {
                eprintln!("Usage: yu-jepa-train eval <FILE.safetensors> [--trajectories DIR]");
                return ExitCode::FAILURE;
            };
            let traj_dir = arg_val(&args, "--trajectories")
                .map(PathBuf::from)
                .unwrap_or_else(default_trajectories_dir);
            let threshold = arg_val(&args, "--threshold")
                .and_then(|s| s.parse::<f32>().ok())
                .unwrap_or(0.35);
            let rt = match JepaRuntime::load(&PathBuf::from(path_str), threshold) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("ERROR: {err}");
                    return ExitCode::FAILURE;
                }
            };
            let (samples, skipped) =
                load_real_trajectories(&traj_dir, rt.model.cfg.embed_dim, 1280.0, 720.0, true);
            if samples.len() < 2 {
                eprintln!("ERROR: need >=2 real GUI samples in {}", traj_dir.display());
                return ExitCode::FAILURE;
            }
            let mut normal_sum = 0.0f32;
            let mut anom_sum = 0.0f32;
            let mut ms_sum = 0.0f32;
            let mut flagged = 0usize;
            for (i, s) in samples.iter().enumerate() {
                let sc = rt.compute_surprise(&s.z_pre, &s.action, &s.z_post, 1280.0, 720.0);
                normal_sum += sc.surprise;
                ms_sum += sc.elapsed_ms;
                if sc.anomalous {
                    flagged += 1;
                }
                let rolled = &samples[(i + 1) % samples.len()];
                let sc_a = rt.compute_surprise(&s.z_pre, &s.action, &rolled.z_post, 1280.0, 720.0);
                anom_sum += sc_a.surprise;
            }
            let n = samples.len() as f64;
            let r4 = |v: f64| (v * 10_000.0).round() / 10_000.0;
            let r3 = |v: f64| (v * 1_000.0).round() / 1_000.0;
            let summary = serde_json::json!({
                "real_gui_samples": samples.len(),
                "filtered_non_gui": skipped,
                "threshold": r4(f64::from(threshold)),
                "flagged_anomalous": flagged,
                "mean_normal_surprise": r4(f64::from(normal_sum) / n),
                "mean_anomalous_surprise": r4(f64::from(anom_sum) / n),
                "separation_margin": r4(f64::from(anom_sum - normal_sum) / n),
                "mean_infer_ms": r3(f64::from(ms_sum) / n),
            });
            println!("{}", serde_json::to_string_pretty(&summary).unwrap_or_default());
            ExitCode::SUCCESS
        }
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            ExitCode::FAILURE
        }
    }
}
