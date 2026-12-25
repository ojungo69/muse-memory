//! In-process latency benchmark (`mboost bench`) over the configured corpus.

use std::time::Instant;

use serde::Serialize;

use crate::chunking;
use crate::config::AppConfig;
use crate::db;
use crate::doctor::{self, DoctorOptions};
use crate::error::{Error, Result};
use crate::lint::{self, LintOptions};
use crate::retrieve::{self, GetOptions};
use crate::search::{self, SearchOptions};

pub struct BenchOptions<'a> {
    pub cfg: &'a AppConfig,
    pub iterations: usize,
    pub hybrid: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchCase {
    pub name: String,
    pub iterations: usize,
    pub skipped: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p50_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p95_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub root: String,
    pub corpus_files: usize,
    pub iterations: usize,
    pub hybrid: bool,
    pub cases: Vec<BenchCase>,
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn percentile(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((pct / 100.0) * sorted.len() as f64).ceil() as usize;
    let clamped = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted[clamped]
}

fn skipped_case(name: &str, note: impl Into<String>) -> BenchCase {
    BenchCase {
        name: name.into(),
        iterations: 0,
        skipped: true,
        note: Some(note.into()),
        p50_ms: None,
        p95_ms: None,
        mean_ms: None,
        min_ms: None,
        max_ms: None,
    }
}

fn measure_case<F>(name: &str, iterations: usize, mut f: F) -> BenchCase
where
    F: FnMut() -> Result<()>,
{
    // 1 warmup iteration before timing.
    if let Err(e) = f() {
        return skipped_case(name, format!("skipped ({e})"));
    }
    let mut samples: Vec<f64> = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        if let Err(e) = f() {
            return skipped_case(name, format!("skipped ({e})"));
        }
        samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(f64::total_cmp);
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    BenchCase {
        name: name.into(),
        iterations,
        skipped: false,
        note: None,
        p50_ms: Some(round3(percentile(&samples, 50.0))),
        p95_ms: Some(round3(percentile(&samples, 95.0))),
        mean_ms: Some(round3(mean)),
        min_ms: Some(round3(samples[0])),
        max_ms: Some(round3(*samples.last().unwrap_or(&0.0))),
    }
}

fn pick_sample_query(files: &[std::path::PathBuf]) -> String {
    for p in files {
        if let Ok(lines) = chunking::read_note_lines(p) {
            for line in lines {
                for tok in line.split_whitespace() {
                    let cleaned = tok.trim_matches(|c: char| !c.is_alphanumeric());
                    if cleaned.chars().count() >= 3 {
                        return cleaned.to_string();
                    }
                }
            }
        }
    }
    "memory".into()
}

/// Run in-process warmup + timed iterations over the configured corpus.
pub fn run_bench(opts: &BenchOptions) -> Result<BenchReport> {
    if opts.iterations == 0 {
        return Err(Error::invalid("--iterations must be >= 1"));
    }
    let cfg = opts.cfg;
    let files = chunking::target_files(cfg);
    let sample_query = pick_sample_query(&files);
    let db_path = cfg.db_path();
    let mut cases: Vec<BenchCase> = Vec::new();

    // 1. search_fts_only
    if !db_path.is_file() {
        cases.push(skipped_case(
            "search_fts_only",
            "index.db not built (run `mboost index` first)",
        ));
    } else {
        match db::open_db(&db_path, false) {
            Ok(conn) => {
                db::defer_checkpoints(&conn);
                let sopts = SearchOptions {
                    fts_only: true,
                    ..Default::default()
                };
                cases.push(measure_case("search_fts_only", opts.iterations, || {
                    search::hybrid_search(&conn, &sample_query, &sopts, cfg, None)?;
                    Ok(())
                }));
            }
            Err(e) => cases.push(skipped_case(
                "search_fts_only",
                format!("failed to open index: {e}"),
            )),
        }
    }

    // 2. search_hybrid (optional)
    if opts.hybrid {
        if !db_path.is_file() {
            cases.push(skipped_case(
                "search_hybrid",
                "index.db not built (run `mboost index` first)",
            ));
        } else {
            match db::open_db(&db_path, false) {
                Ok(conn) => {
                    db::defer_checkpoints(&conn);
                    let sopts = SearchOptions {
                        fts_only: false,
                        ..Default::default()
                    };
                    cases.push(measure_case("search_hybrid", opts.iterations, || {
                        search::hybrid_search(&conn, &sample_query, &sopts, cfg, None)?;
                        Ok(())
                    }));
                }
                Err(e) => cases.push(skipped_case(
                    "search_hybrid",
                    format!("failed to open index: {e}"),
                )),
            }
        }
    }

    // 3. lint
    let ack_file = cfg.lint_ack_file();
    cases.push(measure_case("lint", opts.iterations, || {
        lint::collect_lint(&LintOptions {
            cfg: Some(cfg),
            ack_file: Some(&ack_file),
            ..Default::default()
        })?;
        Ok(())
    }));

    // 4. doctor
    let dopts = DoctorOptions::default();
    cases.push(measure_case("doctor", opts.iterations, || {
        doctor::run_doctor(cfg, &dopts)?;
        Ok(())
    }));

    // 5. get_section
    if let Some(first) = files.first() {
        let rel = chunking::rel_display(first, Some(&cfg.root));
        let gopts = GetOptions {
            start_line: Some(1),
            section: true,
            ..Default::default()
        };
        cases.push(measure_case("get_section", opts.iterations, || {
            retrieve::get_memory(&rel, cfg, &gopts)?;
            Ok(())
        }));
    } else {
        cases.push(skipped_case("get_section", "no corpus files found"));
    }

    // 6. status
    cases.push(measure_case("status", opts.iterations, || {
        lint::collect_status(cfg, false, None)?;
        Ok(())
    }));

    Ok(BenchReport {
        root: cfg.root.to_string_lossy().into_owned(),
        corpus_files: files.len(),
        iterations: opts.iterations,
        hybrid: opts.hybrid,
        cases,
    })
}

pub fn render_bench_json(report: &BenchReport) -> String {
    serde_json::to_string_pretty(report).unwrap_or_else(|_| "{}".into())
}

pub fn render_bench_table(report: &BenchReport) -> String {
    let mut out = vec![
        format!(
            "# muse-memory bench (root={}, files={}, iterations={}, warmup=1)",
            report.root, report.corpus_files, report.iterations
        ),
        String::new(),
        format!(
            "{:<18} {:>9} {:>9} {:>9} {:>9} {:>9}  {}",
            "benchmark", "p50 ms", "p95 ms", "mean ms", "min ms", "max ms", "note"
        ),
        "-".repeat(76),
    ];
    for c in &report.cases {
        if c.skipped {
            out.push(format!(
                "{:<18} {:>9} {:>9} {:>9} {:>9} {:>9}  {}",
                c.name,
                "-",
                "-",
                "-",
                "-",
                "-",
                c.note.as_deref().unwrap_or("skipped")
            ));
        } else {
            out.push(format!(
                "{:<18} {:>9.3} {:>9.3} {:>9.3} {:>9.3} {:>9.3}",
                c.name,
                c.p50_ms.unwrap_or(0.0),
                c.p95_ms.unwrap_or(0.0),
                c.mean_ms.unwrap_or(0.0),
                c.min_ms.unwrap_or(0.0),
                c.max_ms.unwrap_or(0.0),
            ));
        }
    }
    format!("{}\n", out.join("\n"))
}
