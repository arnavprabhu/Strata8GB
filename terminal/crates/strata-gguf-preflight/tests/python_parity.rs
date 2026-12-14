//! Parity tests between the compiled `strata-gguf-preflight` binary and Python's
//! `strata_control.gguf_preflight.inspect_metadata`.
//!
//! Dynamically loads all supported GGML types and their block geometry from
//! `terminal/tools/gguf_reader.py` using only the Python standard library so future
//! drift between Rust and Python fails `cargo test`.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

const BIN_PATH: &str = env!("CARGO_BIN_EXE_strata-gguf-preflight");

fn terminal_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn find_python() -> &'static str {
    #[cfg(windows)]
    let candidates = ["python", "python3"];
    #[cfg(not(windows))]
    let candidates = ["python3", "python"];

    for cand in candidates {
        if Command::new(cand)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            return cand;
        }
    }
    panic!("no Python interpreter found on PATH (tried {:?})", candidates);
}

fn python_command(script: &str) -> Command {
    let mut cmd = Command::new(find_python());
    cmd.arg("-c")
        .arg(script)
        .env("PYTHONPATH", terminal_dir())
        .env("PYTHONIOENCODING", "utf-8")
        // Ensure Python runs its own pure-Python reader rather than invoking the native helper.
        .env_remove("STRATA_NATIVE_HELPERS");
    cmd
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("strata_gguf_parity_{label}_{pid}_{nanos}"));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write_shard(&self, name: &str, data: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        File::create(&p)
            .expect("create shard file")
            .write_all(data)
            .expect("write shard file");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn build_gguf(
    tensors: &[(&str, &[u64], u32, u64)],
    arch: Option<&str>,
    payload_len: usize,
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    let key_count = if arch.is_some() { 2u64 } else { 0u64 };
    buf.extend_from_slice(&key_count.to_le_bytes());
    if let Some(a) = arch {
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, a);

        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut buf, "a");
        push_str(&mut buf, "b");
    }
    for (name, dims, tid, off) in tensors {
        push_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&tid.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    let aligned = buf.len().div_ceil(32) * 32;
    buf.resize(aligned + payload_len, 0);
    buf
}

#[derive(Debug)]
struct GgmlTypeSpec {
    type_id: u32,
    type_name: String,
    block_elems: u64,
    block_bytes: u64,
}

fn load_python_ggml_specs() -> (Vec<GgmlTypeSpec>, Vec<u32>) {
    let script = r#"
from tools.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES
for tid, name in sorted(GGML_TYPES.items()):
    geom = BLOCK_GEOMETRY.get(name)
    if geom is not None:
        print(f"SUPPORTED\t{tid}\t{name}\t{geom[0]}\t{geom[1]}")
    else:
        print(f"UNSUPPORTED\t{tid}\t{name}")
"#;
    let out = python_command(script)
        .output()
        .expect("run python to inspect tools.gguf_reader");
    assert!(
        out.status.success(),
        "python gguf_reader query failed:\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf-8 stdout");
    let mut supported = Vec::new();
    let mut unsupported = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        match parts.as_slice() {
            ["SUPPORTED", tid, name, elems, bytes] => supported.push(GgmlTypeSpec {
                type_id: tid.parse().expect("parse type_id"),
                type_name: (*name).to_string(),
                block_elems: elems.parse().expect("parse block_elems"),
                block_bytes: bytes.parse().expect("parse block_bytes"),
            }),
            ["UNSUPPORTED", tid, _name] => {
                unsupported.push(tid.parse().expect("parse unsupported type_id"));
            }
            other => panic!("unexpected line from gguf_reader query: {other:?}"),
        }
    }
    (supported, unsupported)
}

fn run_rust_preflight(path: &Path) -> String {
    let out = Command::new(BIN_PATH)
        .args(["--strata-protocol", "1", "inspect"])
        .arg(path)
        .output()
        .expect("run strata-gguf-preflight binary");
    assert!(
        out.status.success(),
        "strata-gguf-preflight exited with {:?} for {:?}\nstderr: {}",
        out.status.code(),
        path,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("utf-8 stdout from rust binary")
        .trim()
        .to_string()
}

fn run_python_preflight_batch(paths: &[PathBuf]) -> Vec<String> {
    let script = r#"
import json
import sys
from pathlib import Path
from strata_control.gguf_preflight import inspect_metadata
from strata_control.profiles import ProfileError

for raw in sys.stdin:
    p = raw.rstrip("\r\n")
    if not p:
        continue
    try:
        res = inspect_metadata(Path(p))
        envelope = {"protocol": 1, "ok": True, "result": res}
    except ProfileError as exc:
        code = exc.exit_code if exc.exit_code in (5, 6) else 5
        envelope = {"protocol": 1, "ok": False, "error": {"code": code, "message": str(exc)}}
    print(json.dumps(envelope, separators=(",", ":"), ensure_ascii=False))
"#;
    let mut child = python_command(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python preflight batch");
    {
        let stdin = child.stdin.as_mut().expect("child stdin");
        for p in paths {
            writeln!(stdin, "{}", p.to_str().expect("utf-8 temp path")).expect("write path");
        }
    }
    let out = child.wait_with_output().expect("wait for python batch");
    assert!(
        out.status.success(),
        "python preflight batch failed:\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf-8 python stdout");
    let lines: Vec<String> = stdout.lines().map(|l| l.to_string()).collect();
    assert_eq!(
        lines.len(),
        paths.len(),
        "python preflight batch returned {} lines for {} paths",
        lines.len(),
        paths.len()
    );
    lines
}

#[test]
fn parity_all_supported_ggml_types() {
    let (supported, _unsupported) = load_python_ggml_specs();
    assert!(
        supported.len() >= 40,
        "expected at least 40 supported GGML types in tools/gguf_reader.py, got {}",
        supported.len()
    );
    assert!(
        supported
            .iter()
            .any(|s| s.type_id == 43 && s.type_name == "F8_E4M3" && s.block_elems == 1 && s.block_bytes == 1),
        "expected type 43 (F8_E4M3, 1, 1) in tools/gguf_reader.py"
    );

    let dir = TempDir::new("supported");
    let mut cases: Vec<(String, PathBuf)> = Vec::new();

    for spec in &supported {
        // 1. Single-tensor shard
        let single_data = build_gguf(
            &[("blk.0.weight", &[spec.block_elems], spec.type_id, 0)],
            Some("qwen3next"),
            spec.block_bytes as usize,
        );
        let single_path = dir.write_shard(&format!("single_{}.gguf", spec.type_id), &single_data);
        cases.push((
            format!("single type {} ({})", spec.type_id, spec.type_name),
            single_path,
        ));

        // 2. Multi-tensor shard with both regular and expert tensors
        let off2 = spec.block_bytes.div_ceil(32) * 32;
        let total_payload = (off2 + 2 * spec.block_bytes) as usize;
        let multi_data = build_gguf(
            &[
                ("blk.0.attn_q.weight", &[spec.block_elems], spec.type_id, 0),
                (
                    "blk.0.ffn_gate_exps.weight",
                    &[2, spec.block_elems],
                    spec.type_id,
                    off2,
                ),
            ],
            Some("qwen3next"),
            total_payload,
        );
        let multi_path = dir.write_shard(&format!("multi_{}.gguf", spec.type_id), &multi_data);
        cases.push((
            format!("multi type {} ({})", spec.type_id, spec.type_name),
            multi_path,
        ));
    }

    let paths: Vec<PathBuf> = cases.iter().map(|(_, p)| p.clone()).collect();
    let py_results = run_python_preflight_batch(&paths);

    for ((label, path), py_json) in cases.iter().zip(py_results.iter()) {
        let rust_json = run_rust_preflight(path);
        assert!(
            rust_json.contains("\"ok\":true"),
            "Rust rejected valid shard for {label}: {rust_json}"
        );
        assert_eq!(
            rust_json, *py_json,
            "Rust/Python mismatch for {label}:\n  rust:   {rust_json}\n  python: {py_json}"
        );
    }
}

#[test]
fn parity_rejections() {
    let (_supported, mut unsupported_ids) = load_python_ggml_specs();
    // Also include unknown type IDs not present in GGML_TYPES at all.
    unsupported_ids.extend([44u32, 100, 999]);

    let dir = TempDir::new("rejections");
    let mut cases: Vec<(String, PathBuf)> = Vec::new();

    for tid in unsupported_ids {
        let data = build_gguf(&[("blk.0.weight", &[256], tid, 0)], None, 512);
        let path = dir.write_shard(&format!("unsupported_{tid}.gguf"), &data);
        cases.push((format!("unsupported type_id {tid}"), path));
    }

    // Non-divisible block shape (Q4_0 has block_elems=32, Q2_0 has block_elems=64)
    let bad_shape_q4 = build_gguf(&[("blk.0.weight", &[17], 2, 0)], None, 64);
    cases.push((
        "non-divisible Q4_0 shape".to_string(),
        dir.write_shard("bad_shape_q4.gguf", &bad_shape_q4),
    ));
    let bad_shape_q2 = build_gguf(&[("blk.0.weight", &[32], 42, 0)], None, 64);
    cases.push((
        "non-divisible Q2_0 shape".to_string(),
        dir.write_shard("bad_shape_q2.gguf", &bad_shape_q2),
    ));

    // Unaligned offset
    let unaligned = build_gguf(&[("blk.0.weight", &[16], 43, 8)], None, 64);
    cases.push((
        "unaligned offset".to_string(),
        dir.write_shard("unaligned.gguf", &unaligned),
    ));

    // Overlapping tensor ranges
    let overlap = build_gguf(&[("a", &[64], 43, 0), ("b", &[32], 43, 32)], None, 128);
    cases.push((
        "overlapping tensor ranges".to_string(),
        dir.write_shard("overlap.gguf", &overlap),
    ));

    // Truncated payload
    let truncated = build_gguf(&[("a", &[64], 43, 0)], None, 32);
    cases.push((
        "truncated payload".to_string(),
        dir.write_shard("truncated.gguf", &truncated),
    ));

    // Single-tensor trailing bytes (>= 64 bytes)
    let trailing = build_gguf(&[("a", &[16], 43, 0)], None, 16 + 64);
    cases.push((
        "single-tensor trailing bytes".to_string(),
        dir.write_shard("trailing.gguf", &trailing),
    ));

    let paths: Vec<PathBuf> = cases.iter().map(|(_, p)| p.clone()).collect();
    let py_results = run_python_preflight_batch(&paths);

    for ((label, path), py_json) in cases.iter().zip(py_results.iter()) {
        let rust_json = run_rust_preflight(path);
        assert!(
            rust_json.contains("\"ok\":false"),
            "Rust unexpectedly accepted invalid shard for {label}: {rust_json}"
        );
        assert_eq!(
            rust_json, *py_json,
            "Rust/Python rejection mismatch for {label}:\n  rust:   {rust_json}\n  python: {py_json}"
        );
    }
}
