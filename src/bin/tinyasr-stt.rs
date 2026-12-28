// STT command-provider bridge for Hermes Agent: audio file in (any container ffmpeg
// reads), plain-text transcript out. Language: explicit ru/en/uk/... or "auto" via
// tinylid (78-language spoken LID bundled with tinyasr).
//
// Usage:
//   tinyasr-stt --input <file> --output <file> [--lang auto|ru|en|uk]
//
// Model paths come from env vars (no hardcoded machine paths):
//   TINYASR_MODEL  - the .tzf recognizer (e.g. en-ru-uk.tzf)
//   TINYASR_VAD    - silero_vad.onnx (uncompressed)
//   TINYASR_LID    - tinylid.bin (uncompressed), needed only for --lang auto
use std::path::Path;
use std::process::{Command, Stdio};

fn env_path(name: &str) -> Result<String, String> {
    std::env::var(name).map_err(|_| format!("env var {name} is not set (see README: model download)"))
}

fn decode_16k_f32(input: &str) -> Result<Vec<f32>, String> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i", input, "-map", "a:0", "-f", "f32le", "-ar", "16000", "-ac", "1", "pipe:1"])
        .stderr(Stdio::inherit())
        .stdout(Stdio::piped())
        .output()
        .map_err(|e| format!("ffmpeg spawn failed: {e}"))?;
    if !out.status.success() {
        return Err(format!("ffmpeg exited with {}", out.status));
    }
    let pcm: Vec<f32> = out
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    if pcm.is_empty() {
        return Err("ffmpeg produced no audio".into());
    }
    Ok(pcm)
}

fn main() {
    let mut input = String::new();
    let mut output = String::new();
    let mut lang = "auto".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--input" => input = args.next().unwrap_or_default(),
            "--output" => output = args.next().unwrap_or_default(),
            "--lang" => lang = args.next().unwrap_or_else(|| "auto".into()).to_lowercase(),
            other => {
                eprintln!("unknown arg: {other}");
                eprintln!("usage: tinyasr-stt --input <file> --output <file> [--lang auto|ru|en|uk]");
                std::process::exit(2);
            }
        }
    }
    if input.is_empty() || output.is_empty() {
        eprintln!("usage: tinyasr-stt --input <file> --output <file> [--lang auto|ru|en|uk]");
        std::process::exit(2);
    }

    let model = env_path("TINYASR_MODEL").unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) });
    let vad = env_path("TINYASR_VAD").unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) });

    let pcm = match decode_16k_f32(&input) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("decode error: {e}");
            std::process::exit(1);
        }
    };

    let mut m = tinyasr::Models::load_file(&model, &vad).expect("load tinyasr models");
    m.set_threads(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8));
    let codes: Vec<String> = m.langs().iter().map(|s| s.to_lowercase()).collect();

    // Language: explicit code if the model has it, else tinylid over the model's languages.
    let use_lang = if codes.iter().any(|c| *c == lang) {
        eprintln!("lang: {lang} (explicit)");
        lang.clone()
    } else {
        let lid_path = env_path("TINYASR_LID").unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) });
        match detect_lang(Path::new(&lid_path), Path::new(&vad), &pcm, &codes) {
            Ok((l, p)) => {
                eprintln!("lang: {l} (tinylid, p={p:.2})");
                l
            }
            Err(e) => {
                eprintln!("lang detect failed ({e}), falling back to the model's first language");
                codes.first().cloned().unwrap_or_else(|| "en".into())
            }
        }
    };

    let t = std::time::Instant::now();
    let mut tr = tinyasr::Transcription::new(&m, &use_lang, 0).expect("transcription");
    let chunk = m.chunk_ms() as usize * 16;
    for piece in pcm.chunks(chunk) {
        tr.push(piece);
    }
    tr.finish();
    let mut text = String::new();
    for words in &mut tr {
        for w in &words {
            if !w.join && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&w.text);
        }
        text.push(' ');
    }
    let text = text.trim().to_string();
    eprintln!("decoded {:.2}s audio in {:?}", pcm.len() as f64 / 16000.0, t.elapsed());
    if output == "-" {
        println!("{text}");
    } else {
        std::fs::write(&output, &text).expect("write transcript");
    }
}

fn detect_lang(lid_path: &Path, vad_path: &Path, pcm: &[f32], candidates: &[String]) -> Result<(String, f32), String> {
    let mut m = tinyasr::lid::Model::from_file(lid_path).map_err(|e| e.to_string())?;
    let vad = std::fs::read(vad_path).map_err(|e| e.to_string())?;
    m.set_vad(&vad).map_err(|e| e.to_string())?;
    let refs: Vec<&str> = candidates.iter().map(|s| s.as_str()).collect();
    m.detect(pcm, &refs).ok_or_else(|| "no speech detected".to_string())
}
