// Test-drive TelegramMessenger/TinyASR on real FLEURS audio, file mode (full-context second pass).
// Usage: tinyasr-test <model.tzf> <vad.onnx> <tinypar.tpar|-> <lang> <audio.f32>...
use std::time::Instant;
use tinyasr::{Models, Transcription};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: {} <model.tzf> <vad.onnx> <tinypar.tpar|-> <lang> <audio.f32>...", args[0]);
        std::process::exit(2);
    }
    let (model, vad, para, lang) = (&args[1], &args[2], &args[3], &args[4].to_lowercase());
    let wavs = &args[5..];

    let t0 = Instant::now();
    let mut m = Models::load_file(model, vad).expect("load models");
    if para != "-" {
        m.set_para_file(Some(std::path::Path::new(para))).expect("load tinypar");
    }
    m.set_threads(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8));
    eprintln!("loaded in {:?}, langs: {:?}, chunk: {} ms", t0.elapsed(), m.langs(), m.chunk_ms());

    let chunk = m.chunk_ms() as usize * 16; // samples per 16 kHz chunk
    for path in wavs {
        let pcm: Vec<f32> = std::fs::read(path)
            .expect("read audio")
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let dur = pcm.len() as f64 / 16000.0;

        let t = Instant::now();
        let mut tr = Transcription::new(&m, &lang, 0).expect("new transcription");
        let mut text = String::new();
        let mut words_total = 0;
        let mut take = |words: &[tinyasr::Word], text: &mut String, total: &mut usize| {
            *total += words.len();
            text.push_str(&as_text(words));
            text.push(' ');
        };
        for piece in pcm.chunks(chunk.max(1)) {
            tr.push(piece);
            for words in (&mut tr) {
                take(&words, &mut text, &mut words_total);
            }
        }
        tr.finish();
        for words in &mut tr {
            take(&words, &mut text, &mut words_total);
        }
        let wall = t.elapsed().as_secs_f64();
        println!("=== {} ({:.2}s audio)", path, dur);
        println!("HYP: {}", text.trim());
        println!("stats: {:.3}s decode, RTF {:.3} ({:.1}x realtime), {} words", wall, wall / dur, 1.0 / (wall / dur), words_total);
    }
}

fn as_text(words: &[tinyasr::Word]) -> String {
    let mut s = String::new();
    for w in words {
        if !w.join && !s.is_empty() {
            s.push(' ');
        }
        s.push_str(&w.text);
    }
    s
}

fn print_words(words: &[tinyasr::Word]) {
    println!("piece: {}", as_text(words));
}
