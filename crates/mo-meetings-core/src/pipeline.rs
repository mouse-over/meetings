//! The whole pipeline: decode → diarize → chunk → ASR per chunk → assign speakers → cues.
//!
//! Each step is a public function ([`diarize`], [`speech_chunks`], [`transcribe_chunks`], [`assemble`]);
//! [`run`] chains them with the bundled backends.

use crate::asr::whisper::{WhisperAsr, WhisperParams};
use crate::asr::{Asr, AsrOptions};
use crate::assembly::{self, CueRules};
use crate::audio::{self, Decoder};
use crate::chunk::{self, ChunkRules};
use crate::diarize::sherpa::{SherpaDiarizer, SherpaParams};
use crate::diarize::{Diarization, DiarizeOptions, Diarizer};
use crate::{Chunk, Cue, Result, SAMPLE_RATE, Turn, Word, models};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Load,
    Decode,
    Diarize,
    Transcribe,
    Assemble,
}

#[derive(Clone, Debug)]
pub enum Progress {
    Started(Stage),
    /// ASR progress in chunks and audio seconds.
    Chunk {
        done: usize,
        total: usize,
        audio_done: f64,
        audio_total: f64,
    },
    Finished(Stage, f64),
    /// Something the user should know about the run that does not stop it (e.g. a prompt that is too long).
    Warning(String),
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Registry id of the whisper model (see [`models::MODELS`]).
    pub asr_model: String,
    pub asr: AsrOptions,
    pub num_speakers: Option<usize>,
    /// Threads for diarization (ONNX Runtime, CPU) and whisper's CPU parts.
    pub threads: usize,
    pub cue_rules: CueRules,
    pub chunk_rules: ChunkRules,
    /// Name of the settings profile the options came from (for metadata).
    pub profile: Option<String>,
    /// That profile as resolved (set by [`crate::profile::Resolved::apply`]); project files keep it with the run.
    pub profile_snapshot: Option<crate::profile::Resolved>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            asr_model: "whisper-large-v3-turbo".into(),
            asr: AsrOptions::default(),
            num_speakers: None,
            threads: 4,
            cue_rules: CueRules::default(),
            chunk_rules: ChunkRules::default(),
            profile: None,
            profile_snapshot: None,
        }
    }
}

impl Config {
    /// The settings that change a run's result (not `threads` or `profile`), as JSON: stored with a run in a
    /// project file and compared to decide whether an interrupted run can be resumed.
    pub fn settings_json(&self) -> serde_json::Value {
        let c = &self.chunk_rules;
        let q = &self.cue_rules;
        serde_json::json!({
            "model": self.asr_model,
            "language": self.asr.language,
            "prompt": self.asr.prompt,
            "num_speakers": self.num_speakers,
            "chunks": {"max_len": c.max_len, "max_gap": c.max_gap, "pad": c.pad, "search": c.search},
            "cues": {"max_pause": q.max_pause, "max_duration": q.max_duration,
                     "sentence_min_duration": q.sentence_min_duration},
        })
    }

    /// The configuration [`Config::settings_json`] was written from (default `threads`, no profile); `None` when
    /// a value is missing or has another type.
    pub fn from_settings_json(v: &serde_json::Value) -> Option<Config> {
        let text = |v: &serde_json::Value| match v {
            serde_json::Value::Null => Some(None),
            v => v.as_str().map(|s| Some(s.to_string())),
        };
        let (c, q) = (v.get("chunks")?, v.get("cues")?);
        let num = |v: &serde_json::Value, key: &str| v.get(key)?.as_f64();
        Some(Config {
            asr_model: v.get("model")?.as_str()?.to_string(),
            asr: AsrOptions { language: text(v.get("language")?)?, prompt: text(v.get("prompt")?)? },
            num_speakers: match v.get("num_speakers")? {
                serde_json::Value::Null => None,
                n => Some(n.as_u64()? as usize),
            },
            chunk_rules: ChunkRules {
                max_len: num(c, "max_len")?,
                max_gap: num(c, "max_gap")?,
                pad: num(c, "pad")?,
                search: num(c, "search")?,
            },
            cue_rules: CueRules {
                max_pause: num(q, "max_pause")?,
                max_duration: num(q, "max_duration")?,
                sentence_min_duration: num(q, "sentence_min_duration")?,
            },
            ..Config::default()
        })
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Timings {
    pub load_s: f64,
    pub decode_s: f64,
    pub diarize_s: f64,
    pub asr_s: f64,
    pub assemble_s: f64,
    pub total_s: f64,
}

/// Metadata written next to the VTT (`--json`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metadata {
    pub tool: String,
    pub input: String,
    pub audio_duration_s: f64,
    pub decoder: Option<Decoder>,
    pub model: String,
    /// Settings profile the options came from.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    pub language: Option<String>,
    pub prompt: bool,
    pub num_speakers: usize,
    pub num_speakers_estimated: bool,
    pub num_speakers_hint: Option<usize>,
    pub diarization: serde_json::Value,
    pub chunks: usize,
    pub words: usize,
    pub cues: usize,
    pub timings: Timings,
}

pub struct Transcript {
    pub cues: Vec<Cue>,
    pub words: Vec<Word>,
    /// Non-overlapping turns used for word assignment.
    pub turns: Vec<Turn>,
    pub chunks: Vec<Chunk>,
    /// Language whisper used for each chunk (detected per chunk with auto-detection), parallel to `chunks`.
    pub chunk_languages: Vec<Option<String>>,
    pub diarization: Diarization,
    pub meta: Metadata,
}

// The steps below can be called one by one (e.g. to store intermediate data or re-transcribe some chunks
// with other options); [`transcribe_audio`] and [`run`] chain them.

/// Step 1: speaker turns of the whole recording (16 kHz mono).
pub fn diarize(audio: &[f32], diarizer: &mut dyn Diarizer, num_speakers: Option<usize>) -> Result<Diarization> {
    diarizer.diarize(audio, &DiarizeOptions { num_speakers })
}

/// Step 2: spans of speech sent to the ASR in one call each (see [`chunk::speech_chunks`]).
pub fn speech_chunks(turns: &[Turn], audio: &[f32], rules: &ChunkRules) -> Vec<Chunk> {
    chunk::speech_chunks(turns, audio, rules)
}

/// The words of one transcribed chunk.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ChunkResult {
    /// Position of the chunk in the slice given to [`transcribe_chunks`].
    pub index: usize,
    pub chunk: Chunk,
    /// Words with absolute times, ending inside the chunk; no speakers yet.
    pub words: Vec<Word>,
    /// Language the ASR used: the requested one, or the one it detected with auto-detection.
    pub language: Option<String>,
}

/// Step 3: transcribes `chunks` (all of a recording, or any subset) with `opts`. The loaded model is reused,
/// so the same `asr` can transcribe other chunks with other options afterwards. `sink` gets each chunk's
/// words as soon as the chunk is done (e.g. to store them) and stops the run when it returns an error;
/// `cancel` is checked before every chunk and stops with [`crate::Error::Cancelled`].
pub fn transcribe_chunks(
    audio: &[f32],
    chunks: &[Chunk],
    asr: &mut dyn Asr,
    opts: &AsrOptions,
    sink: &mut dyn FnMut(&ChunkResult) -> Result<()>,
    cancel: &AtomicBool,
) -> Result<Vec<ChunkResult>> {
    let mut out = Vec::with_capacity(chunks.len());
    for (index, c) in chunks.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(crate::Error::Cancelled);
        }
        let a = ((c.start * SAMPLE_RATE as f64) as usize).min(audio.len());
        let b = ((c.end * SAMPLE_RATE as f64) as usize).min(audio.len()).max(a);
        let rec = asr.transcribe(&audio[a..b], opts)?;
        let words = rec
            .words
            .into_iter()
            .map(|mut w| {
                w.start += c.start;
                w.end = (w.end + c.start).min(c.end.max(w.start));
                w
            })
            .collect();
        let r = ChunkResult { index, chunk: *c, words, language: rec.language };
        sink(&r)?;
        out.push(r);
    }
    Ok(out)
}

/// Words with speakers, the turns they were assigned from, and the cues built from them.
#[derive(Clone, Debug, PartialEq)]
pub struct Assembled {
    /// Sorted by start time, each with a speaker.
    pub words: Vec<Word>,
    /// Non-overlapping turns (see [`assembly::exclusive_turns`]).
    pub turns: Vec<Turn>,
    pub cues: Vec<Cue>,
}

/// Step 4: assigns speakers from the diarization `turns` (may overlap) to `words` and builds the cues. Cheap,
/// so it can be re-run after the turns or words change.
pub fn assemble(mut words: Vec<Word>, turns: &[Turn], rules: &CueRules) -> Assembled {
    words.sort_by(|x, y| x.start.total_cmp(&y.start));
    let turns = assembly::exclusive_turns(turns);
    assembly::assign_speakers(&mut words, &turns);
    let cues = assembly::build_cues(&words, rules);
    Assembled { words, turns, cues }
}

/// Work already done by an earlier run with the same settings that was interrupted (see [`transcribe_audio_with`]).
#[derive(Clone, Debug, Default)]
pub struct Resume {
    /// Diarization and the chunks built from it; with `None` both are computed.
    pub prepared: Option<(Diarization, Vec<Chunk>)>,
    /// Chunks already transcribed, `index` into the chunks of `prepared`; only these are not transcribed again.
    pub done: Vec<ChunkResult>,
}

/// Receives a run's intermediate data as soon as it exists, e.g. to save it so an interrupted run can be resumed.
/// An error stops the run.
pub trait RunStore {
    /// The diarization and the chunks (not called when they come from [`Resume::prepared`]).
    fn prepared(&mut self, diarization: &Diarization, chunks: &[Chunk]) -> Result<()>;
    /// One transcribed chunk; `result.index` is its position in the run's chunks.
    fn chunk_done(&mut self, result: &ChunkResult) -> Result<()>;
    /// The recording's decoded audio (16 kHz mono) kept from an earlier run; with `None` it is decoded.
    fn cached_audio(&mut self) -> Option<(Vec<f32>, Decoder)> {
        None
    }
    /// The audio just decoded, to keep for later runs. An error only becomes a [`Progress::Warning`].
    fn decoded(&mut self, _audio: &[f32], _decoder: Decoder) -> Result<()> {
        Ok(())
    }
}

/// A [`RunStore`] that keeps nothing.
pub struct NoStore;

impl RunStore for NoStore {
    fn prepared(&mut self, _: &Diarization, _: &[Chunk]) -> Result<()> {
        Ok(())
    }
    fn chunk_done(&mut self, _: &ChunkResult) -> Result<()> {
        Ok(())
    }
}

/// Backend-agnostic core: audio (16 kHz mono) → transcript. `meta.input`, `decoder` and load/decode
/// timings are left for the caller to fill. `cancel` is checked between the steps and between chunks.
pub fn transcribe_audio(
    audio: &[f32],
    diarizer: &mut dyn Diarizer,
    asr: &mut dyn Asr,
    cfg: &Config,
    progress: &mut dyn FnMut(Progress),
    cancel: &AtomicBool,
) -> Result<Transcript> {
    transcribe_audio_with(audio, diarizer, asr, cfg, Resume::default(), &mut NoStore, progress, cancel)
}

/// [`transcribe_audio`] that continues from `resume` (skipping the diarization and the chunks done there) and
/// hands the intermediate data to `store` as it is produced.
#[allow(clippy::too_many_arguments)]
pub fn transcribe_audio_with(
    audio: &[f32],
    diarizer: &mut dyn Diarizer,
    asr: &mut dyn Asr,
    cfg: &Config,
    resume: Resume,
    store: &mut dyn RunStore,
    progress: &mut dyn FnMut(Progress),
    cancel: &AtomicBool,
) -> Result<Transcript> {
    let mut timings = Timings::default();
    let check = || if cancel.load(Ordering::Relaxed) { Err(crate::Error::Cancelled) } else { Ok(()) };

    check()?;
    let (diarization, chunks) = match resume.prepared {
        Some(p) => p,
        None => {
            progress(Progress::Started(Stage::Diarize));
            let t = Instant::now();
            let diarization = diarize(audio, diarizer, cfg.num_speakers)?;
            timings.diarize_s = t.elapsed().as_secs_f64();
            progress(Progress::Finished(Stage::Diarize, timings.diarize_s));
            let chunks = speech_chunks(&diarization.turns, audio, &cfg.chunk_rules);
            store.prepared(&diarization, &chunks)?;
            (diarization, chunks)
        }
    };

    check()?;
    progress(Progress::Started(Stage::Transcribe));
    let t = Instant::now();
    let mut results: Vec<Option<ChunkResult>> = vec![None; chunks.len()];
    for r in resume.done {
        if r.index >= chunks.len() || r.chunk != chunks[r.index] {
            return Err(crate::Error::InvalidInput(format!(
                "resumed chunk {} does not match the run's chunks",
                r.index
            )));
        }
        let i = r.index;
        results[i] = Some(r);
    }
    let todo: Vec<usize> = (0..chunks.len()).filter(|&i| results[i].is_none()).collect();
    let todo_chunks: Vec<Chunk> = todo.iter().map(|&i| chunks[i]).collect();
    let audio_total: f64 = chunks.iter().map(|c| c.end - c.start).sum();
    let mut audio_done: f64 = results.iter().flatten().map(|r| r.chunk.end - r.chunk.start).sum();
    let mut done = chunks.len() - todo.len();
    let fresh = transcribe_chunks(
        audio,
        &todo_chunks,
        asr,
        &cfg.asr,
        &mut |r| {
            let r = ChunkResult { index: todo[r.index], ..r.clone() };
            store.chunk_done(&r)?;
            done += 1;
            audio_done += r.chunk.end - r.chunk.start;
            progress(Progress::Chunk { done, total: chunks.len(), audio_done, audio_total });
            Ok(())
        },
        cancel,
    )?;
    for r in fresh {
        let i = todo[r.index];
        results[i] = Some(ChunkResult { index: i, ..r });
    }
    timings.asr_s = t.elapsed().as_secs_f64();
    progress(Progress::Finished(Stage::Transcribe, timings.asr_s));

    check()?;
    progress(Progress::Started(Stage::Assemble));
    let t = Instant::now();
    let results: Vec<ChunkResult> = results.into_iter().flatten().collect();
    let chunk_languages = results.iter().map(|r| r.language.clone()).collect();
    let words = results.into_iter().flat_map(|r| r.words).collect();
    let Assembled { words, turns, cues } = assemble(words, &diarization.turns, &cfg.cue_rules);
    timings.assemble_s = t.elapsed().as_secs_f64();
    progress(Progress::Finished(Stage::Assemble, timings.assemble_s));

    let speakers_in_output = assembly::speaker_numbers(&words).len();
    let meta = Metadata {
        tool: format!("mo-meetings {}", env!("CARGO_PKG_VERSION")),
        input: String::new(),
        audio_duration_s: audio.len() as f64 / SAMPLE_RATE as f64,
        decoder: None,
        model: asr.model_name(),
        profile: cfg.profile.clone(),
        language: cfg.asr.language.clone(),
        prompt: cfg.asr.prompt.as_deref().is_some_and(|p| !p.trim().is_empty()),
        num_speakers: speakers_in_output,
        num_speakers_estimated: diarization.estimated,
        num_speakers_hint: cfg.num_speakers,
        diarization: {
            let mut v = serde_json::to_value(&diarization.report).unwrap_or_default();
            if let serde_json::Value::Object(m) = &mut v {
                for (k, t) in &diarization.timings {
                    m.insert(k.clone(), (*t).into());
                }
            }
            v
        },
        chunks: chunks.len(),
        words: words.len(),
        cues: cues.len(),
        timings,
    };
    Ok(Transcript { cues, words, turns, chunks, chunk_languages, diarization, meta })
}

fn sherpa_diarizer(cfg: &Config) -> Result<(SherpaDiarizer, SherpaParams)> {
    let seg_path = models::require("pyannote-segmentation-3.0")?;
    let emb_path = models::require("titanet-large")?;
    let mut sp = SherpaParams::new(seg_path, emb_path);
    sp.threads = cfg.threads;
    Ok((SherpaDiarizer::new(sp.clone())?, sp))
}

/// Diarization only (bundled sherpa-onnx backend): returns the diarization and the audio duration in seconds.
pub fn run_diarization(input: &Path, cfg: &Config) -> Result<(Diarization, f64)> {
    if !input.is_file() {
        return Err(crate::Error::InvalidInput(format!("input file not found: {}", input.display())));
    }
    let (mut diarizer, _) = sherpa_diarizer(cfg)?;
    let (audio, _) = audio::load(input)?;
    let d = diarizer.diarize(&audio, &DiarizeOptions { num_speakers: cfg.num_speakers })?;
    Ok((d, audio.len() as f64 / SAMPLE_RATE as f64))
}

/// The recording's audio from `store`, else decoded and offered to it.
fn load_audio(
    input: &Path,
    store: &mut dyn RunStore,
    progress: &mut dyn FnMut(Progress),
) -> Result<(Vec<f32>, Decoder)> {
    if let Some(cached) = store.cached_audio() {
        return Ok(cached);
    }
    let (audio, decoder) = audio::load(input)?;
    if audio.is_empty() {
        return Err(crate::Error::InvalidInput("input has no audio".into()));
    }
    if let Err(e) = store.decoded(&audio, decoder) {
        progress(Progress::Warning(format!("the decoded audio was not kept: {e}")));
    }
    Ok((audio, decoder))
}

/// Full pipeline with the bundled backends (sherpa-onnx diarization, whisper.cpp ASR) and models from the
/// user cache. Missing models are reported before any work is done.
pub fn run(input: &Path, cfg: &Config, progress: &mut dyn FnMut(Progress)) -> Result<Transcript> {
    run_cancellable(input, cfg, progress, &AtomicBool::new(false))
}

/// [`run`] that stops with [`crate::Error::Cancelled`] once `cancel` is set (checked between the steps and
/// between chunks, so a chunk in progress finishes first).
pub fn run_cancellable(
    input: &Path,
    cfg: &Config,
    progress: &mut dyn FnMut(Progress),
    cancel: &AtomicBool,
) -> Result<Transcript> {
    run_with(input, cfg, Resume::default(), &mut NoStore, progress, cancel)
}

/// [`run_cancellable`] that continues from `resume` and hands intermediate data to `store` (see
/// [`transcribe_audio_with`]).
pub fn run_with(
    input: &Path,
    cfg: &Config,
    resume: Resume,
    store: &mut dyn RunStore,
    progress: &mut dyn FnMut(Progress),
    cancel: &AtomicBool,
) -> Result<Transcript> {
    let start = Instant::now();
    if !input.is_file() {
        return Err(crate::Error::InvalidInput(format!("input file not found: {}", input.display())));
    }
    let asr_path = models::require(&cfg.asr_model)?;
    models::require("pyannote-segmentation-3.0")?;
    models::require("titanet-large")?;

    progress(Progress::Started(Stage::Load));
    let t = Instant::now();
    let (mut diarizer, sp) = sherpa_diarizer(cfg)?;
    let dtw = match cfg.asr_model.as_str() {
        "whisper-large-v3" => Some(whisper_rs::DtwModelPreset::LargeV3),
        "whisper-large-v3-turbo" => Some(whisper_rs::DtwModelPreset::LargeV3Turbo),
        _ => None,
    };
    let wp = WhisperParams { threads: cfg.threads, dtw, ..Default::default() };
    let mut asr = WhisperAsr::new(&asr_path, cfg.asr_model.clone(), wp)?;
    let load_s = t.elapsed().as_secs_f64();
    progress(Progress::Finished(Stage::Load, load_s));
    if let Some(p) = &cfg.asr.prompt
        && let Some(w) = asr.prompt_fit(p)?.warning()
    {
        progress(Progress::Warning(w));
    }

    progress(Progress::Started(Stage::Decode));
    let t = Instant::now();
    let (audio, decoder) = load_audio(input, store, progress)?;
    let decode_s = t.elapsed().as_secs_f64();
    progress(Progress::Finished(Stage::Decode, decode_s));

    let mut tr = transcribe_audio_with(&audio, &mut diarizer, &mut asr, cfg, resume, store, progress, cancel)?;
    tr.meta.input = input.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    tr.meta.decoder = Some(decoder);
    tr.meta.timings.load_s = load_s;
    tr.meta.timings.decode_s = decode_s;
    tr.meta.timings.total_s = start.elapsed().as_secs_f64();
    if let serde_json::Value::Object(map) = &mut tr.meta.diarization {
        map.insert(
            "params".into(),
            serde_json::json!({
                "segmentation": "pyannote-segmentation-3.0",
                "embedding": "titanet-large",
                "threshold": sp.threshold,
                "min_duration_on": sp.min_duration_on,
                "min_duration_off": sp.min_duration_off,
                "merge_min_share": sp.merge.min_share,
                "merge_similarity": sp.merge.similarity,
            }),
        );
    }
    Ok(tr)
}

/// JSON written by `diarize` (CLI and MCP): turns (may overlap) and exclusive turns as `[start, end, label]`
/// with labels `SPEAKER_NN`, plus the merge report and timings.
pub fn diarization_json(d: &Diarization, audio_duration_s: f64, total_s: f64) -> serde_json::Value {
    let label = |s: usize| format!("SPEAKER_{s:02}");
    let turns: Vec<_> = d.turns.iter().map(|t| serde_json::json!([t.start, t.end, label(t.speaker)])).collect();
    let excl: Vec<_> = assembly::exclusive_turns(&d.turns)
        .iter()
        .map(|t| serde_json::json!([t.start, t.end, label(t.speaker)]))
        .collect();
    let timings: serde_json::Map<String, serde_json::Value> =
        d.timings.iter().map(|(k, v)| (k.clone(), (*v).into())).collect();
    serde_json::json!({
        "audio_duration_s": audio_duration_s,
        "num_speakers": d.num_speakers,
        "num_speakers_estimated": d.estimated,
        "report": d.report,
        "timings": timings,
        "total_s": total_s,
        "turns": turns,
        "exclusive": excl,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asr::Recognized;
    use crate::diarize::merge::MergeReport;

    /// Recognizes one word per chunk: the chunk's length and the language it was asked for (or `xx`).
    #[derive(Default)]
    struct FakeAsr {
        calls: Vec<Option<String>>,
    }

    impl Asr for FakeAsr {
        fn transcribe(&mut self, audio: &[f32], opts: &AsrOptions) -> Result<Recognized> {
            self.calls.push(opts.language.clone());
            let lang = opts.language.clone().unwrap_or_else(|| "xx".into());
            let secs = audio.len() as f64 / SAMPLE_RATE as f64;
            let w = Word { prob: Some(0.5), ..Word::new(format!(" {lang}{secs:.0}"), 0.5, secs + 5.0) };
            Ok(Recognized { words: vec![w], language: Some(lang) })
        }
        fn model_name(&self) -> String {
            "fake".into()
        }
    }

    struct FakeDiarizer(Vec<Turn>);

    impl Diarizer for FakeDiarizer {
        fn diarize(&mut self, _: &[f32], _: &DiarizeOptions) -> Result<Diarization> {
            Ok(Diarization {
                turns: self.0.clone(),
                num_speakers: 2,
                estimated: true,
                report: MergeReport::default(),
                timings: vec![],
                embeddings: vec![],
            })
        }
    }

    fn audio(secs: f64) -> Vec<f32> {
        (0..(secs * SAMPLE_RATE as f64) as usize).map(|i| (i as f32 * 0.05).sin() * 0.3).collect()
    }

    #[test]
    fn transcribes_a_subset_of_chunks_with_its_own_options_and_streams_each_chunk() {
        let audio = audio(30.0);
        let chunks = [Chunk { start: 2.0, end: 6.0 }, Chunk { start: 20.0, end: 23.0 }];
        let mut asr = FakeAsr::default();
        let en = AsrOptions { language: Some("en".into()), prompt: None };
        let mut seen = Vec::new();
        let out = transcribe_chunks(
            &audio,
            &chunks,
            &mut asr,
            &en,
            &mut |r| {
                seen.push(r.clone());
                Ok(())
            },
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(seen, out);
        assert_eq!(out[1].index, 1);
        assert_eq!(out[1].language.as_deref(), Some("en"));
        // Absolute times, ending inside the chunk.
        assert_eq!((out[1].words[0].start, out[1].words[0].end), (20.5, 23.0));
        assert_eq!(out[1].words[0].text, " en3");

        // Same model, another chunk, other options.
        let auto = AsrOptions { language: None, prompt: None };
        let out =
            transcribe_chunks(&audio, &chunks[..1], &mut asr, &auto, &mut |_| Ok(()), &AtomicBool::new(false)).unwrap();
        assert_eq!(out[0].language.as_deref(), Some("xx"));
        assert_eq!(asr.calls, [Some("en".into()), Some("en".into()), None]);
    }

    #[test]
    fn settings_json_reads_back() {
        let mut cfg = Config {
            asr_model: "whisper-large-v3".into(),
            asr: AsrOptions { language: None, prompt: Some("Kubernetes\n backlog".into()) },
            num_speakers: Some(3),
            ..Config::default()
        };
        cfg.chunk_rules.max_len = 21.7;
        cfg.cue_rules.max_pause = 0.9999999999999999; // 1.0 without serde_json's float_roundtrip
        for c in [cfg, Config::default()] {
            let json = c.settings_json();
            let stored = serde_json::from_str(&json.to_string()).unwrap();
            assert_eq!(Config::from_settings_json(&stored).unwrap().settings_json(), json);
        }
        assert!(Config::from_settings_json(&serde_json::json!({"model": "x"})).is_none());
    }

    #[test]
    fn audio_comes_from_the_store_or_is_offered_to_it() {
        #[derive(Default)]
        struct Store {
            audio: Option<Vec<f32>>,
            fail: bool,
        }
        impl RunStore for Store {
            fn prepared(&mut self, _: &Diarization, _: &[Chunk]) -> Result<()> {
                Ok(())
            }
            fn chunk_done(&mut self, _: &ChunkResult) -> Result<()> {
                Ok(())
            }
            fn cached_audio(&mut self) -> Option<(Vec<f32>, Decoder)> {
                self.audio.clone().map(|a| (a, Decoder::Symphonia))
            }
            fn decoded(&mut self, audio: &[f32], _: Decoder) -> Result<()> {
                if self.fail {
                    return Err(crate::Error::Io(std::io::Error::other("disk full")));
                }
                self.audio = Some(audio.to_vec());
                Ok(())
            }
        }
        // A 16 kHz mono 16-bit WAV of 100 samples.
        let mut wav = b"RIFF\xec\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00".to_vec();
        wav.extend_from_slice(&16_000u32.to_le_bytes());
        wav.extend_from_slice(&32_000u32.to_le_bytes());
        wav.extend_from_slice(b"\x02\x00\x10\x00data\xc8\x00\x00\x00");
        wav.extend((0..100i16).flat_map(|i| (i * 100).to_le_bytes()));
        let path = std::env::temp_dir().join(format!("mo-meetings-load-audio-{}.wav", std::process::id()));
        std::fs::write(&path, wav).unwrap();

        let mut warnings = Vec::new();
        let mut progress = |p| {
            if let Progress::Warning(w) = p {
                warnings.push(w);
            }
        };
        let (decoded, _) = load_audio(&path, &mut Store { fail: true, ..Store::default() }, &mut progress).unwrap();
        let mut store = Store::default();
        assert_eq!(load_audio(&path, &mut store, &mut progress).unwrap().0, decoded);
        std::fs::remove_file(&path).unwrap();
        // From the store now: the recording is not read again.
        assert_eq!(load_audio(&path, &mut store, &mut progress).unwrap().0, decoded);
        assert_eq!(decoded.len(), 100);
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("disk full"), "{warnings:?}");
    }

    #[test]
    fn cancel_stops_before_the_next_chunk() {
        let audio = audio(30.0);
        let chunks =
            [Chunk { start: 0.0, end: 5.0 }, Chunk { start: 10.0, end: 15.0 }, Chunk { start: 20.0, end: 25.0 }];
        let cancel = AtomicBool::new(false);
        let mut asr = FakeAsr::default();
        let mut done = 0;
        let r = transcribe_chunks(
            &audio,
            &chunks,
            &mut asr,
            &AsrOptions::default(),
            &mut |_| {
                done += 1;
                cancel.store(true, Ordering::Relaxed);
                Ok(())
            },
            &cancel,
        );
        assert!(matches!(r, Err(crate::Error::Cancelled)), "{r:?}");
        assert_eq!((done, asr.calls.len()), (1, 1));
    }

    #[test]
    fn transcribe_audio_chains_the_steps() {
        let audio = audio(30.0);
        let turns = vec![Turn::new(1.0, 8.0, 0), Turn::new(15.0, 25.0, 1)];
        let mut progress = Vec::new();
        let tr = transcribe_audio(
            &audio,
            &mut FakeDiarizer(turns.clone()),
            &mut FakeAsr::default(),
            &Config::default(),
            &mut |p| progress.push(p),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert!(!tr.chunks.is_empty());
        assert_eq!(tr.chunk_languages, vec![Some("cs".to_string()); tr.chunks.len()]);
        assert!(tr.words.iter().all(|w| w.speaker.is_some() && w.prob == Some(0.5)));
        let direct = assemble(
            tr.words.iter().map(|w| Word { speaker: None, ..w.clone() }).collect(),
            &turns,
            &CueRules::default(),
        );
        assert_eq!((direct.words, direct.cues, direct.turns), (tr.words, tr.cues, tr.turns));
        let chunks: Vec<_> = progress.iter().filter(|p| matches!(p, Progress::Chunk { .. })).collect();
        assert_eq!(chunks.len(), tr.chunks.len());

        // Cancelled during the last chunk: no result.
        let cancel = AtomicBool::new(false);
        let r = transcribe_audio(
            &audio,
            &mut FakeDiarizer(turns.clone()),
            &mut FakeAsr::default(),
            &Config::default(),
            &mut |p| {
                if matches!(p, Progress::Chunk { done, total, .. } if done == total) {
                    cancel.store(true, Ordering::Relaxed);
                }
            },
            &cancel,
        );
        assert!(matches!(r, Err(crate::Error::Cancelled)), "{:?}", r.map(|t| t.cues));

        let cancelled = transcribe_audio(
            &audio,
            &mut FakeDiarizer(turns),
            &mut FakeAsr::default(),
            &Config::default(),
            &mut |_| {},
            &AtomicBool::new(true),
        );
        assert!(matches!(cancelled, Err(crate::Error::Cancelled)));
    }
}
