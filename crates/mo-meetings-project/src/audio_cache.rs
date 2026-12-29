//! The decoded audio next to a project: one JSON header line saying which recording it belongs to, then the
//! samples as f32 little-endian. The samples are kept exactly, so a run from the cache gives the same words as one
//! that decodes the recording. Anything unexpected (other recording, cut short) counts as no cache.

use crate::Recording;
use mo_meetings_core::audio::Decoder;
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;

/// Raise when the layout or the decoding (e.g. the resampler) changes.
const FORMAT: &str = "mo-meetings-audio-1";

#[derive(Serialize, Deserialize)]
struct Header {
    format: String,
    recording_size: u64,
    recording_hash: String,
    decoder: Decoder,
    samples: usize,
}

pub fn read(path: &Path, recording: &Recording) -> Option<(Vec<f32>, Decoder)> {
    let file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let mut r = BufReader::with_capacity(1 << 16, file);
    let mut line = Vec::new();
    r.by_ref().take(4096).read_until(b'\n', &mut line).ok()?;
    let h: Header = serde_json::from_slice(&line).ok()?;
    let expected = (h.samples as u64).checked_mul(4)?.checked_add(line.len() as u64)?;
    if h.format != FORMAT
        || h.recording_size != recording.size
        || h.recording_hash != recording.hash
        || h.samples == 0
        || len != expected
    {
        return None;
    }
    let mut audio = Vec::with_capacity(h.samples);
    let mut buf = [0u8; 1 << 14];
    while audio.len() < h.samples {
        let n = buf.len().min((h.samples - audio.len()) * 4);
        r.read_exact(&mut buf[..n]).ok()?;
        audio.extend(buf[..n].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
    }
    Some((audio, h.decoder))
}

/// Writes a temporary file and renames it, so an interrupted write never looks like a cache.
pub fn write(path: &Path, recording: &Recording, audio: &[f32], decoder: Decoder) -> io::Result<()> {
    let mut part = path.to_path_buf().into_os_string();
    part.push(".part");
    let result = (|| {
        let mut w = io::BufWriter::new(std::fs::File::create(&part)?);
        let header = Header {
            format: FORMAT.into(),
            recording_size: recording.size,
            recording_hash: recording.hash.clone(),
            decoder,
            samples: audio.len(),
        };
        serde_json::to_writer(&mut w, &header)?;
        w.write_all(b"\n")?;
        for s in audio {
            w.write_all(&s.to_le_bytes())?;
        }
        w.into_inner().map_err(io::IntoInnerError::into_error)?;
        std::fs::rename(&part, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    result
}
