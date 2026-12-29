//! Projects in the app: create one for a recording, open one (its last transcript, and the run to continue when it
//! was interrupted), point it at a recording that moved, and the list of recently used projects.

use crate::export::{Finished, LastRun};
use crate::run::{ErrorKind, RunError, RunResult, Running};
use mo_meetings_core::pipeline::Config;
use mo_meetings_project::{Error, Project};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use tauri::{AppHandle, Manager, Runtime, State};

/// Projects kept in the recent list.
const MAX_RECENT: usize = 10;

/// `<config>/recent-projects.json`: paths of the projects used last, latest first.
pub struct Recent {
    file: PathBuf,
    lock: Mutex<()>,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct RecentProject {
    path: PathBuf,
    /// The file is still there.
    exists: bool,
}

impl Recent {
    pub fn new(config_dir: &Path) -> Self {
        Self { file: config_dir.join("recent-projects.json"), lock: Mutex::default() }
    }

    fn lock(&self) -> MutexGuard<'_, ()> {
        self.lock.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn paths(&self) -> Vec<PathBuf> {
        std::fs::read(&self.file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    fn save(&self, paths: &[PathBuf]) -> std::io::Result<()> {
        if let Some(dir) = self.file.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&self.file, serde_json::to_vec_pretty(paths)?)
    }

    /// Puts `path` first. The list is a convenience: failing to save it does not fail opening the project.
    fn add(&self, path: &Path) {
        let _guard = self.lock();
        let mut paths = self.paths();
        paths.retain(|p| p != path);
        paths.insert(0, path.to_path_buf());
        paths.truncate(MAX_RECENT);
        if let Err(e) = self.save(&paths) {
            eprintln!("could not save {}: {e}", self.file.display());
        }
    }

    fn list(&self) -> Vec<RecentProject> {
        let _guard = self.lock();
        self.paths().into_iter().map(|path| RecentProject { exists: path.is_file(), path }).collect()
    }
}

/// The settings of a stored run, for the form.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct StoredOptions {
    asr_model: String,
    language: String,
    prompt: String,
    num_speakers: Option<usize>,
}

impl From<Config> for StoredOptions {
    fn from(c: Config) -> Self {
        Self {
            asr_model: c.asr_model,
            language: c.asr.language.unwrap_or_else(|| "auto".into()),
            prompt: c.asr.prompt.unwrap_or_default(),
            num_speakers: c.num_speakers,
        }
    }
}

/// The last run when it did not finish.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Unfinished {
    run: i64,
    chunks: usize,
    chunks_done: usize,
}

/// An open project as the front-end shows it.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectView {
    path: PathBuf,
    recording: PathBuf,
    /// Why the recording cannot be used (moved, or another file at its place); the transcript can still be read.
    recording_problem: Option<String>,
    /// The decoded audio is kept next to the project.
    audio_kept: bool,
    unfinished: Option<Unfinished>,
    /// Settings of the unfinished run, else of the run whose transcript is shown.
    options: Option<StoredOptions>,
    result: Option<RunResult>,
}

impl From<Error> for RunError {
    fn from(e: Error) -> Self {
        match e {
            Error::Core(e) => e.into(),
            Error::RecordingMissing(p) => {
                Self::new(ErrorKind::Input, format!("The recording was not found at {}.", p.display()))
            }
            Error::RecordingMismatch { found, reason } => Self::new(
                ErrorKind::Input,
                format!("{} is not the recording of this project ({reason}).", found.display()),
            ),
            Error::Exists(p) => Self::new(
                ErrorKind::Input,
                format!("{} already exists. Open it, or pick another name for the new project.", p.display()),
            ),
            e => Self::new(ErrorKind::Input, format!("This project can't be used: {e}.")),
        }
    }
}

/// Describes `p`, makes its transcript the one to export, and lets the player read its recording.
fn view<R: Runtime>(app: &AppHandle<R>, p: &Project) -> Result<ProjectView, RunError> {
    let (recording, recording_problem) = match p.recording() {
        Ok(path) => (path, None),
        Err(e @ (Error::RecordingMissing(_) | Error::RecordingMismatch { .. })) => {
            let path = match &e {
                Error::RecordingMissing(path) | Error::RecordingMismatch { found: path, .. } => path.clone(),
                _ => PathBuf::new(),
            };
            (path, Some(RunError::from(e).message))
        }
        Err(e) => return Err(e.into()),
    };
    if recording_problem.is_none() {
        // The file dialog allows only the files picked in it.
        app.asset_protocol_scope()
            .allow_file(&recording)
            .map_err(|e| RunError::new(ErrorKind::Processing, format!("The recording can't be played: {e}")))?;
    }
    let transcript = p.transcript()?;
    let unfinished = p.runs()?.pop().filter(|r| r.status != "done");
    let settings_of = unfinished.as_ref().map(|r| r.id).or(transcript.as_ref().map(|t| t.run_id));
    let view = ProjectView {
        path: p.path().to_path_buf(),
        recording: recording.clone(),
        recording_problem,
        audio_kept: p.audio_path().is_file(),
        unfinished: unfinished.map(|r| Unfinished { run: r.id, chunks: r.chunks, chunks_done: r.chunks_done }),
        options: settings_of.map(|id| p.run_config(id)).transpose()?.map(Into::into),
        result: transcript.as_ref().map(|t| RunResult::new(&t.cues, &t.meta)),
    };
    app.state::<LastRun>().set(transcript.map(|t| Finished {
        input: recording,
        project: Some(p.path().to_path_buf()),
        cues: t.cues,
        meta: t.meta,
    }));
    app.state::<Recent>().add(p.path());
    Ok(view)
}

/// Save dialogs do not add the extension on every platform.
fn with_extension(path: PathBuf) -> PathBuf {
    if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("mom")) {
        return path;
    }
    let mut p = path.into_os_string();
    p.push(".mom");
    p.into()
}

/// Creates a project for `recording` at `path` (`.mom` is added when missing). An existing file is never replaced.
#[tauri::command]
pub fn create_project<R: Runtime>(
    app: AppHandle<R>,
    running: State<'_, Running>,
    path: PathBuf,
    recording: PathBuf,
) -> Result<ProjectView, RunError> {
    running.check_idle()?;
    view(&app, &Project::create(&with_extension(path), &recording)?)
}

#[tauri::command]
pub fn open_project<R: Runtime>(
    app: AppHandle<R>,
    running: State<'_, Running>,
    path: PathBuf,
) -> Result<ProjectView, RunError> {
    running.check_idle()?;
    view(&app, &Project::open(&path)?)
}

/// Points the project at its recording's new place.
#[tauri::command]
pub fn locate_recording<R: Runtime>(
    app: AppHandle<R>,
    running: State<'_, Running>,
    path: PathBuf,
    recording: PathBuf,
) -> Result<ProjectView, RunError> {
    running.check_idle()?;
    let mut p = Project::open(&path)?;
    p.locate(&recording)?;
    view(&app, &p)
}

#[tauri::command]
pub fn recent_projects(recent: State<'_, Recent>) -> Vec<RecentProject> {
    recent.list()
}

/// Takes `path` off the recent list; the project file stays.
#[tauri::command]
pub fn forget_project(recent: State<'_, Recent>, path: PathBuf) -> Result<(), RunError> {
    let _guard = recent.lock();
    let mut paths = recent.paths();
    paths.retain(|p| *p != path);
    recent
        .save(&paths)
        .map_err(|e| RunError::new(ErrorKind::Processing, format!("Could not save the recent projects: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mo_meetings_core::Cue;
    use mo_meetings_core::diarize::Diarization;
    use mo_meetings_core::pipeline::{Metadata, Timings, Transcript};
    use tauri::test::{MockRuntime, mock_builder, mock_context, noop_assets};

    fn setup(name: &str) -> (PathBuf, tauri::App<MockRuntime>) {
        let dir = std::env::temp_dir().join(format!("mo-meetings-desktop-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("meeting.mp4"), b"recording").unwrap();
        let app = mock_builder()
            .manage(Running::default())
            .manage(LastRun::default())
            .manage(Recent::new(&dir.join("config")))
            .build(mock_context(noop_assets()))
            .unwrap();
        (dir, app)
    }

    fn open(app: &tauri::App<MockRuntime>, path: &Path) -> Result<ProjectView, RunError> {
        open_project(app.handle().clone(), app.state(), path.into())
    }

    fn transcript() -> Transcript {
        let cue = Cue { start: 0.5, end: 2.0, speaker: 1, text: "Ahoj".into() };
        Transcript {
            cues: vec![cue],
            words: vec![],
            turns: vec![],
            chunks: vec![],
            chunk_languages: vec![],
            diarization: Diarization::default(),
            meta: Metadata {
                tool: "t".into(),
                input: "meeting.mp4".into(),
                audio_duration_s: 3.0,
                decoder: None,
                model: "whisper-large-v3".into(),
                profile: None,
                language: None,
                prompt: false,
                num_speakers: 1,
                num_speakers_estimated: true,
                num_speakers_hint: None,
                diarization: serde_json::json!({}),
                chunks: 0,
                words: 1,
                cues: 1,
                timings: Timings::default(),
            },
        }
    }

    #[test]
    fn creates_then_reopens_with_the_transcript_and_the_run_to_continue() {
        let (dir, app) = setup("reopen");
        let rec = dir.join("meeting.mp4");
        let create = || create_project(app.handle().clone(), app.state(), dir.join("meeting"), rec.clone());
        let v = create().unwrap();
        assert_eq!((&v.path, &v.recording), (&dir.join("meeting.mom"), &rec));
        assert!(v.result.is_none() && v.options.is_none() && v.unfinished.is_none());
        assert!(app.asset_protocol_scope().is_allowed(&rec));
        let e = create().err().unwrap();
        assert!(e.kind == ErrorKind::Input && e.message.contains("already exists"), "{}", e.message);

        let mut p = Project::open(&v.path).unwrap();
        let mut cfg = Config { asr_model: "whisper-large-v3".into(), num_speakers: Some(3), ..Config::default() };
        cfg.asr.language = None;
        p.transcribe_using(&cfg, &mut |_, _, _| Ok(transcript())).unwrap();
        let v = open(&app, &v.path).unwrap();
        let o = v.options.unwrap();
        assert_eq!((o.asr_model.as_str(), o.language.as_str(), o.num_speakers), ("whisper-large-v3", "auto", Some(3)));
        assert!(v.unfinished.is_none());
        assert_eq!(serde_json::to_value(v.result.unwrap()).unwrap()["cues"][0]["text"], "Ahoj");
        let out = crate::export::export_transcript(app.state(), dir.join("out.vtt"));
        assert!(out.is_ok() && std::fs::read_to_string(dir.join("out.vtt")).unwrap().contains("Ahoj"));

        // A later run that failed: its settings and id, still with the earlier transcript.
        cfg.asr.language = Some("en".into());
        let failed = p.transcribe_using(&cfg, &mut |_, _, _| Err(mo_meetings_core::Error::Asr("boom".into())));
        assert!(failed.is_err());
        let v = open(&app, &v.path).unwrap();
        assert_eq!((v.unfinished.unwrap().run, v.options.unwrap().language.as_str()), (2, "en"));
        assert!(v.result.is_some());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn opens_without_its_recording_and_locates_it() {
        let (dir, app) = setup("locate");
        let (path, rec, moved) = (dir.join("m.mom"), dir.join("meeting.mp4"), dir.join("moved.mp4"));
        Project::create(&path, &rec).unwrap();
        std::fs::rename(&rec, &moved).unwrap();
        let v = open(&app, &path).unwrap();
        assert!(v.recording_problem.unwrap().contains("meeting.mp4"));

        let locate = |r: &Path| locate_recording(app.handle().clone(), app.state(), path.clone(), r.into());
        std::fs::write(dir.join("other.mp4"), b"another").unwrap();
        assert!(locate(&dir.join("other.mp4")).err().unwrap().message.contains("not the recording"));
        let v = locate(&moved).unwrap();
        assert_eq!((v.recording, v.recording_problem), (moved, None));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn recent_lists_the_latest_first_and_marks_missing_files() {
        let (dir, app) = setup("recent");
        let recent = app.state::<Recent>();
        assert_eq!(recent.list(), []);
        let (a, b) = (dir.join("a.mom"), dir.join("b.mom"));
        for p in [&a, &b] {
            Project::create(p, &dir.join("meeting.mp4")).unwrap();
            open(&app, p).unwrap();
        }
        open(&app, &a).unwrap();
        std::fs::remove_file(&b).unwrap();
        let entry = |path: &Path, exists| RecentProject { path: path.into(), exists };
        assert_eq!(recent.list(), [entry(&a, true), entry(&b, false)]);
        forget_project(app.state(), b).unwrap();
        assert_eq!(recent.list(), [entry(&a, true)]);

        for i in 0..MAX_RECENT + 3 {
            recent.add(&dir.join(format!("{i}.mom")));
        }
        assert_eq!(recent.list().len(), MAX_RECENT);
        assert_eq!(recent.list()[0].path, dir.join(format!("{}.mom", MAX_RECENT + 2)));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
