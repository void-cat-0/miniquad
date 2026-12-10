//! The system's file picker: what it offers, and what it returns.
//!
//! Open one with [`crate::window::open_file_picker`]. When the person picks
//! files, or closes the picker without picking, the event handler's
//! [`files_picked_event`](crate::EventHandler::files_picked_event) runs once;
//! the picked files are then read with [`crate::window::picked_file_count`]
//! and the functions beside it, until the next picker closes.
//!
//! Every platform but the web hands over a file on disk: desktop pickers
//! return the files themselves; Android and iOS copy what was picked (a
//! photo, a document from a cloud provider) into the app's cache, since the
//! originals are only readable while the picker's grant lasts. On the web,
//! the files' contents are handed over instead.

/// Whether this platform has a file picker.
pub(crate) const SUPPORTED: bool = cfg!(all(
    not(target_env = "ohos"),
    any(
        windows,
        target_os = "linux",
        target_os = "macos",
        target_os = "android",
        target_os = "ios",
        target_arch = "wasm32"
    )
));

/// What kind of files a picker offers. On phones this picks the picker
/// itself: images, videos, and media open the photo library, the others
/// the document picker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum FileKind {
    /// Any file.
    #[default]
    Any,
    /// Pictures.
    Image,
    /// Videos.
    Video,
    /// Sound files.
    Audio,
    /// Pictures and videos.
    Media,
}

/// The extensions each kind offers on desktop pickers and the web.
const IMAGE: &[&str] = &["png", "jpg", "jpeg", "gif", "webp", "bmp", "heic", "heif", "avif", "tif", "tiff"];
const VIDEO: &[&str] = &["mp4", "mov", "m4v", "webm", "mkv", "avi"];
const AUDIO: &[&str] = &["mp3", "wav", "ogg", "flac", "m4a", "aac", "opus"];

impl FileKind {
    /// The extensions this kind offers, without dots; empty for any file.
    pub fn extensions(self) -> Vec<&'static str> {
        match self {
            FileKind::Any => Vec::new(),
            FileKind::Image => IMAGE.to_vec(),
            FileKind::Video => VIDEO.to_vec(),
            FileKind::Audio => AUDIO.to_vec(),
            FileKind::Media => IMAGE.iter().chain(VIDEO).copied().collect(),
        }
    }

    /// The MIME types this kind offers (Android, the web).
    pub fn mime_types(self) -> &'static [&'static str] {
        match self {
            FileKind::Any => &["*/*"],
            FileKind::Image => &["image/*"],
            FileKind::Video => &["video/*"],
            FileKind::Audio => &["audio/*"],
            FileKind::Media => &["image/*", "video/*"],
        }
    }

    /// Whether phones show the photo library for this kind.
    pub fn is_media(self) -> bool {
        matches!(self, FileKind::Image | FileKind::Video | FileKind::Media)
    }
}

/// A request for the system's file picker.
///
/// ```
/// use miniquad::{FileKind, FilePicker};
/// let photos = FilePicker::new(FileKind::Image).multiple(true);
/// let charts = FilePicker::new(FileKind::Any).extensions(&["zip", "pez"]);
/// # let _ = (photos, charts);
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilePicker {
    /// What kind of files it offers.
    pub kind: FileKind,
    /// Extensions without dots that narrow what desktop pickers and the web
    /// offer, in place of the kind's own; phones offer the kind.
    pub extensions: Vec<String>,
    /// Whether more than one file can be picked.
    pub multiple: bool,
}

impl FilePicker {
    /// A picker for one file of `kind`.
    pub fn new(kind: FileKind) -> Self {
        Self {
            kind,
            ..Self::default()
        }
    }

    /// Offer only files with these extensions (without dots) on desktop
    /// pickers and the web.
    pub fn extensions(mut self, extensions: &[&str]) -> Self {
        self.extensions = extensions
            .iter()
            .map(|extension| extension.trim_start_matches('.').to_ascii_lowercase())
            .collect();
        self
    }

    /// Let the person pick more than one file.
    pub fn multiple(mut self, multiple: bool) -> Self {
        self.multiple = multiple;
        self
    }

    /// The extensions to offer, without dots; empty for any file.
    pub fn offered_extensions(&self) -> Vec<String> {
        if self.extensions.is_empty() {
            self.kind.extensions().into_iter().map(String::from).collect()
        } else {
            self.extensions.clone()
        }
    }

    /// The web's `accept` attribute: the extensions, or the kind's MIME
    /// types.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn accept(&self) -> String {
        if self.extensions.is_empty() {
            self.kind.mime_types().join(",")
        } else {
            self.extensions
                .iter()
                .map(|extension| format!(".{extension}"))
                .collect::<Vec<_>>()
                .join(",")
        }
    }
}

/// One picked file.
#[derive(Debug, Clone, Default)]
pub(crate) struct PickedFile {
    /// The file's name, as the person saw it.
    pub name: String,
    /// Where it is on disk, except on the web.
    pub path: Option<std::path::PathBuf>,
    /// Its contents, on the web.
    pub bytes: Option<Vec<u8>>,
}

impl PickedFile {
    /// A file on disk, named after its last path component.
    #[cfg(not(any(target_arch = "wasm32", target_os = "android", target_os = "ios")))]
    pub fn at(path: std::path::PathBuf) -> Self {
        Self {
            name: path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
            path: Some(path),
            bytes: None,
        }
    }
}
