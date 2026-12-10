#![allow(dead_code)]

#[cfg(not(target_os = "android"))]
use std::sync::mpsc;

#[derive(Default)]
pub(crate) struct DroppedFiles {
    pub paths: Vec<std::path::PathBuf>,
    pub bytes: Vec<Vec<u8>>,
    /// Where they were dropped, in physical pixels, where the platform says.
    pub position: Option<(f32, f32)>,
}
pub(crate) struct NativeDisplayData {
    pub screen_width: i32,
    pub screen_height: i32,
    pub screen_position: (u32, u32),
    pub text_input: Option<crate::TextInputConfig>,
    pub dpi_scale: f32,
    pub high_dpi: bool,
    pub quit_requested: bool,
    pub quit_ordered: bool,
    #[cfg(target_os = "android")]
    pub native_requests: Box<dyn Fn(Request) + Send>,
    #[cfg(not(target_os = "android"))]
    pub native_requests: mpsc::Sender<Request>,
    pub clipboard: Box<dyn Clipboard>,
    pub dropped_files: DroppedFiles,
    /// What the last file picker returned.
    pub picked_files: Vec<crate::file_picker::PickedFile>,
    /// Whether a file picker is open, or closed with files not yet
    /// announced.
    pub picker: PickerState,
    pub blocking_event_loop: bool,

    #[cfg(target_vendor = "apple")]
    pub view: crate::native::apple::frameworks::ObjcId,
    #[cfg(target_os = "ios")]
    pub view_ctrl: crate::native::apple::frameworks::ObjcId,
    #[cfg(target_vendor = "apple")]
    pub gfx_api: crate::conf::AppleGfxApi,
}
#[cfg(target_vendor = "apple")]
unsafe impl Send for NativeDisplayData {}
#[cfg(target_vendor = "apple")]
unsafe impl Sync for NativeDisplayData {}

impl NativeDisplayData {
    pub fn new(
        screen_width: i32,
        screen_height: i32,
        #[cfg(target_os = "android")] native_requests: Box<dyn Fn(Request) + Send>,
        #[cfg(not(target_os = "android"))] native_requests: mpsc::Sender<Request>,
        clipboard: Box<dyn Clipboard>,
    ) -> NativeDisplayData {
        NativeDisplayData {
            screen_width,
            screen_height,
            screen_position: (0, 0),
            text_input: None,
            dpi_scale: 1.,
            high_dpi: false,
            quit_requested: false,
            quit_ordered: false,
            native_requests,
            clipboard,
            dropped_files: Default::default(),
            picked_files: Vec::new(),
            picker: PickerState::Closed,
            blocking_event_loop: false,
            #[cfg(target_vendor = "apple")]
            gfx_api: crate::conf::AppleGfxApi::OpenGl,
            #[cfg(target_vendor = "apple")]
            view: std::ptr::null_mut(),
            #[cfg(target_os = "ios")]
            view_ctrl: std::ptr::null_mut(),
        }
    }
}

#[derive(Debug)]
pub(crate) enum Request {
    ScheduleUpdate,
    SetCursorGrab(bool),
    ShowMouse(bool),
    SetMouseCursor(crate::CursorIcon),
    SetWindowSize { new_width: u32, new_height: u32 },
    SetWindowPosition { new_x: u32, new_y: u32 },
    SetFullscreen(bool),
    ShowKeyboard(bool),
    StartTextInput(crate::TextInputConfig),
    StopTextInput,
    SetTextInputState(crate::TextInputState),
    SetTextInputRect { x: f32, y: f32, w: f32, h: f32 },
    ShowTextMenu { x: f32, y: f32, w: f32, h: f32 },
    HideTextMenu,
    HapticFeedback(crate::HapticFeedback),
    SetOrientation(crate::ScreenOrientation),
    OpenFilePicker(crate::FilePicker),
}

/// Where the file picker is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickerState {
    Closed,
    Open,
    /// Closed, with `files_picked_event` still to run.
    Finished,
}

/// Hand over what a file picker returned, from any thread. The event loop
/// then announces it with [`announce_picked_files`].
pub(crate) fn finish_picking(files: Vec<crate::file_picker::PickedFile>) {
    let mut d = crate::native_display().lock().unwrap();
    d.picked_files = files;
    d.picker = PickerState::Finished;
}

/// Whether a file picker is open.
#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
pub(crate) fn picker_open() -> bool {
    crate::native_display().lock().unwrap().picker == PickerState::Open
}

/// Run `files_picked_event` if a picker finished since the last call, and
/// let another open. Called by the event loop, on its thread.
pub(crate) fn announce_picked_files(event_handler: &mut dyn crate::EventHandler) -> bool {
    {
        let mut d = crate::native_display().lock().unwrap();
        if d.picker != PickerState::Finished {
            return false;
        }
        d.picker = PickerState::Closed;
    }
    event_handler.files_picked_event();
    true
}

/// The files a drop or a desktop picker names: a `text/uri-list`, one
/// `file://` URI or path per line.
#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
pub(crate) fn uri_list_paths(text: &str) -> Vec<std::path::PathBuf> {
    fn decode(text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut k = 0;
        while k < bytes.len() {
            let hex = |at: usize| bytes.get(at).and_then(|&b| (b as char).to_digit(16));
            match (bytes[k], hex(k + 1), hex(k + 2)) {
                (b'%', Some(high), Some(low)) => {
                    out.push((high * 16 + low) as u8);
                    k += 3;
                }
                (byte, ..) => {
                    out.push(byte);
                    k += 1;
                }
            }
        }
        String::from_utf8_lossy(&out).into_owned()
    }
    text.lines()
        .map(|line| line.trim_end_matches('\r'))
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter_map(|line| match line.strip_prefix("file://") {
            // `file:///path`, or `file://host/path` from the same host.
            Some(rest) => rest.find('/').map(|slash| decode(&rest[slash..]).into()),
            None if line.contains("://") => None,
            None => Some(line.into()),
        })
        .collect()
}

/// Take in dropped files, skipping folders and files that cannot be read.
#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
pub(crate) fn take_dropped_files(paths: Vec<std::path::PathBuf>, position: Option<(f32, f32)>) {
    let mut d = crate::native_display().lock().unwrap();
    d.dropped_files = DroppedFiles {
        position,
        ..Default::default()
    };
    for path in paths {
        if let Ok(bytes) = std::fs::read(&path) {
            d.dropped_files.paths.push(path);
            d.dropped_files.bytes.push(bytes);
        }
    }
}

pub trait Clipboard: Send + Sync {
    fn get(&mut self) -> Option<String>;
    fn set(&mut self, string: &str);
}

pub mod module;

#[cfg(target_env = "ohos")]
pub mod ohos;

#[cfg(target_env = "ohos")]
pub use ohos::*;

#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
pub mod linux_x11;

#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
pub mod linux_wayland;

#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
mod linux_file_picker;

#[cfg(target_os = "android")]
pub mod android;

#[cfg(target_os = "windows")]
pub mod windows;

#[cfg(target_os = "android")]
pub use android::*;

#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub mod apple;

#[cfg(target_os = "macos")]
pub mod macos;

#[cfg(target_os = "ios")]
pub mod ios;

#[cfg(any(target_os = "android", target_os = "linux"))]
pub mod egl;

// there is no glGetProcAddr on webgl, so its impossible to make "gl" module work
// on macos.. well, there is, but way easier to just statically link to gl
#[cfg(not(target_arch = "wasm32"))]
pub mod gl;

#[cfg(target_arch = "wasm32")]
pub use wasm::webgl as gl;

pub mod query_stab;
