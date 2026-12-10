//! The Linux file picker, shared by X11 and Wayland: zenity (GTK) or
//! kdialog (KDE), whichever is installed, run on a thread of its own so the
//! window keeps drawing while it is open.

use std::{
    io::ErrorKind,
    process::{Command, Stdio},
};

use crate::{FileKind, FilePicker, file_picker::PickedFile};

/// The name of the kind's filter.
fn filter_name(picker: &FilePicker) -> &'static str {
    match picker.kind {
        _ if !picker.extensions.is_empty() => "Files",
        FileKind::Image => "Images",
        FileKind::Video => "Videos",
        FileKind::Audio => "Audio",
        FileKind::Media => "Images and videos",
        FileKind::Any => "All files",
    }
}

/// Patterns for the extensions in both cases, since the GTK and KDE
/// pickers match case-sensitively: `*.png *.PNG`.
fn patterns(picker: &FilePicker) -> String {
    picker
        .offered_extensions()
        .iter()
        .flat_map(|extension| [format!("*.{extension}"), format!("*.{}", extension.to_ascii_uppercase())])
        .collect::<Vec<_>>()
        .join(" ")
}

fn zenity(picker: &FilePicker) -> Command {
    let mut command = Command::new("zenity");
    command.args(["--file-selection", "--separator=\n"]);
    if picker.multiple {
        command.arg("--multiple");
    }
    let patterns = patterns(picker);
    if !patterns.is_empty() {
        command.arg(format!("--file-filter={} | {patterns}", filter_name(picker)));
        command.arg("--file-filter=All files | *");
    }
    command
}

fn kdialog(picker: &FilePicker) -> Command {
    let mut command = Command::new("kdialog");
    command.arg("--getopenfilename");
    if picker.multiple {
        command.args(["--multiple", "--separate-output"]);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    command.arg(home);
    let patterns = patterns(picker);
    if !patterns.is_empty() {
        command.arg(format!("{patterns}|{}\n*|All files", filter_name(picker)));
    }
    command
}

/// Run one picker program: `None` when it is not installed, else the
/// files picked (none when it was dismissed).
fn run(mut command: Command) -> Option<Vec<PickedFile>> {
    let output = command.stdin(Stdio::null()).stderr(Stdio::null()).output();
    match output {
        Err(error) if error.kind() == ErrorKind::NotFound => None,
        Err(_) => Some(Vec::new()),
        // Either exits with 1 when dismissed.
        Ok(output) if !output.status.success() => Some(Vec::new()),
        Ok(output) => Some(
            crate::native::uri_list_paths(&String::from_utf8_lossy(&output.stdout))
                .into_iter()
                .filter(|path| path.is_file())
                .map(PickedFile::at)
                .collect(),
        ),
    }
}

/// Open the picker. When it closes, the files are handed over with
/// [`crate::native::finish_picking`]; the event loop, polling while the
/// picker is open, then announces them.
pub(super) fn open(picker: FilePicker) {
    std::thread::spawn(move || {
        // KDE first on KDE, where zenity may be installed but looks foreign.
        let kde = std::env::var("XDG_CURRENT_DESKTOP").is_ok_and(|desktop| desktop.contains("KDE"));
        let order = if kde { [kdialog, zenity] } else { [zenity, kdialog] };
        let files = order.iter().find_map(|command| run(command(&picker))).unwrap_or_default();
        crate::native::finish_picking(files);
    });
}
