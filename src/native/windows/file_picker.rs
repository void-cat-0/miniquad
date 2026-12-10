//! The Windows file picker: the shell's `IFileOpenDialog`, shown modally
//! over the window.

use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf, ptr::null_mut};

use winapi::{
    Interface,
    shared::{windef::HWND, winerror::SUCCEEDED, wtypesbase::CLSCTX_INPROC_SERVER},
    um::{
        combaseapi::{CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize},
        objbase::{COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE},
        shobjidl::{FOS_ALLOWMULTISELECT, FOS_FILEMUSTEXIST, FOS_FORCEFILESYSTEM, FOS_PATHMUSTEXIST, IFileOpenDialog},
        shobjidl_core::{CLSID_FileOpenDialog, IShellItem, IShellItemArray, SIGDN_FILESYSPATH},
        shtypes::COMDLG_FILTERSPEC,
    },
};

use crate::{FileKind, FilePicker, file_picker::PickedFile};

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(Some(0)).collect()
}

/// The filter's name in the type list.
fn filter_name(picker: &FilePicker, patterns: &str) -> String {
    if !picker.extensions.is_empty() {
        return patterns.to_owned();
    }
    match picker.kind {
        FileKind::Image => "Images",
        FileKind::Video => "Videos",
        FileKind::Audio => "Audio",
        FileKind::Media => "Images and videos",
        FileKind::Any => "All files",
    }
    .to_owned()
}

/// Show the picker over `owner` and wait for it to close. Empty when it is
/// dismissed or cannot open.
pub(super) unsafe fn pick(owner: HWND, picker: &FilePicker) -> Vec<PickedFile> {
    unsafe {
        // The dialog needs a single-threaded apartment. On a thread already
        // in another one it still works, so carry on without balancing.
        let initialized = CoInitializeEx(null_mut(), COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        let files = show(owner, picker);
        if SUCCEEDED(initialized) {
            CoUninitialize();
        }
        files
    }
}

unsafe fn show(owner: HWND, picker: &FilePicker) -> Vec<PickedFile> {
    unsafe {
        let mut dialog: *mut IFileOpenDialog = null_mut();
        let created = CoCreateInstance(
            &CLSID_FileOpenDialog,
            null_mut(),
            CLSCTX_INPROC_SERVER,
            &IFileOpenDialog::uuidof(),
            &mut dialog as *mut _ as *mut _,
        );
        if !SUCCEEDED(created) || dialog.is_null() {
            return Vec::new();
        }
        let dialog = &*dialog;
        let mut options = 0;
        dialog.GetOptions(&mut options);
        options |= FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST | FOS_PATHMUSTEXIST;
        if picker.multiple {
            options |= FOS_ALLOWMULTISELECT;
        }
        dialog.SetOptions(options);

        // The kind's or the given extensions first, then every file.
        let extensions = picker.offered_extensions();
        let patterns = extensions.iter().map(|extension| format!("*.{extension}")).collect::<Vec<_>>().join(";");
        let names = [wide(&filter_name(picker, &patterns)), wide("All files")];
        let specs = [wide(&patterns), wide("*.*")];
        let filters: Vec<COMDLG_FILTERSPEC> = (0..2)
            .map(|k| COMDLG_FILTERSPEC {
                pszName: names[k].as_ptr(),
                pszSpec: specs[k].as_ptr(),
            })
            .collect();
        let offered = if extensions.is_empty() { &filters[1..] } else { &filters[..] };
        dialog.SetFileTypes(offered.len() as u32, offered.as_ptr());

        let mut files = Vec::new();
        if SUCCEEDED(dialog.Show(owner)) {
            let mut items: *mut IShellItemArray = null_mut();
            if SUCCEEDED(dialog.GetResults(&mut items)) && !items.is_null() {
                let items = &*items;
                let mut count = 0;
                items.GetCount(&mut count);
                for index in 0..count {
                    let mut item: *mut IShellItem = null_mut();
                    if !SUCCEEDED(items.GetItemAt(index, &mut item)) || item.is_null() {
                        continue;
                    }
                    let mut name = null_mut();
                    if SUCCEEDED((*item).GetDisplayName(SIGDN_FILESYSPATH, &mut name)) && !name.is_null() {
                        let length = (0..).take_while(|&k| *name.add(k) != 0).count();
                        let path = PathBuf::from(OsString::from_wide(std::slice::from_raw_parts(name, length)));
                        CoTaskMemFree(name as *mut _);
                        files.push(PickedFile::at(path));
                    }
                    (*item).Release();
                }
                items.Release();
            }
        }
        dialog.Release();
        files
    }
}
