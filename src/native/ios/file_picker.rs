//! The iOS file pickers: the photo picker (`PHPickerViewController`) for
//! images and videos, the document picker for everything else. What is
//! picked is copied into the app's caches, where it stays readable.

use std::{
    ffi::c_char,
    path::{Path, PathBuf},
    sync::Mutex,
};

use crate::{
    FileKind, FilePicker,
    file_picker::PickedFile,
    native::apple::{apple_util::*, frameworks::*},
};

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    static _NSConcreteStackBlock: c_void;
}

/// Where picked files are copied; emptied when a picker opens.
fn folder() -> PathBuf {
    let home = std::env::var_os("HOME").unwrap_or_default();
    Path::new(&home).join("Library/Caches/picked-files")
}

/// Copy a picked file into the caches, as the `index`th of this pick.
fn keep(source: &Path, index: usize, name: &str) -> Option<PickedFile> {
    let name = match name.replace('/', "_") {
        name if name.is_empty() || name == "." || name == ".." => "file".to_owned(),
        name => name,
    };
    // One folder per file keeps same-named files apart.
    let path = folder().join(index.to_string()).join(&name);
    std::fs::create_dir_all(path.parent()?).ok()?;
    std::fs::copy(source, &path).ok()?;
    Some(PickedFile {
        name,
        path: Some(path),
        bytes: None,
    })
}

unsafe fn url_path(url: ObjcId) -> Option<PathBuf> {
    unsafe {
        let path: ObjcId = if url.is_null() { nil } else { msg_send![url, path] };
        (!path.is_null()).then(|| nsstring_to_string(path).into())
    }
}

/// Open the picker over `controller`. When it closes, the files are
/// handed over with [`crate::native::finish_picking`]; the frame loop
/// announces them.
pub(super) unsafe fn open(controller: ObjcId, picker: &FilePicker) {
    unsafe {
        let _ = std::fs::remove_dir_all(folder());
        let shown = picker.kind.is_media() && open_photos(controller, picker);
        if !shown {
            open_documents(controller, picker);
        }
    }
}

/// The delegate of both pickers; pickers hold their delegate weakly, so it
/// is made once and kept.
fn delegate() -> ObjcId {
    static DELEGATE: Mutex<usize> = Mutex::new(0);
    let mut delegate = DELEGATE.lock().unwrap();
    if *delegate == 0 {
        unsafe {
            let class = define_delegate();
            let object: ObjcId = msg_send![class, new];
            *delegate = object as usize;
        }
    }
    *delegate as ObjcId
}

fn define_delegate() -> *const Class {
    let mut decl = ClassDecl::new("QuadFilePickerDlg", class!(NSObject)).unwrap();

    extern "C" fn did_pick_documents(_: &Object, _: Sel, controller: ObjcId, urls: ObjcId) {
        unsafe {
            let count: usize = if urls.is_null() { 0 } else { msg_send![urls, count] };
            let files = (0..count)
                .filter_map(|index| {
                    let url: ObjcId = msg_send![urls, objectAtIndex: index];
                    let source = url_path(url)?;
                    let name = source.file_name()?.to_string_lossy().into_owned();
                    keep(&source, index, &name)
                })
                .collect();
            crate::native::finish_picking(files);
            let _: () = msg_send![controller, release];
        }
    }

    extern "C" fn documents_cancelled(_: &Object, _: Sel, controller: ObjcId) {
        crate::native::finish_picking(Vec::new());
        unsafe {
            let _: () = msg_send![controller, release];
        }
    }

    extern "C" fn did_pick_photos(_: &Object, _: Sel, controller: ObjcId, results: ObjcId) {
        unsafe {
            let _: () = msg_send![controller, dismissViewControllerAnimated: YES completion: nil];
            let count: usize = if results.is_null() { 0 } else { msg_send![results, count] };
            if count == 0 {
                crate::native::finish_picking(Vec::new());
                return;
            }
            *LOADING.lock().unwrap() = Some(Loading {
                files: vec![None; count],
                left: count,
            });
            for index in 0..count {
                let result: ObjcId = msg_send![results, objectAtIndex: index];
                let provider: ObjcId = msg_send![result, itemProvider];
                load(provider, index);
            }
        }
    }

    unsafe {
        decl.add_method(
            sel!(documentPicker:didPickDocumentsAtURLs:),
            did_pick_documents as extern "C" fn(&Object, Sel, ObjcId, ObjcId),
        );
        decl.add_method(
            sel!(documentPickerWasCancelled:),
            documents_cancelled as extern "C" fn(&Object, Sel, ObjcId),
        );
        decl.add_method(
            sel!(picker:didFinishPicking:),
            did_pick_photos as extern "C" fn(&Object, Sel, ObjcId, ObjcId),
        );
    }
    decl.register()
}

unsafe fn open_documents(controller: ObjcId, picker: &FilePicker) {
    unsafe {
        let types: &[&str] = match picker.kind {
            FileKind::Any => &["public.item"],
            FileKind::Image => &["public.image"],
            FileKind::Video => &["public.movie"],
            FileKind::Audio => &["public.audio"],
            FileKind::Media => &["public.image", "public.movie"],
        };
        let array: ObjcId = msg_send![class!(NSMutableArray), array];
        for name in types {
            let _: () = msg_send![array, addObject: str_to_nsstring(name)];
        }
        let documents: ObjcId = msg_send![class!(UIDocumentPickerViewController), alloc];
        // UIDocumentPickerModeImport: the picker hands over copies.
        let documents: ObjcId = msg_send![documents, initWithDocumentTypes: array inMode: 0i64];
        let _: () = msg_send![documents, setAllowsMultipleSelection: if picker.multiple { YES } else { NO }];
        let _: () = msg_send![documents, setDelegate: delegate()];
        // Released by the delegate when it closes.
        let _: () = msg_send![controller, presentViewController: documents animated: YES completion: nil];
    }
}

/// Show the photo picker; false where there is none (before iOS 14).
unsafe fn open_photos(controller: ObjcId, picker: &FilePicker) -> bool {
    unsafe {
        // Loaded on first use, so apps that never pick photos do not link it.
        dlopen(c"/System/Library/Frameworks/PhotosUI.framework/PhotosUI".as_ptr(), 1);
        let (Some(configuration_class), Some(picker_class), Some(filter_class)) = (
            Class::get("PHPickerConfiguration"),
            Class::get("PHPickerViewController"),
            Class::get("PHPickerFilter"),
        ) else {
            return false;
        };
        let configuration: ObjcId = msg_send![configuration_class, alloc];
        let configuration: ObjcId = msg_send![configuration, init];
        let images: ObjcId = msg_send![filter_class, imagesFilter];
        let videos: ObjcId = msg_send![filter_class, videosFilter];
        let filter: ObjcId = match picker.kind {
            FileKind::Image => images,
            FileKind::Video => videos,
            _ => {
                let both: ObjcId = msg_send![class!(NSMutableArray), array];
                let _: () = msg_send![both, addObject: images];
                let _: () = msg_send![both, addObject: videos];
                msg_send![filter_class, anyFilterMatchingSubfilters: both]
            }
        };
        let _: () = msg_send![configuration, setFilter: filter];
        // 0 is no limit.
        let _: () = msg_send![configuration, setSelectionLimit: if picker.multiple { 0i64 } else { 1i64 }];
        let photos: ObjcId = msg_send![picker_class, alloc];
        let photos: ObjcId = msg_send![photos, initWithConfiguration: configuration];
        let _: () = msg_send![configuration, release];
        let _: () = msg_send![photos, setDelegate: delegate()];
        let _: () = msg_send![controller, presentViewController: photos animated: YES completion: nil];
        let _: () = msg_send![photos, release];
        true
    }
}

/// The photos of a pick, while they load.
struct Loading {
    files: Vec<Option<PickedFile>>,
    left: usize,
}

static LOADING: Mutex<Option<Loading>> = Mutex::new(None);

/// One photo or video loaded (or not): hand the pick over once all are.
fn loaded(index: usize, file: Option<PickedFile>) {
    let mut loading = LOADING.lock().unwrap();
    let Some(state) = loading.as_mut() else {
        return;
    };
    state.files[index] = file;
    state.left -= 1;
    if state.left == 0 {
        let files = loading.take().unwrap().files.into_iter().flatten().collect();
        drop(loading);
        crate::native::finish_picking(files);
    }
}

/// An Objective-C block literal for `loadFileRepresentationForTypeIdentifier:
/// completionHandler:`, capturing which file it loads. Its captures are
/// plain data, so the runtime's copy of it, a byte copy, is complete.
#[repr(C)]
struct LoadBlock {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: unsafe extern "C" fn(*mut LoadBlock, ObjcId, ObjcId),
    descriptor: *const BlockDescriptor,
    index: usize,
    /// The item provider, retained until the block runs.
    provider: ObjcId,
}

#[repr(C)]
struct BlockDescriptor {
    reserved: usize,
    size: usize,
}

static LOAD_BLOCK_DESCRIPTOR: BlockDescriptor = BlockDescriptor {
    reserved: 0,
    size: std::mem::size_of::<LoadBlock>(),
};

/// Runs on a background queue; the file at `url` is deleted when it
/// returns, so it is copied here.
unsafe extern "C" fn load_finished(block: *mut LoadBlock, url: ObjcId, _error: ObjcId) {
    unsafe {
        let LoadBlock { index, provider, .. } = *block;
        let file = url_path(url).and_then(|source| {
            let extension = source.extension().map(|e| e.to_string_lossy().into_owned());
            let suggested: ObjcId = msg_send![provider, suggestedName];
            let name = match (suggested.is_null(), extension) {
                (false, Some(extension)) => format!("{}.{extension}", nsstring_to_string(suggested)),
                _ => source.file_name()?.to_string_lossy().into_owned(),
            };
            keep(&source, index, &name)
        });
        let _: () = msg_send![provider, release];
        loaded(index, file);
    }
}

/// Load one photo or video: still images as JPEG or PNG where they can
/// be (most apps cannot decode HEIC), anything else as it is.
unsafe fn load(provider: ObjcId, index: usize) {
    unsafe {
        let conforms = |kind: &str| -> bool {
            let yes: BOOL = msg_send![provider, hasItemConformingToTypeIdentifier: str_to_nsstring(kind)];
            yes != NO
        };
        let kind = if conforms("public.png") {
            "public.png"
        } else if conforms("com.compuserve.gif") {
            "com.compuserve.gif"
        } else if conforms("public.image") {
            "public.jpeg"
        } else if conforms("public.movie") {
            "public.movie"
        } else {
            "public.item"
        };
        let _: () = msg_send![provider, retain];
        let block = LoadBlock {
            isa: &raw const _NSConcreteStackBlock,
            flags: 0,
            reserved: 0,
            invoke: load_finished,
            descriptor: &LOAD_BLOCK_DESCRIPTOR,
            index,
            provider,
        };
        // The provider copies the block before this returns.
        let progress: ObjcId = msg_send![provider,
            loadFileRepresentationForTypeIdentifier: str_to_nsstring(kind)
            completionHandler: &block as *const LoadBlock as *const c_void];
        if progress.is_null() {
            let _: () = msg_send![provider, release];
            loaded(index, None);
        }
    }
}
