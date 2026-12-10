#![allow(dead_code, static_mut_refs)]

mod libwayland_client;
mod libwayland_egl;
mod libxkbcommon;

mod clipboard;
mod decorations;
mod drag_n_drop;
mod extensions;
mod keycodes;
mod shm;

use crate::{wl_request, wl_request_constructor};
use libwayland_client::*;
use libwayland_egl::*;
use libxkbcommon::*;

use crate::{
    event::{EventHandler, KeyCode, KeyMods, MouseButton},
    native::{egl, NativeDisplayData, Request},
};

use core::time::Duration;
use std::collections::HashMap;

fn wl_fixed_to_double(f: i32) -> f32 {
    (f as f32) / 256.0
}

/// A thing to pass around within *void pointer of wayland's event handler
struct WaylandPayload {
    client: LibWaylandClient,
    display: *mut wl_display,
    registry: *mut wl_registry,
    // this is libwayland-egl.so, a library with ~4 functions
    // not the libEGL.so(which will be loaded, but not here)
    egl: LibWaylandEgl,
    xkb: LibXkbCommon,
    compositor: *mut wl_compositor,
    subcompositor: *mut wl_subcompositor,
    xdg_toplevel: *mut extensions::xdg_shell::xdg_toplevel,
    xdg_wm_base: *mut extensions::xdg_shell::xdg_wm_base,
    surface: *mut wl_surface,
    viewporter: *mut extensions::viewporter::wp_viewporter,
    shm: *mut wl_shm,
    seat: *mut wl_seat,
    data_device_manager: *mut wl_data_device_manager,
    data_device: *mut wl_data_device,
    xkb_context: *mut xkb_context,
    xkb_state: *mut xkb_state,
    xkb_compose_table: *mut xkb_compose_table,
    xkb_compose_state: *mut xkb_compose_state,
    compose_preediting: bool,
    /// An input method composition is showing; keys go to it, not to chars.
    ime_preediting: bool,
    /// text-input-v3 events are double-buffered until `done`.
    ime_pending_preedit: Option<(String, i32, i32)>,
    ime_pending_commit: Option<String>,
    /// Caret rectangle in physical window pixels.
    ime_rect: (f32, f32, f32, f32),
    keymap: XkbKeymap,

    egl_window: *mut wl_egl_window,
    pointer_context: PointerContext,
    keyboard: *mut wl_keyboard,
    touch: *mut wl_touch,
    touch_positions: HashMap<core::ffi::c_int, InputPosition>,
    focused_window: *mut wl_surface,
    decoration_manager: *mut extensions::xdg_decoration::zxdg_decoration_manager_v1,
    decorations: decorations::Decorations,

    text_input_manager: *mut extensions::text_input::zwp_text_input_manager_v3,
    text_input: *mut extensions::text_input::zwp_text_input_v3,

    events: Vec<WaylandEvent>,
    keyboard_context: KeyboardContext,
    drag_n_drop: drag_n_drop::WaylandDnD,
    update_requested: bool,
}

fn dead_keysym_to_char(keysym: u32) -> Option<char> {
    match keysym {
        0xfe50 => Some('`'),
        0xfe51 => Some('´'),
        0xfe52 => Some('^'),
        0xfe53 => Some('~'),
        0xfe54 => Some('¯'),
        0xfe55 => Some('˘'),
        0xfe56 => Some('˙'),
        0xfe57 => Some('¨'),
        0xfe58 => Some('˚'),
        0xfe59 => Some('˝'),
        0xfe5a => Some('ˇ'),
        0xfe5b => Some('¸'),
        0xfe5c => Some('˛'),
        _ => None,
    }
}

impl WaylandPayload {
    unsafe fn process_key_event(
        &mut self,
        key: core::ffi::c_uint,
        repeat: bool,
    ) { unsafe {
        let libxkb = &mut self.xkb;
        let keymap = &self.keymap;
        let xkb_state = self.xkb_state;
        let keymods = keymap.get_keymods(libxkb, xkb_state);

        let keysym_raw = libxkb.keymap_key_get_sym_without_mod(keymap.xkb_keymap, key + 8);
        let keycode = keycodes::translate_keysym(keysym_raw);
        self.events.push(WaylandEvent::KeyDown(keycode, keymods, repeat));

        if self.ime_preediting {
            return;
        }

        let keysym = (libxkb.xkb_state_key_get_one_sym)(xkb_state, key + 8);

        let compose_state = self.xkb_compose_state;
        if !compose_state.is_null() {
            (libxkb.xkb_compose_state_feed)(compose_state, keysym);
            let status = (libxkb.xkb_compose_state_get_status)(compose_state);
            match status {
                XKB_COMPOSE_COMPOSING => {
                    let mut buf = [0u8; 64];
                    let len = (libxkb.xkb_compose_state_get_utf8)(
                        compose_state,
                        buf.as_mut_ptr() as *mut _,
                        buf.len(),
                    );
                    let preedit_str = if len > 0 {
                        std::str::from_utf8(&buf[..len as usize]).unwrap_or("").to_string()
                    } else if let Some(c) = dead_keysym_to_char(keysym) {
                        c.to_string()
                    } else {
                        let chr = (libxkb.xkb_keysym_to_utf32)(keysym);
                        if chr > 0 && chr < 0xFE00 {
                            char::from_u32(chr).map(|c| c.to_string()).unwrap_or_default()
                        } else {
                            String::new()
                        }
                    };
                    self.compose_preediting = true;
                    let cursor_pos = preedit_str.len();
                    self.events
                        .push(WaylandEvent::ImePreedit(preedit_str, cursor_pos));
                    return;
                }
                XKB_COMPOSE_COMPOSED => {
                    let mut buf = [0u8; 64];
                    let len = (libxkb.xkb_compose_state_get_utf8)(
                        compose_state,
                        buf.as_mut_ptr() as *mut _,
                        buf.len(),
                    );
                    if self.compose_preediting {
                        self.compose_preediting = false;
                        self.events.push(WaylandEvent::ImePreedit(String::new(), 0));
                    }
                    (libxkb.xkb_compose_state_reset)(compose_state);

                    if len > 0 {
                        if let Ok(composed_str) = std::str::from_utf8(&buf[..len as usize]) {
                            for ch in composed_str.chars() {
                                self.events.push(WaylandEvent::Char(ch, keymods, repeat));
                            }
                            return;
                        }
                    }
                }
                XKB_COMPOSE_CANCELLED => {
                    if self.compose_preediting {
                        self.compose_preediting = false;
                        self.events.push(WaylandEvent::ImePreedit(String::new(), 0));
                    }
                    (libxkb.xkb_compose_state_reset)(compose_state);
                }
                XKB_COMPOSE_NOTHING
                    if self.compose_preediting => {
                        self.compose_preediting = false;
                        self.events.push(WaylandEvent::ImePreedit(String::new(), 0));
                    }
                _ => {}
            }
        }

        let chr = (libxkb.xkb_keysym_to_utf32)(keysym);
        if chr > 0 {
            if let Some(chr) = char::from_u32(chr) {
                self.events.push(WaylandEvent::Char(chr, keymods, repeat));
            }
        }
    }}
    /// Poll new events, `blocking` specifies whether it should block until a new event is
    /// available
    // needs to combine both the Wayland events and the key repeat events
    // the implementation is translated from glfw
    unsafe fn poll_new_event(&mut self, blocking: bool) { unsafe {
        let mut fds = [
            libc::pollfd {
                fd: (self.client.wl_display_get_fd)(self.display),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: self.keyboard_context.timerfd,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        (self.client.wl_display_flush)(self.display);
        while (self.client.wl_display_prepare_read)(self.display) != 0 {
            (self.client.wl_display_dispatch_pending)(self.display);
            (self.client.wl_display_flush)(self.display);
        }
        if libc::poll(fds.as_mut_ptr(), 2, if blocking { i32::MAX } else { 0 }) > 0 {
            // if the Wayland display has events available
            if fds[0].revents & libc::POLLIN == 1 {
                (self.client.wl_display_read_events)(self.display);
                (self.client.wl_display_dispatch_pending)(self.display);
            } else {
                (self.client.wl_display_cancel_read)(self.display);
            }
            // if key repeat takes place
            if fds[1].revents & libc::POLLIN == 1 {
                let mut count: [libc::size_t; 1] = [0];
                let n_bits = core::mem::size_of::<libc::size_t>();
                assert_eq!(
                    libc::read(
                        self.keyboard_context.timerfd,
                        count.as_mut_ptr() as _,
                        n_bits
                    ),
                    n_bits as _
                );
                for _ in 0..count[0] {
                    if let Some(key) = self.keyboard_context.repeated_key {
                        self.process_key_event(key, true);
                    }
                }
            }
        } else {
            (self.client.wl_display_cancel_read)(self.display);
        }
        let errno = (self.client.wl_display_get_error)(self.display);
        // A non-zero errno means the compositor decided that we need to die.
        // Nothing more we can do at this point :(
        // If we want the detailed error message, we need to run with `WAYLAND_DEBUG=client`, since
        // the message string is not accessible to us.
        match errno {
            0 => (),
            libc::EPROTO => {
                let mut interface: *const wl_interface = std::ptr::null();
                let mut id = 0;
                let code = (self.client.wl_display_get_protocol_error)(
                    self.display,
                    &mut interface,
                    &mut id,
                );
                let name = core::ffi::CStr::from_ptr((*interface).name)
                    .to_str()
                    .unwrap();
                panic!(
                    "Wayland protocol error at {}#{} with code {}",
                    name, id, code
                )
            }
            _ => {
                panic!("Wayland display error with code {}", errno)
            }
        }
    }}
    unsafe fn init_data_device(&mut self) { unsafe {
        self.data_device = wl_request_constructor!(
            self.client,
            self.data_device_manager,
            WL_DATA_DEVICE_MANAGER_GET_DATA_DEVICE,
            self.client.wl_data_device_interface,
            self.seat
        );
        assert!(!self.data_device.is_null());
        DATA_DEVICE_LISTENER.data_offer = data_device_handle_data_offer;
        DATA_DEVICE_LISTENER.enter = drag_n_drop::data_device_handle_enter;
        DATA_DEVICE_LISTENER.leave = drag_n_drop::data_device_handle_leave;
        DATA_DEVICE_LISTENER.motion = drag_n_drop::data_device_handle_motion;
        DATA_DEVICE_LISTENER.drop = drag_n_drop::data_device_handle_drop;
        DATA_DEVICE_LISTENER.selection = clipboard::data_device_handle_selection;
        (self.client.wl_proxy_add_listener)(
            self.data_device as _,
            &DATA_DEVICE_LISTENER as *const _ as _,
            self as *mut _ as _,
        );
    }}
    unsafe fn init_pointer_context(&mut self) { unsafe {
        if !self.pointer_context.cursor_shape_manager.is_null() {
            self.pointer_context.cursor_shape_device = wl_request_constructor!(
                self.client,
                self.pointer_context.cursor_shape_manager,
                extensions::cursor::CURSOR_SHAPE_MANAGER_GET_POINTER,
                &extensions::cursor::wp_cursor_shape_device_v1_interface,
                self.pointer_context.pointer
            );
            assert!(!self.pointer_context.cursor_shape_device.is_null());
        } else {
            eprintln!("Wayland compositor does not support cursor shape");
        }
    }}
    unsafe fn init_text_input(&mut self) { unsafe {
        if self.text_input_manager.is_null() || self.seat.is_null() {
            return;
        }
        self.text_input = wl_request_constructor!(
            self.client,
            self.text_input_manager,
            extensions::text_input::zwp_text_input_manager_v3::get_text_input,
            &extensions::text_input::zwp_text_input_v3_interface,
            self.seat
        ) as *mut extensions::text_input::zwp_text_input_v3;
        if self.text_input.is_null() {
            eprintln!("Failed to create zwp_text_input_v3");
            return;
        }
        TEXT_INPUT_LISTENER.enter = text_input_handle_enter;
        TEXT_INPUT_LISTENER.leave = text_input_handle_leave;
        TEXT_INPUT_LISTENER.preedit_string = text_input_handle_preedit_string;
        TEXT_INPUT_LISTENER.commit_string = text_input_handle_commit_string;
        TEXT_INPUT_LISTENER.delete_surrounding_text = text_input_handle_delete_surrounding_text;
        TEXT_INPUT_LISTENER.done = text_input_handle_done;
        (self.client.wl_proxy_add_listener)(
            self.text_input as _,
            &TEXT_INPUT_LISTENER as *const _ as _,
            self as *mut _ as _,
        );
    }}

    unsafe fn set_fullscreen(&mut self, full: bool) { unsafe {
        if full {
            wl_request!(
                self.client,
                self.xdg_toplevel,
                extensions::xdg_shell::xdg_toplevel::set_fullscreen,
                std::ptr::null_mut::<wl_output>()
            );
        } else {
            wl_request!(
                self.client,
                self.xdg_toplevel,
                extensions::xdg_shell::xdg_toplevel::unset_fullscreen
            );
        }
    }}
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RepeatInfo {
    Repeat { delay: Duration, gap: Duration },
    NoRepeat,
}

impl Default for RepeatInfo {
    // default value copied from winit
    fn default() -> Self {
        Self::Repeat {
            delay: Duration::from_millis(200),
            gap: Duration::from_millis(40),
        }
    }
}

// key repeat in Wayland needs to be handled by the client
// `KeyboardContext` is mostly for tracking the currently repeated key
// Note that apparently `timerfd` is not unix compliant and only available on linux
struct KeyboardContext {
    enter_serial: Option<core::ffi::c_uint>,
    repeat_info: RepeatInfo,
    /// This is the actual key being sent by Wayland, not `keysym` or Miniquad `Keycode`
    repeated_key: Option<core::ffi::c_uint>,
    timerfd: core::ffi::c_int,
}

fn new_itimerspec() -> libc::itimerspec {
    libc::itimerspec {
        it_interval: libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
        it_value: libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
    }
}

impl KeyboardContext {
    fn new() -> Self {
        Self {
            enter_serial: None,
            repeat_info: Default::default(),
            repeated_key: None,
            timerfd: unsafe { libc::timerfd_create(libc::CLOCK_MONOTONIC, libc::TFD_CLOEXEC) },
        }
    }
    fn track_key_down(&mut self, key: core::ffi::c_uint) {
        let mut timer = new_itimerspec();
        match self.repeat_info {
            RepeatInfo::Repeat { delay, gap } => {
                self.repeated_key = Some(key);
                timer.it_interval.tv_sec = gap.as_secs() as _;
                timer.it_interval.tv_nsec = gap.subsec_nanos() as _;
                timer.it_value.tv_sec = delay.as_secs() as _;
                timer.it_value.tv_nsec = delay.subsec_nanos() as _;
            }
            RepeatInfo::NoRepeat => self.repeated_key = None,
        }
        unsafe {
            libc::timerfd_settime(self.timerfd, 0, &timer, core::ptr::null_mut());
        }
    }
    fn track_key_up(&mut self, key: core::ffi::c_uint) {
        if self.repeated_key == Some(key) {
            self.repeated_key = None;
            unsafe {
                libc::timerfd_settime(self.timerfd, 0, &new_itimerspec(), core::ptr::null_mut());
            }
        }
    }
    unsafe fn generate_key_repeat_events(
        &self,
        libxkb: &mut LibXkbCommon,
        keymap: &XkbKeymap,
        xkb_state: *mut xkb_state,
        events: &mut Vec<WaylandEvent>,
    ) { unsafe {
        if let Some(key) = self.repeated_key {
            self.generate_key_events(libxkb, keymap, xkb_state, key, true, events)
        }
    }}
    unsafe fn generate_key_events(
        &self,
        libxkb: &mut LibXkbCommon,
        keymap: &XkbKeymap,
        xkb_state: *mut xkb_state,
        key: core::ffi::c_uint,
        repeat: bool,
        events: &mut Vec<WaylandEvent>,
    ) { unsafe {
        let keymods = keymap.get_keymods(libxkb, xkb_state);

        // The keycodes in Miniquad are obtained without modifiers
        let keysym = libxkb.keymap_key_get_sym_without_mod(keymap.xkb_keymap, key + 8);
        let keycode = keycodes::translate_keysym(keysym);
        events.push(WaylandEvent::KeyDown(keycode, keymods, repeat));

        // To obtain the underlying character, we do need to provide the modifiers
        let keysym = (libxkb.xkb_state_key_get_one_sym)(xkb_state, key + 8);
        let chr = (libxkb.xkb_keysym_to_utf32)(keysym);
        if chr > 0 {
            if let Some(chr) = char::from_u32(chr) {
                events.push(WaylandEvent::Char(chr, keymods, repeat));
            }
        }
    }}
}

struct PointerContext {
    pointer: *mut wl_pointer,
    enter_serial: Option<core::ffi::c_uint>,
    // Buttons carry no coordinates; keep the last absolute position in logical units.
    logical_position: (f32, f32),
    /// Wayland does not remember what cursor icon a window has; if the cursor leaves and comes
    /// back, it will not be reset to what icon it had unless we keep track of it.
    cursor_icon: Option<crate::CursorIcon>,
    /// Wayland requires that only the window with focus can set the cursor. So if we don't have
    /// the focus yet, we queue the cursor icon and apply it once we regain focus.
    queued_cursor_icon: Option<Option<crate::CursorIcon>>,
    cursor_shape_manager: *mut extensions::cursor::wp_cursor_shape_manager_v1,
    cursor_shape_device: *mut extensions::cursor::wp_cursor_shape_device_v1,
    pointer_constraints: *mut extensions::cursor::zwp_pointer_constraints_v1,
    locked_pointer: *mut extensions::cursor::zwp_locked_pointer_v1,
    relative_pointer_manager: *mut extensions::cursor::zwp_relative_pointer_manager_v1,
    relative_pointer: *mut extensions::cursor::zwp_relative_pointer_v1,
}
impl PointerContext {
    fn new() -> Self {
        Self {
            pointer: std::ptr::null_mut(),
            enter_serial: None,
            logical_position: (0., 0.),
            cursor_icon: Some(crate::CursorIcon::Default),
            queued_cursor_icon: None,
            cursor_shape_manager: std::ptr::null_mut(),
            cursor_shape_device: std::ptr::null_mut(),
            pointer_constraints: std::ptr::null_mut(),
            locked_pointer: std::ptr::null_mut(),
            relative_pointer_manager: std::ptr::null_mut(),
            relative_pointer: std::ptr::null_mut(),
        }
    }
    unsafe fn set_cursor_with_serial(
        &mut self,
        client: &mut LibWaylandClient,
        icon: Option<crate::CursorIcon>,
        serial: core::ffi::c_uint,
    ) { unsafe {
        self.cursor_icon = icon;
        if let Some(icon) = icon {
            if !self.cursor_shape_device.is_null() {
                wl_request!(
                    client,
                    self.cursor_shape_device,
                    extensions::cursor::CURSOR_SHAPE_DEVICE_SET_SHAPE,
                    serial,
                    extensions::cursor::translate_cursor(icon)
                );
            }
        } else {
            wl_request!(
                client,
                self.pointer,
                WL_POINTER_SET_CURSOR,
                serial,
                std::ptr::null_mut::<wl_surface>(),
                0,
                0
            );
        }
    }}
    fn handle_enter(&mut self, client: &mut LibWaylandClient, serial: core::ffi::c_uint) {
        self.enter_serial = Some(serial);
        let change = self.queued_cursor_icon.take().unwrap_or(self.cursor_icon);
        unsafe {
            self.set_cursor_with_serial(client, change, serial);
        }
    }
    /// Change the cursor to the given icon (or hide it if `None` is passed)
    /// If the window currently does not have focus, the change will be queued and applied once the
    /// window regains focus
    fn set_cursor(&mut self, client: &mut LibWaylandClient, icon: Option<crate::CursorIcon>) {
        if let Some(serial) = self.enter_serial {
            unsafe {
                self.set_cursor_with_serial(client, icon, serial);
            }
        } else {
            self.queued_cursor_icon = Some(icon);
        }
    }
    unsafe fn set_grab(&mut self, data: *mut std::ffi::c_void, grab: bool) { unsafe {
        let display: &mut WaylandPayload = &mut *(data as *mut _);
        if grab {
            if self.locked_pointer.is_null() {
                if !self.pointer_constraints.is_null() {
                    self.locked_pointer = wl_request_constructor!(
                        display.client,
                        self.pointer_constraints,
                        extensions::cursor::POINTER_CONSTRAINTS_LOCK_POINTER,
                        &extensions::cursor::zwp_locked_pointer_v1_interface,
                        display.surface,
                        self.pointer,
                        std::ptr::null_mut::<wl_region>(),
                        extensions::cursor::zwp_pointer_constraints_v1_lifetime_PERSISTENT
                    );
                    assert!(!self.locked_pointer.is_null());
                } else {
                    eprintln!("Wayland compositor does not support locked pointer");
                }
            }

            if self.relative_pointer.is_null() {
                if !self.relative_pointer_manager.is_null() {
                    self.relative_pointer = wl_request_constructor!(
                        display.client,
                        self.relative_pointer_manager,
                        extensions::cursor::RELATIVE_POINTER_MANAGER_GET_RELATIVE_POINTER,
                        &extensions::cursor::zwp_relative_pointer_v1_interface,
                        self.pointer
                    );
                    assert!(!self.relative_pointer.is_null());
                    (RELATIVE_POINTER_LISTENER.relative_motion) =
                        relative_pointer_handle_relative_motion;
                    (display.client.wl_proxy_add_listener)(
                        self.relative_pointer as _,
                        &RELATIVE_POINTER_LISTENER as *const _ as _,
                        data,
                    );
                } else {
                    eprintln!("Wayland compositor does not support relative pointer");
                }
            }
        } else {
            if !self.locked_pointer.is_null() {
                wl_request!(display.client, self.locked_pointer, 0);
                (display.client.wl_proxy_destroy)(self.locked_pointer as _);
                self.locked_pointer = std::ptr::null_mut();
            }
            if !self.relative_pointer.is_null() {
                wl_request!(display.client, self.relative_pointer, 0);
                (display.client.wl_proxy_destroy)(self.relative_pointer as _);
                self.relative_pointer = std::ptr::null_mut();
            }
        }
    }}
}

static mut SEAT_LISTENER: wl_seat_listener = wl_seat_listener::dummy();
static mut KEYBOARD_LISTENER: wl_keyboard_listener = wl_keyboard_listener::dummy();
static mut POINTER_LISTENER: wl_pointer_listener = wl_pointer_listener::dummy();
static mut TOUCH_LISTENER: wl_touch_listener = wl_touch_listener::dummy();
static mut OUTPUT_LISTENER: wl_output_listener = wl_output_listener::dummy();
static mut DATA_DEVICE_LISTENER: wl_data_device_listener = wl_data_device_listener::dummy();
static mut DATA_OFFER_LISTENER: wl_data_offer_listener = wl_data_offer_listener::dummy();
static mut XDG_WM_BASE_LISTENER: extensions::xdg_shell::xdg_wm_base_listener =
    extensions::xdg_shell::xdg_wm_base_listener::dummy();
static mut RELATIVE_POINTER_LISTENER: extensions::cursor::zwp_relative_pointer_v1_listener =
    extensions::cursor::zwp_relative_pointer_v1_listener::dummy();
static mut TEXT_INPUT_LISTENER: extensions::text_input::zwp_text_input_v3_listener =
    extensions::text_input::zwp_text_input_v3_listener::dummy();

unsafe extern "C" fn seat_handle_capabilities(
    data: *mut std::ffi::c_void,
    seat: *mut wl_seat,
    caps: wl_seat_capability,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);

    if caps & wl_seat_capability_WL_SEAT_CAPABILITY_POINTER != 0 {
        display.pointer_context.pointer = wl_request_constructor!(
            display.client,
            seat,
            WL_SEAT_GET_POINTER,
            display.client.wl_pointer_interface
        );
        assert!(!display.pointer_context.pointer.is_null());
        POINTER_LISTENER.enter = pointer_handle_enter;
        POINTER_LISTENER.axis = pointer_handle_axis;
        POINTER_LISTENER.motion = pointer_handle_motion;
        POINTER_LISTENER.button = pointer_handle_button;
        POINTER_LISTENER.leave = pointer_handle_leave;
        (display.client.wl_proxy_add_listener)(
            display.pointer_context.pointer as _,
            &POINTER_LISTENER as *const _ as _,
            data,
        );
    }

    if caps & wl_seat_capability_WL_SEAT_CAPABILITY_KEYBOARD != 0 {
        display.keyboard = wl_request_constructor!(
            display.client,
            seat,
            WL_SEAT_GET_KEYBOARD,
            display.client.wl_keyboard_interface
        );
        assert!(!display.keyboard.is_null());
        KEYBOARD_LISTENER.enter = keyboard_handle_enter;
        KEYBOARD_LISTENER.keymap = keyboard_handle_keymap;
        KEYBOARD_LISTENER.repeat_info = keyboard_handle_repeat_info;
        KEYBOARD_LISTENER.key = keyboard_handle_key;
        KEYBOARD_LISTENER.modifiers = keyboard_handle_modifiers;
        KEYBOARD_LISTENER.leave = keyboard_handle_leave;
        (display.client.wl_proxy_add_listener)(
            display.keyboard as _,
            &KEYBOARD_LISTENER as *const _ as _,
            data,
        );
    }

    if caps & wl_seat_capability_WL_SEAT_CAPABILITY_TOUCH != 0 {
        display.touch = wl_request_constructor!(
            display.client,
            seat,
            WL_SEAT_GET_TOUCH,
            display.client.wl_touch_interface
        );
        assert!(!display.touch.is_null());
        TOUCH_LISTENER.down = touch_handle_down;
        TOUCH_LISTENER.up = touch_handle_up;
        TOUCH_LISTENER.motion = touch_handle_motion;
        TOUCH_LISTENER.cancel = touch_handle_cancel;
        (display.client.wl_proxy_add_listener)(
            display.touch as _,
            &TOUCH_LISTENER as *const _ as _,
            data,
        );
    }
}}

#[derive(Clone, Copy)]
struct InputPosition {
    x: f32,
    y: f32,
    scale: f32,
}

impl InputPosition {
    fn from_logical((x, y): (f32, f32), scale: f32) -> Self {
        Self {
            x: x * scale,
            y: y * scale,
            scale,
        }
    }
}

enum WaylandEvent {
    KeyDown(KeyCode, KeyMods, bool),
    KeyUp(KeyCode, KeyMods),
    Char(char, KeyMods, bool),
    PointerMotion(InputPosition),
    PointerEnter(InputPosition),
    PointerLeave,
    RawMotion(f32, f32),
    PointerButton(MouseButton, bool, InputPosition),
    PointerAxis(f32, f32),
    Touch(crate::TouchPhase, u64, InputPosition, f64),
    /// The dropped files' URI list, and where, in logical pixels.
    FilesDropped(String, (f32, f32)),
    Resize(f32, f32),
    WindowMinimized,
    WindowRestored,
    FrameCompleted,
    ImePreedit(String, usize),
    ImeCommit(Option<String>),
}

unsafe extern "C" fn keyboard_handle_keymap(
    data: *mut ::core::ffi::c_void,
    _wl_keyboard: *mut wl_keyboard,
    _format: u32,
    fd: i32,
    size: u32,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    let map_shm = libc::mmap(
        std::ptr::null_mut::<std::ffi::c_void>(),
        size as usize,
        libc::PROT_READ,
        libc::MAP_PRIVATE,
        fd,
        0,
    );
    assert!(map_shm != libc::MAP_FAILED);
    (display.xkb.xkb_keymap_unref)(display.keymap.xkb_keymap);
    display.keymap.xkb_keymap = (display.xkb.xkb_keymap_new_from_string)(
        display.xkb_context,
        map_shm as *mut libc::FILE,
        1,
        0,
    );
    libc::munmap(map_shm, size as usize);
    libc::close(fd);
    display.keymap.cache_mod_indices(&mut display.xkb);
    (display.xkb.xkb_state_unref)(display.xkb_state);
    display.xkb_state = (display.xkb.xkb_state_new)(display.keymap.xkb_keymap);
    if !display.xkb_compose_state.is_null() {
        (display.xkb.xkb_compose_state_reset)(display.xkb_compose_state);
    }
}}
unsafe extern "C" fn keyboard_handle_enter(
    data: *mut ::core::ffi::c_void,
    _wl_keyboard: *mut wl_keyboard,
    serial: ::core::ffi::c_uint,
    _surface: *mut wl_surface,
    _keys: *mut wl_array,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    // Needed for setting the clipboard
    display.keyboard_context.enter_serial = Some(serial);
    display.events.push(WaylandEvent::WindowRestored);
}}
unsafe extern "C" fn keyboard_handle_leave(
    data: *mut ::core::ffi::c_void,
    _wl_keyboard: *mut wl_keyboard,
    _serial: u32,
    _surface: *mut wl_surface,
) { unsafe {
    // Clear modifiers
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    (display.xkb.xkb_state_update_mask)(display.xkb_state, 0, 0, 0, 0, 0, 0);
    display.keyboard_context.repeated_key = None;
    display.keyboard_context.enter_serial = None;
    if display.compose_preediting {
        display.compose_preediting = false;
        display.events.push(WaylandEvent::ImePreedit(String::new(), 0));
    }
    if !display.xkb_compose_state.is_null() {
        (display.xkb.xkb_compose_state_reset)(display.xkb_compose_state);
    }
    display.events.push(WaylandEvent::WindowMinimized);
}}
unsafe extern "C" fn keyboard_handle_key(
    data: *mut ::core::ffi::c_void,
    _wl_keyboard: *mut wl_keyboard,
    _serial: u32,
    _time: u32,
    key: u32,
    state: wl_keyboard_key_state,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    let libxkb = &mut display.xkb;
    let xkb_keymap = display.keymap.xkb_keymap;
    let xkb_state = display.xkb_state;
    // https://wayland-book.com/seat/keyboard.html
    // To translate this to an XKB scancode, you must add 8 to the evdev scancode.
    let keysym = libxkb.keymap_key_get_sym_without_mod(xkb_keymap, key + 8);
    let keycode = keycodes::translate_keysym(keysym);
    let keymods = display.keymap.get_keymods(libxkb, xkb_state);
    match state {
        0 => {
            display.keyboard_context.track_key_up(key);
            display.events.push(WaylandEvent::KeyUp(keycode, keymods));
        }
        1 | 2 => {
            let repeat = state == 2;
            let should_repeat = (libxkb.xkb_keymap_key_repeats)(xkb_keymap, key + 8) == 1;
            if !repeat && should_repeat {
                display.keyboard_context.track_key_down(key);
            }
            display.process_key_event(key, repeat);
        }
        _ => {
            eprintln!("Unknown wl_keyboard::key_state");
        }
    };
}}
unsafe extern "C" fn keyboard_handle_modifiers(
    data: *mut ::core::ffi::c_void,
    _wl_keyboard: *mut wl_keyboard,
    _serial: u32,
    mods_depressed: u32,
    mods_latched: u32,
    mods_locked: u32,
    group: u32,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    (display.xkb.xkb_state_update_mask)(
        display.xkb_state,
        mods_depressed,
        mods_latched,
        mods_locked,
        0,
        0,
        group,
    );
}}
unsafe extern "C" fn keyboard_handle_repeat_info(
    data: *mut ::core::ffi::c_void,
    _wl_keyboard: *mut wl_keyboard,
    rate: i32,
    delay: i32,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    display.keyboard_context.repeat_info = if rate == 0 {
        RepeatInfo::NoRepeat
    } else {
        RepeatInfo::Repeat {
            delay: Duration::from_millis(delay as u64),
            gap: Duration::from_micros(1_000_000 / rate as u64),
        }
    };
}}

unsafe extern "C" fn pointer_handle_enter(
    data: *mut ::core::ffi::c_void,
    _wl_pointer: *mut wl_pointer,
    serial: u32,
    surface: *mut wl_surface,
    surface_x: i32,
    surface_y: i32,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    display.focused_window = surface;
    if surface == display.surface {
        let scale = crate::native_display().lock().unwrap().dpi_scale;
        let logical = (wl_fixed_to_double(surface_x), wl_fixed_to_double(surface_y));
        display.pointer_context.logical_position = logical;
        let position = InputPosition::from_logical(logical, scale);
        display.events.push(WaylandEvent::PointerEnter(position));
        display
            .pointer_context
            .handle_enter(&mut display.client, serial);
    }
}}

unsafe extern "C" fn pointer_handle_leave(
    data: *mut ::core::ffi::c_void,
    _wl_pointer: *mut wl_pointer,
    _serial: u32,
    surface: *mut wl_surface,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    display.pointer_context.enter_serial = None;
    if surface == display.surface {
        display.events.push(WaylandEvent::PointerLeave);
    }
}}

unsafe extern "C" fn pointer_handle_motion(
    data: *mut ::core::ffi::c_void,
    _wl_pointer: *mut wl_pointer,
    _time: u32,
    surface_x: i32,
    surface_y: i32,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    if display.focused_window == display.surface {
        let scale = crate::native_display().lock().unwrap().dpi_scale;
        let logical = (wl_fixed_to_double(surface_x), wl_fixed_to_double(surface_y));
        display.pointer_context.logical_position = logical;
        let position = InputPosition::from_logical(logical, scale);
        display.events.push(WaylandEvent::PointerMotion(position));
    }
}}
unsafe extern "C" fn pointer_handle_button(
    data: *mut ::core::ffi::c_void,
    _wl_pointer: *mut wl_pointer,
    _serial: u32,
    _time: u32,
    button: u32,
    state: u32,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    if display.focused_window == display.surface {
        // The code is defined in the kernel's linux/input-event-codes.h header file, e.g. BTN_LEFT
        let button = match button {
            272 => MouseButton::Left,
            273 => MouseButton::Right,
            274 => MouseButton::Middle,
            _ => MouseButton::Unknown,
        };
        let scale = crate::native_display().lock().unwrap().dpi_scale;
        let position = InputPosition::from_logical(display.pointer_context.logical_position, scale);
        display
            .events
            .push(WaylandEvent::PointerButton(button, state == 1, position));
    }
}}
unsafe extern "C" fn pointer_handle_axis(
    data: *mut ::core::ffi::c_void,
    _wl_pointer: *mut wl_pointer,
    _time: u32,
    axis: u32,
    value: i32,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    let mut value = wl_fixed_to_double(value);
    // https://wayland-book.com/seat/pointer.html
    if axis == 0 {
        // Vertical scroll
        // Wayland defines the direction differently to miniquad so lets flip it
        value = -value;
        display.events.push(WaylandEvent::PointerAxis(0.0, value));
    } else if axis == 1 {
        // Horizontal scroll
        display.events.push(WaylandEvent::PointerAxis(value, 0.0));
    }
}}

unsafe extern "C" fn relative_pointer_handle_relative_motion(
    data: *mut ::core::ffi::c_void,
    _relative_pointer: *mut extensions::cursor::zwp_relative_pointer_v1,
    _utime_hi: core::ffi::c_uint,
    _utime_lo: core::ffi::c_uint,
    dx: wl_fixed_t,
    dy: wl_fixed_t,
    _dx_unaccel: wl_fixed_t,
    _dy_unaccel: wl_fixed_t,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    if display.focused_window == display.surface {
        // From wl_fixed_to_double(), it simply divides by 256
        let dx = wl_fixed_to_double(dx);
        let dy = wl_fixed_to_double(dy);
        display.events.push(WaylandEvent::RawMotion(dx, dy));
    }
}}

unsafe extern "C" fn output_handle_scale(
    _data: *mut std::ffi::c_void,
    _output: *mut wl_output,
    factor: core::ffi::c_int,
) {
    let mut d = crate::native_display().try_lock().unwrap();
    if d.high_dpi {
        let dpi_scale = d.dpi_scale as i32;
        d.screen_width = d.screen_width / dpi_scale * factor;
        d.screen_height = d.screen_height / dpi_scale * factor;
        d.dpi_scale = factor as _;
    }
}

unsafe extern "C" fn touch_handle_down(
    data: *mut std::ffi::c_void,
    _touch: *mut wl_touch,
    _serial: core::ffi::c_uint,
    time: core::ffi::c_uint,
    surface: *mut wl_surface,
    id: core::ffi::c_int,
    x: wl_fixed_t,
    y: wl_fixed_t,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    display.focused_window = surface;
    if display.focused_window == display.surface {
        let scale = crate::native_display().lock().unwrap().dpi_scale;
        let logical = (wl_fixed_to_double(x), wl_fixed_to_double(y));
        let position = InputPosition::from_logical(logical, scale);
        display.touch_positions.insert(id, position);
        display.events.push(WaylandEvent::Touch(
            crate::TouchPhase::Started,
            id as _,
            position,
            time as f64 / 1000.,
        ));
    }
}}

unsafe extern "C" fn touch_handle_motion(
    data: *mut std::ffi::c_void,
    _touch: *mut wl_touch,
    time: core::ffi::c_uint,
    id: core::ffi::c_int,
    x: wl_fixed_t,
    y: wl_fixed_t,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    if display.focused_window == display.surface {
        let scale = crate::native_display().lock().unwrap().dpi_scale;
        let logical = (wl_fixed_to_double(x), wl_fixed_to_double(y));
        let position = InputPosition::from_logical(logical, scale);
        display.touch_positions.insert(id, position);
        display.events.push(WaylandEvent::Touch(
            crate::TouchPhase::Moved,
            id as _,
            position,
            time as f64 / 1000.,
        ));
    }
}}

unsafe extern "C" fn touch_handle_up(
    data: *mut std::ffi::c_void,
    _touch: *mut wl_touch,
    _serial: core::ffi::c_uint,
    time: core::ffi::c_uint,
    id: core::ffi::c_int,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    if display.focused_window == display.surface {
        if let Some(position) = display.touch_positions.remove(&id) {
            display.events.push(WaylandEvent::Touch(
                crate::TouchPhase::Ended,
                id as _,
                position,
                time as f64 / 1000.,
            ));
        }
    }
}}

unsafe extern "C" fn touch_handle_cancel(data: *mut std::ffi::c_void, _touch: *mut wl_touch) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    for (id, position) in display.touch_positions.drain() {
        display.events.push(WaylandEvent::Touch(
            crate::TouchPhase::Cancelled,
            id as _,
            position,
            0.0,
        ));
    }
}}

unsafe extern "C" fn text_input_handle_enter(
    data: *mut core::ffi::c_void,
    _text_input: *mut extensions::text_input::zwp_text_input_v3,
    _surface: *mut wl_surface,
) { unsafe {
    // The compositor forgets the state when focus leaves; send it again.
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    text_input_sync(display);
}}

unsafe extern "C" fn text_input_handle_leave(
    data: *mut core::ffi::c_void,
    _text_input: *mut extensions::text_input::zwp_text_input_v3,
    _surface: *mut wl_surface,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    if display.ime_preediting {
        display.ime_preediting = false;
        display.events.push(WaylandEvent::ImePreedit(String::new(), 0));
    }
}}

unsafe extern "C" fn text_input_handle_preedit_string(
    data: *mut core::ffi::c_void,
    _text_input: *mut extensions::text_input::zwp_text_input_v3,
    text: *const core::ffi::c_char,
    cursor_begin: core::ffi::c_int,
    cursor_end: core::ffi::c_int,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    let preedit = if text.is_null() {
        String::new()
    } else {
        core::ffi::CStr::from_ptr(text).to_string_lossy().into_owned()
    };
    display.ime_pending_preedit = Some((preedit, cursor_begin, cursor_end));
}}

unsafe extern "C" fn text_input_handle_commit_string(
    data: *mut core::ffi::c_void,
    _text_input: *mut extensions::text_input::zwp_text_input_v3,
    text: *const core::ffi::c_char,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    if !text.is_null() {
        display.ime_pending_commit =
            Some(core::ffi::CStr::from_ptr(text).to_string_lossy().into_owned());
    }
}}

unsafe extern "C" fn text_input_handle_delete_surrounding_text(
    _data: *mut core::ffi::c_void,
    _text_input: *mut extensions::text_input::zwp_text_input_v3,
    _before_length: core::ffi::c_uint,
    _after_length: core::ffi::c_uint,
) {
    // Surrounding text is not sent, so input methods have nothing to delete.
}

unsafe extern "C" fn text_input_handle_done(
    data: *mut core::ffi::c_void,
    _text_input: *mut extensions::text_input::zwp_text_input_v3,
    _serial: core::ffi::c_uint,
) { unsafe {
    // Apply the batch in protocol order: commit, then the new preedit. A
    // batch without preedit_string clears the preedit.
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    if let Some(commit) = display.ime_pending_commit.take() {
        display.events.push(WaylandEvent::ImeCommit(Some(commit)));
    }
    let (preedit, begin, end) = display
        .ime_pending_preedit
        .take()
        .unwrap_or_else(|| (String::new(), -1, -1));
    // Byte offsets; -1 hides the caret, so put it at the end.
    let caret = if begin < 0 || end < 0 {
        preedit.len()
    } else {
        end as usize
    };
    let caret = crate::text_input::byte_to_utf16(&preedit, caret);
    if !preedit.is_empty() || display.ime_preediting {
        display.ime_preediting = !preedit.is_empty();
        display.events.push(WaylandEvent::ImePreedit(preedit, caret));
    }
}}

/// Send the session's enable state, content type, and caret rectangle.
unsafe fn text_input_sync(display: &mut WaylandPayload) { unsafe {
    use extensions::text_input::zwp_text_input_v3 as ti;
    if display.text_input.is_null() {
        return;
    }
    let config = crate::text_input::session().filter(|config| !config.read_only);
    match config {
        Some(config) => {
            let (hint, purpose) = content_type(&config);
            wl_request!(display.client, display.text_input, ti::enable);
            wl_request!(display.client, display.text_input, ti::set_content_type, hint, purpose);
            let scale = crate::native_display().lock().unwrap().dpi_scale.max(1.);
            let (x, y, w, h) = display.ime_rect;
            wl_request!(
                display.client,
                display.text_input,
                ti::set_cursor_rectangle,
                (x / scale).round() as i32,
                (y / scale).round() as i32,
                (w / scale).round().max(1.) as i32,
                (h / scale).round().max(1.) as i32
            );
        }
        None => {
            wl_request!(display.client, display.text_input, ti::disable);
        }
    }
    wl_request!(display.client, display.text_input, ti::commit);
}}

/// zwp_text_input_v3 content hint flags and purpose for a session.
fn content_type(config: &crate::TextInputConfig) -> (u32, u32) {
    use crate::{TextInputCapitalization as C, TextInputKind as K};
    const COMPLETION: u32 = 0x1;
    const SPELLCHECK: u32 = 0x2;
    const AUTO_CAPITALIZATION: u32 = 0x4;
    const UPPERCASE: u32 = 0x10;
    const TITLECASE: u32 = 0x20;
    const HIDDEN_TEXT: u32 = 0x40;
    const SENSITIVE_DATA: u32 = 0x80;
    const MULTILINE: u32 = 0x200;
    let mut hint = match config.capitalization {
        C::None => 0,
        C::Characters => UPPERCASE,
        C::Words => TITLECASE,
        C::Sentences => AUTO_CAPITALIZATION,
    };
    if config.autocorrect {
        hint |= COMPLETION | SPELLCHECK;
    }
    let purpose = match config.kind {
        K::Text | K::Search => 0,
        K::Multiline => {
            hint |= MULTILINE;
            0
        }
        K::Number => 2,
        K::Decimal => 3,
        K::Phone => 4,
        K::Url => 5,
        K::Email => 6,
        K::Password => {
            hint = HIDDEN_TEXT | SENSITIVE_DATA;
            8
        }
    };
    (hint, purpose)
}

unsafe extern "C" fn registry_add_object(
    data: *mut std::ffi::c_void,
    registry: *mut wl_registry,
    name: u32,
    interface: *const ::core::ffi::c_char,
    version: u32,
) { unsafe {
    let display: &mut WaylandPayload = &mut *(data as *mut _);

    let interface = std::ffi::CStr::from_ptr(interface).to_str().unwrap();
    match interface {
        "wl_output" => {
            let wl_output: *mut wl_output = display.client.wl_registry_bind(
                registry,
                name,
                display.client.wl_output_interface,
                3.min(version),
            ) as _;
            assert!(!wl_output.is_null());
            OUTPUT_LISTENER.scale = output_handle_scale;
            (display.client.wl_proxy_add_listener)(
                wl_output as _,
                &OUTPUT_LISTENER as *const _ as _,
                display as *mut _ as _,
            );
        }
        "wl_compositor" => {
            display.compositor = display.client.wl_registry_bind(
                registry,
                name,
                display.client.wl_compositor_interface,
                3.min(version),
            ) as _;
            assert!(!display.compositor.is_null());
            display.surface = wl_request_constructor!(
                display.client,
                display.compositor,
                WL_COMPOSITOR_CREATE_SURFACE,
                display.client.wl_surface_interface
            );
            assert!(!display.surface.is_null());
        }
        "wl_subcompositor" => {
            display.subcompositor = display.client.wl_registry_bind(
                registry,
                name,
                display.client.wl_subcompositor_interface,
                1,
            ) as _;
            assert!(!display.subcompositor.is_null());
        }
        "xdg_wm_base" => {
            display.xdg_wm_base = display.client.wl_registry_bind(
                registry,
                name,
                &extensions::xdg_shell::xdg_wm_base_interface,
                1,
            ) as _;
            assert!(!display.xdg_wm_base.is_null());
            XDG_WM_BASE_LISTENER.ping = xdg_wm_base_handle_ping;
            (display.client.wl_proxy_add_listener)(
                display.xdg_wm_base as _,
                &XDG_WM_BASE_LISTENER as *const _ as _,
                display as *mut _ as _,
            );
        }
        "zxdg_decoration_manager" | "zxdg_decoration_manager_v1" => {
            display.decoration_manager = display.client.wl_registry_bind(
                registry,
                name,
                &extensions::xdg_decoration::zxdg_decoration_manager_v1_interface,
                1,
            ) as _;
        }
        "wp_viewporter" => {
            display.viewporter = display.client.wl_registry_bind(
                registry,
                name,
                &extensions::viewporter::wp_viewporter_interface,
                1,
            ) as _;
        }
        "wp_cursor_shape_manager_v1" => {
            display.pointer_context.cursor_shape_manager = display.client.wl_registry_bind(
                registry,
                name,
                &extensions::cursor::wp_cursor_shape_manager_v1_interface as _,
                1,
            ) as _;
        }
        "zwp_pointer_constraints_v1" => {
            display.pointer_context.pointer_constraints = display.client.wl_registry_bind(
                registry,
                name,
                &extensions::cursor::zwp_pointer_constraints_v1_interface as _,
                1,
            ) as _;
        }
        "zwp_relative_pointer_manager_v1" => {
            display.pointer_context.relative_pointer_manager = display.client.wl_registry_bind(
                registry,
                name,
                &extensions::cursor::zwp_relative_pointer_manager_v1_interface as _,
                1,
            ) as _;
        }
        "wl_shm" => {
            display.shm =
                display
                    .client
                    .wl_registry_bind(registry, name, display.client.wl_shm_interface, 1)
                    as _;
        }
        "wl_seat" => {
            let seat_version = 4.min(version);
            display.seat = display.client.wl_registry_bind(
                registry,
                name,
                display.client.wl_seat_interface,
                seat_version,
            ) as _;
            assert!(!display.seat.is_null());
            SEAT_LISTENER.capabilities = seat_handle_capabilities;
            (display.client.wl_proxy_add_listener)(
                display.seat as _,
                &SEAT_LISTENER as *const _ as _,
                data,
            );
        }
        "wl_data_device_manager" => {
            display.data_device_manager = display.client.wl_registry_bind(
                registry,
                name,
                display.client.wl_data_device_manager_interface,
                3,
            ) as _;
            assert!(!display.data_device_manager.is_null());
        }
        "zwp_text_input_manager_v3" => {
            display.text_input_manager = display.client.wl_registry_bind(
                registry,
                name,
                &extensions::text_input::zwp_text_input_manager_v3_interface,
                1.min(version),
            ) as _;
        }

        _ => {}
    }
}}

unsafe extern "C" fn xdg_wm_base_handle_ping(
    data: *mut std::ffi::c_void,
    toplevel: *mut extensions::xdg_shell::xdg_wm_base,
    serial: u32,
) { unsafe {
    assert!(!data.is_null());
    let payload: &mut WaylandPayload = &mut *(data as *mut _);

    wl_request!(
        payload.client,
        toplevel,
        extensions::xdg_shell::xdg_wm_base::pong,
        serial
    );
}}

unsafe extern "C" fn data_device_handle_data_offer(
    data: *mut ::core::ffi::c_void,
    data_device: *mut wl_data_device,
    data_offer: *mut wl_data_offer,
) { unsafe {
    DATA_OFFER_LISTENER.source_actions = drag_n_drop::data_offer_handle_source_actions;
    let display: &mut WaylandPayload = &mut *(data as *mut _);
    assert_eq!(data_device, display.data_device);
    (display.client.wl_proxy_add_listener)(
        data_offer as _,
        &DATA_OFFER_LISTENER as *const _ as _,
        data,
    );
}}

pub fn run<F>(conf: &crate::conf::Conf, f: &mut Option<F>) -> Option<()>
where
    F: 'static + FnOnce() -> Box<dyn EventHandler>,
{
    unsafe {
        let client = LibWaylandClient::try_load().ok()?;
        let egl = LibWaylandEgl::try_load().ok()?;
        let xkb = LibXkbCommon::try_load().ok()?;

        let wdisplay = (client.wl_display_connect)(std::ptr::null_mut());
        if wdisplay.is_null() {
            eprintln!("Failed to connect to Wayland display.");
            return None;
        }

        let registry: *mut wl_registry = wl_request_constructor!(
            client,
            wdisplay,
            WL_DISPLAY_GET_REGISTRY,
            client.wl_registry_interface
        );
        assert!(!registry.is_null());

        let xkb_context = (xkb.xkb_context_new)(0);

        let locale = std::env::var("LC_ALL")
            .or_else(|_| std::env::var("LC_CTYPE"))
            .or_else(|_| std::env::var("LANG"))
            .unwrap_or_else(|_| "C".to_string());
        let locale_c = std::ffi::CString::new(locale).unwrap_or_else(|_| std::ffi::CString::new("C").unwrap());

        let xkb_compose_table = if !xkb_context.is_null() {
            (xkb.xkb_compose_table_new_from_locale)(
                xkb_context,
                locale_c.as_ptr(),
                XKB_COMPOSE_COMPILE_NO_FLAGS,
            )
        } else {
            std::ptr::null_mut()
        };

        let xkb_compose_state = if !xkb_compose_table.is_null() {
            (xkb.xkb_compose_state_new)(xkb_compose_table, XKB_COMPOSE_STATE_NO_FLAGS)
        } else {
            std::ptr::null_mut()
        };

        let mut display = WaylandPayload {
            client,
            display: wdisplay,
            registry,
            egl,
            xkb,
            compositor: std::ptr::null_mut(),
            subcompositor: std::ptr::null_mut(),
            xdg_toplevel: std::ptr::null_mut(),
            xdg_wm_base: std::ptr::null_mut(),
            surface: std::ptr::null_mut(),
            viewporter: std::ptr::null_mut(),
            shm: std::ptr::null_mut(),
            seat: std::ptr::null_mut(),
            data_device_manager: std::ptr::null_mut(),
            data_device: std::ptr::null_mut(),
            xkb_context,
            keymap: Default::default(),
            xkb_state: std::ptr::null_mut(),
            xkb_compose_table,
            xkb_compose_state,
            compose_preediting: false,
            ime_preediting: false,
            ime_pending_preedit: None,
            ime_pending_commit: None,
            ime_rect: (0., 0., 0., 0.),
            egl_window: std::ptr::null_mut(),
            keyboard: std::ptr::null_mut(),
            touch: std::ptr::null_mut(),
            touch_positions: HashMap::new(),
            focused_window: std::ptr::null_mut(),
            decoration_manager: std::ptr::null_mut(),
            decorations: decorations::Decorations::None,
            text_input_manager: std::ptr::null_mut(),
            text_input: std::ptr::null_mut(),
            events: Vec::new(),
            pointer_context: PointerContext::new(),
            keyboard_context: KeyboardContext::new(),
            drag_n_drop: Default::default(),
            update_requested: true,
        };

        let mut registry_listener = wl_registry_listener::dummy();
        registry_listener.global = registry_add_object;
        (display.client.wl_proxy_add_listener)(
            display.registry as _,
            &registry_listener as *const _ as _,
            &mut display as *mut _ as _,
        );

        let (tx, rx) = std::sync::mpsc::channel();
        let clipboard = Box::new(clipboard::WaylandClipboard::new(&mut display as *mut _));
        crate::set_display(NativeDisplayData {
            high_dpi: conf.high_dpi,
            dpi_scale: 1., // At this point dpi_scale is not known to us
            blocking_event_loop: conf.platform.blocking_event_loop,
            ..NativeDisplayData::new(conf.window_width, conf.window_height, tx, clipboard)
        });

        (display.client.wl_display_dispatch)(display.display);
        (display.client.wl_display_dispatch)(display.display);

        display.init_data_device();
        display.init_pointer_context();
        display.init_text_input();

        let mut libegl = egl::LibEgl::try_load().ok()?;
        let (context, config, egl_display) = egl::create_egl_context(
            &mut libegl,
            wdisplay as *mut _,
            conf.platform.framebuffer_alpha,
            conf.sample_count,
        )
        .unwrap();

        {
            // At this point we have been told the dpi_scale
            let d = crate::native_display().try_lock().unwrap();
            display.egl_window = (display.egl.wl_egl_window_create)(
                display.surface as _,
                d.screen_width,
                d.screen_height,
            );
            wl_request!(
                display.client,
                display.surface,
                WL_SURFACE_SET_BUFFER_SCALE,
                d.dpi_scale as i32
            );
        }

        let egl_surface = (libegl.eglCreateWindowSurface)(
            egl_display,
            config,
            display.egl_window as _,
            std::ptr::null_mut(),
        );

        if egl_surface.is_null() {
            // == EGL_NO_SURFACE
            panic!("surface creation failed");
        }
        if (libegl.eglMakeCurrent)(egl_display, egl_surface, egl_surface, context) == 0 {
            panic!("eglMakeCurrent failed");
        }

        if (libegl.eglSwapInterval)(egl_display, conf.platform.swap_interval.unwrap_or(1)) == 0 {
            eprintln!("eglSwapInterval failed");
        }

        crate::native::gl::load_gl_funcs(|proc| {
            let name = std::ffi::CString::new(proc).unwrap();
            (libegl.eglGetProcAddress)(name.as_ptr() as _)
        });

        display.decorations = decorations::Decorations::new(&mut display, conf);
        assert!(!display.xdg_toplevel.is_null());

        display.decorations.set_title(
            &mut display.client,
            display.xdg_toplevel,
            conf.window_title.as_str(),
        );

        let wm_class = std::ffi::CString::new(conf.platform.linux_wm_class).unwrap();
        wl_request!(
            display.client,
            display.xdg_toplevel,
            extensions::xdg_shell::xdg_toplevel::set_app_id,
            wm_class.as_ptr()
        );

        if !conf.window_resizable {
            for set_size in [
                extensions::xdg_shell::xdg_toplevel::set_max_size,
                extensions::xdg_shell::xdg_toplevel::set_min_size,
            ] {
                wl_request!(
                    display.client,
                    display.xdg_toplevel,
                    set_size,
                    conf.window_width,
                    conf.window_height
                );
            }
        }

        if conf.fullscreen {
            display.set_fullscreen(true);
        }

        wl_request!(display.client, display.surface, WL_SURFACE_COMMIT);
        (display.client.wl_display_dispatch)(display.display);
        (display.client.wl_display_dispatch)(display.display);

        let mut event_handler = (f.take().unwrap())();

        // track cursor visibility and icon separately, so that we can show/hide cursor without resetting icon
        let mut cursor_icon = crate::CursorIcon::Default;
        let mut cursor_visible = true;

        while !crate::native_display().try_lock().unwrap().quit_ordered {
            while let Ok(request) = rx.try_recv() {
                match request {
                    Request::SetFullscreen(full) => {
                        display.set_fullscreen(full);
                    }
                    Request::ScheduleUpdate => display.update_requested = true,
                    Request::SetMouseCursor(icon) => {
                        cursor_icon = icon;
                        display
                            .pointer_context
                            .set_cursor(&mut display.client, cursor_visible.then_some(cursor_icon));
                    }
                    Request::SetCursorGrab(grab) => {
                        let payload = &mut display as *mut _ as _;
                        display.pointer_context.set_grab(payload, grab);
                    }
                    Request::ShowMouse(show) => {
                        cursor_visible = show;
                        display
                            .pointer_context
                            .set_cursor(&mut display.client, cursor_visible.then_some(cursor_icon));
                    }
                    Request::StartTextInput(_) | Request::StopTextInput => {
                        // The session itself is read from crate::text_input.
                        text_input_sync(&mut display);
                        if crate::text_input::session().is_none() && display.ime_preediting {
                            display.ime_preediting = false;
                            display.events.push(WaylandEvent::ImePreedit(String::new(), 0));
                        }
                    }
                    Request::SetTextInputRect { x, y, w, h }
                        if display.ime_rect != (x, y, w, h) => {
                            display.ime_rect = (x, y, w, h);
                            if crate::text_input::session().is_some() {
                                text_input_sync(&mut display);
                            }
                        }
                    Request::OpenFilePicker(picker) => {
                        crate::native::linux_file_picker::open(picker)
                    }
                    // TODO: implement the other events
                    _ => (),
                }
            }

            // If `blocking_event_loop` is set but an update is requested, we should still poll the
            // new events but continue without blocking
            // While a picker is open, poll: it hands its files over from a
            // thread of its own.
            let picking = crate::native::picker_open();
            let blocking = conf.platform.blocking_event_loop && !display.update_requested && !picking;
            display.poll_new_event(blocking);
            if crate::native::announce_picked_files(&mut *event_handler) {
                display.update_requested = true;
            } else if picking && conf.platform.blocking_event_loop && !display.update_requested {
                std::thread::sleep(Duration::from_millis(16));
            }

            for event in display.events.drain(..) {
                match event {
                    WaylandEvent::KeyDown(keycode, keymods, repeat) => {
                        event_handler.key_down_event(keycode, keymods, repeat)
                    }
                    WaylandEvent::KeyUp(keycode, keymods) => {
                        event_handler.key_up_event(keycode, keymods)
                    }
                    WaylandEvent::Char(chr, keymods, repeat) => {
                        event_handler.char_event(chr, keymods, repeat)
                    }
                    WaylandEvent::PointerEnter(InputPosition { x, y, scale }) => {
                        event_handler.input_event_dpi_scale(scale * crate::window::content_scale());
                        event_handler.mouse_enter_event(MouseButton::Unknown, x, y)
                    }
                    WaylandEvent::PointerLeave => event_handler.mouse_leave_event(),
                    WaylandEvent::PointerMotion(InputPosition { x, y, scale }) => {
                        event_handler.input_event_dpi_scale(scale * crate::window::content_scale());
                        event_handler.mouse_motion_event(x, y);
                    }
                    WaylandEvent::RawMotion(dx, dy) => {
                        event_handler.raw_mouse_motion(dx, dy);
                    }
                    WaylandEvent::PointerButton(button, state, InputPosition { x, y, scale }) => {
                        if state {
                            event_handler.input_event_dpi_scale(scale * crate::window::content_scale());
                            event_handler.mouse_button_down_event(button, x, y);
                        } else {
                            event_handler.input_event_dpi_scale(scale * crate::window::content_scale());
                            event_handler.mouse_button_up_event(button, x, y);
                        }
                    }
                    WaylandEvent::PointerAxis(x, y) => event_handler.mouse_wheel_event(x, y),
                    WaylandEvent::Touch(phase, id, InputPosition { x, y, scale }, time) => {
                        event_handler.input_event_dpi_scale(scale * crate::window::content_scale());
                        event_handler.touch_event(phase, id, x, y, time)
                    }
                    WaylandEvent::Resize(width, height) => {
                        event_handler.resize_event(width, height)
                    }
                    WaylandEvent::WindowMinimized => event_handler.window_minimized_event(),
                    WaylandEvent::WindowRestored => event_handler.window_restored_event(),
                    WaylandEvent::FrameCompleted => {
                        if !conf.platform.blocking_event_loop {
                            display.update_requested = true;
                        }
                    }
                    WaylandEvent::ImePreedit(text, cursor_pos) => {
                        event_handler.on_ime_preedit(&text, cursor_pos);
                    }
                    WaylandEvent::ImeCommit(text) => {
                        event_handler.on_ime_commit(text.as_deref());
                    }
                    WaylandEvent::FilesDropped(filenames, (x, y)) => {
                        let scale = crate::native_display().lock().unwrap().dpi_scale;
                        crate::native::take_dropped_files(
                            crate::native::uri_list_paths(&filenames),
                            Some((x * scale, y * scale)),
                        );
                        event_handler.files_dropped_event();
                    }
                }
            }

            {
                let d = crate::native_display().try_lock().unwrap();
                if d.quit_requested && !d.quit_ordered {
                    drop(d);
                    event_handler.quit_requested_event();
                    let mut d = crate::native_display().try_lock().unwrap();
                    if d.quit_requested {
                        d.quit_ordered = true
                    }
                }
            }

            if !conf.platform.blocking_event_loop || display.update_requested {
                display.update_requested = false;
                event_handler.update();
                event_handler.draw();
                (libegl.eglSwapBuffers)(egl_display, egl_surface);
            }
        }
    }

    Some(())
}
