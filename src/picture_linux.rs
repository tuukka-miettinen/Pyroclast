//! Decode with the Linux desktop's GdkPixbuf codecs, keeping the Rust crate dependency free.
use super::{Rgb, MAX_PIXELS};
use std::ffi::{c_char, c_void, CStr};
use std::ptr::null_mut;
type H = *mut c_void;
#[repr(C)]
struct Error { domain: u32, code: i32, message: *mut c_char }

#[link(name = "libgdk_pixbuf-2.0.so.0", kind = "dylib", modifiers = "+verbatim")]
extern "C" {
    fn gdk_pixbuf_loader_new() -> H;
    fn gdk_pixbuf_loader_write(loader: H, data: *const u8, size: usize, error: *mut *mut Error) -> i32;
    fn gdk_pixbuf_loader_close(loader: H, error: *mut *mut Error) -> i32;
    fn gdk_pixbuf_loader_set_size(loader: H, width: i32, height: i32);
    fn gdk_pixbuf_loader_get_pixbuf(loader: H) -> H;
    fn gdk_pixbuf_apply_embedded_orientation(pixbuf: H) -> H;
    fn gdk_pixbuf_get_width(pixbuf: H) -> i32;
    fn gdk_pixbuf_get_height(pixbuf: H) -> i32;
    fn gdk_pixbuf_get_n_channels(pixbuf: H) -> i32;
    fn gdk_pixbuf_get_rowstride(pixbuf: H) -> i32;
    fn gdk_pixbuf_get_bits_per_sample(pixbuf: H) -> i32;
    fn gdk_pixbuf_get_pixels(pixbuf: H) -> *mut u8;
}
#[link(name = "libgobject-2.0.so.0", kind = "dylib", modifiers = "+verbatim")]
extern "C" {
    fn g_object_unref(object: H);
    fn g_signal_connect_data(object: H, signal: *const c_char, callback: unsafe extern "C" fn(), data: H,
        destroy: Option<unsafe extern "C" fn(H, H)>, flags: u32) -> u64;
}
#[link(name = "libglib-2.0.so.0", kind = "dylib", modifiers = "+verbatim")]
extern "C" { fn g_error_free(error: *mut Error); }

struct Object(H);
impl Drop for Object { fn drop(&mut self) { if !self.0.is_null() { unsafe { g_object_unref(self.0); } } } }
unsafe fn message(error: *mut Error) -> String {
    if error.is_null() { return "the picture cannot be opened".into(); }
    let text = CStr::from_ptr((*error).message).to_string_lossy().into_owned();
    g_error_free(error);
    format!("the picture cannot be opened: {text}")
}
unsafe extern "C" fn size_prepared(loader: H, w: i32, h: i32, data: H) {
    if w <= 0 || h <= 0 || (w as usize).saturating_mul(h as usize) > MAX_PIXELS {
        *(data as *mut bool) = true;
        // Reject after loader_write, and prevent it allocating the full image meanwhile.
        gdk_pixbuf_loader_set_size(loader, 1, 1);
    }
}

pub fn open(data: &[u8]) -> Result<Rgb, String> {
    if data.is_empty() || data.len() > u32::MAX as usize { return Err("the picture is empty or too large".into()); }
    unsafe {
        let loader = Object(gdk_pixbuf_loader_new());
        if loader.0.is_null() { return Err("cannot create the Linux image decoder".into()); }
        let mut too_big = false;
        let callback = std::mem::transmute::<unsafe extern "C" fn(H, i32, i32, H), unsafe extern "C" fn()>(size_prepared);
        g_signal_connect_data(loader.0, c"size-prepared".as_ptr(), callback, &mut too_big as *mut bool as H, None, 0);
        let mut error = null_mut();
        let written = gdk_pixbuf_loader_write(loader.0, data.as_ptr(), data.len(), &mut error);
        if written == 0 {
            let text = message(error);
            gdk_pixbuf_loader_close(loader.0, null_mut());
            return Err(text);
        }
        if gdk_pixbuf_loader_close(loader.0, &mut error) == 0 { return Err(message(error)); }
        if too_big { return Err("the picture dimensions exceed the supported limit".into()); }
        let source = gdk_pixbuf_loader_get_pixbuf(loader.0);
        if source.is_null() { return Err("the picture has no frame".into()); }
        let pixbuf = Object(gdk_pixbuf_apply_embedded_orientation(source));
        if pixbuf.0.is_null() { return Err("cannot orient the picture".into()); }
        let (w, h) = (gdk_pixbuf_get_width(pixbuf.0) as usize, gdk_pixbuf_get_height(pixbuf.0) as usize);
        let channels = gdk_pixbuf_get_n_channels(pixbuf.0) as usize;
        let stride = gdk_pixbuf_get_rowstride(pixbuf.0) as usize;
        if w == 0 || h == 0 || w.saturating_mul(h) > MAX_PIXELS || ![3, 4].contains(&channels)
            || gdk_pixbuf_get_bits_per_sample(pixbuf.0) != 8 || stride < w * channels { return Err("unsupported picture layout".into()); }
        let pixels = gdk_pixbuf_get_pixels(pixbuf.0);
        if pixels.is_null() { return Err("the picture has no pixels".into()); }
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h { for x in 0..w {
            let p = pixels.add(y * stride + x * channels);
            let alpha = if channels == 4 { *p.add(3) as u32 } else { 255 };
            for c in 0..3 { out.push(((*p.add(c) as u32 * alpha + 255 * (255 - alpha) + 127) / 255) as u8); }
        } }
        Ok(Rgb { w, h, px: out })
    }
}
