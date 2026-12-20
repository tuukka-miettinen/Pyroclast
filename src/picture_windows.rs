use super::{Rgb, MAX_PIXELS};
use std::ffi::c_void;
use std::ptr::{null, null_mut};

// ---------------------------------------------------------------- opening the file (Windows Imaging Component)
type Com = *mut *const usize; // an object starts with the address of its table of functions
#[repr(C)] #[derive(Clone, Copy)] struct Guid(u32, u16, u16, [u8; 8]);
#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(r: *mut c_void, kind: u32) -> i32;
    fn CoCreateInstance(class: *const Guid, outer: *mut c_void, ctx: u32, id: *const Guid, out: *mut Com) -> i32;
    fn PropVariantClear(v: *mut c_void) -> i32;
}
const FACTORY: Guid = Guid(0xcacaf262, 0x9370, 0x4615, [0xa1, 0x3b, 0x9f, 0x55, 0x39, 0xda, 0x4c, 0x0a]);
const I_FACTORY: Guid = Guid(0xec5ec8a9, 0xc395, 0x4314, [0x9c, 0x77, 0x54, 0xd7, 0xa9, 0x35, 0xff, 0x70]);
const BGRA: Guid = Guid(0x6fddc324, 0x4e03, 0x4bfe, [0xb1, 0x85, 0x3d, 0x77, 0x76, 0x8d, 0xc9, 0x0f]);
struct Obj(Com);
impl Drop for Obj { fn drop(&mut self) { if !self.0.is_null() { call!(self.0, 2); } } }
macro_rules! call { ($o:expr, $slot:expr $(, $a:expr => $t:ty)*) => { unsafe { let o: Com = $o; std::mem::transmute::<usize, unsafe extern "system" fn(Com $(, $t)*) -> i32>(*(*o).add($slot))(o $(, $a)*) } } }
use call;

/// Any format Windows knows: PNG, JPEG, WebP, GIF (first frame), BMP, TIFF, and HEIC where its codec is installed.
pub fn open(data: &[u8]) -> Result<Rgb, String> {
    let ck = |r: i32, what: &str| if r < 0 { Err(format!("the picture cannot be opened: {what} (Windows error {r:#x})")) } else { Ok(()) };
    if data.is_empty() || data.len() > u32::MAX as usize { return Err("the picture is empty or too large".into()); }
    unsafe { CoInitializeEx(null_mut(), 0) };
    let (mut f, mut s, mut d, mut p, mut c) = (Obj(null_mut()), Obj(null_mut()), Obj(null_mut()), Obj(null_mut()), Obj(null_mut()));
    ck(unsafe { CoCreateInstance(&FACTORY, null_mut(), 1, &I_FACTORY, &mut f.0) }, "no imaging component")?;
    ck(call!(f.0, 14, &mut s.0 => *mut Com), "no stream")?;
    ck(call!(s.0, 16, data.as_ptr() => *const u8, data.len() as u32 => u32), "no stream")?;
    ck(call!(f.0, 4, s.0 => Com, null() => *const Guid, 0 => u32, &mut d.0 => *mut Com), "its format is unknown or damaged")?;
    ck(call!(d.0, 13, 0 => u32, &mut p.0 => *mut Com), "it has no frame")?;
    let (mut w, mut h) = (0u32, 0u32);
    ck(call!(p.0, 3, &mut w => *mut u32, &mut h => *mut u32), "its size is unknown")?;
    let (w, h) = (w as usize, h as usize);
    if w == 0 || h == 0 || w.saturating_mul(h) > MAX_PIXELS { return Err(format!("a picture of {w} x {h} pixels is not supported")); }
    ck(call!(f.0, 10, &mut c.0 => *mut Com), "no converter")?;
    ck(call!(c.0, 8, p.0 => Com, &BGRA => *const Guid, 0 => u32, null_mut() => *mut c_void, 0.0 => f64, 0 => u32), "its colours cannot be converted")?;
    let mut px = vec![0u8; w * h * 4];
    ck(call!(c.0, 7, null() => *const c_void, (w * 4) as u32 => u32, px.len() as u32 => u32, px.as_mut_ptr() => *mut u8), "it is damaged")?;
    // clear parts become white, as in the model's own preparation
    let rgb = |x: usize, y: usize| { let p = &px[(y * w + x) * 4..][..4]; let a = p[3] as u32; [p[2], p[1], p[0]].map(|c| ((c as u32 * a + 255 * (255 - a) + 127) / 255) as u8) };
    let turn = orientation(p.0);
    let (ow, oh) = if turn >= 5 { (h, w) } else { (w, h) };
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..oh { for x in 0..ow {
        out.extend(match turn { 2 => rgb(w - 1 - x, y), 3 => rgb(w - 1 - x, h - 1 - y), 4 => rgb(x, h - 1 - y), 5 => rgb(y, x), 6 => rgb(y, h - 1 - x), 7 => rgb(w - 1 - y, h - 1 - x), 8 => rgb(w - 1 - y, x), _ => rgb(x, y) });
    } }
    Ok(Rgb { w: ow, h: oh, px: out })
}
/// How a camera was held (EXIF, 1 to 8); photos are stored unturned.
fn orientation(frame: Com) -> u16 {
    let mut m = Obj(null_mut());
    if call!(frame, 8, &mut m.0 => *mut Com) < 0 || m.0.is_null() { return 1; }
    let name: Vec<u16> = "/app1/ifd/{ushort=274}\0".encode_utf16().collect();
    let mut v = [0u64; 3]; // PROPVARIANT: type, then the value 8 bytes on
    if call!(m.0, 5, name.as_ptr() => *const u16, v.as_mut_ptr() => *mut u64) < 0 { return 1; }
    let r = if v[0] as u16 == 18 { v[1] as u16 } else { 1 };
    unsafe { PropVariantClear(v.as_mut_ptr() as _) };
    r
}
