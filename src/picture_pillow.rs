use super::*;
// Linux has no Windows Imaging Component. Python 3 with Pillow opens PNG, JPEG, WebP, GIF (first frame), BMP and TIFF,
// and applies the EXIF orientation the WIC path read itself.
const DECODER: &str = r#"
import sys, io, struct
try:
    from PIL import Image, ImageOps
except Exception as e:
    print("no Pillow: %s" % e, file=sys.stderr); sys.exit(3)
try:
    im = Image.open(io.BytesIO(sys.stdin.buffer.read()))
    if im.width * im.height > int(sys.argv[1]):
        raise ValueError("image exceeds pixel limit")
    im.load()
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    sys.stdout.buffer.write(struct.pack("<II", im.width, im.height) + im.tobytes())
except Exception as e:
    print("%s" % e, file=sys.stderr); sys.exit(2)
"#;

/// Any format Pillow knows: PNG, JPEG, WebP, GIF (first frame), BMP, TIFF; the orientation tag is applied.
pub fn open(data: &[u8]) -> Result<Rgb, String> {
    if data.is_empty() || data.len() > u32::MAX as usize { return Err("the picture is empty or too large".into()); }
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("python3").args(["-c", DECODER]).arg(MAX_PIXELS.to_string()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
        .map_err(|e| format!("the picture decoder is not available: {e}"))?;
    let fed = child.stdin.take().unwrap().write_all(data); // fails if Python stops early, and then says why below
    let out = child.wait_with_output().map_err(|e| format!("the picture cannot be opened: {e}"))?;
    if !out.status.success() {
        return Err(format!("the picture cannot be opened: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    fed.map_err(|e| format!("the picture cannot be opened: {e}"))?;
    let o = out.stdout;
    if o.len() < 8 { return Err("the picture cannot be opened: no answer".into()); }
    let (w, h) = (u32::from_le_bytes(o[0..4].try_into().unwrap()) as usize, u32::from_le_bytes(o[4..8].try_into().unwrap()) as usize);
    if w == 0 || h == 0 || w.saturating_mul(h) > MAX_PIXELS { return Err(format!("a picture of {w} x {h} pixels is not supported")); }
    let px = &o[8..];
    if px.len() < w * h * 4 { return Err("the picture is damaged".into()); }
    // clear parts become white, as in the model's own preparation
    let rgb = |x: usize, y: usize| { let p = &px[(y * w + x) * 4..][..4]; let a = p[3] as u32; [p[0], p[1], p[2]].map(|c| ((c as u32 * a + 255 * (255 - a) + 127) / 255) as u8) };
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h { for x in 0..w { out.extend(rgb(x, y)); } }
    Ok(Rgb { w, h, px: out })
}
