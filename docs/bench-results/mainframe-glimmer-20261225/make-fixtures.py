from pathlib import Path
import base64,zlib,struct,hashlib
def picture(w, h, colour):
    rows = b"".join(b"\0" + b"".join(bytes(colour(x, y)) for x in range(w)) for y in range(h))
    part = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")).decode()}}

def pattern(x,y):
    return ((x*21^y*31)&255, (x//7*17+y//17*79)&255, (x*29-y*23)&255)
for w,h in [(280,280),(729,517),(1344,896),(1792,1792)]:
    path=Path(f"fixture{w}.png")
    data=base64.b64decode(picture(w,h,pattern)["image_url"]["url"].split(",")[1])
    with path.open("xb") as f:f.write(data)
    print(path,hashlib.sha256(data).hexdigest())
