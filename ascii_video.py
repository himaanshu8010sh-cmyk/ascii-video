"""
ASCII animation video maker.

Usage:
  python ascii_video.py input.mp4 output.mp4            # video -> ASCII video
  python ascii_video.py photo.jpg output.mp4            # photo -> animated ASCII video

Install:  pip install opencv-python pillow numpy
"""
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CHARS = " .:-=+*#%@"          # dark -> bright
COLS = 160                     # more columns = more detail
BG = (5, 5, 25)                # dark navy background
FG = (235, 235, 235)           # light text
FPS = 24
IMAGE_SECONDS = 6              # length when input is a photo


def get_font():
    for name in ("DejaVuSansMono.ttf", "consola.ttf", "Menlo.ttc", "Courier New.ttf"):
        try:
            return ImageFont.truetype(name, 12)
        except OSError:
            pass
    return ImageFont.load_default()


FONT = get_font()
CW = max(1, int(FONT.getlength("A")))
CH = FONT.getbbox("Ag")[3] + 1


def to_ascii_frame(gray):
    h, w = gray.shape
    rows = int(h / w * COLS * CW / CH)
    small = cv2.resize(gray, (COLS, rows), interpolation=cv2.INTER_AREA)
    small = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(small)
    idx = (small.astype(np.float32) / 255 * (len(CHARS) - 1)).astype(int)
    img = Image.new("RGB", (COLS * CW, rows * CH), BG)
    draw = ImageDraw.Draw(img)
    for y, row in enumerate(idx):
        draw.text((0, y * CH), "".join(CHARS[i] for i in row), font=FONT, fill=FG)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def animate_still(gray, t):
    """Add life to a single photo: slow zoom, drifting scanline, flicker."""
    h, w = gray.shape
    zoom = 1.0 + 0.05 * np.sin(t * 0.8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0.8 * np.sin(t * 0.6), zoom)
    g = cv2.warpAffine(gray, M, (w, h), borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    scan = int((t * 0.25 % 1) * h)
    g[max(0, scan - 6):scan + 6] *= 1.35                      # moving scanline
    g += np.random.normal(0, 10, g.shape)                     # grain
    g *= 0.95 + 0.05 * np.sin(t * 12)                         # flicker
    return np.clip(g, 0, 255).astype(np.uint8)


def main(src, dst):
    img = cv2.imread(src)
    writer = None

    def write(frame):
        nonlocal writer
        if writer is None:
            hh, ww = frame.shape[:2]
            writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (ww, hh))
        writer.write(frame)

    if img is not None:                                       # photo mode
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for i in range(FPS * IMAGE_SECONDS):
            write(to_ascii_frame(animate_still(gray, i / FPS)))
    else:                                                     # video mode
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            sys.exit(f"Cannot open {src}")
        global FPS
        FPS = cap.get(cv2.CAP_PROP_FPS) or FPS
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            write(to_ascii_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        cap.release()

    if writer:
        writer.release()
    print("Saved", dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python ascii_video.py input.(mp4|jpg|png) output.mp4")
    main(sys.argv[1], sys.argv[2])
