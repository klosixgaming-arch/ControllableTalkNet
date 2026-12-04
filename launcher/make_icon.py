"""Generate multi-size studio .ico icon for ControllableTalkNet2.exe."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO = Path(r"A:\ControllableTalkNet2.0")
OUT_ICO = REPO / "assets" / "app_icon.ico"
OUT_PNG = Path(r"C:\Users\Mega\.gemini\antigravity\brain\11319ce8-28e6-4036-9728-9faf37d3f939\scratch\app_icon_preview.png")

SIZE = 512
img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
px = img.load()

# Diagonal purple (#7c5cff) -> cyan (#22d3ee) gradient inside rounded squircle
c1 = (124, 92, 255)
c2 = (34, 211, 238)
for y in range(SIZE):
    for x in range(SIZE):
        t = (x + y) / (2.0 * (SIZE - 1))
        r = int(c1[0] + (c2[0] - c1[0]) * t)
        g = int(c1[1] + (c2[1] - c1[1]) * t)
        b = int(c1[2] + (c2[2] - c1[2]) * t)
        px[x, y] = (r, g, b, 255)

# Rounded square alpha mask
mask = Image.new("L", (SIZE, SIZE), 0)
mdraw = ImageDraw.Draw(mask)
pad = 16
mdraw.rounded_rectangle([pad, pad, SIZE - pad, SIZE - pad], radius=112, fill=255)
img.putalpha(mask)

draw = ImageDraw.Draw(img)

# Subtle dark glass inner plate for high contrast
draw.rounded_rectangle(
    [42, 42, SIZE - 42, SIZE - 42],
    radius=92,
    fill=(15, 20, 34, 155),
    outline=(255, 255, 255, 55),
    width=4,
)

# Studio audio waveform bars (upper half)
bar_heights = [46, 98, 152, 118, 170, 128, 86, 52]
bar_w = 24
gap = 18
total_w = len(bar_heights) * bar_w + (len(bar_heights) - 1) * gap
start_x = (SIZE - total_w) // 2
center_y = 188
for i, h in enumerate(bar_heights):
    x0 = start_x + i * (bar_w + gap)
    y0 = center_y - h // 2
    y1 = center_y + h // 2
    frac = i / max(1, len(bar_heights) - 1)
    col = (
        int(180 + (34 - 180) * frac),
        int(150 + (225 - 150) * frac),
        int(255 + (245 - 255) * frac),
        255,
    )
    draw.rounded_rectangle([x0, y0, x0 + bar_w, y1], radius=12, fill=col)

# Bold "CTN 2" text across lower half
font = None
for fp in [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
]:
    if Path(fp).exists():
        font = ImageFont.truetype(fp, 126)
        break
if font is None:
    font = ImageFont.load_default()

label = "CTN 2"
bbox = draw.textbbox((0, 0), label, font=font)
tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
tx = (SIZE - tw) // 2 - bbox[0]
ty = 318 - bbox[1]
draw.text((tx, ty + 4), label, font=font, fill=(0, 0, 0, 120))
draw.text((tx, ty), label, font=font, fill=(255, 255, 255, 255))

OUT_ICO.parent.mkdir(parents=True, exist_ok=True)
img.save(str(OUT_PNG))
img.save(str(OUT_ICO), format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
print(f"Saved icon: {OUT_ICO} ({OUT_ICO.stat().st_size} bytes)")
