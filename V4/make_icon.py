"""Draw the app icon: "RC" in white on a blue rounded tile.

Writes app/assets/icon.ico (16-256 px, for Windows: installer, shortcuts,
Apps list) and app/assets/icon.png (512 px, the window icon).
usage: python make_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "app" / "assets"
TOP, BOTTOM = (88, 166, 255), (31, 87, 214)       # theme accent -> deeper blue
FONTS = [r"C:\Windows\Fonts\seguibl.ttf", r"C:\Windows\Fonts\arialbd.ttf"]


def tile(size: int) -> Image.Image:
    big = size * 4                                  # draw large, then shrink: smooth edges
    grad = Image.new("RGBA", (big, big))
    px = grad.load()
    for y in range(big):
        t = y / (big - 1)
        c = tuple(round(a + (b - a) * t) for a, b in zip(TOP, BOTTOM)) + (255,)
        for x in range(big):
            px[x, y] = c
    mask = Image.new("L", (big, big), 0)
    pad = round(big * 0.04)
    ImageDraw.Draw(mask).rounded_rectangle((pad, pad, big - pad, big - pad),
                                           radius=round(big * 0.22), fill=255)
    img = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    img.paste(grad, (0, 0), mask)
    font_path = next(p for p in FONTS if Path(p).is_file())
    font = ImageFont.truetype(font_path, round(big * 0.50))
    d = ImageDraw.Draw(img)
    l, t, r, b = d.textbbox((0, 0), "RC", font=font)
    x = (big - (r - l)) / 2 - l
    y = (big - (b - t)) / 2 - t
    d.text((x + big * 0.012, y + big * 0.018), "RC", font=font, fill=(10, 30, 80, 90))
    d.text((x, y), "RC", font=font, fill=(255, 255, 255, 255))
    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tile(512).save(OUT / "icon.png")
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    big = tile(256)
    big.save(OUT / "icon.ico", sizes=[(s, s) for s in sizes],
             append_images=[tile(s) for s in sizes if s != 256])
    print("wrote", OUT / "icon.ico", "and", OUT / "icon.png")


if __name__ == "__main__":
    main()
