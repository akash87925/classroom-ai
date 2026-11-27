import os
from pathlib import Path
from PIL import Image, ImageDraw

public_dir = Path(r"c:\Users\akash\OneDrive\Desktop\akashakashmajor\classroom_behaviour_detection\frontend\public")
public_dir.mkdir(parents=True, exist_ok=True)

# Generate favicon.svg
svg_content = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" fill="none">
  <rect width="512" height="512" rx="128" fill="#080D0A"/>
  <rect x="16" y="16" width="480" height="480" rx="112" stroke="#10b981" stroke-width="8" stroke-opacity="0.3"/>
  <circle cx="256" cy="256" r="160" fill="url(#grad)" fill-opacity="0.15" stroke="#10b981" stroke-width="20"/>
  <circle cx="256" cy="256" r="80" fill="#10b981"/>
  <circle cx="230" cy="230" r="28" fill="#ffffff" fill-opacity="0.8"/>
  <path d="M120 256C160 170 352 170 392 256C352 342 160 342 120 256Z" stroke="#34d399" stroke-width="16" stroke-linecap="round"/>
  <defs>
    <radialGradient id="grad" cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(256 256) rotate(90) scale(160)">
      <stop stop-color="#10b981"/>
      <stop offset="1" stop-color="#059669" stop-opacity="0"/>
    </radialGradient>
  </defs>
</svg>'''

(public_dir / "favicon.svg").write_text(svg_content, encoding="utf-8")
print("Saved favicon.svg")

def create_icon(size: int, is_maskable: bool = False) -> Image.Image:
    img = Image.new("RGBA", (size, size), (8, 13, 10, 255))
    draw = ImageDraw.Draw(img)
    
    # Scale helper
    def s(v):
        return int(v * size / 512)
    
    pad = s(64) if is_maskable else s(24)
    # Background rounded container
    # Draw glow circle
    cx, cy = size // 2, size // 2
    r_outer = s(160) - (pad // 2 if is_maskable else 0)
    draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], outline=(16, 185, 129, 255), width=max(2, s(16)))
    
    # Eye curve
    # Inner iris
    r_inner = s(75) - (pad // 4 if is_maskable else 0)
    draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=(16, 185, 129, 255))
    
    # Catchlight pupil
    r_pupil = s(24)
    px, py = cx - s(24), cy - s(24)
    draw.ellipse([px - r_pupil, py - r_pupil, px + r_pupil, py + r_pupil], fill=(255, 255, 255, 220))
    
    return img

# Create PNGs
icon192 = create_icon(192)
icon192.save(public_dir / "icon-192.png", "PNG")

icon512 = create_icon(512)
icon512.save(public_dir / "icon-512.png", "PNG")

icon_apple = create_icon(180)
icon_apple.save(public_dir / "apple-touch-icon.png", "PNG")

icon_maskable = create_icon(512, is_maskable=True)
icon_maskable.save(public_dir / "maskable-icon-512.png", "PNG")

print("Generated PWA icons (192, 512, apple, maskable).")
