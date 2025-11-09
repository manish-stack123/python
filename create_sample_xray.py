"""Generate a more realistic-looking sample chest X-ray for testing."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter, ImageDraw

OUTPUT_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def create_realistic_xray(has_cardiomegaly: bool = False):
    """Create a semi-realistic chest X-ray-like image."""
    # Start with grayscale base
    img = Image.new("L", (512, 512), color=30)
    draw = ImageDraw.Draw(img)
    
    # Lung fields (darker regions)
    for side in [-1, 1]:
        center_x = 256 + side * 120
        for i in range(150):
            y = 150 + i * 2
            width = int(80 + 30 * np.sin(i / 30))
            left = center_x - width // 2
            right = center_x + width // 2
            brightness = 80 + int(40 * np.random.rand())
            draw.ellipse([(left, y - 5), (right, y + 5)], fill=brightness)
    
    # Spine (bright vertical line)
    draw.rectangle([250, 100, 262, 450], fill=200)
    
    # Ribs (curved horizontal lines)
    for i in range(8):
        y = 150 + i * 35
        curve_points = []
        for x in range(100, 412, 8):
            y_curve = y + int(10 * np.sin((x - 256) / 60))
            curve_points.append((x, y_curve))
        draw.line(curve_points, fill=180, width=2)
    
    # Heart shadow (bright region in center-left)
    heart_size = 100 if has_cardiomegaly else 70
    heart_center = (220, 300)
    for i in range(heart_size):
        alpha = 1 - (i / heart_size) ** 0.7
        brightness = int(150 + 50 * alpha)
        draw.ellipse([
            heart_center[0] - i, heart_center[1] - int(i * 1.2),
            heart_center[0] + i, heart_center[1] + int(i * 0.8)
        ], fill=brightness)
    
    # Add noise for texture
    arr = np.array(img)
    noise = np.random.normal(0, 15, arr.shape).astype(np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    
    # Slight blur for realism
    img = img.filter(ImageFilter.GaussianBlur(radius=1.5))
    
    return img.convert("RGB")

# Generate both samples
normal = create_realistic_xray(has_cardiomegaly=False)
normal.save(OUTPUT_DIR / "sample_normal_xray.png")
print(f"Created: {OUTPUT_DIR / 'sample_normal_xray.png'}")

cardiomegaly = create_realistic_xray(has_cardiomegaly=True)
cardiomegaly.save(OUTPUT_DIR / "sample_cardiomegaly_xray.png")
print(f"Created: {OUTPUT_DIR / 'sample_cardiomegaly_xray.png'}")

print("\nYou can now upload these images at http://127.0.0.1:5000/images")
