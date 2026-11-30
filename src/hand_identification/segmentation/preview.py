"""Draw skeleton, contour and palm circle on images.

uv run geometry_preview                 # photos in img/
uv run geometry_preview photo.jpg ...   # given images
Writes results/geometry_preview/.
"""

import argparse
from pathlib import Path

import cv2

from hand_identification.segmentation.geometry import PROJECT_ROOT, GeometryAnalyzer, draw

OUT_DIR = PROJECT_ROOT / "results" / "geometry_preview"


def main():
    parser = argparse.ArgumentParser(description="Preview skeleton + contour + palm circle")
    parser.add_argument("images", nargs="*", type=Path)
    args = parser.parse_args()

    paths = args.images or sorted((PROJECT_ROOT / "img").glob("*.jpg"))
    analyzer = GeometryAnalyzer()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path in paths:
        image = cv2.imread(str(path))
        geometry = analyzer(image)
        if geometry is None:
            print(f"{path.name}: no hand found")
            continue
        cv2.imwrite(str(OUT_DIR / f"{path.stem}.jpg"), draw(image, geometry), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{path.name}: palm radius {geometry.palm_radius:.0f}px")
    print(f"Wrote {OUT_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
