import argparse
from pathlib import Path

import cv2

from hand_identification.geometry import GeometryAnalyzer, draw

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Draw skeleton, contour and palm circle on photos")
    parser.add_argument("images", nargs="*", type=Path, help="defaults to the photos in img/")
    args = parser.parse_args()

    out_dir = ROOT / "results" / "geometry_preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    analyzer = GeometryAnalyzer()
    for path in args.images or sorted((ROOT / "img").glob("*.jpg")):
        image = cv2.imread(str(path))
        geometry = analyzer(image)
        if geometry is None:
            print(f"{path.name}: no hand found")
            continue
        cv2.imwrite(str(out_dir / f"{path.stem}.jpg"), draw(image, geometry))
        print(f"{path.name}: palm radius {geometry.palm_radius:.0f} px")


if __name__ == "__main__":
    main()
