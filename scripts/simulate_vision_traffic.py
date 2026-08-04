import argparse
import json
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlparse


def send_request(url: str, image_path: Path) -> dict:
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"Only http/https schemes are permitted, got: {url!r}")
    boundary = "----veilleboundary"
    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{image_path.name}"\r\n'
            f"Content-Type: image/jpeg\r\n\r\n"
        ).encode()
        + image_path.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        f"{url}/predict",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:  # nosec B310 -- scheme validated above
        return json.loads(resp.read())


def _shifted_images(images: list[Path]) -> list[Path]:
    from PIL import Image

    tmpdir = Path(tempfile.mkdtemp())
    cropped = []
    for img_path in images:
        img = Image.open(img_path)
        w, h = img.size
        # crop to the top-left quadrant -- fewer/smaller visible objects
        # than the reference set saw, aiming to depress detection count
        # and confidence enough to breach the drift thresholds.
        cropped_img = img.crop((0, 0, w // 4, h // 4))
        out_path = tmpdir / img_path.name
        cropped_img.save(out_path)
        cropped.append(out_path)
    return cropped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["normal", "shifted"], required=True)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--delay", type=float, default=200, help="ms between requests")
    args = parser.parse_args()

    from ultralytics import ASSETS

    images = sorted(ASSETS.glob("*.jpg"))
    if args.phase == "shifted":
        images = _shifted_images(images)

    for i in range(args.count):
        image_path = images[i % len(images)]
        result = send_request(args.url, image_path)
        count = len(result["detections"])
        print(
            f"[{i + 1:>3}/{args.count}] {image_path.name}: {count} detection(s)",
            flush=True,
        )
        if args.delay > 0:
            time.sleep(args.delay / 1000)


if __name__ == "__main__":
    main()
