"""Local-only, consent-based face recognition demo.

This script intentionally avoids social-media scraping or internet lookups.
It compares camera frames only against a local enrollment gallery and can display
optional profile cards from a local JSON file.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


Encoding = Any


@dataclass(frozen=True)
class Profile:
    """Local profile card for a consented enrolled person."""

    display_name: str
    role: str = ""
    organization: str = ""
    notes: str = ""
    links: Optional[List[str]] = None


def dependency_health_check() -> List[str]:
    """Return a list of missing runtime dependencies."""
    missing: List[str] = []
    for module in ("cv2", "face_recognition", "numpy"):
        if importlib.util.find_spec(module) is None:
            missing.append(module)
    return missing


def load_profiles(profile_path: Optional[Path]) -> Dict[str, Profile]:
    """Load local profile cards from JSON."""
    if profile_path is None:
        return {}

    if not profile_path.exists():
        raise FileNotFoundError(f"Profile JSON not found: {profile_path}")

    with profile_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    profiles: Dict[str, Profile] = {}
    for key, value in raw.items():
        profiles[key] = Profile(
            display_name=value.get("display_name", key),
            role=value.get("role", ""),
            organization=value.get("organization", ""),
            notes=value.get("notes", ""),
            links=value.get("links", []),
        )

    return profiles


def load_gallery(gallery_dir: Path, face_recognition: Any) -> Tuple[List[Encoding], List[str]]:
    """Load enrolled face encodings from a directory structure."""
    known_encodings: List[Encoding] = []
    known_names: List[str] = []

    if not gallery_dir.exists():
        raise FileNotFoundError(f"Gallery directory not found: {gallery_dir}")

    for person_dir in sorted(p for p in gallery_dir.iterdir() if p.is_dir()):
        person_name = person_dir.name
        for image_path in sorted(person_dir.iterdir()):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue

            image = face_recognition.load_image_file(str(image_path))
            locations = face_recognition.face_locations(image, model="hog")
            encodings = face_recognition.face_encodings(image, locations)

            if len(encodings) != 1:
                print(
                    f"Skipping {image_path}: expected exactly 1 face, found {len(encodings)}"
                )
                continue

            known_encodings.append(encodings[0])
            known_names.append(person_name)

    if not known_encodings:
        raise ValueError("No valid enrolled faces found in gallery.")

    return known_encodings, known_names


def log_event(csv_path: Optional[Path], person: str, distance: float) -> None:
    if csv_path is None:
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    has_file = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not has_file:
            writer.writerow(["timestamp_utc", "person", "distance"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            person,
            f"{distance:.4f}",
        ])


def draw_profile_card(
    frame_bgr: Any,
    x: int,
    y: int,
    profile: Optional[Profile],
    fallback_name: str,
    distance: float,
    cv2: Any,
) -> None:
    lines = [fallback_name if profile is None else profile.display_name]
    if profile and profile.role:
        lines.append(profile.role)
    if profile and profile.organization:
        lines.append(profile.organization)
    lines.append(f"match distance: {distance:.2f}")

    pad = 8
    line_h = 20
    card_w = 280
    card_h = pad * 2 + line_h * len(lines)

    x = max(0, min(x, frame_bgr.shape[1] - card_w - 1))
    y = max(card_h + 1, y)

    cv2.rectangle(frame_bgr, (x, y - card_h), (x + card_w, y), (25, 25, 25), -1)
    cv2.rectangle(frame_bgr, (x, y - card_h), (x + card_w, y), (0, 255, 255), 1)

    for i, line in enumerate(lines):
        cv2.putText(
            frame_bgr,
            line,
            (x + pad, y - card_h + pad + (i + 1) * line_h - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )


def run_camera_recognition(
    gallery_dir: Path,
    camera_index: int,
    tolerance: float,
    model: str,
    scale: float,
    profile_path: Optional[Path],
    events_csv: Optional[Path],
) -> None:
    import cv2
    import face_recognition
    import numpy as np

    known_encodings, known_names = load_gallery(gallery_dir, face_recognition)
    profiles = load_profiles(profile_path)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    print("Running local face recognition. Press 'q' to quit.")

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            print("Failed to read frame from camera.")
            break

        small_bgr = cv2.resize(frame_bgr, (0, 0), fx=scale, fy=scale)
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

        face_locations_small = face_recognition.face_locations(small_rgb, model=model)
        face_encodings = face_recognition.face_encodings(small_rgb, face_locations_small)

        inv_scale = 1.0 / scale
        face_locations = [
            (
                int(top * inv_scale),
                int(right * inv_scale),
                int(bottom * inv_scale),
                int(left * inv_scale),
            )
            for top, right, bottom, left in face_locations_small
        ]

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_index = int(np.argmin(distances))
            best_distance = float(distances[best_match_index])

            name = "Unknown"
            profile = None
            box_color = (30, 144, 255)
            if best_distance <= tolerance:
                name = known_names[best_match_index]
                profile = profiles.get(name)
                box_color = (0, 220, 0)
                log_event(events_csv, name, best_distance)

            cv2.rectangle(frame_bgr, (left, top), (right, bottom), box_color, 2)
            title = f"{name} ({best_distance:.2f})" if name != "Unknown" else name
            cv2.putText(
                frame_bgr,
                title,
                (left, max(top - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2,
            )

            if name != "Unknown":
                draw_profile_card(frame_bgr, right + 8, top + 110, profile, name, best_distance, cv2)

        cv2.imshow("Local Face Recognition", frame_bgr)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local-only face recognition demo")
    parser.add_argument(
        "--gallery",
        type=Path,
        required=False,
        help="Directory containing enrolled faces organized by person name.",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0).")
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.5,
        help="Match threshold (lower is stricter, default: 0.5).",
    )
    parser.add_argument(
        "--model",
        choices=["hog", "cnn"],
        default="hog",
        help="Face detection backend (`cnn` is more accurate but slower).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="Frame resize scale for speed (0<scale<=1, default: 0.5).",
    )
    parser.add_argument(
        "--profiles-json",
        type=Path,
        default=None,
        help="Optional local JSON profile cards for enrolled users.",
    )
    parser.add_argument(
        "--events-csv",
        type=Path,
        default=None,
        help="Optional CSV path for logging recognized (consented) matches.",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run dependency/environment checks and exit.",
    )

    args = parser.parse_args()
    if not (0.0 < args.scale <= 1.0):
        parser.error("--scale must be > 0 and <= 1")
    if not args.doctor and args.gallery is None:
        parser.error("--gallery is required unless --doctor is provided")
    return args


def main() -> None:
    args = parse_args()

    if args.doctor:
        missing = dependency_health_check()
        if missing:
            print("Missing dependencies:", ", ".join(missing))
            print("Install with: pip install -r requirements.txt")
            return
        print("Dependency check passed: cv2, face_recognition, numpy available.")
        return

    missing = dependency_health_check()
    if missing:
        raise RuntimeError(
            "Missing dependencies: "
            + ", ".join(missing)
            + ". Install with: pip install -r requirements.txt"
        )

    run_camera_recognition(
        gallery_dir=args.gallery,
        camera_index=args.camera,
        tolerance=args.tolerance,
        model=args.model,
        scale=args.scale,
        profile_path=args.profiles_json,
        events_csv=args.events_csv,
    )


if __name__ == "__main__":
    main()
