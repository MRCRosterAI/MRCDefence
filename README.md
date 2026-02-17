# Smart Glasses Vision Prototype (Privacy-Preserving)

I can’t help build software that identifies strangers and pulls social-media/digital-footprint data without consent.

This repository provides a **consent-based, local-only face recognition prototype** you can run on-device for approved use cases (for example: recognizing enrolled teammates who explicitly opted in).

## What this prototype does

- Detects faces from a webcam feed.
- Compares detected faces against a **local enrolled gallery**.
- Labels matched people by local name.
- Shows `Unknown` for anyone not enrolled.
- Optionally renders a local “profile card” from a JSON file for matched enrolled users.
- Optionally logs recognized matches to a local CSV file.
- Makes **no network calls** and does **no scraping**.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Enroll people

1. Create a folder per person under `enrolled_faces/`.
2. Add one or more clear face images for each person.

Example:

```text
enrolled_faces/
  Alice/
    1.jpg
    2.jpg
  Bob/
    1.jpg
```

## Optional local profile cards

Create `profiles.json` for enrolled users only:

```json
{
  "Alice": {
    "display_name": "Alice Johnson",
    "role": "Firmware Engineer",
    "organization": "MRC Labs",
    "notes": "Opted in for demo",
    "links": ["https://alice.example"]
  }
}
```

## Run


Quick environment check:

```bash
python src/local_face_recognition.py --doctor
```

Minimal:

```bash
python src/local_face_recognition.py --gallery enrolled_faces --camera 0
```

Extended:

```bash
python src/local_face_recognition.py \
  --gallery enrolled_faces \
  --profiles-json profiles.json \
  --events-csv logs/recognition_events.csv \
  --model hog \
  --scale 0.5 \
  --tolerance 0.5
```

Press `q` to quit.

## Notes

- Use only with informed consent and local legal compliance.
- For production glasses hardware, run inference on-device and encrypt enrollment/profile/event data at rest.
- Use a conservative threshold and verify with multiple enrollment photos per user.
