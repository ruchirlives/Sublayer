#!/usr/bin/env python3
"""
Upload Sublayer tutorial videos to YouTube via the YouTube Data API v3
and add them to a playlist.

One-time setup:
  1. pip install google-api-python-client google-auth-oauthlib
  2. In Google Cloud Console -> APIs & Services -> Library -> enable "YouTube Data API v3".
  3. Create OAuth 2.0 Client ID (Application type: Desktop app) and save JSON as:
       .agents/skills/make-tutorial/youtube_client_secret.json
     (git-ignored if you add it to .gitignore or rename to youtube_client_secret.local.json)
  4. Run:
       python .agents/skills/make-tutorial/scripts/youtube_upload.py --batch

Note: Videos uploaded through an unverified Google Cloud OAuth app are locked to
"private" by YouTube until the app is audited, or you can flip them to Public in Studio.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

SCOPES = ["https://www.googleapis.com/auth/youtube"]
SKILL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SECRET = SKILL_DIR / "youtube_client_secret.local.json"
DEFAULT_TOKEN = SKILL_DIR / "youtube_token.local.json"
DEFAULT_PLAYLIST_ID = "PLOB6jg2ioFTE"

TUTORIALS = [
    {
        "file": r"M:\Desktop\Videos\Orch\01_Getting_Started_USD_Graph.mp4",
        "title": "Sublayer Tutorial 1: Getting Started with Non-Destructive USD Graphs",
        "description": (
            "Learn the basics of Sublayer, a non-destructive OpenUSD node-graph workspace.\n\n"
            "GitHub: https://github.com/ruchirlives/Sublayer\n\n"
            "In this tutorial:\n"
            "• Add a Source node and link an external USD stage (cube.usda) without copying files\n"
            "• Frame and navigate the 3D Hydra viewport (Left-Drag Orbit, Right-Drag Pan, Scroll Zoom)\n"
            "• Drag-connect a Transform node onto Source to auto-wire edges\n"
            "• Adjust translation, rotation, and scale, and pin a live viewport preview\n\n"
            "#Sublayer #OpenUSD #USD #3D #Hydra #NodeGraph #Tutorial"
        ),
        "tags": ["Sublayer", "OpenUSD", "USD", "Hydra", "3D workflow", "node graph", "non-destructive 3D", "USD tutorial", "CGI", "VFX"],
    },
    {
        "file": r"M:\Desktop\Videos\Orch\02_Multi_Asset_Composition.mp4",
        "title": "Sublayer Tutorial 2: Non-Destructive Multi-Asset USD Composition",
        "description": (
            "Combine multiple external OpenUSD assets cleanly in memory without duplicating or flattening geometry.\n\n"
            "GitHub: https://github.com/ruchirlives/Sublayer\n\n"
            "In this tutorial:\n"
            "• Load two separate USD files (cube.usda in meters & sphere_test.usda in centimeters)\n"
            "• Normalize cm-to-m unit scale directly on the Source node\n"
            "• Position each asset with independent Transform branches and merge them with a Group node\n"
            "• Pin the composed Group preview and edit an upstream Transform live\n\n"
            "#Sublayer #OpenUSD #USD #MultiAsset #3DComposition #Hydra #Tutorial"
        ),
        "tags": ["Sublayer", "OpenUSD", "USD", "multi-asset composition", "USD Group", "non-destructive 3D", "Hydra", "3D pipeline", "USD tutorial"],
    },
    {
        "file": r"M:\Desktop\Videos\Orch\03_MaterialX_Rule_Based_Shading.mp4",
        "title": "Sublayer Tutorial 3: MaterialX Overrides & Rule-Based Shading in USD",
        "description": (
            "Author live MaterialX Standard Surface shaders and per-object shading rules over composed OpenUSD scenes.\n\n"
            "GitHub: https://github.com/ruchirlives/Sublayer\n\n"
            "In this tutorial:\n"
            "• Bind a MaterialX Standard Surface override over a multi-asset USD stage\n"
            "• Add Studio RectLights + DomeLight for clean Hydra Storm illumination\n"
            "• Open the non-blocking MaterialX Shading Rules editor to shade Cube (Amber Gold) and Sphere (Cobalt Blue) independently\n"
            "• Orbit the lit multi-material scene in unobstructed Scene mode\n\n"
            "#Sublayer #OpenUSD #MaterialX #USD #Shading #Lookdev #Hydra #Tutorial"
        ),
        "tags": ["Sublayer", "OpenUSD", "MaterialX", "USD shading", "lookdev", "Standard Surface", "rule-based shading", "Hydra Storm", "3D tutorial"],
    },
]


def get_youtube_service(secret_path: Path, token_path: Path):
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not secret_path.exists():
                raise FileNotFoundError(
                    f"Missing OAuth client secret JSON at {secret_path}.\n"
                    "Download a Desktop OAuth client JSON from Google Cloud Console (YouTube Data API v3) and save it there."
                )
            flow = InstalledAppFlow.from_client_secrets_file(str(secret_path), SCOPES)
            creds = flow.run_local_server(port=0, open_browser=False)
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return build("youtube", "v3", credentials=creds)


def upload_video(youtube, file_path: str, title: str, description: str, tags: list[str], privacy: str, playlist_id: str | None):
    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": "27",  # Education
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(file_path, mimetype="video/mp4", resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = req.next_chunk()
    video_id = response["id"]
    if playlist_id:
        youtube.playlistItems().insert(
            part="snippet",
            body={
                "snippet": {
                    "playlistId": playlist_id,
                    "resourceId": {"kind": "youtube#video", "videoId": video_id},
                }
            },
        ).execute()
    return {"id": video_id, "url": f"https://youtu.be/{video_id}", "title": title}


def main():
    parser = argparse.ArgumentParser(description="Upload Sublayer tutorials to YouTube via Data API v3.")
    parser.add_argument("--batch", action="store_true", help="Upload Tutorials 1-3 using built-in metadata.")
    parser.add_argument("--file", help="Single MP4 file to upload.")
    parser.add_argument("--title", help="Video title (for single upload).")
    parser.add_argument("--description", default="", help="Video description (for single upload).")
    parser.add_argument("--tags", default="", help="Comma-separated tags (for single upload).")
    parser.add_argument("--privacy", default="public", choices=["public", "unlisted", "private"])
    parser.add_argument("--playlist", default=DEFAULT_PLAYLIST_ID, help="YouTube playlist ID.")
    parser.add_argument("--secret", default=str(DEFAULT_SECRET), help="Path to OAuth client_secret JSON.")
    parser.add_argument("--token", default=str(DEFAULT_TOKEN), help="Path to saved OAuth token JSON.")
    args = parser.parse_args()

    youtube = get_youtube_service(Path(args.secret), Path(args.token))
    results = []
    if args.batch:
        for item in TUTORIALS:
            results.append(
                upload_video(
                    youtube,
                    item["file"],
                    item["title"],
                    item["description"],
                    item["tags"],
                    args.privacy,
                    args.playlist,
                )
            )
    elif args.file and args.title:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        results.append(upload_video(youtube, args.file, args.title, args.description, tags, args.privacy, args.playlist))
    else:
        parser.error("Pass --batch or both --file and --title.")

    print(json.dumps({"playlist": f"https://www.youtube.com/playlist?list={args.playlist}", "uploaded": results}, indent=2))


if __name__ == "__main__":
    main()
