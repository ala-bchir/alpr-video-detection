#!/usr/bin/env python3
"""
Batch PL — capture des frames contenant un poids lourd, SAM3 uniquement (pas d'OCR).

Pour chaque poste de data/videos/{POSTE}/ :
  - convertit les .265 en MP4 si besoin (data/tmp_h265/)
  - lance UN container SAM3 (modèle chargé une seule fois par poste)
  - enregistre les frames entières dans data/pl_frames/{POSTE}/
    + pl_detections.json (vidéo, frame, horodatage, score, box)

Exemples :
  python3 extract_pl_frames.py
  python3 extract_pl_frames.py --postes CA1 CA3
  python3 extract_pl_frames.py --postes CA1 --max-videos 1          # test
  python3 extract_pl_frames.py --threshold 0.5 --min-gap 2
  python3 extract_pl_frames.py --dry-run
Reprise automatique : les vidéos listées dans _done_videos.txt sont sautées (--redo pour tout refaire).
"""
import os
import sys
import json
import argparse
import subprocess
from datetime import datetime

from batch_processor import (
    BASE_DIR, DATA_DIR, VIDEOS_BASE_DIR,
    discover_postes, discover_videos, load_mask_config,
    parse_video_name, convert_h265_to_mp4, release_gpu,
)

PL_BASE_DIR = os.path.join(DATA_DIR, "pl_frames")
TMP_H265_DIR = os.path.join(DATA_DIR, "tmp_h265")
DOCKER_IMAGE = "sam3-video-processor"


def run_poste(poste_name, poste_dir, args):
    out_dir = os.path.join(PL_BASE_DIR, poste_name)
    videos = discover_videos(poste_dir, poste_name)
    if args.max_videos:
        videos = videos[:args.max_videos]

    done = set()
    done_file = os.path.join(out_dir, "_done_videos.txt")
    if not args.redo and os.path.exists(done_file):
        with open(done_file) as f:
            done = {l.strip() for l in f if l.strip()}

    todo = [v for v in videos if os.path.basename(v) not in done
            and os.path.splitext(os.path.basename(v))[0] + ".mp4" not in done]
    print(f"\n📂 Poste {poste_name} : {len(videos)} vidéo(s), {len(videos) - len(todo)} déjà faite(s), "
          f"{len(todo)} à traiter → {out_dir}")
    if args.dry_run:
        for v in todo:
            print(f"   - {os.path.relpath(v, poste_dir)}")
        return True
    if not todo:
        return True

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(TMP_H265_DIR, exist_ok=True)

    video_list = []
    for v in todo:
        name = os.path.basename(v)
        _, start_dt = parse_video_name(name)
        if v.lower().endswith(".265"):
            mp4 = convert_h265_to_mp4(v)
            if not mp4:
                print(f"   ⚠️  Conversion échouée, ignorée : {name}")
                continue
            cpath = "/h265/" + os.path.basename(mp4)
            name = os.path.basename(mp4)
        else:
            cpath = "/videos/" + os.path.relpath(v, poste_dir)
        video_list.append({
            "path": cpath,
            "name": name,
            "start": start_dt.isoformat() if start_dt else None,
        })
    if not video_list:
        return False

    cmd = [
        "docker", "run", "--rm", "--gpus", "all", "--ipc=host",
        "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
        "-e", f"VIDEO_LIST={json.dumps(video_list)}",
        "-e", "OUTPUT_DIR=/out",
        "-e", "WEIGHTS_PATH=/app/sam3_weights.pt",
        "-e", f"FRAME_SKIP={args.frame_skip}",
        "-e", f"PL_PROMPTS={'|'.join(args.prompts)}",
        "-e", f"PL_THRESHOLD={args.threshold}",
        "-e", f"MIN_AREA={args.min_area}",
        "-e", f"MIN_GAP={args.min_gap}",
        "-e", "PYTHONUNBUFFERED=1",
    ]
    masks = load_mask_config(poste_dir, poste_name)
    if masks:
        cmd += ["-e", f"MASK_ZONES={json.dumps(masks)}"]
    cmd += [
        "-v", f"{poste_dir}:/videos:ro",
        "-v", f"{TMP_H265_DIR}:/h265:ro",
        "-v", f"{out_dir}:/out",
        "-v", f"{os.path.join(BASE_DIR, 'sam3_weights.pt')}:/app/sam3_weights.pt:ro",
        "-v", f"{os.path.join(BASE_DIR, 'pl_frame_extractor.py')}:/app/pl_frame_extractor.py:ro",
        DOCKER_IMAGE, "python", "/app/pl_frame_extractor.py",
    ]
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print(f"   ❌ SAM3 a échoué pour {poste_name} (code {rc})")
        return False
    n = len([f for f in os.listdir(out_dir) if f.endswith(".jpg")])
    print(f"   ✅ {poste_name} : {n} frame(s) PL dans {out_dir}")
    return True


def main():
    p = argparse.ArgumentParser(description="Capture des frames poids lourd par poste (SAM3 seul)")
    p.add_argument("--postes", "-p", nargs="+", default=None, help="Postes à traiter (défaut : tous)")
    p.add_argument("--frame-skip", "-f", type=int, default=3, help="Analyser 1 frame sur N (défaut 3)")
    p.add_argument("--threshold", "-t", type=float, default=0.4, help="Score SAM3 minimum (défaut 0.4)")
    p.add_argument("--min-area", type=float, default=0.02,
                   help="Surface min. de la box en fraction de l'image (défaut 0.02)")
    p.add_argument("--min-gap", type=float, default=1.0,
                   help="Secondes min. entre deux frames sauvegardées d'une vidéo (0 = toutes, défaut 1)")
    p.add_argument("--prompts", nargs="+", default=["Heavy-Duty Truck"],
                   help="Prompt(s) SAM3 (défaut : 'Heavy-Duty Truck')")
    p.add_argument("--max-videos", type=int, default=0, help="Max vidéos par poste (0 = toutes)")
    p.add_argument("--redo", action="store_true", help="Ignorer _done_videos.txt et tout retraiter")
    p.add_argument("--dry-run", action="store_true", help="Lister sans traiter")
    args = p.parse_args()

    print("=" * 70)
    print(f"🚛 EXTRACTION FRAMES PL (SAM3) — {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 70)
    postes = discover_postes(VIDEOS_BASE_DIR, args.postes)
    if not postes:
        print(f"❌ Aucun poste trouvé dans {VIDEOS_BASE_DIR}")
        sys.exit(1)
    print(f"📂 {len(postes)} poste(s) : {', '.join(n for n, _ in postes)}")

    failed = []
    try:
        if not args.dry_run:
            release_gpu()  # libère la VRAM si GLM-OCR tourne encore
        for name, pdir in postes:
            if not run_poste(name, pdir, args):
                failed.append(name)
    except KeyboardInterrupt:
        print("\n⛔ Interrompu (relancer la même commande pour reprendre)")
        failed.append("interrompu")
    finally:
        if not args.dry_run:
            release_gpu()

    print("\n" + ("✅ Terminé" if not failed else f"⚠️  Échecs : {', '.join(failed)}"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
