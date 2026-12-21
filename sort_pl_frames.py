#!/usr/bin/env python3
"""
Tri des frames PL : ne garder que les images montrant un poids lourd avec une plaque visible.

Étape 1 (GPU, Docker SAM3, reprise possible) : pl_plate_scorer.py détecte plaques + véhicules
         (prompts « license plate », « truck », « van », « car », « bus ») → data/pl_frames/_sam3_scores.jsonl
Étape 2 (hôte) : décision — une image est gardée si une plaque assez nette/grande se trouve
         dans un véhicule dont la meilleure étiquette SAM3 est « truck ».
         Les images rejetées sont DÉPLACÉES (jamais supprimées) vers data/pl_frames_rejected/{jour}/.

Exemples :
  python3 sort_pl_frames.py                 # score (si besoin) + tri
  python3 sort_pl_frames.py --score-only    # étape 1 seulement
  python3 sort_pl_frames.py --dry-run       # affiche les comptes sans rien déplacer
  python3 sort_pl_frames.py --restore       # remet toutes les images rejetées en place
"""
import os
import sys
import json
import shutil
import argparse
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PL_DIR = os.path.join(BASE_DIR, "data", "pl_frames")
REJ_DIR = os.path.join(BASE_DIR, "data", "pl_frames_rejected")
SCORES = os.path.join(PL_DIR, "_sam3_scores.jsonl")
IMAGE_LIST = os.path.join(PL_DIR, "_sam3_images.txt")
DOCKER_IMAGE = "sam3-video-processor"
VEHICLES = ["truck", "van", "car", "bus"]


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def contains(box, p, margin=4):
    cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    return box[0] - margin <= cx <= box[2] + margin and box[1] - margin <= cy <= box[3] + margin


def decide(rec, a):
    """Retourne (garder: bool, raison: str)."""
    if "error" in rec:
        return False, "erreur"
    d = rec["dets"]
    W, H = rec["size"]
    plates = [p for p in d.get("license plate", [])
              if p[4] >= a.plate_score and (p[2] - p[0]) >= a.min_plate_w and (p[3] - p[1]) >= a.min_plate_h
              and p[0] >= a.edge and p[2] <= W - a.edge and p[3] <= H - a.edge and p[1] >= a.edge]
    if not plates:
        return False, "pas_de_plaque"
    vehicles = [(k, b) for k in VEHICLES for b in d.get(k, []) if b[4] >= a.vehicle_score]
    best_reason = "plaque_hors_PL"
    for p in plates:
        # véhicules contenant la plaque ; on prend le plus petit (le plus proche de la plaque)
        cands = [(k, b) for k, b in vehicles if contains(b, p)]
        if not cands:
            continue
        k, b = min(cands, key=lambda kb: (kb[1][2] - kb[1][0]) * (kb[1][3] - kb[1][1]))
        # étiquette = meilleur score parmi toutes les boxes qui recouvrent ce véhicule
        same = [(k2, b2) for k2, b2 in vehicles if iou(b, b2) >= 0.5]
        label, lb = max(same, key=lambda kb: kb[1][4])
        if label != "truck":
            best_reason = f"vehicule_{label}"
            continue
        if lb[4] < a.truck_score:
            best_reason = "camion_incertain"
            continue
        if (lb[2] - lb[0]) * (lb[3] - lb[1]) < a.min_truck_area * W * H:
            best_reason = "camion_trop_petit"
            continue
        return True, "ok"
    return False, best_reason


def load_scores():
    recs = {}
    if os.path.exists(SCORES):
        with open(SCORES) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    recs[r["path"].replace("/in/", "", 1)] = r
                except (json.JSONDecodeError, KeyError):
                    pass
    return recs


def list_images():
    out = []
    for day in sorted(os.listdir(PL_DIR)):
        ddir = os.path.join(PL_DIR, day)
        if os.path.isdir(ddir):
            out += [f"{day}/{f}" for f in sorted(os.listdir(ddir)) if f.endswith(".jpg")]
    return out


def run_scoring(images):
    with open(IMAGE_LIST, "w") as f:
        f.write("\n".join("/in/" + p for p in images) + "\n")
    cmd = [
        "docker", "run", "--rm", "--gpus", "all", "--ipc=host",
        "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
        "-e", "IMAGE_LIST=/in/_sam3_images.txt",
        "-e", "OUTPUT_FILE=/in/_sam3_scores.jsonl",
        "-e", "PYTHONUNBUFFERED=1",
        "-v", f"{PL_DIR}:/in",
        "-v", f"{os.path.join(BASE_DIR, 'sam3_weights.pt')}:/app/sam3_weights.pt:ro",
        "-v", f"{os.path.join(BASE_DIR, 'pl_plate_scorer.py')}:/app/pl_plate_scorer.py:ro",
        DOCKER_IMAGE, "python", "/app/pl_plate_scorer.py",
    ]
    return subprocess.run(cmd).returncode == 0


def restore():
    n = 0
    for root, _, files in os.walk(REJ_DIR):
        for f in files:
            if f.endswith(".jpg"):
                day = os.path.relpath(root, REJ_DIR).split(os.sep)[0]
                os.makedirs(os.path.join(PL_DIR, day), exist_ok=True)
                shutil.move(os.path.join(root, f), os.path.join(PL_DIR, day, f))
                n += 1
    print(f"↩️  {n} image(s) restaurée(s) dans {PL_DIR}")


def main():
    p = argparse.ArgumentParser(description="Garder uniquement les frames PL avec plaque visible")
    p.add_argument("--plate-score", type=float, default=0.6)
    p.add_argument("--min-plate-w", type=int, default=35, help="Largeur min. de la plaque (px)")
    p.add_argument("--min-plate-h", type=int, default=10, help="Hauteur min. de la plaque (px)")
    p.add_argument("--edge", type=int, default=2, help="Plaque coupée par le bord → rejet (px)")
    p.add_argument("--vehicle-score", type=float, default=0.4)
    p.add_argument("--truck-score", type=float, default=0.6)
    p.add_argument("--min-truck-area", type=float, default=0.04, help="Surface min. du camion (fraction)")
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--no-score", action="store_true", help="Utiliser les scores existants seulement")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--restore", action="store_true")
    a = p.parse_args()

    if a.restore:
        return restore()

    images = list_images()
    recs = load_scores()
    missing = [i for i in images if i not in recs]
    print(f"📷 {len(images)} image(s), {len(images) - len(missing)} déjà scorée(s)")
    if missing and not a.no_score and not a.dry_run:
        if not run_scoring(missing):
            print("❌ SAM3 a échoué (relancer pour reprendre)")
            sys.exit(1)
        recs = load_scores()
    if a.score_only:
        return

    stats, moved = {}, 0
    for img in images:
        r = recs.get(img)
        if r is None:
            stats["non_scorée"] = stats.get("non_scorée", 0) + 1
            continue
        keep, reason = decide(r, a)
        stats[reason] = stats.get(reason, 0) + 1
        if not keep and not a.dry_run:
            day, name = img.split("/", 1)
            dst = os.path.join(REJ_DIR, day, reason)
            os.makedirs(dst, exist_ok=True)
            shutil.move(os.path.join(PL_DIR, img), os.path.join(dst, name))
            moved += 1
    print("\n📊 Résultat :")
    for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
        print(f"   {k:<20} {v}")
    print(f"\n{'(dry-run) ' if a.dry_run else ''}✅ gardées : {stats.get('ok', 0)} | "
          f"déplacées vers {os.path.relpath(REJ_DIR, BASE_DIR)} : {moved}")


if __name__ == "__main__":
    main()
