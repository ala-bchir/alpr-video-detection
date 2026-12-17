"""
Extraction des frames contenant un poids lourd (PL) — SAM3 uniquement.

S'exécute À L'INTÉRIEUR du container Docker SAM3 (lancé par extract_pl_frames.py).
Paramètres via variables d'environnement :
  VIDEO_LIST      JSON : [{"path": "/app/...", "name": "video.avi", "start": "2026-03-10T06:58:44" | null}, ...]
  OUTPUT_DIR      dossier de sortie du poste (frames + pl_detections.json)
  WEIGHTS_PATH    poids SAM3
  FRAME_SKIP      analyser 1 frame sur N
  PL_PROMPTS      prompts SAM3 séparés par '|'
  PL_THRESHOLD    score minimum
  MIN_AREA        surface minimale de la box (fraction de l'image)
  MIN_GAP         écart minimal (s) entre deux frames sauvegardées d'une même vidéo
  MASK_ZONES      JSON des zones à masquer (pour la détection seulement)
"""
import os
import gc
import json
from datetime import datetime, timedelta

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS_PATH = os.environ.get("WEIGHTS_PATH", "/app/sam3_weights.pt")
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/app/data/pl_frames")
FRAME_SKIP = max(1, int(os.environ.get("FRAME_SKIP", "3")))
PL_PROMPTS = [p.strip() for p in os.environ.get("PL_PROMPTS", "Heavy-Duty Truck").split("|") if p.strip()]
PL_THRESHOLD = float(os.environ.get("PL_THRESHOLD", "0.4"))
MIN_AREA = float(os.environ.get("MIN_AREA", "0.02"))
MIN_GAP = float(os.environ.get("MIN_GAP", "1.0"))
VIDEO_LIST = json.loads(os.environ.get("VIDEO_LIST", "[]"))
try:
    MASK_ZONES = json.loads(os.environ.get("MASK_ZONES", "") or "[]")
except json.JSONDecodeError:
    MASK_ZONES = []

DETECTIONS_FILE = os.path.join(OUTPUT_DIR, "pl_detections.json")
DONE_FILE = os.path.join(OUTPUT_DIR, "_done_videos.txt")


def apply_mask(frame, zones):
    for zone in zones:
        if "points" in zone:
            pts = np.array([[int(p["x"]), int(p["y"])] for p in zone["points"]], dtype=np.int32)
            cv2.fillPoly(frame, [pts], (0, 0, 0))
        else:
            x1, y1 = max(0, int(zone.get("x1", 0))), max(0, int(zone.get("y1", 0)))
            x2, y2 = min(frame.shape[1], int(zone.get("x2", 0))), min(frame.shape[0], int(zone.get("y2", 0)))
            frame[y1:y2, x1:x2] = 0
    return frame


def load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return default


def save_json_atomic(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def detect_pl(processor, pil_img, total_area):
    """Retourne la meilleure détection PL {score, box, prompt} ou None."""
    state = processor.set_image(pil_img)
    best = None
    for prompt in PL_PROMPTS:
        out = processor.set_text_prompt(state=state, prompt=prompt)
        boxes, scores = out.get("boxes"), out.get("scores")
        if boxes is None or len(boxes) == 0:
            continue
        for b, s in zip(boxes.float().cpu().numpy(), scores.float().cpu().numpy()):
            s = float(s)
            if s < PL_THRESHOLD:
                continue
            x1, y1, x2, y2 = b
            if (x2 - x1) * (y2 - y1) / total_area < MIN_AREA:
                continue
            if best is None or s > best["score"]:
                best = {"score": s, "box": [int(v) for v in b], "prompt": prompt}
    del state
    return best


def process_video(processor, video, detections):
    cap = cv2.VideoCapture(video["path"])
    if not cap.isOpened():
        print(f"❌ Impossible d'ouvrir {video['name']}")
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_dt = datetime.fromisoformat(video["start"]) if video.get("start") else None
    stem = os.path.splitext(video["name"])[0]

    print(f"\n🎬 {video['name']}  ({total} frames, {fps:.1f} fps)")
    pbar = tqdm(total=total, unit="frame", mininterval=5)
    frame_idx, saved, last_saved_t = 0, 0, -1e9

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        pbar.update(1)
        t = frame_idx / fps
        if frame_idx % FRAME_SKIP == 0 and (t - last_saved_t) >= MIN_GAP:
            to_process = apply_mask(frame.copy(), MASK_ZONES) if MASK_ZONES else frame
            pil_img = Image.fromarray(cv2.cvtColor(to_process, cv2.COLOR_BGR2RGB))
            try:
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    det = detect_pl(processor, pil_img, w * h)
            except Exception as e:
                tqdm.write(f"❌ Erreur frame {frame_idx}: {e}")
                det = None

            if det:
                if start_dt:
                    ts = start_dt + timedelta(seconds=t)
                    tag = ts.strftime("%Y%m%d_%H%M%S")
                else:
                    ts, tag = None, f"t{int(t):05d}s"
                filename = f"{stem}_f{frame_idx:06d}_{tag}.jpg"
                cv2.imwrite(os.path.join(OUTPUT_DIR, filename), frame)  # frame originale, non masquée
                detections[filename] = {
                    "video": video["name"],
                    "frame": frame_idx,
                    "video_time_s": round(t, 2),
                    "timestamp": ts.isoformat() if ts else None,
                    "score": round(det["score"], 4),
                    "box": det["box"],
                    "prompt": det["prompt"],
                }
                saved += 1
                last_saved_t = t
                tqdm.write(f"🚛 PL f{frame_idx} conf={det['score']:.2f} → {filename}")

        frame_idx += 1
        if frame_idx % 300 == 0:
            torch.cuda.empty_cache()
            gc.collect()

    cap.release()
    pbar.close()
    print(f"✅ {video['name']} : {saved} frame(s) PL")
    return True


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not VIDEO_LIST:
        print("⚠️ VIDEO_LIST vide")
        return
    print(f"🏗️ Chargement SAM3 sur {DEVICE} | prompts={PL_PROMPTS} seuil={PL_THRESHOLD} "
          f"min_area={MIN_AREA} frame_skip={FRAME_SKIP} min_gap={MIN_GAP}s")
    model = build_sam3_image_model(checkpoint_path=WEIGHTS_PATH, device=DEVICE).float().eval()
    processor = Sam3Processor(model)

    detections = load_json(DETECTIONS_FILE, {})
    for video in VIDEO_LIST:
        ok = process_video(processor, video, detections)
        save_json_atomic(DETECTIONS_FILE, detections)
        if ok:
            with open(DONE_FILE, "a") as f:
                f.write(video["name"] + "\n")
    print(f"\n🏁 Poste terminé : {len(detections)} frame(s) PL au total dans {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
