"""
Score SAM3 des frames PL : détection des plaques et des véhicules sur chaque image.

S'exécute À L'INTÉRIEUR du container Docker SAM3 (lancé par sort_pl_frames.py).
N'effectue aucun tri : écrit seulement les détections brutes (JSONL, reprise possible),
la décision garder/rejeter est prise côté hôte par sort_pl_frames.py.

Variables d'environnement :
  IMAGE_LIST    fichier texte : un chemin d'image (dans le container) par ligne
  OUTPUT_FILE   JSONL de sortie (append) : {"path", "dets": {prompt: [[x1,y1,x2,y2,score], ...]}}
  WEIGHTS_PATH  poids SAM3
  PROMPTS       prompts SAM3 séparés par '|'
  MIN_SCORE     score minimum conservé (défaut 0.2)
"""
import os
import json

import torch
from PIL import Image
from tqdm import tqdm

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHTS_PATH = os.environ.get("WEIGHTS_PATH", "/app/sam3_weights.pt")
IMAGE_LIST = os.environ["IMAGE_LIST"]
OUTPUT_FILE = os.environ["OUTPUT_FILE"]
PROMPTS = [p.strip() for p in os.environ.get(
    "PROMPTS", "license plate|truck|van|car|bus").split("|") if p.strip()]
MIN_SCORE = float(os.environ.get("MIN_SCORE", "0.2"))


def main():
    with open(IMAGE_LIST) as f:
        paths = [l.strip() for l in f if l.strip()]
    done = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["path"])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = [p for p in paths if p not in done]
    print(f"🏗️ SAM3 sur {DEVICE} | prompts={PROMPTS} | {len(done)} déjà faites, {len(todo)} à traiter")
    if not todo:
        return

    model = build_sam3_image_model(checkpoint_path=WEIGHTS_PATH, device=DEVICE).float().eval()
    processor = Sam3Processor(model)

    with open(OUTPUT_FILE, "a") as out:
        for i, path in enumerate(tqdm(todo, unit="img", mininterval=10)):
            try:
                img = Image.open(path).convert("RGB")
                dets = {}
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                    state = processor.set_image(img)
                    for prompt in PROMPTS:
                        o = processor.set_text_prompt(state=state, prompt=prompt)
                        boxes, scores = o.get("boxes"), o.get("scores")
                        lst = []
                        if boxes is not None and len(boxes):
                            for b, s in zip(boxes.float().cpu().numpy(), scores.float().cpu().numpy()):
                                if float(s) >= MIN_SCORE:
                                    lst.append([round(float(v), 1) for v in b] + [round(float(s), 4)])
                        dets[prompt] = lst
                    del state
                rec = {"path": path, "size": list(img.size), "dets": dets}
            except Exception as e:
                rec = {"path": path, "error": str(e)}
            out.write(json.dumps(rec) + "\n")
            if i % 200 == 0:
                out.flush()
                torch.cuda.empty_cache()
    print("🏁 Terminé")


if __name__ == "__main__":
    main()
