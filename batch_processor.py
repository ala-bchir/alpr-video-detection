#!/usr/bin/env python3
"""
Batch Processor — Traitement multi-vidéos / multi-postes.

Scanne data/videos/ pour trouver les dossiers de postes (CA1, CA3, CA4, …),
traite toutes les vidéos de chaque poste et génère un CSV par poste.

Formats vidéo acceptés :
  - AVI : 2_YYYYMMDD_HHMMSS_0025d5.avi
  - H.265 : U20260310-06584419N100.265
  → La date et l'heure de début sont extraites du nom du fichier.

Colonnes CSV : Poste, Date, Timestamp, Categorie, Plaque, Sens
  Sens = autorise / interdit / indetermine, d'après la flèche dessinée avec
  mask_picker.py (sans flèche : toujours indetermine)

Usage:
    python3 batch_processor.py
    python3 batch_processor.py --postes CA1 CA3
    python3 batch_processor.py --dry-run
    python3 batch_processor.py --frame-skip 3 --time-window 3
"""

import os
import sys
import re
import csv
import json
import argparse
import subprocess
import shutil
import base64
import time
import glob
from datetime import datetime, timedelta
from pathlib import Path

import cv2
from openai import OpenAI

import plate_direction

# ============== CONFIGURATION ==============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VIDEOS_BASE_DIR = os.path.join(DATA_DIR, "videos")
CROP_DIR = os.path.join(DATA_DIR, "crop")
CLEAN_DIR = os.path.join(DATA_DIR, "clean_plates")
CORRECTED_DIR = os.path.join(DATA_DIR, "corrected_plates")
WORK_VIDEO_DIR = os.path.join(DATA_DIR, "work_video")  # Dossier temporaire pour SAM3
CROPS_BASE_DIR = os.path.join(DATA_DIR, "crops_per_video")  # Crops isolés par vidéo
IMAGES_DIR = os.path.join(DATA_DIR, "images")               # Photos entières (SAM3)
FRAMES_BASE_DIR = os.path.join(DATA_DIR, "frames_per_poste")  # Frames entières par poste
RESULTS_DIR = os.path.join(BASE_DIR, "results")

VLLM_URL = "http://localhost:8000/v1"
GLM_MODEL = "zai-org/GLM-OCR"

MIN_PLATE_LENGTH = 5
STANDARD_PLATE_LENGTH = 7
MAX_PLATE_LENGTH = 8

OCR_PROMPT = """Read the license plate in this image.
Output ONLY the plate text in uppercase (letters and numbers only, no spaces or dashes).
If a character is unreadable or unclear, replace it with an asterisk (*).
No explanation, no formatting, just the characters on the plate."""

# Regex pour parser le nom de la vidéo : 2_YYYYMMDD_HHMMSS_0025d5.avi (ou .mp4, ou 0025h5.mp4)
VIDEO_NAME_PATTERN = re.compile(
    r'^\d+_(\d{4})(\d{2})(\d{2})[_-](\d{2})(\d{2})(\d{2})_[0-9a-zA-Z]+\.(avi|mp4|mkv|mov)$',
    re.IGNORECASE
)

# Regex pour parser le format U (ex: U20260310-06584419N100.265 ou .mp4)
VIDEO_H265_PATTERN = re.compile(
    r'^U(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})\d*N\d+\.(265|mp4|avi|mkv|mov)$',
    re.IGNORECASE
)

# Regex pour parser le format Dahua (ex: Dahua_ANPR_01_ch1_20261112084409_20261112094409.avi)
VIDEO_DAHUA_PATTERN = re.compile(
    r'^[A-Za-z0-9]+_[A-Za-z0-9]+_\d+_ch\d+_(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})_\d{14}\.(avi|mp4|mkv|mov|265)$',
    re.IGNORECASE
)


# ============== UTILITAIRES ==============

def parse_video_name(filename):
    """
    Parse le nom de la vidéo pour extraire la date et l'heure de début.
    Formats supportés:
      - AVI : 2_YYYYMMDD_HHMMSS_0025d5.avi
      - H.265 : U20260310-06584419N100.265
    Retourne (date_str, start_datetime) ou (None, None) si le parsing échoue.
    """
    # Essayer le format AVI classique
    match = VIDEO_NAME_PATTERN.match(filename)
    if not match:
        # Essayer le format H.265
        match = VIDEO_H265_PATTERN.match(filename)
    if not match:
        # Essayer le format Dahua (Dahua_ANPR_01_ch1_YYYYMMDDHHMMSS_YYYYMMDDHHMMSS.avi)
        match = VIDEO_DAHUA_PATTERN.match(filename)
    if not match:
        return None, None

    year, month, day = match.group(1), match.group(2), match.group(3)
    hour, minute, second = match.group(4), match.group(5), match.group(6)

    date_str = f"{year}-{month}-{day}"
    start_dt = datetime(
        int(year), int(month), int(day),
        int(hour), int(minute), int(second)
    )
    return date_str, start_dt


def _dahua_camera_id(filename):
    """
    Extrait l'identifiant caméra d'un fichier Dahua pour en faire un nom de poste.
    Dahua_ANPR_01_ch1_... → 'Dahua_ANPR_01'
    Retourne None si le fichier ne correspond pas au format Dahua.
    """
    m = VIDEO_DAHUA_PATTERN.match(filename)
    if not m:
        return None
    # Prendre les trois premiers segments : Marque_Type_Num
    parts = filename.split('_')
    if len(parts) >= 3:
        return '_'.join(parts[:3])
    return 'Dahua'


def discover_postes(base_dir, filter_postes=None):
    """
    Découvre les dossiers de postes dans le répertoire de base.
    Gère aussi les vidéos déposées directement dans base_dir (sans sous-dossier) :
    elles sont regroupées sous un poste virtuel dont le nom est dérivé du nom de fichier
    (ex: Dahua_ANPR_01) ou 'DEFAULT' si le nom ne peut être parsé.
    Retourne une liste triée de (nom_poste, chemin_absolu).
    """
    postes = []
    loose_videos_by_poste = {}  # nom_poste → base_dir (les vidéos restent sur place)

    for entry in sorted(os.listdir(base_dir)):
        full_path = os.path.join(base_dir, entry)
        if os.path.isdir(full_path):
            if filter_postes and entry not in filter_postes:
                continue
            postes.append((entry, full_path))
        elif entry.lower().endswith(('.avi', '.mp4', '.mkv', '.mov', '.265')):
            # Vidéo déposée directement dans base_dir : dériver le nom de poste
            poste_name = _dahua_camera_id(entry) or 'DEFAULT'
            if filter_postes and poste_name not in filter_postes:
                continue
            if poste_name not in loose_videos_by_poste:
                loose_videos_by_poste[poste_name] = base_dir

    # Ajouter les postes virtuels (vidéos en vrac) s'ils n'ont pas déjà un dossier dédié
    existing_names = {p[0] for p in postes}
    for poste_name, poste_dir in sorted(loose_videos_by_poste.items()):
        if poste_name not in existing_names:
            postes.append((poste_name, poste_dir))
            print(f"   ℹ️  Poste virtuel '{poste_name}' : vidéos trouvées directement dans {poste_dir}")

    return postes


def discover_videos(poste_dir, poste_name=None):
    """
    Découvre toutes les vidéos dans un dossier de poste.
    Recherche récursive dans les sous-dossiers (ex: 20260228_07/).
    Formats supportés: .avi, .mp4, .mkv, .mov, .265

    Quand poste_dir est le répertoire de base des vidéos (poste virtuel),
    seules les vidéos dont le nom correspond au poste_name sont retournées,
    afin de ne pas mélanger des caméras différentes.

    Retourne une liste triée de chemins absolus vers les fichiers vidéo.
    """
    videos = []
    is_virtual = poste_name and poste_name != os.path.basename(poste_dir)

    for root, dirs, files in os.walk(poste_dir):
        # Pour un poste virtuel (vidéos en vrac dans le répertoire de base),
        # on ne descend pas dans les sous-dossiers : ils appartiennent à d'autres postes.
        if is_virtual and root != poste_dir:
            dirs.clear()
            continue

        for f in files:
            if f.lower().endswith(('.avi', '.mp4', '.mkv', '.mov', '.265')):
                if is_virtual:
                    cam_id = _dahua_camera_id(f)
                    if cam_id and cam_id != poste_name:
                        continue
                    if not cam_id and poste_name != 'DEFAULT':
                        continue
                videos.append(os.path.join(root, f))
    return sorted(videos)


def get_video_lane(filename):
    """
    Retourne la voie ('1' ou '2') selon le préfixe du nom de fichier.
    Retourne None si le fichier ne commence pas par '1_' ou '2_'.
    """
    basename = os.path.basename(filename)
    if basename.startswith("1_"):
        return "1"
    elif basename.startswith("2_"):
        return "2"
    return None


def is_dual_lane(videos):
    """
    Détecte si un poste a deux voies (contient des vidéos 1_ et 2_).
    """
    has_1 = any(get_video_lane(v) == "1" for v in videos)
    has_2 = any(get_video_lane(v) == "2" for v in videos)
    return has_1 and has_2


def load_mask_config(poste_dir, poste_name=None):
    """
    Charge le fichier mask.json d'un poste.
    Pour un poste normal : cherche poste_dir/mask.json
    Pour un poste virtuel (poste_dir == répertoire de base des vidéos) :
      cherche poste_dir/mask_{poste_name}.json pour éviter les collisions.
    Retourne la liste des zones de masquage ou [] si pas de fichier.
    """
    is_virtual = poste_name and poste_name != os.path.basename(poste_dir)
    if is_virtual:
        mask_file = os.path.join(poste_dir, f"mask_{poste_name}.json")
    else:
        mask_file = os.path.join(poste_dir, "mask.json")

    if not os.path.exists(mask_file):
        return []
    try:
        with open(mask_file, 'r') as f:
            data = json.load(f)
        zones = data.get("mask_zones", [])
        if zones:
            print(f"   🎭 Mask chargé: {len(zones)} zone(s) à masquer")
        return zones
    except (json.JSONDecodeError, IOError) as e:
        print(f"   ⚠️  Erreur lecture mask.json: {e}")
        return []


def load_direction_arrow(poste_dir, video_name, poste_name=None):
    """
    Flèche du sens autorisé pour cette vidéo (dessinée avec mask_picker.py), ou None.
    Chaque voie (fichiers 1_… / 2_…) est une caméra différente : elle a sa flèche.
    """
    is_virtual = poste_name and poste_name != os.path.basename(poste_dir)
    mask_file = os.path.join(poste_dir, f"mask_{poste_name}.json" if is_virtual else "mask.json")
    try:
        with open(mask_file) as f:
            directions = json.load(f).get("directions") or {}
    except (OSError, json.JSONDecodeError):
        return None
    return directions.get(get_video_lane(video_name) or "default")


def get_video_fps(video_path):
    """Récupère le FPS de la vidéo."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps if fps > 0 else 25.0


def extract_frame_number(filename):
    """Extrait le numéro de frame du nom de fichier crop."""
    match = re.search(r'_f(\d+)_', filename)
    if match:
        return int(match.group(1))
    return 0


def extract_vehicle_category(filename):
    """
    Extrait la catégorie de véhicule depuis le nom du fichier crop.
    Format attendu: plaque_f{frame}_{timestamp}_{CATEGORY}.jpg
    Catégories possibles: VL, PL, MOTO, BUS, VUL, INCONNU (VAN : ancien nom)
    """
    # Chercher le dernier segment avant l'extension
    name_no_ext = os.path.splitext(filename)[0]
    parts = name_no_ext.split('_')
    if parts:
        last_part = parts[-1].upper()
        if last_part in ('VL', 'PL', 'MOTO', 'BUS', 'VUL', 'VAN', 'INCONNU'):
            return last_part
    return "INCONNU"


# ============== GLM-OCR SERVER ==============

def check_glm_server():
    """Vérifie si le container ou le serveur GLM-OCR est actif.

    Vérifie d'abord le container Docker (même si l'API HTTP est tombée),
    puis l'API HTTP en fallback.
    """
    # Vérification Docker (plus fiable pour la détection VRAM)
    result = subprocess.run(
        ["docker", "inspect", "--format={{.State.Running}}", "qwen-labeler"],
        capture_output=True, text=True
    )
    if result.stdout.strip() == "true":
        return True
    # Fallback : vérifier l'API HTTP (cas où le container a un autre nom)
    try:
        import requests
        response = requests.get(f"{VLLM_URL}/models", timeout=5)
        if response.status_code == 200:
            return True
    except Exception:
        pass
    return False


def stop_glm_server():
    """Arrête le serveur GLM-OCR pour libérer la VRAM."""
    print("🛑 Arrêt de GLM-OCR pour libérer la VRAM...")
    # Arrêt direct du container (ne dépend pas de l'API HTTP)
    subprocess.run(["docker", "stop", "qwen-labeler"], capture_output=True, text=True)
    subprocess.run(["docker", "rm", "-f", "qwen-labeler"], capture_output=True, text=True)
    time.sleep(3)


def start_glm_server():
    """Démarre le serveur GLM-OCR."""
    print("🚀 Démarrage de GLM-OCR...")
    subprocess.run(
        ["docker", "rm", "-f", "qwen-labeler"],
        capture_output=True, text=True
    )
    result = subprocess.run(
        ["make", "start-glm-ocr"],
        cwd=BASE_DIR,
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"❌ Erreur au démarrage de GLM-OCR: {result.stderr}")
        return False
    print("✅ GLM-OCR démarré, attente du chargement...")
    return True


def glm_api_ready():
    """
    True seulement si vLLM a fini de charger le modèle et répond à une vraie
    requête (le container peut tourner bien avant que le modèle soit prêt).
    """
    try:
        import requests
        if requests.get(f"{VLLM_URL}/models", timeout=5).status_code != 200:
            return False
        r = requests.post(f"{VLLM_URL}/chat/completions", timeout=60, json={
            "model": GLM_MODEL,
            "messages": [{"role": "user", "content": "OK"}],
            "max_tokens": 1,
        })
        return r.status_code == 200
    except Exception:
        return False


def wait_for_glm_server(timeout=600):
    """Attend que le serveur GLM-OCR réponde réellement aux requêtes."""
    start_time = time.time()
    while time.time() - start_time < timeout:
        if glm_api_ready():
            print(f"✅ Serveur GLM-OCR prêt! ({int(time.time() - start_time)}s)")
            return True
        print(f"⏳ Attente du chargement... ({int(time.time() - start_time)}s)")
        time.sleep(10)
    print("❌ Timeout: le serveur GLM-OCR ne répond pas")
    return False


def restart_glm_server():
    """Redémarre complètement le container GLM-OCR et attend qu'il réponde."""
    print("🔄 Redémarrage de GLM-OCR...")
    stop_glm_server()
    return start_glm_server() and wait_for_glm_server()


def ensure_glm_ready():
    """
    Garantit un serveur GLM-OCR qui répond : le démarre s'il est absent,
    attend s'il est en cours de chargement, le redémarre s'il est bloqué.
    """
    if glm_api_ready():
        return True
    if not check_glm_server():
        print("🚀 Démarrage de GLM-OCR...")
        if start_glm_server() and wait_for_glm_server():
            return True
    elif wait_for_glm_server(timeout=300):  # peut-être encore en chargement
        return True
    return restart_glm_server()


# Échecs de traitement (vidéos/crops non traités) — récapitulés en fin de batch
FAILURES = []


def record_failure(poste, video, step, detail):
    FAILURES.append({"poste": poste, "video": video, "step": step, "detail": detail})


def release_gpu():
    """Arrête tous les containers GPU du pipeline (GLM-OCR + SAM3) et libère la VRAM."""
    print("\n🧹 Libération de la VRAM : arrêt des containers GLM-OCR et SAM3...")
    subprocess.run(["docker", "stop", "qwen-labeler"], capture_output=True, text=True)
    subprocess.run(["docker", "rm", "-f", "qwen-labeler"], capture_output=True, text=True)
    ids = subprocess.run(
        ["docker", "ps", "-q", "--filter", "ancestor=sam3-video-processor"],
        capture_output=True, text=True
    ).stdout.split()
    if ids:
        subprocess.run(["docker", "stop", *ids], capture_output=True, text=True)
    try:
        used = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15
        ).stdout.strip()
        print(f"   ✅ Containers arrêtés — VRAM utilisée : {used}")
    except Exception:
        print("   ✅ Containers arrêtés")


# ============== PIPELINE STEPS ==============

def clean_work_directories():
    """Nettoie les répertoires de travail entre chaque vidéo."""
    for dir_path in [CROP_DIR, CLEAN_DIR, CORRECTED_DIR, WORK_VIDEO_DIR, IMAGES_DIR]:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
        os.makedirs(dir_path, exist_ok=True)


def convert_h265_to_mp4(video_path):
    """
    Convertit un fichier H.265 brut (.265) en MP4 via ffmpeg.
    Le fichier MP4 est créé dans un dossier temporaire.
    Retourne le chemin du fichier MP4 converti, ou None en cas d'erreur.
    """
    tmp_dir = os.path.join(DATA_DIR, "tmp_h265")
    os.makedirs(tmp_dir, exist_ok=True)

    basename = os.path.splitext(os.path.basename(video_path))[0]
    mp4_path = os.path.join(tmp_dir, f"{basename}.mp4")

    # Si déjà converti, réutiliser
    if os.path.exists(mp4_path):
        print(f"   ♻️  Fichier déjà converti: {os.path.basename(mp4_path)}")
        return mp4_path

    print(f"   🔄 Conversion H.265 → MP4...")
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-fflags", "+genpts",
            "-c:v", "hevc",       # Forcer ffmpeg à l'interpréter l'entrée comme du HEVC
            "-i", video_path,
            "-map", "0:v:0",      # Sélectionner uniquement la première piste vidéo (ignorer l'audio et les métadonnées inconnues)
            "-c:v", "copy",       # Copier le flux sans réencoder
            "-tag:v", "hvc1",     # Forcer le tag MP4 correct pour le HEVC
            "-an",
            mp4_path
        ],
        capture_output=True, text=True
    )

    if result.returncode != 0:
        error_msg = result.stderr[-500:] if result.stderr else "Erreur inconnue"
        print(f"   ❌ Erreur conversion ffmpeg:\n{error_msg}")
        return None

    size_mb = os.path.getsize(mp4_path) / (1024 * 1024)
    print(f"   ✅ Converti: {os.path.basename(mp4_path)} ({size_mb:.0f} MB)")
    return mp4_path


def prepare_video_for_sam3(video_path):
    """
    Copie la vidéo dans le dossier de travail pour SAM3.
    SAM3 via Docker lit depuis data/videos, donc on utilise un dossier temporaire.
    """
    dest = os.path.join(WORK_VIDEO_DIR, os.path.basename(video_path))
    shutil.copy2(video_path, dest)
    return dest


def run_sam3_extraction(frame_skip=1, mask_zones=None):
    """Exécute l'extraction SAM3 via Docker avec sortie en temps réel."""
    # Construire la commande Docker
    docker_cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "--ipc=host",
        "--ulimit", "memlock=-1",
        "--ulimit", "stack=67108864",
        "-e", f"FRAME_SKIP={frame_skip}",
    ]

    # Passer MASK_ZONES comme env var Docker
    if mask_zones:
        docker_cmd += ["-e", f"MASK_ZONES={json.dumps(mask_zones)}"]

    docker_cmd += [
        "-v", f"{WORK_VIDEO_DIR}:/app/data/videos",
        "-v", f"{os.path.join(DATA_DIR, 'images')}:/app/data/images",
        "-v", f"{CROP_DIR}:/app/data/crop",
        "-v", f"{os.path.join(BASE_DIR, 'sam3_weights.pt')}:/app/sam3_weights.pt",
        "-v", f"{os.path.join(BASE_DIR, 'video_processor.py')}:/app/video_processor.py",
        "sam3-video-processor",
    ]

    # Streaming: on affiche la sortie en temps réel
    process = subprocess.Popen(
        docker_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    # Lire et afficher chaque ligne en temps réel
    for line in process.stdout:
        line = line.rstrip()
        if line:
            print(f"      {line}")

    process.wait()

    if process.returncode != 0:
        print(f"   ❌ SAM3 erreur (code {process.returncode})")
        return None  # erreur ≠ aucune plaque (False)

    crop_count = len([f for f in os.listdir(CROP_DIR)
                      if f.endswith(('.jpg', '.png', '.jpeg'))])
    print(f"   ✅ {crop_count} crops extraits")
    return crop_count > 0


def run_auto_sort():
    """Exécute le tri automatique des plaques."""
    env = os.environ.copy()
    env["CROP_DIR"] = CROP_DIR
    env["CLEAN_DIR"] = CLEAN_DIR
    env["REJECTED_BASE_DIR"] = os.path.join(DATA_DIR, "rejected_plates")

    result = subprocess.run(
        [sys.executable, "auto_sort_plates.py"],
        env=env,
        cwd=BASE_DIR,
        capture_output=True, text=True
    )

    if result.returncode != 0:
        print(f"   ❌ Erreur tri: {result.stderr[:300]}")
        return None  # erreur ≠ aucune plaque après tri (False)

    clean_count = len([f for f in os.listdir(CLEAN_DIR)
                       if f.endswith(('.jpg', '.png', '.jpeg'))])
    print(f"   ✅ {clean_count} plaques valides après tri")
    return clean_count > 0


def run_homography():
    """Correction de perspective (homographie)."""
    from homography import process_directory
    process_directory(CLEAN_DIR, CORRECTED_DIR)


def is_unreadable_crop(path, max_brightness=45, max_contrast=9):
    """
    Crop noir et sans contraste (nuit, zone sombre) : l'OCR y invente une plaque.
    Seuils mesurés sur ~290 000 crops : ne touche que ~0,2 % d'entre eux, tous
    illisibles ; les plaques délavées mais lisibles ont un contraste ≥ 7-10 avec
    une luminosité plus élevée.
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
    return img.mean() < max_brightness and img.std() < max_contrast


def encode_image(path):
    """Encode une image en base64."""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def clean_plate_text(text):
    """Nettoie le texte de la plaque."""
    return re.sub(r'[^A-Z0-9*]', '', text.upper())


def run_glm_ocr():
    """Exécute l'OCR avec GLM-OCR sur les plaques corrigées (en parallèle)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    client = OpenAI(api_key="EMPTY", base_url=VLLM_URL)

    files = sorted([f for f in os.listdir(CORRECTED_DIR)
                    if f.lower().endswith(('.jpg', '.png', '.jpeg'))])

    if not files:
        print("   ⚠️  Aucune image à OCR")
        return []

    results = []
    
    def process_file(filename):
        img_path = os.path.join(CORRECTED_DIR, filename)
        try:
            base64_image = encode_image(img_path)
            response = client.chat.completions.create(
                model=GLM_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                        {"type": "text", "text": OCR_PROMPT}
                    ]
                }],
                max_tokens=50
            )
            raw_answer = response.choices[0].message.content.strip()
            plate_text = clean_plate_text(raw_answer)
            return {
                "filename": filename,
                "plate": plate_text,
                "frame": extract_frame_number(filename),
                "category": extract_vehicle_category(filename)
            }
        except Exception as e:
            print(f"   ❌ Erreur OCR sur {filename}: {e}")
            return None

    # Parallélisation des appels OCR vers vLLM (vLLM est conçu pour le batching asynchrone)
    print(f"   🚀 OCR parallèle sur {len(files)} crops...")
    with ThreadPoolExecutor(max_workers=8) as executor:
        future_to_file = {executor.submit(process_file, f): f for f in files}
        for future in as_completed(future_to_file):
            res = future.result()
            if res is not None:
                results.append(res)

    print(f"   ✅ {len(results)} plaques lues par OCR")
    return results


def _has_letters_and_digits(plate_text):
    """Vérifie qu'une plaque contient à la fois des lettres ET des chiffres (ignore *)."""
    clean = plate_text.replace("*", "")
    has_letter = any(c.isalpha() for c in clean)
    has_digit = any(c.isdigit() for c in clean)
    return has_letter and has_digit


def apply_filters(ocr_results):
    """Applique les filtres de validation des plaques.

    Règles :
      1. Longueur entre MIN_PLATE_LENGTH et MAX_PLATE_LENGTH (8)
      2. Doit contenir au moins une lettre ET un chiffre
         (les plaques 100% lettres ou 100% chiffres sont rejetées)
      3. Padding avec '*' si < STANDARD_PLATE_LENGTH
    """
    initial_count = len(ocr_results)

    # Filtre longueur sur la forme normalisée (sans espaces/tirets) pour ne pas
    # rejeter les plaques FNI dont le format formaté "1234 AB 75" a 10 chars
    def _plate_norm_len(plate):
        return len(re.sub(r'[\s\-]', '', plate))

    filtered = [r for r in ocr_results
                if MIN_PLATE_LENGTH <= _plate_norm_len(r["plate"]) <= MAX_PLATE_LENGTH]
    rejected_length = initial_count - len(filtered)

    # Filtre alphanumérique : doit contenir lettres ET chiffres
    before_alpha = len(filtered)
    filtered = [r for r in filtered if _has_letters_and_digits(r["plate"])]
    rejected_alpha = before_alpha - len(filtered)

    # Padding uniquement pour les plaques SIV incomplètes (pas les FNI)
    for r in filtered:
        norm_len = _plate_norm_len(r["plate"])
        if norm_len < STANDARD_PLATE_LENGTH and r.get("format") != "FNI":
            missing = STANDARD_PLATE_LENGTH - norm_len
            r["plate"] = r["plate"] + "*" * missing

    print(f"   📋 Filtres: {len(filtered)}/{initial_count} conservées "
          f"(rejetées: {rejected_length} longueur, {rejected_alpha} non-alphanum)")
    return filtered


def apply_regex_correction(results):
    """Correction regex multi-format."""
    from regex_augmente import recognize_plate
    corrected = 0
    for r in results:
        result = recognize_plate(r["plate"])
        if result.plate and result.format != "UNKNOWN":
            r["plate"] = result.plate
            r["format"] = result.format
            corrected += 1
        else:
            r["format"] = "UNKNOWN"
    print(f"   ✅ {corrected}/{len(results)} plaques corrigées (regex)")
    return results


def apply_deduplication(results, fps, time_window=3):
    """Déduplication intelligente."""
    from dedup_plates import deduplicate

    deduped = deduplicate(results, fps, time_window=time_window)
    print(f"   📋 Dédup: {len(results)} → {len(deduped)} plaques uniques")
    return deduped


def calculate_timestamps(results, start_datetime, fps):
    """
    Calcule l'heure de passage pour chaque plaque.
    Retourne une liste de dicts avec 'date', 'timestamp', 'plate'.
    """
    final = []
    for r in results:
        seconds_elapsed = r["frame"] / fps
        passage_time = start_datetime + timedelta(seconds=seconds_elapsed)
        final.append({
            "date": start_datetime.strftime("%Y-%m-%d"),
            "timestamp": passage_time.strftime("%H:%M:%S"),
            "plate": r["plate"],
            "format": r.get("format", "UNKNOWN"),
            "frame": r["frame"],
            "category": r.get("category", "INCONNU"),
            "filename": r.get("filename", ""),
            "readings": r.get("readings", [r["plate"]]),
            "sens": r.get("sens", plate_direction.SENS_INCONNU),
            "moving": r.get("moving", False),
            "solo_box": r.get("solo_box"),
        })
    return final


def apply_same_second_filter(results):
    """
    Filtre anti-hallucination : une seule plaque par seconde, sauf les plaques
    suivies en mouvement (deux véhicules réels peuvent passer en même temps).
    """
    from collections import defaultdict

    FORMAT_PRIORITY = {"SIV": 0, "FNI": 1, "UNKNOWN": 2}
    groups = defaultdict(list)
    for r in results:
        key = f"{r['date']} {r['timestamp']}"
        groups[key].append(r)

    cleaned = []
    for time_key, plates in sorted(groups.items()):
        moving = [r for r in plates if r.get("moving")]
        if moving:
            cleaned.extend(moving)
            continue
        best = min(plates, key=lambda r: (
            FORMAT_PRIORITY.get(r.get("format", "UNKNOWN"), 2),
            r["plate"].count("*")
        ))
        cleaned.append(best)

    if len(results) != len(cleaned):
        print(f"   🧹 Anti-hallucination: {len(results)} → {len(cleaned)}")
    return cleaned


def _normalize_plate(plate_text):
    """Normalise une plaque pour la comparaison (supprime tirets, espaces, *)."""
    return re.sub(r'[\s\-*]', '', plate_text.upper())


def remove_cross_video_duplicates(results, time_window_s=10):
    """
    Supprime les doublons inter-vidéos dans une fenêtre temporelle.

    time_window_s=None : fenêtre infinie — une seule occurrence par plaque
                         sur l'ensemble du poste (dédup globale).
    time_window_s=N    : filtre les doublons vus dans les N dernières secondes.
    """
    from datetime import datetime as _dt
    if time_window_s is None:
        # Dédup globale : garder uniquement la première occurrence de chaque plaque
        seen: set[str] = set()
        unique = []
        for r in results:
            normalized = _normalize_plate(r["plate"])
            if normalized not in seen:
                seen.add(normalized)
                unique.append(r)
    else:
        seen_ts: dict[str, object] = {}  # plate_norm → dernier datetime
        unique = []
        for r in results:
            normalized = _normalize_plate(r["plate"])
            try:
                ts = _dt.strptime(f"{r['date']} {r['timestamp']}", "%Y-%m-%d %H:%M:%S")
            except (KeyError, ValueError):
                unique.append(r)
                continue
            last = seen_ts.get(normalized)
            if last is None or (ts - last).total_seconds() > time_window_s:
                seen_ts[normalized] = ts
                unique.append(r)
    if len(results) != len(unique):
        print(f"   🔁 Doublons inter-vidéos: {len(results)} → {len(unique)}")
    return unique


def remove_poste_duplicates(results):
    """
    Dédup finale d'un poste (toutes vidéos et voies confondues) :
    variantes OCR d'un même passage (≤ time_window_s s, cf. dedup_plates.are_near_duplicates),
    y compris le même véhicule vu par les caméras voie 1 et voie 2,
    puis plaques identiques sur tout le poste.
    """
    from dedup_plates import deduplicate_poste
    unique = deduplicate_poste(results)
    if len(results) != len(unique):
        print(f"   🔁 Dédup poste: {len(results)} → {len(unique)}")
    return unique

# ============== TRAITEMENT D'UNE VIDÉO ==============

def process_single_video(video_path, frame_skip=1, time_window=3, glm_ready=False):
    """
    Traite une seule vidéo à travers le pipeline complet.
    Retourne une liste de résultats [{date, timestamp, plate}, ...] ou [].
    """
    video_name = os.path.basename(video_path)
    date_str, start_dt = parse_video_name(video_name)

    if not date_str:
        print(f"   ⚠️  Nom de vidéo non reconnu: {video_name}, ignoré")
        return []

    print(f"\n   📹 {video_name} (début: {start_dt.strftime('%H:%M:%S')})")

    # Conversion H.265 si nécessaire
    converted_mp4 = None
    if video_path.lower().endswith('.265'):
        converted_mp4 = convert_h265_to_mp4(video_path)
        if not converted_mp4:
            print(f"   ❌ Impossible de convertir {video_name}, ignoré")
            return []
        video_path = converted_mp4

    # Nettoyer les dossiers de travail
    clean_work_directories()

    # Copier la vidéo dans le dossier de travail
    prepare_video_for_sam3(video_path)

    # Récupérer le FPS
    fps = get_video_fps(video_path)

    # Étape 1: SAM3
    print(f"   🔍 SAM3 (frame_skip={frame_skip})...")
    if not run_sam3_extraction(frame_skip=frame_skip):
        print(f"   ⚠️  Aucune plaque détectée, passage à la vidéo suivante")
        return []

    # Étape 2: Tri automatique
    print("   🗂️  Auto-sort...")
    if not run_auto_sort():
        print(f"   ⚠️  Aucune plaque valide après tri")
        return []

    # Étape 3: Homographie
    print("   📐 Homographie...")
    run_homography()

    # Étape 4: OCR
    print("   🤖 OCR GLM...")
    ocr_results = run_glm_ocr()
    if not ocr_results:
        print(f"   ⚠️  OCR n'a retourné aucun résultat")
        return []

    # Étape 5: Correction regex (avant filtre — la correction peut valider une plaque rejetée)
    corrected_raw = apply_regex_correction(ocr_results)

    # Étape 6: Filtre longueur + alphanumérique
    filtered = apply_filters(corrected_raw)
    if not filtered:
        print(f"   ⚠️  Aucune plaque valide après filtrage")
        return []

    corrected = filtered  # déjà corrigé

    # Étape 7: Déduplication
    deduped = apply_deduplication(corrected, fps, time_window)

    # Étape 8: Calcul des timestamps
    timestamped = calculate_timestamps(deduped, start_dt, fps)

    # Étape 9: Filtre même seconde
    unique = apply_same_second_filter(timestamped)

    print(f"   ✅ {len(unique)} plaques détectées dans cette vidéo")
    return unique


# ============== EXPORT CSV ==============

def export_poste_csv(poste_name, all_results):
    """
    Exporte les résultats d'un poste entier dans un seul CSV.
    Colonnes: Poste, Date, Timestamp, Categorie, Plaque, Sens
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(RESULTS_DIR, f"batch_{poste_name}_{timestamp}.csv")

    # Trier tous les résultats par date puis timestamp
    all_results.sort(key=lambda r: (r["date"], r["timestamp"]))

    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Poste", "Date", "Timestamp", "Categorie", "Plaque", "Sens"])

        for r in all_results:
            writer.writerow([
                poste_name,
                r["date"],
                r["timestamp"],
                r.get("category", "INCONNU"),
                r["plate"],
                r.get("sens", plate_direction.SENS_INCONNU)
            ])

    print(f"\n📄 CSV exporté: {output_file}")
    print(f"📊 Total: {len(all_results)} plaques")

    # Aperçu
    if all_results:
        print("\n📋 Aperçu (5 premières lignes):")
        print("-" * 60)
        for r in all_results[:5]:
            print(f"  {poste_name} | {r['date']} | {r['timestamp']} | {r.get('category', 'INCONNU')} | {r['plate']}")
        if len(all_results) > 5:
            print(f"  ... et {len(all_results) - 5} autres")

    return output_file


# ============== MAIN ==============

def _main():
    parser = argparse.ArgumentParser(
        description="Batch Processor - Traitement multi-vidéos / multi-postes"
    )
    parser.add_argument(
        "--postes", "-p",
        nargs="+",
        default=None,
        help="Liste des postes à traiter (ex: CA1 CA3). Par défaut: tous."
    )
    parser.add_argument(
        "--frame-skip", "-f",
        type=int,
        default=3,
        help="Sauter N frames entre chaque traitement SAM3 (défaut: 3)"
    )
    parser.add_argument(
        "--time-window", "-w",
        type=int,
        default=5,
        help="Fenêtre temporelle de déduplication en secondes (défaut: 5)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Affiche les postes et vidéos détectés sans traitement"
    )
    parser.add_argument(
        "--ocr-only",
        action="store_true",
        help="Ne relance pas SAM3 : refait OCR + dédup + CSV à partir des crops "
             "déjà extraits dans data/crops_per_video/{POSTE}/"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reprise après interruption : saute les postes ayant déjà un CSV "
             "results/batch_{POSTE}_*.csv et réutilise les vidéos dont les crops "
             "sont déjà dans data/crops_per_video/{POSTE}/ (SAM3 non relancé)"
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=0,
        help="Nombre max de vidéos à traiter par poste (0 = toutes)"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("🎬 BATCH PROCESSOR — TRAITEMENT MULTI-POSTES")
    print("=" * 70)
    print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"⏭️  Frame skip: {args.frame_skip}")
    print(f"🔄 Fenêtre dédup: {args.time_window}s")

    # Découvrir les postes
    postes = discover_postes(VIDEOS_BASE_DIR, args.postes)
    if not postes:
        print(f"❌ Aucun poste trouvé dans {VIDEOS_BASE_DIR}")
        sys.exit(1)

    print(f"\n📂 {len(postes)} poste(s) détecté(s): {', '.join(p[0] for p in postes)}")

    # Découvrir les vidéos par poste
    poste_videos = {}
    poste_dual = {}  # True si le poste a deux voies (vidéos 1_ et 2_)
    total_videos = 0
    for poste_name, poste_dir in postes:
        videos = discover_videos(poste_dir, poste_name)
        # Filtrer uniquement les vidéos dont le nom est parsable
        valid_videos = []
        for v in videos:
            date_str, start_dt = parse_video_name(os.path.basename(v))
            if date_str:
                valid_videos.append(v)
        poste_videos[poste_name] = valid_videos
        dual = is_dual_lane(valid_videos)
        poste_dual[poste_name] = dual
        total_videos += len(valid_videos)
        dual_label = " ↔️ 2 voies (CSV unique)" if dual else ""
        print(f"   📁 {poste_name}: {len(valid_videos)} vidéo(s){dual_label}")

    if total_videos == 0:
        print("❌ Aucune vidéo valide trouvée")
        sys.exit(1)

    # Mode dry-run : afficher les vidéos et sortir
    if args.dry_run:
        print("\n" + "=" * 70)
        print("🔍 MODE DRY-RUN — Liste des vidéos détectées")
        print("=" * 70)
        for poste_name, videos in poste_videos.items():
            dual_label = " ↔️ 2 voies (CSV unique)" if poste_dual.get(poste_name) else ""
            print(f"\n📁 {poste_name} ({len(videos)} vidéos){dual_label}:")
            for v in videos:
                vname = os.path.basename(v)
                date_str, start_dt = parse_video_name(vname)
                size_mb = os.path.getsize(v) / (1024 * 1024)
                lane = get_video_lane(v)
                lane_label = f" [Voie {lane}]" if lane else ""
                print(f"   🎥 {vname}{lane_label} | {date_str} {start_dt.strftime('%H:%M:%S')} | {size_mb:.0f} MB")
        print(f"\n📊 Total: {total_videos} vidéos dans {len(postes)} postes")
        print("✅ Dry-run terminé (aucun traitement effectué)")
        return

    # ============ TRAITEMENT RÉEL ============

    def fmt_duration(secs):
        """Formate une durée en texte lisible."""
        h, r = divmod(int(secs), 3600)
        m, s = divmod(r, 60)
        if h > 0:
            return f"{h}h{m:02d}m{s:02d}s"
        elif m > 0:
            return f"{m}m{s:02d}s"
        return f"{s}s"

    def fmt_size(bytes_val):
        """Formate une taille en MB/GB."""
        mb = bytes_val / (1024 * 1024)
        if mb >= 1024:
            return f"{mb / 1024:.1f} GB"
        return f"{mb:.0f} MB"

    def log_progress(msg):
        """Écrit un message dans le fichier de log + stdout."""
        print(msg)
        try:
            with open(progress_log, 'a') as f:
                f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")
        except Exception:
            pass

    # Fichier de log pour suivi en temps réel
    os.makedirs(RESULTS_DIR, exist_ok=True)
    progress_log = os.path.join(RESULTS_DIR, "batch_progress.log")
    with open(progress_log, 'a' if args.resume else 'w') as f:
        if args.resume:
            f.write("\n\n")
        f.write(f"=== BATCH PROCESSOR {'(REPRISE) ' if args.resume else ''}— Démarré {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        f.write(f"Postes: {', '.join(p[0] for p in postes)}\n")
        f.write(f"Vidéos total: {total_videos}\n\n")

    log_progress(f"\n📝 Log: {progress_log}")
    log_progress(f"   (suivre: tail -f {progress_log})\n")

    generated_csvs = []
    global_start = time.time()

    for poste_idx, (poste_name, poste_dir) in enumerate(postes):
        videos = poste_videos[poste_name]
        if args.max_videos > 0:
            videos = videos[:args.max_videos]

        if args.resume and not args.ocr_only and glob.glob(
                os.path.join(RESULTS_DIR, f"batch_{poste_name}_*.csv")):
            log_progress(f"\n⏭️  POSTE {poste_idx + 1}/{len(postes)}: {poste_name} déjà terminé (CSV présent) → ignoré (--resume)")
            continue

        poste_start = time.time()
        poste_total_size = sum(os.path.getsize(v) for v in videos)

        log_progress("\n" + "=" * 70)
        log_progress(f"📂 POSTE {poste_idx + 1}/{len(postes)}: {poste_name} ({len(videos)} vidéos, {fmt_size(poste_total_size)})")
        log_progress("=" * 70)

        # Charger le mask pour ce poste
        mask_zones = load_mask_config(poste_dir, poste_name)
        sans_fleche = sorted({get_video_lane(v) or "unique" for v in videos
                              if not load_direction_arrow(poste_dir, os.path.basename(v), poste_name)})
        if sans_fleche:
            log_progress(f"   ⚠️  Pas de flèche de sens (voie {', '.join(sans_fleche)}) → sens "
                         f"'indetermine'. À dessiner : python3 mask_picker.py {poste_dir}")

        # Préparer le dossier de crops par vidéo
        poste_crops_dir = os.path.join(CROPS_BASE_DIR, poste_name)
        if os.path.exists(poste_crops_dir) and not args.ocr_only and not args.resume:
            shutil.rmtree(poste_crops_dir)
        os.makedirs(poste_crops_dir, exist_ok=True)

        # ══════════════════════════════════════════════════════
        # PHASE 1 : SAM3 + Sort + Homographie sur TOUTES les vidéos
        # ══════════════════════════════════════════════════════
        log_progress(f"\n{'━' * 70}")
        log_progress(f"🔬 PHASE 1/{poste_name}: SAM3 + Tri + Homographie ({len(videos)} vidéos)")
        log_progress(f"{'━' * 70}")

        # Arrêter GLM-OCR si actif (libérer la VRAM pour SAM3)
        if check_glm_server() and not args.ocr_only:
            stop_glm_server()

        videos_with_crops = []  # (video_path, crops_dir, video_name, fps, date_str, start_dt)
        video_times = []

        for vid_idx, video_path in enumerate(videos):
            video_name = os.path.basename(video_path)
            video_size = os.path.getsize(video_path)
            video_start = time.time()

            date_str, start_dt = parse_video_name(video_name)

            if args.resume and not args.ocr_only:
                # Vidéo déjà extraite avant l'interruption ? Le dossier _frames est écrit
                # en dernier : sa présence (non vide) signale une extraction complète.
                video_base = os.path.splitext(video_name)[0]
                video_crop_dir = os.path.join(poste_crops_dir, video_base)
                video_frames_dir = os.path.join(poste_crops_dir, video_base + "_frames")
                crop_files = [f for f in os.listdir(video_crop_dir)
                              if f.lower().endswith(('.jpg', '.png', '.jpeg'))] \
                    if os.path.isdir(video_crop_dir) else []
                frames_done = os.path.isdir(video_frames_dir) and os.listdir(video_frames_dir)
                if crop_files and frames_done:
                    videos_with_crops.append({
                        "video_path": video_path,
                        "crops_dir": video_crop_dir,
                        "frames_dir": video_frames_dir,
                        "video_name": video_name,
                        "fps": get_video_fps(video_path),
                        "date_str": date_str,
                        "start_dt": start_dt,
                        "crop_count": len(crop_files),
                    })
                    log_progress(f"📹 {video_name}: {len(crop_files)} crops déjà extraits → SAM3 sauté (--resume)")
                    continue
                # Extraction partielle éventuelle : repartir de zéro pour cette vidéo
                for d in (video_crop_dir, video_frames_dir):
                    if os.path.isdir(d):
                        shutil.rmtree(d)

            if args.ocr_only:
                # Réutiliser les crops déjà extraits par SAM3 (aucun traitement GPU SAM3)
                video_base = os.path.splitext(video_name)[0]
                video_crop_dir = os.path.join(poste_crops_dir, video_base)
                crop_files = [f for f in os.listdir(video_crop_dir)
                              if f.lower().endswith(('.jpg', '.png', '.jpeg'))] \
                    if os.path.isdir(video_crop_dir) else []
                if crop_files:
                    videos_with_crops.append({
                        "video_path": video_path,
                        "crops_dir": video_crop_dir,
                        "frames_dir": os.path.join(poste_crops_dir, video_base + "_frames"),
                        "video_name": video_name,
                        "fps": get_video_fps(video_path),
                        "date_str": date_str,
                        "start_dt": start_dt,
                        "crop_count": len(crop_files),
                    })
                    log_progress(f"📹 {video_name}: {len(crop_files)} crops existants (--ocr-only)")
                else:
                    log_progress(f"📹 {video_name}: aucun crop existant → ignorée (--ocr-only)")
                continue

            # Conversion H.265 si nécessaire
            actual_video_path = video_path
            if video_path.lower().endswith('.265'):
                converted = convert_h265_to_mp4(video_path)
                if not converted:
                    log_progress(f"   ❌ Impossible de convertir {video_name}, ignoré")
                    record_failure(poste_name, video_name, "conversion H.265", "ffmpeg a échoué")
                    video_times.append(time.time() - video_start)
                    continue
                actual_video_path = converted

            fps = get_video_fps(actual_video_path)

            # Progress bar
            progress_pct = (vid_idx / len(videos)) * 100
            bar_len = 20
            filled = int(bar_len * vid_idx / len(videos))
            bar = "█" * filled + "░" * (bar_len - filled)

            if video_times:
                avg_t = sum(video_times) / len(video_times)
                eta = fmt_duration(avg_t * (len(videos) - vid_idx))
            else:
                eta = "calcul..."

            log_progress(f"\n{'─' * 60}")
            log_progress(f"[{bar}] {progress_pct:.0f}% — Phase 1 — Vidéo {vid_idx + 1}/{len(videos)} — ETA: {eta}")
            log_progress(f"📹 {video_name} ({fmt_size(video_size)}, {start_dt.strftime('%H:%M:%S')}, FPS:{fps:.0f})")

            # Nettoyer les dossiers de travail
            clean_work_directories()
            prepare_video_for_sam3(actual_video_path)

            # SAM3
            log_progress(f"   🔍 SAM3 (frame_skip={args.frame_skip})...")
            step_start = time.time()
            has_crops = run_sam3_extraction(frame_skip=args.frame_skip, mask_zones=mask_zones)
            sam3_dur = time.time() - step_start
            log_progress(f"   ⏱️  SAM3: {fmt_duration(sam3_dur)}")

            if has_crops is None:
                log_progress(f"   ❌ SAM3 en erreur → vidéo non traitée")
                record_failure(poste_name, video_name, "SAM3", "container SAM3 en erreur")
                video_times.append(time.time() - video_start)
                continue
            if not has_crops:
                log_progress(f"   ⏭️  Aucune plaque → vidéo suivante")
                video_times.append(time.time() - video_start)
                continue

            # Auto-sort
            log_progress("   🗂️  Auto-sort...")
            sort_ok = run_auto_sort()
            if sort_ok is None:
                log_progress(f"   ❌ Tri en erreur → vidéo non traitée")
                record_failure(poste_name, video_name, "tri", "auto_sort_plates.py en erreur")
                video_times.append(time.time() - video_start)
                continue
            if not sort_ok:
                log_progress(f"   ⏭️  Rien après tri → vidéo suivante")
                video_times.append(time.time() - video_start)
                continue

            # Homographie
            log_progress("   📐 Homographie...")
            run_homography()

            # Sauvegarder les crops corrigés dans un dossier par vidéo
            video_base = os.path.splitext(video_name)[0]
            video_crop_dir = os.path.join(poste_crops_dir, video_base)
            os.makedirs(video_crop_dir, exist_ok=True)

            corrected_count = 0
            for f in os.listdir(CORRECTED_DIR):
                if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                    shutil.copy2(os.path.join(CORRECTED_DIR, f), os.path.join(video_crop_dir, f))
                    corrected_count += 1
            positions_src = os.path.join(CROP_DIR, plate_direction.POSITIONS_FILE)
            if os.path.exists(positions_src):
                shutil.copy2(positions_src, video_crop_dir)

            # Sauvegarder les frames entières (data/images/) par vidéo
            video_frames_dir = os.path.join(poste_crops_dir, video_base + "_frames")
            os.makedirs(video_frames_dir, exist_ok=True)
            frames_count = 0
            if os.path.exists(IMAGES_DIR):
                for f in os.listdir(IMAGES_DIR):
                    if f.lower().endswith(('.jpg', '.png', '.jpeg')):
                        shutil.copy2(os.path.join(IMAGES_DIR, f), os.path.join(video_frames_dir, f))
                        frames_count += 1

            video_dur = time.time() - video_start
            video_times.append(video_dur)

            if corrected_count > 0:
                videos_with_crops.append({
                    "video_path": video_path,
                    "crops_dir": video_crop_dir,
                    "frames_dir": video_frames_dir,
                    "video_name": video_name,
                    "fps": fps,
                    "date_str": date_str,
                    "start_dt": start_dt,
                    "crop_count": corrected_count
                })
                log_progress(f"   ✅ {corrected_count} crops + {frames_count} frames sauvegardés ({fmt_duration(video_dur)})")
            else:
                log_progress(f"   ⏭️  Aucun crop valide ({fmt_duration(video_dur)})")

        phase1_dur = time.time() - poste_start
        log_progress(f"\n📊 Phase 1 terminée: {len(videos_with_crops)}/{len(videos)} vidéos avec plaques ({fmt_duration(phase1_dur)})")
        total_crops = sum(v["crop_count"] for v in videos_with_crops)
        log_progress(f"   📷 Total crops à OCR: {total_crops}")

        if not videos_with_crops:
            log_progress(f"\n⚠️  Poste {poste_name}: aucune plaque détectée dans aucune vidéo")
            continue

        # ══════════════════════════════════════════════════════
        # PHASE 2 : OCR + Filtres sur TOUS les crops
        # ══════════════════════════════════════════════════════
        log_progress(f"\n{'━' * 70}")
        log_progress(f"🤖 PHASE 2/{poste_name}: OCR + Filtres ({len(videos_with_crops)} vidéos, {total_crops} crops)")
        log_progress(f"{'━' * 70}")

        # GLM-OCR prêt (démarré une seule fois pour tout le poste, redémarré si bloqué)
        log_progress("   🚀 Vérification / démarrage GLM-OCR...")
        if not ensure_glm_ready():
            log_progress("   ❌ GLM-OCR indisponible même après redémarrage — OCR du poste non fait")
            for vinfo in videos_with_crops:
                record_failure(poste_name, vinfo["video_name"], "OCR",
                               f"GLM-OCR indisponible ({vinfo['crop_count']} crops non lus)")
            continue

        phase2_start = time.time()
        poste_results = []

        # Client unique pour tout le poste (évite de recréer une session HTTP par vidéo)
        ocr_client = OpenAI(api_key="EMPTY", base_url=VLLM_URL)

        for vid_idx, vinfo in enumerate(videos_with_crops):
            log_progress(f"\n   {'─' * 40}")
            log_progress(f"   📋 OCR {vid_idx + 1}/{len(videos_with_crops)}: {vinfo['video_name']} ({vinfo['crop_count']} crops)")

            files = sorted([f for f in os.listdir(vinfo["crops_dir"])
                           if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
            unreadable = [f for f in files
                          if is_unreadable_crop(os.path.join(vinfo["crops_dir"], f))]
            if unreadable:
                files = [f for f in files if f not in set(unreadable)]
                log_progress(f"   🌑 {len(unreadable)} crops sombres sans contraste ignorés (illisibles)")

            import threading
            ocr_errors = []
            # Coupe-circuit : après N échecs consécutifs, le serveur est considéré hors
            # service → les crops restants sont mis de côté immédiatement (sans attendre
            # leurs essais), puis GLM-OCR est redémarré et ces crops relancés.
            server_down = threading.Event()
            fail_streak = [0]
            streak_lock = threading.Lock()
            MAX_FAIL_STREAK = 16

            def _ocr_one(filename, crops_dir=vinfo["crops_dir"], client=ocr_client):
                if server_down.is_set():
                    ocr_errors.append((filename, "serveur GLM-OCR hors service"))
                    return None
                for attempt in range(4):
                    try:
                        result = _ocr_attempt(filename, crops_dir, client)
                        with streak_lock:
                            fail_streak[0] = 0
                        return result
                    except Exception as e:
                        if attempt == 3 or server_down.is_set():
                            with streak_lock:
                                fail_streak[0] += 1
                                if fail_streak[0] >= MAX_FAIL_STREAK:
                                    server_down.set()
                            ocr_errors.append((filename, f"{type(e).__name__}: {e}"))
                            return None
                        time.sleep(2 ** attempt * 2)

            def _ocr_attempt(filename, crops_dir, client):
                base64_image = encode_image(os.path.join(crops_dir, filename))
                response = client.chat.completions.create(
                    model=GLM_MODEL,
                    messages=[{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}},
                            {"type": "text", "text": OCR_PROMPT}
                        ]
                    }],
                    max_tokens=50,
                    # Décodage glouton : sans ce paramètre vLLM échantillonne (temperature=1.0,
                    # le generation_config de GLM-OCR ne fixe pas de température) → ~18 % de
                    # lectures différentes d'un run à l'autre sur les mêmes crops.
                    temperature=0
                )
                raw_answer = response.choices[0].message.content.strip()
                plate_text = clean_plate_text(raw_answer)
                return {
                    "filename": filename,
                    "plate": plate_text,
                    "frame": extract_frame_number(filename),
                    "category": extract_vehicle_category(filename)
                }

            from concurrent.futures import ThreadPoolExecutor, as_completed

            def _run_ocr(file_list):
                out = []
                with ThreadPoolExecutor(max_workers=8) as executor:
                    futures = {executor.submit(_ocr_one, f): f for f in file_list}
                    for future in as_completed(futures):
                        result = future.result()
                        if result is not None:
                            out.append(result)
                return out

            ocr_results = _run_ocr(files)

            restarts = 0
            had_errors = bool(ocr_errors)
            while ocr_errors and restarts < 2:
                failed_files = [f for f, _ in ocr_errors]
                log_progress(f"   ❌ {len(failed_files)}/{len(files)} crops en échec OCR "
                             f"(ex: {ocr_errors[0][1][:150]}) → redémarrage GLM-OCR et nouvel essai")
                ocr_errors.clear()
                server_down.clear()
                fail_streak[0] = 0
                restarts += 1
                if not restart_glm_server():
                    ocr_errors.extend((f, "GLM-OCR indisponible après redémarrage") for f in failed_files)
                    break
                ocr_results += _run_ocr(failed_files)
            if had_errors:
                if ocr_errors:
                    log_progress(f"   ❌ {len(ocr_errors)} crops toujours non lus (ex: {ocr_errors[0][1][:150]})")
                    record_failure(poste_name, vinfo["video_name"], "OCR",
                                   f"{len(ocr_errors)}/{len(files)} crops non lus ({ocr_errors[0][1][:100]})")
                else:
                    log_progress(f"   ✅ Tous les crops en échec ont été rattrapés après redémarrage")

            if not ocr_results:
                log_progress(f"   ⚠️  OCR sans résultat")
                continue

            log_progress(f"   ✅ {len(ocr_results)} plaques lues")

            # Correction regex d'abord — peut valider des plaques qu'un filtre brut rejetterait
            corrected = apply_regex_correction(ocr_results)
            filtered = apply_filters(corrected)
            if not filtered:
                continue

            # Sens de circulation : passages suivis + flèche du poste
            positions = plate_direction.load_positions(vinfo["crops_dir"])
            if not positions:
                log_progress("   ⚠️  Positions des plaques absentes (crops d'une ancienne version) → sens inconnu")
            plate_direction.assign_tracks(
                filtered, positions,
                load_direction_arrow(poste_dir, vinfo["video_name"], poste_name), vinfo["fps"])
            from dedup_plates import collapse_tracks
            passages = collapse_tracks(filtered)
            log_progress(f"   🧭 Suivi: {len(filtered)} lectures → {len(passages)} passages")

            deduped = apply_deduplication(passages, vinfo["fps"], args.time_window)
            timestamped = calculate_timestamps(deduped, vinfo["start_dt"], vinfo["fps"])
            unique = apply_same_second_filter(timestamped)

            # Renommer les crops avec le texte de la plaque
            renamed_count = 0
            for r in unique:
                old_filename = r.get("filename", "")
                if old_filename:
                    old_path = os.path.join(vinfo["crops_dir"], old_filename)
                    if os.path.exists(old_path):
                        # Construire le nouveau nom : PLATE_f{frame}_p{n}_{CATEGORY}.jpg
                        # (f/p conservés : ils relient le crop à positions.json en --ocr-only)
                        plate_safe = r["plate"].replace("*", "_")
                        ext = os.path.splitext(old_filename)[1]
                        category = r.get("category", "INCONNU")
                        key = plate_direction.detection_key(old_filename) or f"f{r['frame']}"
                        new_filename = f"{plate_safe}_{key}_{category}{ext}"
                        new_path = os.path.join(vinfo["crops_dir"], new_filename)
                        try:
                            os.rename(old_path, new_path)
                            r["filename"] = new_filename
                            renamed_count += 1
                        except OSError:
                            pass  # En cas de conflit de nom, on garde l'original
            if renamed_count > 0:
                log_progress(f"   📝 {renamed_count} crops renommés avec le texte de la plaque")

            # Copier les frames entières dans un dossier par poste avec le nom de la plaque
            poste_frames_dir = os.path.join(FRAMES_BASE_DIR, poste_name)
            os.makedirs(poste_frames_dir, exist_ok=True)
            frames_dir = vinfo.get("frames_dir", "")
            frames_copied = 0
            if frames_dir and os.path.exists(frames_dir):
                for r in unique:
                    old_filename = r.get("filename", "")
                    if not old_filename:
                        continue
                    # Le nom original avant renommage (crop et frame ont le même nom initial)
                    # Retrouver le fichier frame correspondant par le numéro de frame
                    frame_num = r.get("frame", 0)
                    plate_safe = r["plate"].replace("*", "_")
                    category = r.get("category", "INCONNU")
                    # Chercher la frame correspondante dans le dossier frames
                    for ff in os.listdir(frames_dir):
                        if f"_f{frame_num}_" in ff:
                            ext = os.path.splitext(ff)[1]
                            new_name = f"{plate_safe}_{category}_f{frame_num}{ext}"
                            src = os.path.join(frames_dir, ff)
                            dst = os.path.join(poste_frames_dir, new_name)
                            try:
                                shutil.copy2(src, dst)
                                frames_copied += 1
                            except OSError:
                                pass
                            break
            if frames_copied > 0:
                log_progress(f"   🖼️  {frames_copied} frames entières sauvées dans frames_per_poste/{poste_name}/")

            # Ajouter la voie (préfixe 1_/2_) à chaque résultat (stats uniquement, pas dans le CSV)
            video_lane = get_video_lane(vinfo["video_name"])
            for r in unique:
                r["voie"] = video_lane

            poste_results.extend(unique)
            log_progress(f"   📊 {len(unique)} plaques uniques (total poste: {len(poste_results)})")

        phase2_dur = time.time() - phase2_start
        log_progress(f"\n📊 Phase 2 terminée: {len(poste_results)} plaques ({fmt_duration(phase2_dur)})")

        # ── Déduplication globale du poste (toutes vidéos confondues) ──
        before_global = len(poste_results)
        poste_results = remove_poste_duplicates(poste_results)
        if len(poste_results) != before_global:
            log_progress(f"   🔁 Dédup globale: {before_global} → {len(poste_results)} plaques uniques")

        # ── Plaques vues sur une seule image : sens déduit de leur position (par caméra) ──
        for lane in {r.get("voie") for r in poste_results}:
            refs = []
            for v in videos_with_crops:
                if get_video_lane(v["video_name"]) == lane:
                    refs += plate_direction.reference_tracks(
                        plate_direction.load_positions(v["crops_dir"]),
                        load_direction_arrow(poste_dir, v["video_name"], poste_name), v["fps"])
            n_deduits = plate_direction.deduce_sens(
                [r for r in poste_results if r.get("voie") == lane], refs)
            if n_deduits:
                log_progress(f"   🧭 {n_deduits} sens déduits de la position (plaque vue sur une seule image)")

        # ── Export CSV pour ce poste ──
        poste_dur = time.time() - poste_start
        if poste_results:
            # Un seul CSV par poste (les deux voies fusionnées, triées par Date puis Timestamp)
            csv_path = export_poste_csv(poste_name, poste_results)
            generated_csvs.append(csv_path)
            n_sens = {s: sum(r.get("sens") == s for r in poste_results)
                      for s in (plate_direction.SENS_OK, plate_direction.SENS_KO, plate_direction.SENS_INCONNU)}
            log_progress("   🧭 Sens: " + ", ".join(f"{n} {s}" for s, n in n_sens.items()))
            if poste_dual.get(poste_name):
                v1_count = sum(1 for r in poste_results if r.get("voie") == "1")
                v2_count = sum(1 for r in poste_results if r.get("voie") == "2")
                log_progress(f"\n✅ Poste {poste_name} (2 voies): {len(poste_results)} plaques (V1:{v1_count} V2:{v2_count}) en {fmt_duration(poste_dur)}")
            else:
                log_progress(f"\n✅ Poste {poste_name}: {len(poste_results)} plaques en {fmt_duration(poste_dur)}")
        else:
            log_progress(f"\n⚠️  Poste {poste_name}: aucun résultat ({fmt_duration(poste_dur)})")

        # Arrêter GLM-OCR pour le prochain poste (SAM3 a besoin de VRAM)
        if check_glm_server() and not args.ocr_only:
            stop_glm_server()

    # ============ RÉSUMÉ FINAL ============
    elapsed = time.time() - global_start

    summary = []
    summary.append("\n" + "=" * 70)
    summary.append("✅ BATCH PROCESSOR TERMINÉ")
    summary.append("=" * 70)
    summary.append(f"⏱️  Durée totale: {fmt_duration(elapsed)}")
    summary.append(f"📂 Postes traités: {len(postes)}")
    summary.append(f"🎬 Vidéos traitées: {total_videos}")

    summary.append(f"\n📄 Fichiers CSV générés:")
    for csv_path in generated_csvs:
        summary.append(f"   → {csv_path}")

    if not generated_csvs:
        summary.append("   ⚠️  Aucun CSV généré")

    if FAILURES:
        summary.append(f"\n❌ {len(FAILURES)} ÉCHEC(S) — vidéos/crops NON traités :")
        for f in FAILURES:
            summary.append(f"   → {f['poste']} | {f['video']} | {f['step']} | {f['detail']}")
        ocr_postes = sorted({f['poste'] for f in FAILURES if f['step'] == 'OCR'})
        if ocr_postes:
            summary.append("   ↪ Rattrapage OCR sans refaire SAM3 : "
                           "python3 batch_processor.py --ocr-only --postes " + " ".join(ocr_postes))
    else:
        summary.append("\n✅ Aucun échec : toutes les vidéos ont été traitées")

    summary.append(f"\n📝 Log complet: {progress_log}")

    for line in summary:
        log_progress(line)


def main():
    """Lance le batch puis libère toujours la VRAM (fin normale, erreur ou Ctrl+C)."""
    exit_code = 0
    try:
        _main()
    except KeyboardInterrupt:
        print("\n⛔ Interrompu par l'utilisateur")
        exit_code = 130
    except Exception:
        import traceback
        traceback.print_exc()
        exit_code = 2
    finally:
        if not {"--dry-run", "-h", "--help"} & set(sys.argv):
            release_gpu()
    if FAILURES and exit_code == 0:
        exit_code = 1
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
