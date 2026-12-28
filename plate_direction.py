#!/usr/bin/env python3
"""
Sens de circulation : suit chaque plaque d'une image à l'autre et compare son
déplacement à la flèche du poste (dessinée avec mask_picker.py).

  video_processor.py  → positions.json : la boîte de CHAQUE plaque détectée
  build_tracks()      → regroupe les boîtes d'un même véhicule (un « passage »)
  track_direction()   → 'autorise' / 'interdit' / 'indetermine'
  deduce_sens()       → plaque vue sur une seule image : sens des passages suivis
                        au même endroit de l'image

Le sens est calculé APRÈS SAM3, à partir des positions enregistrées : modifier
une flèche ne demande que `batch_processor.py --ocr-only`.
"""

import json
import math
import os
import re

SENS_OK = "autorise"
SENS_KO = "interdit"
SENS_INCONNU = "indetermine"

POSITIONS_FILE = "positions.json"

MAX_GAP_S = 1.0        # trou maximal entre deux détections d'un même passage
MAX_SIZE_RATIO = 2.0   # une plaque ne double pas de taille entre deux détections
FAST_GAP_S = 0.25      # véhicule rapide : grand saut admis entre deux images proches
FAST_GATE = 4.0        # ... jusqu'à 4 largeurs de plaque
MIN_MOVE_WIDTHS = 0.3  # déplacement minimal, en largeurs de plaque
MIN_MOVE_PX = 15       # ... et en pixels (tremblement de la boîte, véhicule arrêté)
MIN_COS = 0.35         # déplacement presque perpendiculaire à la flèche → indéterminé

# Plaque vue une seule fois : comparaison aux passages suivis les plus proches
NEAR_TRACKS = 15       # nombre de passages comparés
NEAR_WIDTHS = 0.6      # tous à moins de 0,6 largeur de plaque
NEAR_AGREE = 0.93      # ... et presque tous du même sens, sinon indéterminé

_KEY_RE = re.compile(r'_f(\d+)_(?:\d{6}_)?p(\d+)_')


def detection_key(filename):
    """'plaque_f120_171005_p0_VL.jpg' ou 'AB-123-CD_f120_p0_VL.jpg' → 'f120_p0'."""
    m = _KEY_RE.search(filename)
    return f"f{m.group(1)}_p{m.group(2)}" if m else None


def load_positions(crops_dir):
    """{clé: {'frame', 'box'}} ; {} pour des crops extraits avant cette fonction."""
    path = os.path.join(crops_dir, POSITIONS_FILE)
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def build_tracks(positions, fps):
    """
    Associe les plaques d'image en image, la paire la plus proche d'abord ; les
    passages déjà en mouvement (position attendue connue) sont servis avant les
    plaques vues une seule fois, dont on ignore encore la vitesse.
    Retourne une liste de passages ; un passage = liste de (frame, clé, box).
    """
    by_frame = {}
    for key, d in positions.items():
        by_frame.setdefault(d["frame"], []).append((d["frame"], key, d["box"]))

    max_gap = MAX_GAP_S * fps
    active, done = [], []
    for frame in sorted(by_frame):
        still = []
        for t in active:
            (still if frame - t[-1][0] <= max_gap else done).append(t)
        active = still

        pairs = []
        for ti, t in enumerate(active):
            last_f, _, last_b = t[-1]
            lx, ly = _center(last_b)
            width, height = max(last_b[2] - last_b[0], 1), max(last_b[3] - last_b[1], 1)
            fast = frame - last_f <= FAST_GAP_S * fps
            px, py, gate = lx, ly, (FAST_GATE if fast else 2.0) * width
            if len(t) >= 2:
                prev_f, _, prev_b = t[-2]
                qx, qy = _center(prev_b)
                k = (frame - last_f) / max(last_f - prev_f, 1)
                px, py = lx + (lx - qx) * k, ly + (ly - qy) * k
                gate = 1.2 * width
            for di, (_, _, box) in enumerate(by_frame[frame]):
                w, h = max(box[2] - box[0], 1), max(box[3] - box[1], 1)
                # largeur OU hauteur : une plaque coupée par le bord n'en garde qu'une
                if min(max(w / width, width / w), max(h / height, height / h)) > MAX_SIZE_RATIO:
                    continue
                cx, cy = _center(box)
                # un véhicule qui freine reste près de sa dernière position
                d = min(math.hypot(cx - px, cy - py), math.hypot(cx - lx, cy - ly))
                # plaque coupée par le bord : la largeur de référence est la plus grande
                if d <= gate * max(w, width) / width:
                    pairs.append((len(t) < 2, d / width, ti, di))

        used_t, used_d = set(), set()
        for _, _, ti, di in sorted(pairs):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            active[ti].append(by_frame[frame][di])
        for di, det in enumerate(by_frame[frame]):
            if di not in used_d:
                active.append([det])
    return done + active


def track_motion(track):
    """
    Déplacement (dx, dy) du passage, ou None si la plaque n'a pas vraiment bougé.
    Moyenne du premier tiers contre moyenne du dernier : une boîte mal placée ne
    suffit pas à inverser le sens.
    """
    if len(track) < 2:
        return None
    n = max(1, len(track) // 3)

    def mean(part):
        cs = [_center(b) for _, _, b in part]
        return sum(c[0] for c in cs) / len(cs), sum(c[1] for c in cs) / len(cs)

    (x0, y0), (x1, y1) = mean(track[:n]), mean(track[-n:])
    widths = sorted(b[2] - b[0] for _, _, b in track)
    if math.hypot(x1 - x0, y1 - y0) < max(MIN_MOVE_PX, MIN_MOVE_WIDTHS * widths[len(widths) // 2]):
        return None
    return x1 - x0, y1 - y0


def track_direction(motion, arrow):
    """Sens d'un déplacement par rapport à la flèche {'x1','y1','x2','y2'} du poste."""
    if motion is None or not arrow:
        return SENS_INCONNU
    ax, ay = arrow["x2"] - arrow["x1"], arrow["y2"] - arrow["y1"]
    norm = math.hypot(ax, ay) * math.hypot(*motion)
    if norm == 0:
        return SENS_INCONNU
    cos = (ax * motion[0] + ay * motion[1]) / norm
    if abs(cos) < MIN_COS:
        return SENS_INCONNU
    return SENS_OK if cos > 0 else SENS_KO


def assign_tracks(results, positions, arrow, fps):
    """
    Ajoute à chaque lecture OCR : 'track' (n° de passage ou None), 'sens' et
    'moving' (passage réellement suivi en mouvement). Une plaque vue sur une seule
    image reçoit aussi 'solo_box', sa position, pour deduce_sens().
    """
    info, solo = {}, {}
    for tid, track in enumerate(build_tracks(positions, fps)):
        motion = track_motion(track)
        sens = track_direction(motion, arrow)
        for _, key, _ in track:
            info[key] = (tid, sens, motion is not None)
        if len(track) == 1:
            solo[track[0][1]] = track[0][2]
    for r in results:
        key = detection_key(r["filename"])
        r["track"], r["sens"], r["moving"] = info.get(key, (None, SENS_INCONNU, False))
        r["solo_box"] = solo.get(key)
    return results


def reference_tracks(positions, arrow, fps):
    """Passages au sens mesuré : liste de (sens, [boîtes])."""
    refs = []
    for track in build_tracks(positions, fps):
        sens = track_direction(track_motion(track), arrow)
        if sens != SENS_INCONNU:
            refs.append((sens, [box for _, _, box in track]))
    return refs


def guess_sens(box, refs):
    """Sens d'une plaque vue une seule fois, d'après les passages au même endroit."""
    if len(refs) < NEAR_TRACKS:
        return SENS_INCONNU
    widths = sorted(b[2] - b[0] for _, boxes in refs for b in boxes)
    x, y = _center(box)
    near = sorted(
        (min(math.hypot(cx - x, cy - y) for cx, cy in map(_center, boxes)), sens)
        for sens, boxes in refs)[:NEAR_TRACKS]
    if near[-1][0] > NEAR_WIDTHS * widths[len(widths) // 2]:
        return SENS_INCONNU
    ok = sum(sens == SENS_OK for _, sens in near) / NEAR_TRACKS
    if ok >= NEAR_AGREE:
        return SENS_OK
    return SENS_KO if ok <= 1 - NEAR_AGREE else SENS_INCONNU


def deduce_sens(rows, refs):
    """
    Complète les lignes 'indetermine' dont la plaque n'a été vue qu'une fois. À
    appeler après la déduplication : aucune ligne n'est ajoutée ni retirée.
    Retourne le nombre de sens déduits.
    """
    n = 0
    for r in rows:
        if r.get("sens") == SENS_INCONNU and r.get("solo_box"):
            r["sens"] = guess_sens(r["solo_box"], refs)
            n += r["sens"] != SENS_INCONNU
    return n


def merge_sens(rows):
    """Sens d'un groupe de lectures du même véhicule : majorité, égalité → indéterminé."""
    ok = sum(r.get("sens") == SENS_OK for r in rows)
    ko = sum(r.get("sens") == SENS_KO for r in rows)
    if ok == ko:
        return SENS_INCONNU
    return SENS_OK if ok > ko else SENS_KO


def opposite(sens1, sens2):
    return {sens1, sens2} == {SENS_OK, SENS_KO}
