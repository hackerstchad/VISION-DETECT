#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD-LEARN-VISION - Vision par Ordinateur Avancée (sans MediaPipe)
Développé par HiddenWorld Communauté Tchadienne
"""

import os
import sys
import cv2
import math
import time
import json
import random
import urllib.request
import numpy as np
from datetime import datetime

# ─── COULEURS HACKER ───
class C:
    R = '\033[91m'; G = '\033[92m'; Y = '\033[93m'
    B = '\033[94m'; M = '\033[95m'; C = '\033[96m'
    W = '\033[97m'; D = '\033[2m'; BLD = '\033[1m'
    RST = '\033[0m'

def clear(): os.system('cls' if os.name=='nt' else 'clear')

def banner():
    print(f"{C.C}{C.BLD}")
    print("  ████████╗██████╗        ██╗     ███████╗ █████╗ ██████╗ ███╗   ██╗")
    print("  ╚══██╔══╝██╔══██╗       ██║     ██╔════╝██╔══██╗██╔══██╗████╗  ██║")
    print("     ██║   ██║  ██║       ██║     █████╗  ███████║██████╔╝██╔██╗ ██║")
    print("     ██║   ██║  ██║       ██║     ██╔══╝  ██╔══██║██╔══██╗██║╚██╗██║")
    print("     ██║   ██████╔╝       ███████╗███████╗██║  ██║██║  ██║██║ ╚████║")
    print("     ╚═╝   ╚═════╝        ╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝")
    print(f"{C.G}{C.BLD}        TD-LEARN-VISION v7.0 - Vision par Ordinateur OpenCV{ C.RST }")
    print(f"{C.Y}        Développé par HiddenWorld Communauté Tchadienne{ C.RST }\n")

def log(msg, t='INFO'):
    colors = {'INFO':C.C,'OK':C.G,'WARN':C.Y,'ERR':C.R,'FNC':C.M}
    print(f"{C.D}[{datetime.now().strftime('%H:%M:%S')}]{C.RST} {colors.get(t,C.W)}[{t}]{C.RST} {msg}")

# ─── CHARGEMENT CASCADES ───
CASCADE_DIR = cv2.data.haarcascades
FACE_C = cv2.CascadeClassifier(CASCADE_DIR + 'haarcascade_frontalface_default.xml')
EYE_C = cv2.CascadeClassifier(CASCADE_DIR + 'haarcascade_eye.xml')
SMILE_C = cv2.CascadeClassifier(CASCADE_DIR + 'haarcascade_smile.xml')
BODY_C = cv2.CascadeClassifier(CASCADE_DIR + 'haarcascade_fullbody.xml')
UPPER_C = cv2.CascadeClassifier(CASCADE_DIR + 'haarcascade_upperbody.xml')
LOWER_C = cv2.CascadeClassifier(CASCADE_DIR + 'haarcascade_lowerbody.xml')
HAND_C = cv2.CascadeClassifier(CASCADE_DIR + 'haarcascade_hand.xml')
PROFILE_C = cv2.CascadeClassifier(CASCADE_DIR + 'haarcascade_profileface.xml')

# ─── FONCTIONS DE BASE ───
def list_cameras():
    idx, cams = 0, []
    while idx < 5:
        cap = cv2.VideoCapture(idx)
        if cap.read()[0]:
            cams.append(idx)
        cap.release()
        idx += 1
    return cams

def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_C.detectMultiScale(gray, 1.3, 5)
    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(frame, 'VISAGE', (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    return frame, len(faces)

def detect_eyes(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_C.detectMultiScale(gray, 1.3, 5)
    eye_count = 0
    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        eyes = EYE_C.detectMultiScale(roi_gray, 1.1, 10)
        for (ex,ey,ew,eh) in eyes:
            cv2.rectangle(roi_color, (ex,ey), (ex+ew,ey+eh), (255,0,0), 2)
            eye_count += 1
    return frame, eye_count

def detect_smile(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_C.detectMultiScale(gray, 1.3, 5)
    smile_count = 0
    for (x,y,w,h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        smiles = SMILE_C.detectMultiScale(roi_gray, 1.7, 20)
        for (sx,sy,sw,sh) in smiles:
            cv2.rectangle(roi_color, (sx,sy), (sx+sw,sy+sh), (0,0,255), 2)
            smile_count += 1
    return frame, smile_count

def detect_body(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bodies = BODY_C.detectMultiScale(gray, 1.1, 3)
    for (x,y,w,h) in bodies:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,255,0), 2)
        cv2.putText(frame, 'CORPS', (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
    return frame, len(bodies)

def detect_upper_body(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    uppers = UPPER_C.detectMultiScale(gray, 1.1, 3)
    for (x,y,w,h) in uppers:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,255), 2)
        cv2.putText(frame, 'HAUT DU CORPS', (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,255), 2)
    return frame, len(uppers)

def detect_profile(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    profiles = PROFILE_C.detectMultiScale(gray, 1.1, 3)
    for (x,y,w,h) in profiles:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,255), 2)
        cv2.putText(frame, 'PROFIL', (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
    return frame, len(profiles)

def detect_hands(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hands = HAND_C.detectMultiScale(gray, 1.1, 5)
    for (x,y,w,h) in hands:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0), 2)
        cv2.putText(frame, 'MAIN', (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)
    return frame, len(hands)

def detect_motion(cap):
    ret, frame1 = cap.read()
    ret, frame2 = cap.read()
    if not ret:
        return None
    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) < 5000: continue
        x,y,w,h = cv2.boundingRect(c)
        cv2.rectangle(frame1, (x,y), (x+w,y+h), (0,0,255), 2)
        cv2.putText(frame1, 'MOUVEMENT', (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
    return frame1

def detect_edges(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

def detect_contours(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, 0)
    contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(frame, contours, -1, (0,255,255), 2)
    return frame

def dominant_color(frame):
    data = np.reshape(frame, (-1,3))
    data = np.float32(data)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(data, 1, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    return [int(c) for c in centers[0]]

def detect_color(frame, lower_hsv, upper_hsv):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
    res = cv2.bitwise_and(frame, frame, mask=mask)
    return res

def flip_frame(frame, mode=1):
    return cv2.flip(frame, mode)

def grayscale(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

def blur_frame(frame, ksize=15):
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)

def threshold_frame(frame, thresh=127):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)

def invert_frame(frame):
    return cv2.bitwise_not(frame)

def sepia(frame):
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    return cv2.transform(frame, kernel)

def sketch(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    blur = cv2.GaussianBlur(inv, (21,21), 0)
    return cv2.divide(gray, 255-blur, scale=256)

def optical_flow(cap):
    ret, frame1 = cap.read()
    if not ret: return None
    prev = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    hsv = np.zeros_like(frame1)
    hsv[...,1] = 255
    while True:
        ret, frame2 = cap.read()
        if not ret: break
        next = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowPyrLK(prev, next, None, None)
        prev = next
        return frame2

def histogram_equalization(frame):
    if len(frame.shape) == 3:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        ycrcb[:,:,0] = cv2.equalizeHist(ycrcb[:,:,0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    else:
        return cv2.equalizeHist(frame)

def resize_frame(frame, width=640, height=480):
    return cv2.resize(frame, (width, height))

def rotate_frame(frame, angle=45):
    h, w = frame.shape[:2]
    M = cv2.getRotationMatrix2D((w//2,h//2), angle, 1)
    return cv2.warpAffine(frame, M, (w,h))

def detect_circles(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 20, param1=50, param2=30, minRadius=10, maxRadius=100)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for c in circles[0,:]:
            cv2.circle(frame, (c[0],c[1]), c[2], (0,255,0), 2)
    return frame

def detect_lines(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    if lines is not None:
        for line in lines:
            x1,y1,x2,y2 = line[0]
            cv2.line(frame, (x1,y1), (x2,y2), (255,0,0), 2)
    return frame

def aruco_detect(frame):
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    return frame

def qr_detect(frame):
    detector = cv2.QRCodeDetector()
    data, bbox, _ = detector.detectAndDecode(frame)
    if bbox is not None:
        for i in range(len(bbox[0])):
            pt1 = tuple(bbox[0][i].astype(int))
            pt2 = tuple(bbox[0][(i+1)%4].astype(int))
            cv2.line(frame, pt1, pt2, (0,255,0), 2)
        if data:
            cv2.putText(frame, data, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    return frame

def save_snapshot(frame, prefix='td_vision'):
    os.makedirs('snapshots', exist_ok=True)
    path = f"snapshots/{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(path, frame)
    return path

def record_video(cap, duration=10):
    os.makedirs('recordings', exist_ok=True)
    path = f"recordings/td_vision_{datetime.now().strftime('%Y%m%d_%H%M%S')}.avi"
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    w = int(cap.get(3)); h = int(cap.get(4))
    out = cv2.VideoWriter(path, fourcc, 20.0, (w,h))
    start = time.time()
    while time.time() - start < duration:
        ret, frame = cap.read()
        if ret:
            out.write(frame)
    out.release()
    return path

# ─── FLUX WEBCAM AVEC FILTRE ───
def webcam_loop(filter_name='face', cam=0):
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        log("Impossible d'ouvrir la webcam", 'ERR')
        return
    log(f"Webcam ouverte. Filtre: {filter_name}. Appuyez sur 'Q' pour quitter.", 'INFO')
    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (800,600))

        if filter_name == 'face':
            frame, n = detect_faces(frame)
            cv2.putText(frame, f"Visages: {n}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        elif filter_name == 'eyes':
            frame, n = detect_eyes(frame)
            cv2.putText(frame, f"Yeux: {n}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
        elif filter_name == 'smile':
            frame, n = detect_smile(frame)
            cv2.putText(frame, f"Sourires: {n}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        elif filter_name == 'body':
            frame, n = detect_body(frame)
            cv2.putText(frame, f"Corps: {n}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
        elif filter_name == 'upper':
            frame, n = detect_upper_body(frame)
            cv2.putText(frame, f"Hauts: {n}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,255), 2)
        elif filter_name == 'hands':
            frame, n = detect_hands(frame)
            cv2.putText(frame, f"Mains: {n}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
        elif filter_name == 'motion':
            frame = detect_motion(cap)
            if frame is None: break
        elif filter_name == 'edges':
            frame = detect_edges(frame)
        elif filter_name == 'contours':
            frame = detect_contours(frame)
        elif filter_name == 'gray':
            frame = grayscale(frame)
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif filter_name == 'blur':
            frame = blur_frame(frame)
        elif filter_name == 'invert':
            frame = invert_frame(frame)
        elif filter_name == 'sepia':
            frame = sepia(frame)
        elif filter_name == 'sketch':
            frame = sketch(frame)
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif filter_name == 'circles':
            frame = detect_circles(frame)
        elif filter_name == 'lines':
            frame = detect_lines(frame)
        elif filter_name == 'equalize':
            frame = histogram_equalization(frame)
        elif filter_name == 'qr':
            frame = qr_detect(frame)
        elif filter_name == 'aruco':
            frame = aruco_detect(frame)
        elif filter_name == 'profile':
            frame, n = detect_profile(frame)
            cv2.putText(frame, f"Profils: {n}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        elif filter_name == 'red':
            frame = detect_color(frame, np.array([0,100,100]), np.array([10,255,255]))
        elif filter_name == 'green':
            frame = detect_color(frame, np.array([40,40,40]), np.array([80,255,255]))
        elif filter_name == 'blue':
            frame = detect_color(frame, np.array([90,50,50]), np.array([130,255,255]))
        elif filter_name == 'flip':
            frame = flip_frame(frame)
        else:
            frame, _ = detect_faces(frame)

        cv2.putText(frame, 'TD-LEARN-VISION - HiddenWorld Tchad', (10,570), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        cv2.imshow('TD-LEARN-VISION', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            p = save_snapshot(frame)
            log(f"Snapshot sauvegardé: {p}", 'OK')
    cap.release()
    cv2.destroyAllWindows()

# ─── ANALYSE IMAGE STATIQUE ───
def analyze_image(path):
    if not os.path.exists(path):
        log("Image introuvable", 'ERR')
        return
    img = cv2.imread(path)
    if img is None:
        log("Impossible de lire l'image", 'ERR')
        return
    log(f"Analyse de {path}", 'INFO')
    log(f"Dimensions: {img.shape[1]}x{img.shape[0]} pixels", 'INFO')
    log(f"Canaux: {img.shape[2] if len(img.shape)>2 else 1}", 'INFO')
    dom = dominant_color(img)
    log(f"Couleur dominante (BGR): {dom}", 'INFO')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    log(f"Luminosité moyenne: {brightness:.2f}", 'INFO')
    edges = detect_edges(img.copy())
    faces_img, faces = detect_faces(img.copy())
    log(f"Visages détectés: {faces}", 'OK')
    cv2.imshow('Original', img)
    cv2.imshow('Edges', edges)
    cv2.imshow('Faces', faces_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ─── MENU INTERACTIF ───
FILTER_MENU = {
    '1': ('face', 'Détection de visages'),
    '2': ('eyes', 'Détection des yeux'),
    '3': ('smile', 'Détection des sourires'),
    '4': ('body', 'Détection du corps entier'),
    '5': ('upper', 'Détection du haut du corps'),
    '6': ('hands', 'Détection des mains'),
    '7': ('profile', 'Détection de profil'),
    '8': ('motion', 'Détection de mouvement'),
    '9': ('edges', 'Détection de contours (Canny)'),
    '10': ('contours', 'Dessin des contours'),
    '11': ('gray', 'Niveaux de gris'),
    '12': ('blur', 'Flou gaussien'),
    '13': ('invert', 'Inversion des couleurs'),
    '14': ('sepia', 'Filtre sépia'),
    '15': ('sketch', 'Effet croquis'),
    '16': ('equalize', 'Égalisation d\'histogramme'),
    '17': ('circles', 'Détection de cercles'),
    '18': ('lines', 'Détection de lignes'),
    '19': ('qr', 'Détection QR Code'),
    '20': ('aruco', 'Détection ArUco'),
    '21': ('red', 'Filtrage couleur rouge'),
    '22': ('green', 'Filtrage couleur verte'),
    '23': ('blue', 'Filtrage couleur bleue'),
    '24': ('flip', 'Miroir horizontal'),
}

def show_menu():
    while True:
        clear()
        banner()
        print(f"{C.C}{C.BLD}╔═══════════════════ MENU PRINCIPAL ═══════════════════╗{C.RST}")
        print(f"{C.C}║{C.RST}  [1] Webcam - Détection visage                        {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [2] Webcam - Détection yeux                          {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [3] Webcam - Détection sourire                       {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [4] Webcam - Détection corps                         {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [5] Webcam - Détection haut du corps                 {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [6] Webcam - Détection mains                         {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [7] Webcam - Profil                                  {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [8] Webcam - Mouvement                               {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [9] Webcam - Canny edges                             {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [10] Webcam - Contours                               {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [11] Webcam - Niveaux de gris                       {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [12] Webcam - Flou                                  {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [13] Webcam - Inversion                             {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [14] Webcam - Sépia                                 {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [15] Webcam - Croquis                               {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [16] Webcam - Égalisation                           {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [17] Webcam - Cercles                               {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [18] Webcam - Lignes                                {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [19] Webcam - QR Code                               {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [20] Webcam - ArUco                                 {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [21] Webcam - Rouge                                 {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [22] Webcam - Vert                                  {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [23] Webcam - Bleu                                  {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [24] Webcam - Miroir                                {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [25] Analyser une image                             {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [26] Liste des caméras                              {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [27] Enregistrer une vidéo                          {C.C}║{C.RST}")
        print(f"{C.C}║{C.RST}  [0] Quitter                                         {C.C}║{C.RST}")
        print(f"{C.C}{C.BLD}╚══════════════════════════════════════════════════════╝{C.RST}")
        choice = input(f"{C.Y}[?] Choix: {C.RST}").strip()
        if choice in FILTER_MENU:
            webcam_loop(FILTER_MENU[choice][0])
        elif choice == '25':
            path = input("Chemin de l'image: ").strip()
            analyze_image(path)
            input("\nAppuyez sur Entrée...")
        elif choice == '26':
            cams = list_cameras()
            log(f"Caméras trouvées: {cams}", 'OK')
            input("\nAppuyez sur Entrée...")
        elif choice == '27':
            cam = int(input("Index caméra [0]: ").strip() or '0')
            cap = cv2.VideoCapture(cam)
            d = int(input("Durée en secondes [10]: ").strip() or '10')
            p = record_video(cap, d)
            cap.release()
            log(f"Vidéo enregistrée: {p}", 'OK')
            input("\nAppuyez sur Entrée...")
        elif choice == '0':
            log("Au revoir.", 'INFO')
            break
        else:
            log("Choix invalide", 'WARN')
            time.sleep(1)

def main():
    try:
        show_menu()
    except KeyboardInterrupt:
        log("Interrompu.", 'WARN')
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
