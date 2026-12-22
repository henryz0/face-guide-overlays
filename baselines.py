"""Off-the-shelf detectors. Each returns (8 points, jaw points, pose) or None."""
import bz2, os, urllib.request
import cv2, numpy as np
from common import IDX68

MP_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
DLIB_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
MP_IDX = [33, 133, 362, 263, 1, 61, 291, 152]
MP_JAW = [127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378,
          379, 365, 397, 288, 361, 323, 454, 356]


class MediaPipe:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not os.path.exists("face_landmarker.task"):
            urllib.request.urlretrieve(MP_URL, "face_landmarker.task")
        self.mp = mp
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path="face_landmarker.task"),
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.3))

    def __call__(self, bgr):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        r = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not r.face_landmarks:
            return None
        h, w = bgr.shape[:2]
        p = np.array([[l.x * w, l.y * h] for l in r.face_landmarks[0]])
        R = np.array(r.facial_transformation_matrixes[0])[:3, :3]
        pitch = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
        yaw = np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1)))
        return p[MP_IDX], p[MP_JAW], (float(pitch), float(yaw))


class Dlib:
    def __init__(self):
        import dlib
        f = "shape_predictor_68_face_landmarks.dat"
        if not os.path.exists(f):
            urllib.request.urlretrieve(DLIB_URL, f + ".bz2")
            with open(f, "wb") as out:
                out.write(bz2.open(f + ".bz2").read())
        self.face, self.shape = dlib.get_frontal_face_detector(), dlib.shape_predictor(f)

    def __call__(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        rects = self.face(g, 1)
        if not rects:
            return None
        s = self.shape(g, max(rects, key=lambda r: r.area()))
        p = np.array([[s.part(i).x, s.part(i).y] for i in range(68)], float)
        return p[IDX68], p[:17], (0.0, 0.0)
