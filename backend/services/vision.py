import asyncio
import sys
import threading
import time

LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

_MODEL_LOCK = threading.Lock()
_SHARED_ASSETS = {}


def preload_vision_assets(model_path, cascade_path):
    """Load, warm up, and cache Keras emotion model + Haar cascade safely once."""
    key = (str(model_path), str(cascade_path))
    with _MODEL_LOCK:
        if key in _SHARED_ASSETS:
            return _SHARED_ASSETS[key]
        import cv2
        import numpy as np
        from keras.models import load_model
        model = load_model(str(model_path), compile=False)
        # Warm up TensorFlow execution path so the first live frame does not stutter.
        _ = model(np.zeros((1, 48, 48, 1), dtype='float32'), training=False)
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            raise RuntimeError('Could not load face cascade')
        _SHARED_ASSETS[key] = (model, cascade)
        return model, cascade


def empty_vision():
    return dict(probabilities={k: 0.0 for k in LABELS}, dominant_emotion=None,
                confidence=None, face_detected=False, face_count=0, face_box=None,
                face_center=None, face_offset=None, simulated=False)


class Vision:
    def __init__(self, settings, callback):
        self.settings, self.callback = settings, callback
        self.status = {'camera': False, 'model': False, 'error': None}
        self.frames = (None, None)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.infer_thread = None
        self._frame_seq = 0
        self._raw_event = threading.Event()
        self._raw_frame = None
        self._overlay_state = None  # (x, y, w, h, label)

    def start(self, loop):
        if not self.settings.camera_enabled or self.settings.simulate:
            return
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self._raw_event.clear()
        self._raw_frame = None
        self._overlay_state = None
        self.thread = threading.Thread(target=self.worker, args=(loop,), daemon=True)
        self.infer_thread = threading.Thread(target=self._infer_worker, args=(loop,), daemon=True)
        self.thread.start()
        self.infer_thread.start()

    def _infer_worker(self, loop):
        try:
            import cv2
            import numpy as np
            model, cascade = preload_vision_assets(self.settings.model_path, self.settings.cascade_path)
            self.status['model'] = True
            while not self.stop_event.is_set():
                if not self._raw_event.wait(0.2):
                    continue
                self._raw_event.clear()
                with self.lock:
                    frame = self._raw_frame
                if frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                faces_small = cascade.detectMultiScale(small, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
                faces = [(int(x * 2), int(y * 2), int(w * 2), int(h * 2)) for (x, y, w, h) in faces_small]
                result = empty_vision()
                result['face_count'] = len(faces)
                result['face_detected'] = bool(len(faces))
                overlay = None
                if len(faces):
                    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                    height, width = gray.shape
                    x = max(0, min(x, width - 1))
                    y = max(0, min(y, height - 1))
                    w = max(1, min(w, width - x))
                    h = max(1, min(h, height - y))
                    result['face_box'] = dict(x=x / width, y=y / height, w=w / width, h=h / height)
                    result['face_center'] = dict(x=(x + w / 2) / width, y=(y + h / 2) / height)
                    result['face_offset'] = {k: v - .5 for k, v in result['face_center'].items()}
                    roi = cv2.resize(gray[y:y + h, x:x + w], (48, 48), interpolation=cv2.INTER_AREA)
                    if np.sum(roi) != 0:
                        batch = (roi.astype('float32') / 255.0)[None, :, :, None]
                        prediction = model(batch, training=False).numpy()[0]
                        if len(prediction) != 7 or not np.isfinite(prediction).all():
                            raise RuntimeError('Expected seven finite model outputs')
                        result['probabilities'] = dict(zip(LABELS, map(float, prediction)))
                        result['dominant_emotion'] = LABELS[int(prediction.argmax())]
                        result['confidence'] = float(prediction.max())
                    overlay = (x, y, w, h, result['dominant_emotion'] or 'Face')
                with self.lock:
                    self._overlay_state = overlay
                if not self.stop_event.is_set():
                    loop.call_soon_threadsafe(self.callback, result)
        except Exception as exc:
            print(f'[DrivePulse Vision Inference] error: {exc}', file=sys.stderr, flush=True)
            self.status['error'] = str(exc)

    def worker(self, loop):
        cap = None
        try:
            import cv2
            preload_vision_assets(self.settings.model_path, self.settings.cascade_path)
            self.status['model'] = True
            cap = cv2.VideoCapture(self.settings.camera_index, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(self.settings.camera_index)
            if not cap.isOpened() and sys.platform == 'win32':
                cap.release()
                cap = cv2.VideoCapture(self.settings.camera_index)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            encode_params = [cv2.IMWRITE_JPEG_QUALITY, 78]
            target_fps = max(float(self.settings.vision_fps), 30.0)
            while not self.stop_event.is_set():
                started = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    self.status.update(camera=False, error='Camera frame unavailable')
                    self.stop_event.wait(.25)
                    continue
                self.status.update(camera=True, error=None)
                with self.lock:
                    self._raw_frame = frame
                    overlay = self._overlay_state
                self._raw_event.set()

                annotated = frame.copy()
                if overlay is not None:
                    x, y, w, h, label = overlay
                    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 2)
                    cv2.putText(annotated, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 0), 2)

                ok_raw, jpg_raw = cv2.imencode('.jpg', frame, encode_params)
                ok_ann, jpg_ann = cv2.imencode('.jpg', annotated, encode_params)
                with self.lock:
                    self.frames = (jpg_raw.tobytes() if ok_raw else None, jpg_ann.tobytes() if ok_ann else None)
                    self._frame_seq += 1
                self.stop_event.wait(max(0, 1.0 / target_fps - (time.monotonic() - started)))
        except Exception as exc:
            print(f'[DrivePulse Vision] error: {exc}', file=sys.stderr, flush=True)
            self.status.update(camera=False, error=str(exc))
        finally:
            if cap is not None:
                cap.release()

    async def stop(self):
        self.stop_event.set()
        self._raw_event.set()
        for t in (self.thread, self.infer_thread):
            if t:
                await asyncio.to_thread(t.join, 15)
        if not (self.thread and self.thread.is_alive()):
            self.thread = None
        if not (self.infer_thread and self.infer_thread.is_alive()):
            self.infer_thread = None
        with self.lock:
            self.frames = (None, None)
        self.status = {'camera': False, 'model': False, 'error': None}

    async def frames_stream(self, overlay=True):
        last_seq = -1
        while not self.stop_event.is_set():
            with self.lock:
                seq = self._frame_seq
                frame = self.frames[int(overlay)]
            if frame and self.status['camera'] and seq != last_seq:
                last_seq = seq
                yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
            else:
                await asyncio.sleep(0.005)
