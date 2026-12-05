import asyncio
import sys
import threading
import time

LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

_MODEL_LOCK = threading.Lock()
_SHARED_ASSETS = {}


def preload_vision_assets(model_path, cascade_path):
    """Load and cache Keras emotion model + Haar cascade safely once."""
    key = (str(model_path), str(cascade_path))
    with _MODEL_LOCK:
        if key in _SHARED_ASSETS:
            return _SHARED_ASSETS[key]
        import cv2
        from keras.models import load_model
        model = load_model(str(model_path), compile=False)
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

    def start(self, loop):
        if not self.settings.camera_enabled or self.settings.simulate:
            return
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self.worker, args=(loop,), daemon=True)
        self.thread.start()

    def worker(self, loop):
        cap = None
        try:
            import cv2
            import numpy as np
            model, cascade = preload_vision_assets(self.settings.model_path, self.settings.cascade_path)
            self.status['model'] = True
            cap = cv2.VideoCapture(self.settings.camera_index, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(self.settings.camera_index)
            if not cap.isOpened() and sys.platform == 'win32':
                cap.release()
                cap = cv2.VideoCapture(self.settings.camera_index)
            while not self.stop_event.is_set():
                started = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    self.status.update(camera=False, error='Camera frame unavailable')
                    self.stop_event.wait(.5)
                    continue
                self.status.update(camera=True, error=None)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray)
                result = empty_vision()
                result['face_count'] = len(faces)
                result['face_detected'] = bool(len(faces))
                annotated = frame.copy()
                if len(faces):
                    x,y,w,h = map(int, max(faces, key=lambda b: b[2]*b[3]))
                    height,width = gray.shape
                    result['face_box'] = dict(x=x/width,y=y/height,w=w/width,h=h/height)
                    result['face_center'] = dict(x=(x+w/2)/width,y=(y+h/2)/height)
                    result['face_offset'] = {k: v-.5 for k,v in result['face_center'].items()}
                    roi = cv2.resize(gray[y:y+h,x:x+w], (48,48), interpolation=cv2.INTER_AREA)
                    if np.sum(roi) != 0:
                        prediction = model.predict((roi.astype('float')/255.0)[None,:,:,None], verbose=0)[0]
                        if len(prediction) != 7 or not np.isfinite(prediction).all():
                            raise RuntimeError('Expected seven finite model outputs')
                        result['probabilities'] = dict(zip(LABELS, map(float,prediction)))
                        result['dominant_emotion'] = LABELS[int(prediction.argmax())]
                        result['confidence'] = float(prediction.max())
                    cv2.rectangle(annotated,(x,y),(x+w,y+h),(0,255,255),2)
                    cv2.putText(annotated,result['dominant_emotion'] or 'Face',(x,y),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,0),2)
                encoded = []
                for img in (frame,annotated):
                    ok, jpg = cv2.imencode('.jpg',img)
                    encoded.append(jpg.tobytes() if ok else None)
                with self.lock:
                    self.frames = tuple(encoded)
                if not self.stop_event.is_set():
                    loop.call_soon_threadsafe(self.callback,result)
                self.stop_event.wait(max(0,1/self.settings.vision_fps-(time.monotonic()-started)))
        except Exception as exc:
            print(f'[DrivePulse Vision] error: {exc}', file=sys.stderr, flush=True)
            self.status.update(camera=False, error=str(exc))
        finally:
            if cap is not None:
                cap.release()

    async def stop(self):
        self.stop_event.set()
        if self.thread:
            await asyncio.to_thread(self.thread.join, 15)
            if not self.thread.is_alive():
                self.thread = None
        with self.lock:
            self.frames = (None, None)
        self.status = {'camera': False, 'model': False, 'error': None}

    async def frames_stream(self, overlay=True):
        while not self.stop_event.is_set():
            with self.lock:
                frame = self.frames[int(overlay)]
            if frame and self.status['camera']:
                yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'+frame+b'\r\n'
            await asyncio.sleep(1/self.settings.vision_fps)
