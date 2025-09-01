import threading
import time
import csv
import os
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2
from PIL import Image, ImageTk

from face_utils import detect_faces, ensure_person_dir, draw_label, load_labels_map, MODEL_PATH
from trainer import train_model

CONF_THRESHOLD = 65
CAM_WIDTH, CAM_HEIGHT = 640, 480
LOG_PATH = "logs.csv"

# Preload eye cascade for alignment (unused here but kept)
EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# ---------------- Styling helpers -----------------
THEMES = {
    "Aurora": {
        "bg": "#0b0f19",
        "panel": "#111827",
        "accent": "#7c3aed",
        "accent2": "#22d3ee",
        "text": "#e5e7eb",
        "muted": "#9ca3af",
        "good": "#10b981",
        "warn": "#f59e0b",
        "bad": "#ef4444",
        "edge": "#1f2937",
    },
    "Sunrise": {
        "bg": "#0d1117",
        "panel": "#161b22",
        "accent": "#ff7b72",
        "accent2": "#d2a8ff",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "good": "#2ea043",
        "warn": "#d29922",
        "bad": "#f85149",
        "edge": "#30363d",
    },
    "Ocean": {
        "bg": "#0b132b",
        "panel": "#1c2541",
        "accent": "#3a506b",
        "accent2": "#5bc0be",
        "text": "#e0fbfc",
        "muted": "#9fb6c3",
        "good": "#7ae582",
        "warn": "#f6bd60",
        "bad": "#ef476f",
        "edge": "#3a506b",
    },
}


def apply_ttk_theme(root: tk.Tk, palette: dict):
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass

    bg = palette["bg"]
    panel = palette["panel"]
    text = palette["text"]
    accent = palette["accent"]
    accent2 = palette["accent2"]
    muted = palette["muted"]

    root.configure(bg=bg)
    style.configure("TFrame", background=panel)
    style.configure("TLabelframe", background=panel, foreground=text)
    style.configure("TLabel", background=panel, foreground=text)
    style.configure("Header.TLabel", background=panel, foreground=text, font=("Segoe UI", 13, "bold"))

    style.configure("TButton", background=accent, foreground="white", padding=(10, 6), borderwidth=0)
    style.map("TButton", background=[("active", accent2)], foreground=[("disabled", muted)])
    style.configure("Accent.TButton", background=accent2, foreground="#0d1117")
    style.map("Accent.TButton", background=[("active", accent)])

    style.configure("TNotebook", background=panel, borderwidth=0)
    style.configure("TNotebook.Tab", background=bg, foreground=text, padding=(14, 8))
    style.map("TNotebook.Tab", background=[("selected", panel), ("active", panel)], foreground=[("selected", text)])

    style.configure("Treeview", background=bg, fieldbackground=bg, foreground=text, rowheight=26, borderwidth=0)
    style.configure("Treeview.Heading", background=panel, foreground=text, relief="flat")
    style.configure("TProgressbar", background=accent2)


class CameraLoop:
    def __init__(self, video_label: tk.Label, fps_label: ttk.Label = None, status_cb=None):
        self.video_label = video_label
        self.fps_label = fps_label
        self.cam = None
        self.running = False
        self.photo = None
        self.index = 0
        self._last_time = 0.0
        self._frame_count = 0
        self._status_cb = status_cb

    def start(self, index=0):
        if self._status_cb:
            self._status_cb(f"Opening camera {index}...")
        self.index = index
        # Use DirectShow on Windows (cv2.CAP_DSHOW) to reduce device locking problems
        self.cam = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cam or not self.cam.isOpened():
            messagebox.showerror("Camera Error", f"Cannot access webcam index {index}. Close other apps and check permissions.")
            if self._status_cb:
                self._status_cb(f"Camera {index} not available.")
            return False

        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

        self.running = True
        self._last_time = time.time()
        self._frame_count = 0
        if self._status_cb:
            self._status_cb(f"Camera {index} started.")
        self._loop()
        return True

    def _loop(self):
        if not self.running:
            return
        ok, frame = self.cam.read()
        if ok:
            # maintain UI size
            frame = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT))
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            self.photo = ImageTk.PhotoImage(image=img)
            self.video_label.configure(image=self.photo)
            self.video_label.image = self.photo

            # FPS
            self._frame_count += 1
            elapsed = time.time() - self._last_time
            if elapsed >= 1.0:
                fps = self._frame_count / elapsed
                if self.fps_label:
                    self.fps_label.configure(text=f"FPS: {fps:.1f}")
                self._last_time = time.time()
                self._frame_count = 0
        else:
            # print helpful debug line (not a user alert)
            print(">>> Failed to capture frame in CameraLoop")

        # schedule next
        self.video_label.after(15, self._loop)

    def get_frame(self):
        if not (self.cam and self.running):
            return None
        ok, frame = self.cam.read()
        return frame if ok else None

    def stop(self):
        if self._status_cb:
            self._status_cb("Stopping camera...")
        self.running = False
        if self.cam:
            try:
                self.cam.release()
            except Exception:
                pass
            self.cam = None
        # clear UI
        self.video_label.configure(image="")
        self.video_label.image = None
        if self.fps_label:
            self.fps_label.configure(text="FPS: --")
        if self._status_cb:
            self._status_cb("Camera stopped.")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Facial Recognition System")
        self.geometry("1200x860")
        self.minsize(1000, 720)

        self.current_theme = "Sunrise"
        apply_ttk_theme(self, THEMES[self.current_theme])

        self._build_header()

        self.notebook = ttk.Notebook(self)
        self.tab_add = ttk.Frame(self.notebook)
        self.tab_train = ttk.Frame(self.notebook)
        self.tab_rec = ttk.Frame(self.notebook)
        self.tab_logs = ttk.Frame(self.notebook)
        self.tab_img = ttk.Frame(self.notebook)
        self.tab_improve = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_add, text="Add Person")
        self.notebook.add(self.tab_train, text="Train Model")
        self.notebook.add(self.tab_rec, text="Recognize")
        self.notebook.add(self.tab_img, text="Image Recognition")
        self.notebook.add(self.tab_logs, text="Logs")
        self.notebook.add(self.tab_improve, text="Improve Recognition")
        self.notebook.pack(fill=tk.BOTH, expand=True)

        palette = THEMES[self.current_theme]
        self.status_var = tk.StringVar(value="Ready")
        self.status_bar = tk.Label(self, textvariable=self.status_var, anchor="w",
                                   bg=palette["panel"], fg=palette["muted"], padx=12)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # Build tabs
        self._build_add_tab()
        self._build_train_tab()
        self._build_rec_tab()
        self._build_img_tab()
        self._build_logs_tab()
        self._build_improve_tab()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._ensure_logfile()
        self._populate_camera_lists()
        # Populate names dropdown (improve tab)
        self._populate_person_list()

    # ---------------- Header ----------------
    def _build_header(self):
        palette = THEMES[self.current_theme]
        header = tk.Frame(self, bg=palette["accent"])
        header.pack(fill=tk.X)
        tk.Label(header, text="📸 Facial Recognition System", font=("Segoe UI", 18, "bold"),
                 bg=palette["accent"], fg="white").pack(side=tk.LEFT, padx=14, pady=10)

        right = tk.Frame(header, bg=palette["accent"])
        right.pack(side=tk.RIGHT, padx=10)
        ttk.Button(right, text="Switch Theme", style="Accent.TButton",
                   command=self._toggle_theme).pack(side=tk.LEFT, padx=6, pady=6)
        ttk.Button(right, text="Rescan Cameras", command=self._populate_camera_lists).pack(side=tk.LEFT, padx=6, pady=6)

    def _toggle_theme(self):
        keys = list(THEMES.keys())
        idx = keys.index(self.current_theme)
        self.current_theme = keys[(idx + 1) % len(keys)]
        apply_ttk_theme(self, THEMES[self.current_theme])
        self.status_bar.configure(bg=THEMES[self.current_theme]["panel"],
                                  fg=THEMES[self.current_theme]["muted"])

    # ---------------- Helpers ----------------
    def _set_status(self, msg: str):
        self.status_var.set(msg)
        self.update_idletasks()

    def _scan_cameras(self, max_idx=6):
        available = []
        for i in range(0, max_idx + 1):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if not cap or not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
            ok, _ = cap.read()
            if ok:
                available.append(i)
            try:
                cap.release()
            except Exception:
                pass
        return available

    def _populate_camera_lists(self):
        cams = self._scan_cameras(max_idx=6) or [0]
        cam_values = [str(c) for c in cams]
        # Safely update any comboboxes if they exist
        for name in ("combo_cam_add", "combo_cam_rec", "combo_cam_improve"):
            cb = getattr(self, name, None)
            if cb is not None:
                try:
                    cb['values'] = cam_values
                    if not cb.get() and cam_values:
                        cb.set(cam_values[0])
                except Exception:
                    pass

    def _populate_person_list(self):
        dataset_dir = "data/dataset"
        cb = getattr(self, "combo_person_improve", None)
        if cb is None:
            return
        if not os.path.exists(dataset_dir):
            cb["values"] = []
            cb.set("")
            return
        names = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
        cb["values"] = names
        if names:
            cb.set(names[0])
        else:
            cb.set("")

    # ========== Add Person Tab ==========
    def _build_add_tab(self):
        frm = ttk.Frame(self.tab_add, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Add Person", style="Header.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))

        top = ttk.Frame(frm)
        top.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="Person Name:").grid(row=0, column=0, sticky="e", padx=(0, 8))
        self.entry_name = ttk.Entry(top)
        self.entry_name.grid(row=0, column=1, sticky="ew")

        cam_ctrl = ttk.Frame(frm)
        cam_ctrl.grid(row=1, column=1, sticky="e", padx=(8, 0))
        ttk.Label(cam_ctrl, text="Camera:").pack(side=tk.LEFT)
        self.combo_cam_add = ttk.Combobox(cam_ctrl, width=5, state="readonly")
        self.combo_cam_add.pack(side=tk.LEFT, padx=(4, 8))
        ttk.Button(cam_ctrl, text="Refresh Cameras", command=self._populate_camera_lists).pack(side=tk.LEFT)

        self.lbl_cam1 = ttk.Label(frm)
        self.lbl_cam1.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=8)
        frm.rowconfigure(2, weight=1)
        frm.columnconfigure(0, weight=1)
        frm.columnconfigure(1, weight=0)

        btns = ttk.Frame(frm)
        btns.grid(row=3, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self.btn_start_cam = ttk.Button(btns, text="Start Camera", command=self._start_cam1)
        self.btn_stop_cam = ttk.Button(btns, text="Stop Camera", command=self._stop_cam1)
        self.btn_capture = ttk.Button(btns, text="Capture 50 Samples", style="Accent.TButton", command=self._capture_samples)
        self.btn_start_cam.pack(side=tk.LEFT, padx=6, pady=4)
        self.btn_stop_cam.pack(side=tk.LEFT, padx=6, pady=4)
        self.btn_capture.pack(side=tk.LEFT, padx=6, pady=4)

        meta = ttk.Frame(frm)
        meta.grid(row=4, column=0, columnspan=2, sticky="w")
        self.progress = ttk.Progressbar(meta, orient=tk.HORIZONTAL, mode='determinate', length=400)
        self.progress.pack(side=tk.LEFT)
        self.lbl_fps1 = ttk.Label(meta, text="   FPS: --")
        self.lbl_fps1.pack(side=tk.LEFT, padx=8)

        self.cam1 = CameraLoop(self.lbl_cam1, fps_label=self.lbl_fps1, status_cb=self._set_status)

    def _start_cam1(self):
        try:
            idx = int(self.combo_cam_add.get())
        except Exception:
            idx = 0
        self.cam1.start(idx)

    def _stop_cam1(self):
        self.cam1.stop()

    def _capture_samples(self, total=50):
        name = self.entry_name.get().strip()
        if not name:
            messagebox.showwarning("Name required", "Enter a person name first.")
            return
        if not (self.cam1 and self.cam1.cam and self.cam1.running):
            messagebox.showwarning("Camera", "Start the camera first.")
            return

        self._set_status(f"Capturing {total} samples for {name}...")
        person_dir = ensure_person_dir(name)
        self.progress.configure(maximum=total, value=0)
        self.btn_capture.state(["disabled"])

        def run_capture():
            count = 0
            while count < total and self.cam1.running:
                frame = self.cam1.get_frame()
                if frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = detect_faces(gray)
                if len(faces) == 0:
                    continue
                x, y, w, h = faces[0]
                roi = gray[y:y + h, x:x + w]
                roi = cv2.resize(roi, (200, 200))
                img_path = person_dir / f"{name}_{count:03d}.jpg"
                cv2.imwrite(str(img_path), roi)
                count += 1
                self.progress["value"] = count
                self.update_idletasks()

            self.btn_capture.state(["!disabled"])
            self._set_status("Ready")
            messagebox.showinfo("Done", f"Captured {count} samples for {name}.")
            # refresh names list to include newly added person
            self._populate_person_list()

        threading.Thread(target=run_capture, daemon=True).start()

    # ========== Image Recognition Tab ==========
    def _build_img_tab(self):
        frm = ttk.Frame(self.tab_img, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Image Recognition", style="Header.TLabel").pack(anchor="w", pady=(0, 8))

        controls = ttk.Frame(frm)
        controls.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(controls, text="Upload Image", command=self._upload_image).pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Save Annotated Image", command=self._save_annotated_image).pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Save Faces to Dataset", style="Accent.TButton", command=self._save_faces_dataset).pack(side=tk.LEFT, padx=4)

        ttk.Label(controls, text="Assign Name:").pack(side=tk.LEFT, padx=8)
        self.entry_img_name = ttk.Entry(controls, width=20)
        self.entry_img_name.pack(side=tk.LEFT, padx=(0, 4))

        self.lbl_img_status = ttk.Label(frm, text="No image loaded")
        self.lbl_img_status.pack(anchor="w", pady=(4, 8))

        self.lbl_img = ttk.Label(frm)
        self.lbl_img.pack(fill=tk.BOTH, expand=True)

        self._annotated_image_disp = None
        self._annotated_image_full = None
        self._detected_faces = []  # list of (roi_gray, resolved_name)

    def _upload_image(self):
        if not MODEL_PATH.exists():
            messagebox.showwarning("Model", "Train the model first (Train tab).")
            return

        filetypes = [("Image Files", "*.jpg *.jpeg *.png *.bmp"), ("All Files", "*.*")]
        path = filedialog.askopenfilename(title="Select Image", filetypes=filetypes)
        if not path:
            return

        img_bgr = cv2.imread(path)
        if img_bgr is None:
            messagebox.showerror("Error", "Failed to open image.")
            return

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)

        if len(faces) == 0:
            self._annotated_image_full = None
            self._annotated_image_disp = None
            self._detected_faces = []
            self.lbl_img.configure(image="")
            self.lbl_img.image = None
            self.lbl_img_status.configure(text="No faces detected in image.")
            return

        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(str(MODEL_PATH))
        labels_map = load_labels_map()
        id_to_name = {v: k for k, v in labels_map.items()}

        typed_name = self.entry_img_name.get().strip()
        self._detected_faces = []
        annotated = img_bgr.copy()

        for (x, y, w, h) in faces:
            roi_gray = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
            label_id, conf = recognizer.predict(roi_gray)
            predicted_name = id_to_name.get(label_id, "Unknown")
            is_known = conf <= CONF_THRESHOLD

            # If user typed a name, use it for every face; else use predicted/Unknown
            name = typed_name if typed_name else (predicted_name if is_known else "Unknown")

            color = (46, 160, 67) if (is_known or typed_name) else (248, 81, 73)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            text = name if typed_name else (f"{name} ({conf:.1f})" if is_known else f"Unknown ({conf:.1f})")
            draw_label(annotated, text, x, y)

            self._detected_faces.append((roi_gray, name))

        # keep full-res annotated for saving
        self._annotated_image_full = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        disp = self._annotated_image_full.copy()
        disp.thumbnail((800, 600), Image.LANCZOS)
        photo = ImageTk.PhotoImage(image=disp)
        self.lbl_img.configure(image=photo)
        self.lbl_img.image = photo
        self._annotated_image_disp = disp

        self.lbl_img_status.configure(text=f"Detected {len(faces)} face(s). "
                                           f"{'Assigned to: ' + typed_name if typed_name else 'Leave a name to override.'}")

    def _save_annotated_image(self):
        if self._annotated_image_full is None:
            messagebox.showwarning("No Image", "No annotated image available to save. Upload and detect first.")
            return

        filetypes = [("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("All Files", "*.*")]
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=filetypes, title="Save Annotated Image")
        if not path:
            return
        try:
            self._annotated_image_full.save(path)
            messagebox.showinfo("Saved", f"Annotated image saved:\n{path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save image:\n{e}")

    def _save_faces_dataset(self):
        if not self._detected_faces:
            messagebox.showwarning("No Faces", "No detected faces to save. Upload and detect first.")
            return

        typed_name = self.entry_img_name.get().strip()
        saved = 0
        skipped = 0

        for i, (face_crop, name) in enumerate(self._detected_faces):
            final_name = typed_name if typed_name else name
            if final_name == "Unknown":
                skipped += 1
                continue
            person_dir = ensure_person_dir(final_name)
            filename = f"{final_name}_{int(time.time())}_{i}.jpg"
            cv2.imwrite(str(person_dir / filename), face_crop)
            saved += 1

        if saved == 0:
            messagebox.showwarning("Nothing Saved", "No faces were saved. Type a name in 'Assign Name' or ensure faces are recognized.")
        else:
            msg = f"Saved {saved} face(s) to dataset."
            if skipped:
                msg += f" Skipped {skipped} Unknown face(s)."
            messagebox.showinfo("Saved", msg)
            # refresh names after saving
            self._populate_person_list()

    # ========== Train Model Tab ==========
    def _build_train_tab(self):
        frm = ttk.Frame(self.tab_train, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Train Model", style="Header.TLabel").pack(anchor="w", pady=(0, 8))
        ttk.Button(frm, text="Train Now", style="Accent.TButton", command=self._train_now).pack(anchor="w", pady=(0, 4))

        self.txt_train = tk.Text(frm, height=18, bg="#0d1117", fg="#e6edf3", insertbackground="#e6edf3",
                                 relief="flat", padx=10, pady=10)
        self.txt_train.pack(fill=tk.BOTH, expand=True, pady=(8, 0))

    def _train_now(self):
        self.txt_train.insert(tk.END, "Training started...\n")
        self.txt_train.see(tk.END)
        self._set_status("Training model...")

        def run_training():
            ok = train_model()
            self.txt_train.insert(tk.END, "Training completed.\n" if ok else "Training failed.\n")
            self.txt_train.see(tk.END)
            self._set_status("Ready" if ok else "Training failed")
            # refresh names after training (if new folders were added)
            self._populate_person_list()

        threading.Thread(target=run_training, daemon=True).start()

    # ========== Live Recognize Tab ==========
    def _build_rec_tab(self):
        frm = ttk.Frame(self.tab_rec, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Live Recognition", style="Header.TLabel").pack(anchor="w", pady=(0, 8))

        top = ttk.Frame(frm)
        top.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(top, text="Camera:").pack(side=tk.LEFT)
        self.combo_cam_rec = ttk.Combobox(top, width=5, state="readonly")
        self.combo_cam_rec.pack(side=tk.LEFT, padx=(4, 8))
        ttk.Button(top, text="Refresh Cameras", command=self._populate_camera_lists).pack(side=tk.LEFT)

        self.lbl_cam2 = ttk.Label(frm)
        self.lbl_cam2.pack(fill=tk.BOTH, expand=True)

        btns = ttk.Frame(frm)
        btns.pack(pady=(8, 4), anchor="w")
        ttk.Button(btns, text="Start Recognition", style="Accent.TButton", command=self._start_recognition).pack(side=tk.LEFT, padx=6, pady=4)
        ttk.Button(btns, text="Stop", command=self._stop_recognition).pack(side=tk.LEFT, padx=6, pady=4)

        meta = ttk.Frame(frm)
        meta.pack(anchor="w", pady=(8, 0))
        self.lbl_status = ttk.Label(meta, text="Status: Idle")
        self.lbl_status.pack(side=tk.LEFT)
        self.lbl_fps2 = ttk.Label(meta, text="   FPS: --")
        self.lbl_fps2.pack(side=tk.LEFT, padx=8)

        self.cam2 = CameraLoop(self.lbl_cam2, fps_label=self.lbl_fps2, status_cb=self._set_status)
        self._recognizer = None
        self._id_to_name = {}
        self._rec_thread_running = False
        self._last_log_time = {}

    def _start_recognition(self):
        if not MODEL_PATH.exists():
            messagebox.showwarning("Model", "Train the model first (Train tab).")
            return

        self._recognizer = cv2.face.LBPHFaceRecognizer_create()
        self._recognizer.read(str(MODEL_PATH))
        labels_map = load_labels_map()
        self._id_to_name = {v: k for k, v in labels_map.items()}

        try:
            idx = int(self.combo_cam_rec.get())
        except Exception:
            idx = 0

        if self.cam2.start(idx):
            self._set_status(f"Recognition running on camera {idx}.")
            self._rec_thread_running = True
            threading.Thread(target=self._rec_thread, daemon=True).start()

    def _rec_thread(self):
        good = (46, 160, 67)
        bad = (248, 81, 73)
        while self._rec_thread_running and self.cam2.running:
            frame = self.cam2.get_frame()
            if frame is None:
                continue

            small = cv2.resize(frame, (320, 240))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(gray)

            status_text = "No faces detected"
            status_color = THEMES[self.current_theme]["muted"]

            for (x, y, w, h) in faces:
                roi = cv2.resize(gray[y:y + h, x:x + w], (200, 200))
                try:
                    label_id, conf = self._recognizer.predict(roi)
                    name = self._id_to_name.get(label_id, "Unknown")
                    is_known = conf <= CONF_THRESHOLD
                except Exception as e:
                    print(">>> Prediction error:", e)
                    name, conf, is_known = "Error", 9999, False

                color = good if is_known else bad
                text = f"{name} ({conf:.1f})" if is_known else f"Unknown ({conf:.1f})"
                status_text = f"Recognized: {text}"
                status_color = THEMES[self.current_theme]["good"] if is_known else THEMES[self.current_theme]["bad"]

                # scale rectangle back to full frame size
                scale_x = frame.shape[1] / 320
                scale_y = frame.shape[0] / 240
                rx, ry, rw, rh = int(x * scale_x), int(y * scale_y), int(w * scale_x), int(h * scale_y)
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, 2)
                draw_label(frame, text, rx, ry)

                # log with debounce
                if is_known:
                    now = time.time()
                    last = self._last_log_time.get(name, 0)
                    if now - last > 5:
                        self.log_recognition(name, conf)
                        self._last_log_time[name] = now

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            photo = ImageTk.PhotoImage(image=img)
            self.after(0, self._update_recognition_ui, photo, status_text, status_color)

    def _update_recognition_ui(self, photo, status_text, status_color):
        self.lbl_cam2.configure(image=photo)
        self.lbl_cam2.image = photo
        self.lbl_status.configure(text=f"Status: {status_text}")
        # color expects a hex; status_color is theme token — set to muted if not string
        self.status_bar.configure(fg=status_color if isinstance(status_color, str) else THEMES[self.current_theme]["muted"])

    def _stop_recognition(self):
        self._rec_thread_running = False
        self.cam2.stop()
        self.lbl_status.configure(text="Status: Idle")
        self._set_status("Recognition stopped.")

    # ========== Logs Tab ==========
    def _build_logs_tab(self):
        frm = ttk.Frame(self.tab_logs, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Recognition Logs", style="Header.TLabel").pack(anchor="w", pady=(0, 8))

        # Search controls
        search_frame = ttk.Frame(frm)
        search_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(search_frame, text="Search by Name:").pack(side=tk.LEFT, padx=(0, 4))
        self.entry_search_name = ttk.Entry(search_frame, width=20)
        self.entry_search_name.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(search_frame, text="Search by Date (YYYY-MM-DD):").pack(side=tk.LEFT, padx=(0, 4))
        self.entry_search_date = ttk.Entry(search_frame, width=12)
        self.entry_search_date.pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(search_frame, text="Search", style="Accent.TButton", command=self._search_logs).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(search_frame, text="Clear", command=self._load_logs).pack(side=tk.LEFT, padx=(0, 4))

        controls = ttk.Frame(frm)
        controls.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(controls, text="Refresh", command=self._load_logs).pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Open Folder", command=self._open_logs_folder).pack(side=tk.LEFT, padx=4)
        ttk.Button(controls, text="Export to Excel", style="Accent.TButton", command=self._export_logs_excel).pack(side=tk.LEFT, padx=4)
        ttk.Label(controls, text=f"Log file: {LOG_PATH}").pack(side=tk.LEFT, padx=12)

        cols = ("time", "name", "confidence")
        self.tree_logs = ttk.Treeview(frm, columns=cols, show="headings", height=20)
        self.tree_logs.heading("time", text="Time")
        self.tree_logs.heading("name", text="Name")
        self.tree_logs.heading("confidence", text="Confidence")
        self.tree_logs.column("time", width=200, anchor="w")
        self.tree_logs.column("name", width=220, anchor="w")
        self.tree_logs.column("confidence", width=140, anchor="center")
        self.tree_logs.pack(fill=tk.BOTH, expand=True)

        self._load_logs()

    def _ensure_logfile(self):
        if not os.path.exists(LOG_PATH):
            with open(LOG_PATH, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["time", "name", "confidence"])

    def log_recognition(self, name, conf):
        self._ensure_logfile()
        with open(LOG_PATH, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), name, f"{conf:.2f}"])

    def _load_logs(self):
        """Load all logs without filters"""
        self._display_logs()

    def _search_logs(self):
        """Filter logs by name and/or date"""
        name_filter = self.entry_search_name.get().strip().lower()
        date_filter = self.entry_search_date.get().strip()
        # Basic date validation (YYYY-MM-DD) if provided
        if date_filter:
            try:
                datetime.strptime(date_filter, "%Y-%m-%d")
            except ValueError:
                messagebox.showwarning("Date format", "Date must be in YYYY-MM-DD format.")
                return
        self._display_logs(name_filter=name_filter, date_filter=date_filter)

    def _display_logs(self, name_filter="", date_filter=""):
        for r in self.tree_logs.get_children():
            self.tree_logs.delete(r)
        try:
            with open(LOG_PATH, newline="") as f:
                reader = csv.reader(f)
                _ = next(reader, None)
                for row in reader:
                    if len(row) < 3:
                        continue
                    time_str, name, conf = row[0], row[1], row[2]
                    if name_filter and name_filter not in name.lower():
                        continue
                    if date_filter and not time_str.startswith(date_filter):
                        continue
                    self.tree_logs.insert("", tk.END, values=(time_str, name, conf))
        except FileNotFoundError:
            messagebox.showinfo("Logs", "No logs yet. Start recognition to generate entries.")

    def _open_logs_folder(self):
        try:
            folder = os.path.abspath(os.path.dirname(LOG_PATH) or ".")
            # Windows only convenience; this call will raise on other OSes — wrapped in try/except
            os.startfile(folder)
        except AttributeError:
            # Fallback for non-Windows
            try:
                if os.name == "posix":
                    # mac / linux
                    if sys.platform == "darwin":
                        os.system(f'open "{folder}"')
                    else:
                        os.system(f'xdg-open "{folder}"')
                else:
                    messagebox.showinfo("Open Folder", f"Logs folder: {folder}")
            except Exception as e:
                messagebox.showerror("Open Folder", f"Could not open folder:\n{e}")
        except Exception as e:
            messagebox.showerror("Open Folder", f"Could not open folder:\n{e}")

    def _export_logs_excel(self):
        try:
            import openpyxl
            from openpyxl import Workbook

            if not os.path.exists(LOG_PATH):
                messagebox.showwarning("Export", "No logs available to export.")
                return

            wb = Workbook()
            ws = wb.active
            ws.title = "Recognition Logs"

            with open(LOG_PATH, newline="") as f:
                reader = csv.reader(f)
                for r, row in enumerate(reader, start=1):
                    for c, val in enumerate(row, start=1):
                        ws.cell(row=r, column=c, value=val)

            xlsx_path = LOG_PATH.replace(".csv", ".xlsx")
            wb.save(xlsx_path)
            messagebox.showinfo("Export", f"Logs exported to {xlsx_path}")
            try:
                os.startfile(os.path.abspath(xlsx_path))
            except Exception:
                pass

        except ImportError:
            messagebox.showerror("Export", "openpyxl is not installed. Run: pip install openpyxl")
        except Exception as e:
            messagebox.showerror("Export Error", f"Could not export logs:\n{e}")

    # ========== Improve Recognition Tab ==========
    def _build_improve_tab(self):
        frm = ttk.Frame(self.tab_improve, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frm, text="Improve Recognition", style="Header.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 8))

        top = ttk.Frame(frm)
        top.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(top, text="Select Person:").pack(side=tk.LEFT, padx=(0, 8))
        self.combo_person_improve = ttk.Combobox(top, state="readonly", width=20)
        self.combo_person_improve.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(top, text="Refresh Names", command=self._populate_person_list).pack(side=tk.LEFT)

        cam_ctrl = ttk.Frame(frm)
        cam_ctrl.grid(row=1, column=1, sticky="e", padx=(8, 0))
        ttk.Label(cam_ctrl, text="Camera:").pack(side=tk.LEFT)
        self.combo_cam_improve = ttk.Combobox(cam_ctrl, width=5, state="readonly")
        self.combo_cam_improve.pack(side=tk.LEFT, padx=(4, 8))
        ttk.Button(cam_ctrl, text="Refresh Cameras", command=self._populate_camera_lists).pack(side=tk.LEFT)

        self.lbl_cam3 = ttk.Label(frm)
        self.lbl_cam3.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=8)
        frm.rowconfigure(2, weight=1)
        frm.columnconfigure(0, weight=1)

        btns = ttk.Frame(frm)
        btns.grid(row=3, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Button(btns, text="Start Camera", command=self._start_cam3).pack(side=tk.LEFT, padx=6, pady=4)
        ttk.Button(btns, text="Stop Camera", command=self._stop_cam3).pack(side=tk.LEFT, padx=6, pady=4)
        ttk.Button(btns, text="Capture 50 Samples", style="Accent.TButton", command=self._capture_samples_improve).pack(side=tk.LEFT, padx=6, pady=4)

        meta = ttk.Frame(frm)
        meta.grid(row=4, column=0, columnspan=2, sticky="w")
        self.progress3 = ttk.Progressbar(meta, orient=tk.HORIZONTAL, mode='determinate', length=400)
        self.progress3.pack(side=tk.LEFT)
        self.lbl_fps3 = ttk.Label(meta, text="   FPS: --")
        self.lbl_fps3.pack(side=tk.LEFT, padx=8)

        self.cam3 = CameraLoop(self.lbl_cam3, fps_label=self.lbl_fps3, status_cb=self._set_status)

    def _start_cam3(self):
        try:
            idx = int(self.combo_cam_improve.get())
        except Exception:
            idx = 0
        self.cam3.start(idx)

    def _stop_cam3(self):
        self.cam3.stop()

    def _capture_samples_improve(self, total=50):
        name = self.combo_person_improve.get().strip()
        if not name:
            messagebox.showwarning("Person required", "Select a person from the dropdown.")
            return
        if not (self.cam3 and self.cam3.cam and self.cam3.running):
            messagebox.showwarning("Camera", "Start the camera first.")
            return

        self._set_status(f"Adding {total} more samples for {name}...")
        person_dir = ensure_person_dir(name)
        self.progress3.configure(maximum=total, value=0)

        def run_capture():
            count = 0
            while count < total and self.cam3.running:
                frame = self.cam3.get_frame()
                if frame is None:
                    continue
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = detect_faces(gray)
                if len(faces) == 0:
                    continue
                x, y, w, h = faces[0]
                roi = gray[y:y + h, x:x + w]
                roi = cv2.resize(roi, (200, 200))
                img_path = person_dir / f"{name}_extra_{int(time.time())}_{count:03d}.jpg"
                cv2.imwrite(str(img_path), roi)
                count += 1
                self.progress3["value"] = count
                self.update_idletasks()

            self._set_status("Ready")
            messagebox.showinfo("Done", f"Captured {count} new samples for {name}.")
            # Refresh name list in case folder structure changed
            self._populate_person_list()

        threading.Thread(target=run_capture, daemon=True).start()

    # ========== Shutdown ==========
    def _on_close(self):
        try:
            self.cam1.stop()
        except Exception:
            pass
        try:
            self._stop_recognition()
        except Exception:
            pass
        try:
            self.cam3.stop()
        except Exception:
            pass
        self.destroy()


# ---------------- MAIN ENTRY ----------------
if __name__ == "__main__":
    print(">>> Creating App...")
    app = App()
    print(">>> Running mainloop")
    app.mainloop()
