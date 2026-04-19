import os
import queue
import re
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from main import MODEL_PATH, process_video


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / 'input_videos'
OUTPUT_DIR = PROJECT_ROOT / 'output_videos'
STUB_DIR = PROJECT_ROOT / 'stubs'


def safe_stem(path):
    stem = Path(path).stem
    return re.sub(r'[^A-Za-z0-9_-]+', '_', stem).strip('_') or 'video'


class FootballAnalysisApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Football Analysis')
        self.geometry('780x560')
        self.minsize(720, 520)

        self.events = queue.Queue()
        self.worker = None
        self.last_output_path = None

        default_input = INPUT_DIR / 'test.mp4'
        default_output = OUTPUT_DIR / 'test_output_video.avi'

        self.input_var = tk.StringVar(value=str(default_input if default_input.exists() else INPUT_DIR))
        self.output_var = tk.StringVar(value=str(default_output))
        self.model_var = tk.StringVar(value=str(PROJECT_ROOT / MODEL_PATH))
        self.use_cache_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value='Ready')

        self._build_ui()
        self.after(100, self._drain_events)

    def _build_ui(self):
        root = ttk.Frame(self, padding=18)
        root.pack(fill='both', expand=True)

        title = ttk.Label(root, text='Football Analysis', font=('TkDefaultFont', 20, 'bold'))
        title.pack(anchor='w')

        subtitle = ttk.Label(
            root,
            text='Choose a clip, run detection/tracking, and save an annotated video.',
        )
        subtitle.pack(anchor='w', pady=(4, 18))

        form = ttk.Frame(root)
        form.pack(fill='x')
        form.columnconfigure(1, weight=1)

        self._path_row(form, 0, 'Input video', self.input_var, self._choose_input)
        self._path_row(form, 1, 'Output video', self.output_var, self._choose_output)
        self._path_row(form, 2, 'YOLO model', self.model_var, self._choose_model)

        options = ttk.Frame(root)
        options.pack(fill='x', pady=(14, 8))

        cache = ttk.Checkbutton(
            options,
            text='Use cached analysis when available',
            variable=self.use_cache_var,
        )
        cache.pack(side='left')

        hint = ttk.Label(
            root,
            text='First runs on a new video can be slow. Cached reruns use stubs from the stubs folder.',
            foreground='#555555',
        )
        hint.pack(anchor='w', pady=(0, 14))

        actions = ttk.Frame(root)
        actions.pack(fill='x')

        self.run_button = ttk.Button(actions, text='Run Analysis', command=self._run_analysis)
        self.run_button.pack(side='left')

        self.open_output_button = ttk.Button(
            actions,
            text='Open Output',
            command=self._open_output,
            state='disabled',
        )
        self.open_output_button.pack(side='left', padx=(8, 0))

        self.open_folder_button = ttk.Button(
            actions,
            text='Open Output Folder',
            command=self._open_output_folder,
        )
        self.open_folder_button.pack(side='left', padx=(8, 0))

        status_frame = ttk.Frame(root)
        status_frame.pack(fill='x', pady=(18, 6))
        ttk.Label(status_frame, text='Status:').pack(side='left')
        ttk.Label(status_frame, textvariable=self.status_var).pack(side='left', padx=(6, 0))

        self.progress = ttk.Progressbar(root, mode='indeterminate')
        self.progress.pack(fill='x', pady=(0, 12))

        log_frame = ttk.LabelFrame(root, text='Run Log')
        log_frame.pack(fill='both', expand=True)

        self.log = tk.Text(log_frame, height=12, wrap='word', state='disabled')
        self.log.pack(side='left', fill='both', expand=True)

        scroll = ttk.Scrollbar(log_frame, command=self.log.yview)
        scroll.pack(side='right', fill='y')
        self.log.configure(yscrollcommand=scroll.set)

    def _path_row(self, parent, row, label, variable, command):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky='w', pady=5)
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky='ew', padx=8, pady=5)
        ttk.Button(parent, text='Browse', command=command).grid(row=row, column=2, sticky='e', pady=5)

    def _choose_input(self):
        path = filedialog.askopenfilename(
            title='Choose input video',
            initialdir=str(INPUT_DIR),
            filetypes=[('Video files', '*.mp4 *.mov *.avi *.mkv'), ('All files', '*.*')],
        )
        if not path:
            return
        self.input_var.set(path)

        output_path = OUTPUT_DIR / f'{safe_stem(path)}_output.avi'
        self.output_var.set(str(output_path))

    def _choose_output(self):
        path = filedialog.asksaveasfilename(
            title='Choose output video',
            initialdir=str(OUTPUT_DIR),
            defaultextension='.avi',
            filetypes=[('AVI video', '*.avi'), ('MP4 video', '*.mp4'), ('All files', '*.*')],
        )
        if path:
            self.output_var.set(path)

    def _choose_model(self):
        path = filedialog.askopenfilename(
            title='Choose YOLO model',
            initialdir=str(PROJECT_ROOT / 'models'),
            filetypes=[('PyTorch model', '*.pt'), ('All files', '*.*')],
        )
        if path:
            self.model_var.set(path)

    def _run_analysis(self):
        if self.worker and self.worker.is_alive():
            return

        input_path = Path(self.input_var.get()).expanduser()
        output_path = Path(self.output_var.get()).expanduser()
        model_path = Path(self.model_var.get()).expanduser()

        if not input_path.exists():
            messagebox.showerror('Missing input video', f'Input video does not exist:\n{input_path}')
            return
        if not model_path.exists():
            messagebox.showerror('Missing model', f'YOLO model does not exist:\n{model_path}')
            return

        output_path.parent.mkdir(parents=True, exist_ok=True)
        STUB_DIR.mkdir(parents=True, exist_ok=True)

        stem = safe_stem(input_path)
        track_stub_path = STUB_DIR / f'track_stubs_{stem}.pkl'
        camera_stub_path = STUB_DIR / f'camera_movement_stub_{stem}.pkl'

        self.last_output_path = str(output_path)
        self.open_output_button.configure(state='disabled')
        self.run_button.configure(state='disabled')
        self.progress.start(12)
        self._clear_log()
        self._append_log(f'Input: {input_path}')
        self._append_log(f'Output: {output_path}')
        self._append_log(f'Track stub: {track_stub_path}')
        self._append_log(f'Camera stub: {camera_stub_path}')

        use_cache = self.use_cache_var.get()

        self.worker = threading.Thread(
            target=self._worker,
            args=(input_path, output_path, model_path, track_stub_path, camera_stub_path, use_cache),
            daemon=True,
        )
        self.worker.start()

    def _worker(self, input_path, output_path, model_path, track_stub_path, camera_stub_path, use_cache):
        try:
            result = process_video(
                input_video_path=str(input_path),
                output_video_path=str(output_path),
                model_path=str(model_path),
                track_stub_path=str(track_stub_path),
                camera_movement_stub_path=str(camera_stub_path),
                read_track_stub=use_cache,
                read_camera_movement_stub=use_cache,
                status_callback=lambda message: self.events.put(('status', message)),
            )
            self.events.put(('done', result))
        except Exception as exc:
            self.events.put(('error', str(exc)))

    def _drain_events(self):
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == 'status':
                    self.status_var.set(payload)
                    self._append_log(payload)
                elif event == 'done':
                    self.status_var.set('Done')
                    self._append_log(f'Done: {payload}')
                    self.progress.stop()
                    self.run_button.configure(state='normal')
                    self.open_output_button.configure(state='normal')
                    messagebox.showinfo('Analysis complete', f'Output saved to:\n{payload}')
                elif event == 'error':
                    self.status_var.set('Failed')
                    self._append_log(f'Error: {payload}')
                    self.progress.stop()
                    self.run_button.configure(state='normal')
                    messagebox.showerror('Analysis failed', payload)
        except queue.Empty:
            pass
        self.after(100, self._drain_events)

    def _append_log(self, message):
        self.log.configure(state='normal')
        self.log.insert('end', f'{message}\n')
        self.log.see('end')
        self.log.configure(state='disabled')

    def _clear_log(self):
        self.log.configure(state='normal')
        self.log.delete('1.0', 'end')
        self.log.configure(state='disabled')

    def _open_output(self):
        if self.last_output_path and Path(self.last_output_path).exists():
            subprocess.run(['open', self.last_output_path], check=False)
        else:
            messagebox.showwarning('No output yet', 'Run analysis before opening the output video.')

    def _open_output_folder(self):
        path = Path(self.output_var.get()).expanduser().parent
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(['open', str(path)], check=False)


if __name__ == '__main__':
    app = FootballAnalysisApp()
    app.mainloop()
