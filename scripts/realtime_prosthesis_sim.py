import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pulse2percept as p2p


class ProsthesisSimulatorApp:
    """基于摄像头的人工视网膜实时模拟 GUI"""

    performance_profiles = {
        "流畅优先": {"stim": (12, 8), "xystep": 1.2, "process_every": 2},
        "平衡模式": {"stim": (16, 10), "xystep": 1.0, "process_every": 1},
        "清晰优先": {"stim": (20, 12), "xystep": 0.7, "process_every": 1},
    }

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.state = {
            "model_type": args.model,
            "rho": args.rho,
            "axlambda": args.axlambda,
            "contrast": args.contrast,
            "residual": {
                "blur": args.residual_blur,
                "brightness": args.residual_brightness,
                "contrast": args.residual_contrast,
            },
        }

        default_profile = args.profile if args.profile in self.performance_profiles else "流畅优先"
        self.process_every = max(1, args.process_every)
        self._apply_profile_settings(self.performance_profiles[default_profile], rebuild_model=False)

        self.root = tk.Tk()
        self.root.title("人工视网膜实时模拟")

        self.display_size = (
            args.display_width,
            int(args.display_width * 3 / 4),
        )

        container = ttk.Frame(self.root)
        container.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)

        ttk.Label(container, text="正常人视角").grid(row=0, column=0, padx=5, pady=(0, 5))
        ttk.Label(container, text="视障者残余视野").grid(row=0, column=1, padx=5, pady=(0, 5))
        ttk.Label(container, text="人工视网膜模拟").grid(row=0, column=2, padx=5, pady=(0, 5))

        self.original_canvas = tk.Label(container)
        self.original_canvas.grid(row=1, column=0, padx=5)
        self.residual_canvas = tk.Label(container)
        self.residual_canvas.grid(row=1, column=1, padx=5)
        self.percept_canvas = tk.Label(container)
        self.percept_canvas.grid(row=1, column=2, padx=5)

        self.info_var = tk.StringVar(value="初始化中…")
        ttk.Label(container, textvariable=self.info_var).grid(
            row=2, column=0, columnspan=3, pady=(8, 0)
        )

        controls = ttk.Frame(self.root)
        controls.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0, 10))

        # row 0: camera controls
        ttk.Label(controls, text="摄像头编号：").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.available_cameras = args.cameras
        self.camera_var = tk.IntVar(value=args.camera)
        self.camera_menu = ttk.Combobox(
            controls,
            textvariable=self.camera_var,
            values=self.available_cameras,
            state="readonly",
            width=6,
        )
        self.camera_menu.grid(row=0, column=1, padx=5, pady=5)
        self.camera_menu.bind("<<ComboboxSelected>>", self._on_camera_change)

        ttk.Button(controls, text="刷新摄像头", command=self.refresh_cameras).grid(
            row=0, column=2, padx=5, pady=5
        )

        self.model_button = ttk.Button(
            controls,
            text=self._model_button_text(),
            command=self.toggle_model,
        )
        self.model_button.grid(row=0, column=3, padx=5, pady=5)

        ttk.Button(controls, text="退出程序", command=self.close).grid(
            row=0, column=4, padx=10, pady=5
        )

        # row 1: performance profile
        ttk.Label(controls, text="性能模式：").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.performance_var = tk.StringVar(value=default_profile)
        self.profile_menu = ttk.Combobox(
            controls,
            textvariable=self.performance_var,
            values=list(self.performance_profiles.keys()),
            state="readonly",
            width=10,
        )
        self.profile_menu.grid(row=1, column=1, padx=5, pady=5)
        self.profile_menu.bind("<<ComboboxSelected>>", self._on_profile_change)

        ttk.Label(controls, text="提示：模式会调整刺激矩阵/采样步长/更新频率以兼顾帧率与细节").grid(
            row=1, column=2, columnspan=3, padx=5, pady=5, sticky=tk.W
        )

        # row 2: rho controls
        ttk.Label(controls, text="rho（磷光扩散，μm）：").grid(row=2, column=0, padx=5, pady=5, sticky=tk.W)
        ttk.Button(
            controls, text="-", width=3, command=lambda: self.adjust_rho(-25.0)
        ).grid(row=2, column=1, padx=2)
        ttk.Button(
            controls, text="+", width=3, command=lambda: self.adjust_rho(25.0)
        ).grid(row=2, column=2, padx=2)
        self.rho_var = tk.DoubleVar(value=self.state["rho"])
        ttk.Label(controls, textvariable=self.rho_var).grid(row=2, column=3, padx=5)

        # row 3: axlambda controls
        ttk.Label(controls, text="axλ（轴突延展，μm）：").grid(row=3, column=0, padx=5, pady=5, sticky=tk.W)
        ttk.Button(
            controls, text="-", width=3, command=lambda: self.adjust_axlambda(-100.0)
        ).grid(row=3, column=1, padx=2)
        ttk.Button(
            controls, text="+", width=3, command=lambda: self.adjust_axlambda(100.0)
        ).grid(row=3, column=2, padx=2)
        self.axlambda_var = tk.DoubleVar(value=self.state["axlambda"])
        ttk.Label(controls, textvariable=self.axlambda_var).grid(row=3, column=3, padx=5)

        # row 4: contrast controls
        ttk.Label(controls, text="对比度增益：").grid(row=4, column=0, padx=5, pady=5, sticky=tk.W)
        ttk.Button(
            controls, text="-", width=3, command=lambda: self.adjust_contrast(1 / 1.1)
        ).grid(row=4, column=1, padx=2)
        ttk.Button(
            controls, text="+", width=3, command=lambda: self.adjust_contrast(1.1)
        ).grid(row=4, column=2, padx=2)
        self.contrast_var = tk.DoubleVar(value=self.state["contrast"])
        ttk.Label(controls, textvariable=self.contrast_var).grid(row=4, column=3, padx=5)

        # row 5: residual vision controls
        ttk.Label(controls, text="残余视力模糊半径：").grid(row=5, column=0, padx=5, pady=5, sticky=tk.W)
        ttk.Button(
            controls, text="-", width=3, command=lambda: self.adjust_residual_blur(-1.0)
        ).grid(row=5, column=1, padx=2)
        ttk.Button(
            controls, text="+", width=3, command=lambda: self.adjust_residual_blur(1.0)
        ).grid(row=5, column=2, padx=2)
        self.residual_blur_var = tk.DoubleVar(value=self.state["residual"]["blur"])
        ttk.Label(controls, textvariable=self.residual_blur_var).grid(row=5, column=3, padx=5)

        ttk.Label(controls, text="残余视力亮度：").grid(row=6, column=0, padx=5, pady=5, sticky=tk.W)
        ttk.Button(
            controls, text="-", width=3, command=lambda: self.adjust_residual_brightness(-0.05)
        ).grid(row=6, column=1, padx=2)
        ttk.Button(
            controls, text="+", width=3, command=lambda: self.adjust_residual_brightness(0.05)
        ).grid(row=6, column=2, padx=2)
        self.residual_brightness_var = tk.DoubleVar(value=self.state["residual"]["brightness"])
        ttk.Label(controls, textvariable=self.residual_brightness_var).grid(row=6, column=3, padx=5)

        ttk.Label(controls, text="残余视力对比度：").grid(row=7, column=0, padx=5, pady=5, sticky=tk.W)
        ttk.Button(
            controls, text="-", width=3, command=lambda: self.adjust_residual_contrast(1 / 1.1)
        ).grid(row=7, column=1, padx=2)
        ttk.Button(
            controls, text="+", width=3, command=lambda: self.adjust_residual_contrast(1.1)
        ).grid(row=7, column=2, padx=2)
        self.residual_contrast_var = tk.DoubleVar(value=self.state["residual"]["contrast"])
        ttk.Label(controls, textvariable=self.residual_contrast_var).grid(row=7, column=3, padx=5)

        self.cap = None
        self.implant = p2p.implants.ArgusII()
        self.model = self._build_model()

        self.last_frame_time = time.time()
        self.fps = 0.0
        self.cached_percept_rgb: np.ndarray | None = None
        self.frame_counter = 0

        self.open_camera(self.camera_var.get())
        self.update_loop()

    def _model_button_text(self) -> str:
        return "切换至 AxonMap 模型" if self.state["model_type"] == "scoreboard" else "切换至 Scoreboard 模型"

    def _build_model(self) -> p2p.models.Model:
        if self.state["model_type"] == "axonmap":
            model = p2p.models.AxonMapModel(rho=self.state["rho"], axlambda=self.state["axlambda"])
        else:
            model = p2p.models.ScoreboardModel(rho=self.state["rho"])
        model.build(
            xrange=tuple(self.args.xrange),
            yrange=tuple(self.args.yrange),
            xystep=self.args.xystep,
        )
        return model

    def _apply_profile_settings(self, settings: dict[str, float | Tuple[int, int]], rebuild_model: bool = True) -> None:
        stim_width, stim_height = settings["stim"]
        self.args.stim_width = stim_width
        self.args.stim_height = stim_height
        self.args.xystep = settings["xystep"]
        self.process_every = max(1, int(settings["process_every"]))
        self.cached_percept_rgb = None
        self.frame_counter = 0
        if rebuild_model:
            self.rebuild_model()

    def refresh_cameras(self) -> None:
        detected = []
        for index in range(self.args.max_camera_index + 1):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                detected.append(index)
                cap.release()
        if not detected:
            messagebox.showwarning("摄像头", "未检测到可用摄像头。")
            return
        self.available_cameras = detected
        self.camera_menu["values"] = detected
        if self.camera_var.get() not in detected:
            self.camera_var.set(detected[0])
            self.open_camera(self.camera_var.get())

    def open_camera(self, index: int) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            messagebox.showerror("摄像头", f"无法打开编号 {index} 的摄像头。")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.frame_height)
        self.cap = cap
        self.camera_var.set(index)

    def _on_camera_change(self, _event=None) -> None:
        self.open_camera(self.camera_var.get())

    def adjust_rho(self, delta: float) -> None:
        self.state["rho"] = float(np.clip(self.state["rho"] + delta, 25.0, 2000.0))
        self.rho_var.set(self.state["rho"])
        self.rebuild_model()

    def adjust_axlambda(self, delta: float) -> None:
        self.state["axlambda"] = float(np.clip(self.state["axlambda"] + delta, 100.0, 5000.0))
        self.axlambda_var.set(self.state["axlambda"])
        if self.state["model_type"] == "axonmap":
            self.rebuild_model()

    def adjust_contrast(self, factor: float) -> None:
        self.state["contrast"] = float(np.clip(self.state["contrast"] * factor, 0.1, 5.0))
        self.contrast_var.set(self.state["contrast"])

    def adjust_residual_blur(self, delta: float) -> None:
        self.state["residual"]["blur"] = float(np.clip(self.state["residual"]["blur"] + delta, 0.5, 15.0))
        self.residual_blur_var.set(self.state["residual"]["blur"])

    def adjust_residual_brightness(self, delta: float) -> None:
        self.state["residual"]["brightness"] = float(np.clip(self.state["residual"]["brightness"] + delta, 0.1, 1.0))
        self.residual_brightness_var.set(self.state["residual"]["brightness"])

    def adjust_residual_contrast(self, factor: float) -> None:
        self.state["residual"]["contrast"] = float(np.clip(self.state["residual"]["contrast"] * factor, 0.2, 5.0))
        self.residual_contrast_var.set(self.state["residual"]["contrast"])

    def toggle_model(self) -> None:
        self.state["model_type"] = "axonmap" if self.state["model_type"] == "scoreboard" else "scoreboard"
        self.model_button["text"] = self._model_button_text()
        self.rebuild_model()

    def rebuild_model(self) -> None:
        self.info_var.set("正在重新构建模型…")
        self.root.update_idletasks()
        self.model = self._build_model()
        self.cached_percept_rgb = None
        self.frame_counter = 0
        self.info_var.set("模型已更新。")

    def frame_to_stimulus(self, frame_gray: np.ndarray) -> p2p.stimuli.ImageStimulus:
        resized = cv2.resize(
            frame_gray,
            (self.args.stim_width, self.args.stim_height),
            interpolation=cv2.INTER_AREA,
        )
        normalized = resized.astype(np.float32) / 255.0
        if self.state["contrast"] != 1.0:
            normalized = np.clip(normalized * self.state["contrast"], 0.0, 1.0)
        return p2p.stimuli.ImageStimulus(normalized)

    def simulate_residual_vision(self, frame_gray: np.ndarray) -> np.ndarray:
        blur_radius = self.state["residual"]["blur"]
        brightness = self.state["residual"]["brightness"]
        contrast_gain = self.state["residual"]["contrast"]

        blurred = gaussian_filter(frame_gray.astype(np.float32), sigma=blur_radius)
        blurred = blurred / 255.0
        contrast_adjusted = np.clip((blurred - 0.5) * contrast_gain + 0.5, 0.0, 1.0)
        adjusted = np.clip(contrast_adjusted * brightness, 0.0, 1.0)
        return (adjusted * 255).astype(np.uint8)

    def percept_to_rgb(self, percept: p2p.percepts.Percept) -> np.ndarray:
        data = percept.data
        if data.ndim == 3:
            data = data[..., -1]
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        if np.max(data) > np.min(data):
            scaled = cv2.normalize(data, None, 0, 255, cv2.NORM_MINMAX)
        else:
            scaled = np.zeros_like(data, dtype=np.uint8)
        image = scaled.astype(np.uint8)
        colored = cv2.applyColorMap(image, cv2.COLORMAP_INFERNO)
        display_percept = cv2.resize(colored, self.display_size, interpolation=cv2.INTER_NEAREST)
        return cv2.cvtColor(display_percept, cv2.COLOR_BGR2RGB)

    def _on_profile_change(self, _event=None) -> None:
        profile = self.performance_var.get()
        settings = self.performance_profiles.get(profile)
        if settings is None:
            return
        self._apply_profile_settings(settings, rebuild_model=True)

    def update_loop(self) -> None:
        if self.cap is None:
            self.info_var.set("未连接摄像头。")
            self.root.after(500, self.update_loop)
            return

        ret, frame = self.cap.read()
        if not ret:
            self.info_var.set("读取摄像头画面失败。")
            self.root.after(500, self.update_loop)
            return

        if self.args.mirror:
            frame = cv2.flip(frame, 1)

        display_frame = cv2.resize(frame, self.display_size, interpolation=cv2.INTER_LINEAR)
        display_frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)

        self.frame_counter += 1
        need_update_percept = self.cached_percept_rgb is None or self.frame_counter % self.process_every == 0

        residual_gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        residual_view = self.simulate_residual_vision(residual_gray)
        residual_rgb = cv2.cvtColor(residual_view, cv2.COLOR_GRAY2RGB)

        if need_update_percept:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            stim = self.frame_to_stimulus(gray)
            self.implant.stim = stim
            percept = self.model.predict_percept(self.implant)
            self.cached_percept_rgb = self.percept_to_rgb(percept)

        original_image = ImageTk.PhotoImage(Image.fromarray(display_frame_rgb))
        residual_image = ImageTk.PhotoImage(Image.fromarray(residual_rgb))
        percept_image = ImageTk.PhotoImage(Image.fromarray(self.cached_percept_rgb))

        self.original_canvas.configure(image=original_image)
        self.original_canvas.image = original_image
        self.residual_canvas.configure(image=residual_image)
        self.residual_canvas.image = residual_image
        self.percept_canvas.configure(image=percept_image)
        self.percept_canvas.image = percept_image

        now = time.time()
        dt = now - self.last_frame_time
        self.last_frame_time = now
        if dt > 0:
            self.fps = (self.fps * 0.7) + (0.3 * (1.0 / dt)) if self.fps else 1.0 / dt

        model_name = "AxonMap" if self.state["model_type"] == "axonmap" else "Scoreboard"
        ax_text = f"axλ={self.state['axlambda']:.0f} μm" if self.state["model_type"] == "axonmap" else "axλ=--"
        info_text = (
            f"模型：{model_name} | rho={self.state['rho']:.1f} μm | {ax_text} | 对比度×{self.state['contrast']:.2f}"
            f" | FPS≈{self.fps:.1f} | 刺激矩阵：{self.args.stim_width}×{self.args.stim_height}"
            f" | 预测间隔：每 {self.process_every} 帧 | 残余视力（模糊σ={self.state['residual']['blur']:.1f}, "
            f"亮度={self.state['residual']['brightness']:.2f}, 对比度×{self.state['residual']['contrast']:.2f})"
        )
        self.info_var.set(info_text)

        self.root.after(10, self.update_loop)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()

    def run(self) -> None:
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="实时人工视网膜模拟")
    parser.add_argument("--camera", type=int, default=1, help="默认摄像头编号")
    parser.add_argument("--cameras", type=int, nargs="*", default=[1, 0], help="初始摄像头编号列表")
    parser.add_argument("--max-camera-index", type=int, default=5, help="刷新摄像头时最大探测编号")
    parser.add_argument("--frame-width", type=int, default=640, help="摄像头采集宽度")
    parser.add_argument("--frame-height", type=int, default=480, help="摄像头采集高度")
    parser.add_argument("--stim-width", type=int, default=16, help="刺激矩阵宽度（像素）")
    parser.add_argument("--stim-height", type=int, default=10, help="刺激矩阵高度（像素）")
    parser.add_argument("--rho", type=float, default=250.0, help="初始 rho")
    parser.add_argument("--axlambda", type=float, default=1200.0, help="初始 axλ")
    parser.add_argument("--xrange", type=float, nargs=2, default=(-8.0, 8.0), help="水平视野范围（度）")
    parser.add_argument("--yrange", type=float, nargs=2, default=(-5.0, 5.0), help="垂直视野范围（度）")
    parser.add_argument("--xystep", type=float, default=1.0, help="空间采样步长（度）")
    parser.add_argument("--display-width", type=int, default=420, help="界面中每个画面的宽度")
    parser.add_argument("--contrast", type=float, default=1.0, help="初始对比度增益")
    parser.add_argument("--model", choices=["scoreboard", "axonmap"], default="scoreboard", help="初始模型")
    parser.add_argument("--mirror", action="store_true", help="镜像摄像头画面")
    parser.add_argument("--process-every", type=int, default=2, help="每隔多少帧重新预测一次")
    parser.add_argument(
        "--profile",
        choices=["流畅优先", "平衡模式", "清晰优先"],
        default="流畅优先",
        help="启动时的性能预设",
    )
    parser.add_argument("--residual-blur", type=float, default=6.0, help="残余视力模糊半径σ")
    parser.add_argument("--residual-brightness", type=float, default=0.4, help="残余视力亮度比例")
    parser.add_argument("--residual-contrast", type=float, default=0.8, help="残余视力对比度增益")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = ProsthesisSimulatorApp(args)
    app.run()


if __name__ == "__main__":
    main()
