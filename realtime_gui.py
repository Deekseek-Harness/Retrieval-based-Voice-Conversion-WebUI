import os
import sys

now_dir = os.path.dirname(os.path.abspath(__file__))

from tools.file_io import read_text

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

os.environ["OMP_NUM_THREADS"] = "4"

realtime_config_path = os.path.join(now_dir, "configs", "config.json")

flag_vc = False


def printt(strr, *args):
    if len(args) == 0:
        print(strr, flush=True)
    else:
        print(strr % args, flush=True)


if __name__ == "__main__":
    import collections
    import hashlib
    import json
    import re
    import time
    import traceback

    import librosa
    from tools.torchgate import TorchGate
    import numpy as np
    import FreeSimpleGUI as sg
    import sounddevice as sd
    import torch
    import torch.nn.functional as F
    import torchaudio.transforms as tat

    from configs.config import Config
    from infer import rtrvc as rvc_for_realtime
    from i18n.i18n import I18nAuto
    from tools.cuda_graph import cuda_graph_enabled, run_cuda_graph

    i18n = I18nAuto()
    # Per-block logging is opt-in: the audio callback runs several times
    # per second, so a normal run only emits one aggregated status line
    # every REPORT_INTERVAL seconds.
    VERBOSE = os.environ.get("RVC_REALTIME_VERBOSE", "0") == "1"
    REPORT_INTERVAL = 5.0  # s
    # Event key -> label of a setting that only takes effect when the audio
    # stream is rebuilt (block/crossfade/extra buffers are sized in start_vc).
    # Changing one of these while converting must stop the stream *and say so*;
    # every other event must leave the audio alone.
    RESTART_REQUIRED = {
        "block_time": "采样长度",
        "crossfade_length": "淡入淡出长度",
        "extra_time": "额外推理时长",
        "sg_input_device": "输入设备",
        "sg_output_device": "输出设备",
        "sg_wasapi_exclusive": "独占 WASAPI 设备",
        "sr_model": "使用模型采样率",
        "sr_device": "使用设备采样率",
    }

    class GUIConfig:
        def __init__(self) :
            self.pth_path = ""
            self.index_path = ""
            self.pitch = 0
            self.formant=0.0
            self.sr_type = "sr_model"
            self.block_time = 0.25  # s
            self.threhold = -60
            self.crossfade_time = 0.05
            self.extra_time = 2.5
            self.I_noise_reduce = False
            self.O_noise_reduce = False
            self.rms_mix_rate = 0.0
            self.index_rate = 0.0
            self.f0method = "rmvpe"
            self.sg_hostapi = ""
            self.wasapi_exclusive = False
            self.sg_input_device = ""
            self.sg_output_device = ""

    class GUI:
        def __init__(self) :
            self.gui_config = GUIConfig()
            self.config = Config()
            printt("RVC_CUDA_GRAPH=%s", os.environ.get("RVC_CUDA_GRAPH", "0"))
            self.function = "vc"
            self.delay_time = 0
            self.hostapis = None
            self.input_devices = None
            self.output_devices = None
            self.input_devices_indices = None
            self.output_devices_indices = None
            self.stream = None
            # Rolling statistics for the periodic status report; the audio
            # thread only appends, all printing happens on the UI thread.
            self.perf_times = collections.deque(maxlen=256)
            self.perf_sola = collections.deque(maxlen=256)
            self.perf_blocks = 0
            self.perf_slow = 0
            self.perf_last_report = time.time()
            # Settings the running stream was actually built with.  A control
            # event only stops the stream when its value really differs, so
            # clicking a slider without moving it does not cut the audio.
            self.applied_settings = None
            # label -> absolute path, rebuilt by list_models()
            self.model_paths = {}
            # row key -> original pack settings, so expanding the advanced
            # fields re-creates the exact same layout instead of centering them
            self._advanced_row_pack = {}
            self.update_devices()
            self.launcher()

        # A 74-character absolute path can never show its file name in a
        # 40-character combo, so the picker shows names only and the full
        # path lives in tooltips / the advanced fields.
        INDEX_ELIDE_LIMIT = 44

        def list_models(self):
            """Model basenames for the combo; also fills self.model_paths."""
            folder = os.path.join(os.getcwd(), "assets", "weights")
            mapping = {}
            try:
                for name in sorted(os.listdir(folder)):
                    if not name.lower().endswith(".pth"):
                        continue
                    label = name
                    if label in mapping:
                        # Same basename in subfolders: keep only the folder
                        # segment that disambiguates them, never the full path.
                        label = os.path.join(os.path.basename(folder), name)
                    mapping[label] = os.path.join(folder, name)
            except Exception:
                pass
            self.model_paths = mapping
            return list(mapping)

        def label_for_path(self, path):
            if not path:
                return ""
            normalized = os.path.normcase(os.path.abspath(path))
            for label, candidate in self.model_paths.items():
                if os.path.normcase(os.path.abspath(candidate)) == normalized:
                    return label
            return os.path.basename(path)

        @staticmethod
        def elide_middle(text, limit):
            """Keep both ends of an over-long name so ..._v2.index stays readable."""
            if len(text) <= limit:
                return text
            keep = limit - 1
            head = keep - keep // 2
            tail = keep // 2
            return text[:head] + "…" + text[-tail:]

        def sync_selection_display(self, pth_path=None, index_path=None):
            """Show file names; keep the absolute paths in tooltips/state."""
            if pth_path is None:
                pth_path = self.window["pth_path"].get()
            if index_path is None:
                index_path = self.window["index_path"].get()
            try:
                self.window["model_combo"].update(value=self.label_for_path(pth_path))
                self.window["model_combo"].set_tooltip(pth_path or i18n("未选择模型"))
            except Exception:
                pass
            try:
                if index_path:
                    shown = self.elide_middle(
                        os.path.basename(index_path), self.INDEX_ELIDE_LIMIT
                    )
                    tooltip = index_path
                else:
                    shown = i18n("无")
                    tooltip = i18n("未使用索引")
                self.window["index_name"].update(value=shown)
                self.window["index_name"].set_tooltip(tooltip)
            except Exception:
                pass

        def on_paths_changed(self, pth_path=None, index_path=None):
            """Persist the selection and stop a running stream only if it changed."""
            if pth_path is None:
                pth_path = self.window["pth_path"].get()
            if index_path is None:
                index_path = self.window["index_path"].get()
            changed = (pth_path, index_path) != (
                self.gui_config.pth_path,
                self.gui_config.index_path,
            )
            self.gui_config.pth_path = pth_path
            self.gui_config.index_path = index_path
            self.sync_selection_display(pth_path, index_path)
            self.save_selection({"pth_path": pth_path, "index_path": index_path})
            if flag_vc and changed:
                self.stop_stream(i18n("模型/索引"))

        def toggle_advanced(self, show):
            """Collapse/expand the raw path fields without shifting the rows."""
            rows = ("adv_pth_label", "adv_index_label")
            fields = ("pth_path", "index_path")
            try:
                if show:
                    for key in rows + fields:
                        self.window[key].update(visible=True)
                    for key in rows:
                        frame = self.window[key].ParentRowFrame
                        info = self._advanced_row_pack.get(key, {})
                        kwargs = {
                            name: info[name]
                            for name in (
                                "side",
                                "fill",
                                "expand",
                                "anchor",
                                "padx",
                                "pady",
                                "ipadx",
                                "ipady",
                            )
                            if name in info
                        }
                        frame.pack(**kwargs)
                else:
                    for key in rows:
                        frame = self.window[key].ParentRowFrame
                        if key not in self._advanced_row_pack:
                            self._advanced_row_pack[key] = frame.pack_info()
                        frame.pack_forget()
                    for key in rows + fields:
                        self.window[key].update(visible=False)
            except Exception:
                printt(traceback.format_exc())

        def find_index_for(self, pth_path):
            """Best-effort match of an added_*.index for the selected model."""
            stem = os.path.splitext(os.path.basename(pth_path))[0].lower()
            try:
                for name in sorted(os.listdir(os.path.join(os.getcwd(), "logs"))):
                    low = name.lower()
                    if low.endswith(".index") and "added" in low and stem in low:
                        return os.path.join(os.getcwd(), "logs", name)
            except Exception:
                pass
            return ""

        def load(self):
            try:
                data = json.loads(read_text(realtime_config_path))
                data["sr_model"] = data["sr_type"] == "sr_model"
                data["sr_device"] = data["sr_type"] == "sr_device"
                if data.get("f0method") not in ("pm", "rmvpe", "fcpe"):
                    data["f0method"] = "rmvpe"
                data["pm"] = data["f0method"] == "pm"
                data["rmvpe"] = data["f0method"] == "rmvpe"
                data["fcpe"] = data["f0method"] == "fcpe"
                if data["sg_hostapi"] in self.hostapis:
                    self.update_devices(hostapi_name=data["sg_hostapi"])
                    if (
                        data["sg_input_device"] not in self.input_devices
                        or data["sg_output_device"] not in self.output_devices
                    ):
                        self.update_devices()
                        data["sg_hostapi"] = self.hostapis[0]
                        data["sg_input_device"] = self.input_devices[
                            self.input_devices_indices.index(sd.default.device[0])
                        ]
                        data["sg_output_device"] = self.output_devices[
                            self.output_devices_indices.index(sd.default.device[1])
                        ]
                else:
                    data["sg_hostapi"] = self.hostapis[0]
                    data["sg_input_device"] = self.input_devices[
                        self.input_devices_indices.index(sd.default.device[0])
                    ]
                    data["sg_output_device"] = self.output_devices[
                        self.output_devices_indices.index(sd.default.device[1])
                    ]
            except:
                with open(realtime_config_path, "w", encoding="utf8") as j:
                    data = {
                        "pth_path": "",
                        "index_path": "",
                        "sg_hostapi": self.hostapis[0],
                        "sg_wasapi_exclusive": False,
                        "sg_input_device": self.input_devices[
                            self.input_devices_indices.index(sd.default.device[0])
                        ],
                        "sg_output_device": self.output_devices[
                            self.output_devices_indices.index(sd.default.device[1])
                        ],
                        "sr_type": "sr_model",
                        "threhold": -60,
                        "pitch": 0,
                        "formant": 0.0,
                        "index_rate": 0,
                        "rms_mix_rate": 0,
                        "block_time": 0.25,
                        "crossfade_length": 0.05,
                        "extra_time": 2.5,
                        "f0method": "rmvpe",
                    }
                    data["sr_model"] = data["sr_type"] == "sr_model"
                    data["sr_device"] = data["sr_type"] == "sr_device"
                    data["pm"] = data["f0method"] == "pm"
                    data["rmvpe"] = data["f0method"] == "rmvpe"
                    data["fcpe"] = data["f0method"] == "fcpe"
            return data

        def launcher(self):
            data = self.load()
            # config.json keeps absolute paths; the window only shows names, so
            # seed the state here and let the display sync from it.
            self.gui_config.pth_path = data.get("pth_path", "")
            self.gui_config.index_path = data.get("index_path", "")
            model_labels = self.list_models()
            default_model = self.label_for_path(self.gui_config.pth_path)
            index_path = self.gui_config.index_path
            index_display = (
                self.elide_middle(os.path.basename(index_path), self.INDEX_ELIDE_LIMIT)
                if index_path
                else i18n("无")
            )
            sg.theme("LightBlue3")
            layout = [
                [
                    sg.Frame(
                        title=i18n("加载模型"),
                        layout=[
                            [
                                sg.Text(i18n("模型列表")),
                                sg.Combo(
                                    model_labels,
                                    key="model_combo",
                                    default_value=default_model,
                                    size=(40, 1),
                                    enable_events=True,
                                    readonly=True,
                                    tooltip=self.gui_config.pth_path,
                                ),
                                sg.Button(i18n("刷新"), key="refresh_models"),
                                sg.FileBrowse(
                                    i18n("选择.pth文件"),
                                    key="pth_browse",
                                    target="pth_path",
                                    initial_folder=os.path.join(
                                        os.getcwd(), "assets/weights"
                                    ),
                                    file_types=(("pth 文件", "*.pth"), ("所有文件", "*.*")),
                                ),
                            ],
                            [
                                sg.Text(i18n("索引文件")),
                                sg.Text(
                                    index_display,
                                    key="index_name",
                                    size=(46, 1),
                                    tooltip=index_path,
                                ),
                                sg.FileBrowse(
                                    i18n("选择.index文件"),
                                    key="index_browse",
                                    target="index_path",
                                    initial_folder=os.path.join(os.getcwd(), "logs"),
                                    file_types=(("index 文件", "*.index"), ("所有文件", "*.*")),
                                ),
                            ],
                            [
                                sg.Checkbox(
                                    i18n("高级：手动输入路径"),
                                    key="advanced_paths",
                                    enable_events=True,
                                )
                            ],
                            [
                                sg.Text(
                                    i18n("模型文件路径"),
                                    key="adv_pth_label",
                                    visible=False,
                                ),
                                sg.Input(
                                    default_text=self.gui_config.pth_path,
                                    key="pth_path",
                                    enable_events=True,
                                    visible=False,
                                ),
                            ],
                            [
                                sg.Text(
                                    i18n("索引文件路径"),
                                    key="adv_index_label",
                                    visible=False,
                                ),
                                sg.Input(
                                    default_text=index_path,
                                    key="index_path",
                                    enable_events=True,
                                    visible=False,
                                ),
                            ],
                        ],
                    )
                ],
                [
                    sg.Frame(
                        layout=[
                            [
                                sg.Text(i18n("设备类型")),
                                sg.Combo(
                                    self.hostapis,
                                    key="sg_hostapi",
                                    default_value=data.get("sg_hostapi", ""),
                                    enable_events=True,
                                    size=(20, 1),
                                ),
                                sg.Checkbox(
                                    i18n("独占 WASAPI 设备"),
                                    key="sg_wasapi_exclusive",
                                    default=data.get("sg_wasapi_exclusive", False),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text(i18n("输入设备")),
                                sg.Combo(
                                    self.input_devices,
                                    key="sg_input_device",
                                    default_value=data.get("sg_input_device", ""),
                                    enable_events=True,
                                    size=(45, 1),
                                ),
                            ],
                            [
                                sg.Text(i18n("输出设备")),
                                sg.Combo(
                                    self.output_devices,
                                    key="sg_output_device",
                                    default_value=data.get("sg_output_device", ""),
                                    enable_events=True,
                                    size=(45, 1),
                                ),
                            ],
                            [
                                sg.Button(i18n("重载设备列表"), key="reload_devices"),
                                sg.Radio(
                                    i18n("使用模型采样率"),
                                    "sr_type",
                                    key="sr_model",
                                    default=data.get("sr_model", True),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    i18n("使用设备采样率"),
                                    "sr_type",
                                    key="sr_device",
                                    default=data.get("sr_device", False),
                                    enable_events=True,
                                ),
                                sg.Text(i18n("采样率:")),
                                sg.Text("", key="sr_stream"),
                            ],
                        ],
                        title=i18n("音频设备"),
                    )
                ],
                [
                    sg.Frame(
                        layout=[
                            [
                                sg.Text(i18n("响应阈值")),
                                sg.Slider(
                                    range=(-60, 0),
                                    key="threhold",
                                    resolution=1,
                                    orientation="h",
                                    default_value=data.get("threhold", -60),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text(i18n("音调设置")),
                                sg.Slider(
                                    range=(-16, 16),
                                    key="pitch",
                                    resolution=1,
                                    orientation="h",
                                    default_value=data.get("pitch", 0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text(i18n("性别因子/声线粗细")),
                                sg.Slider(
                                    range=(-2, 2),
                                    key="formant",
                                    resolution=0.05,
                                    orientation="h",
                                    default_value=data.get("formant", 0.0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text(i18n("Index Rate")),
                                sg.Slider(
                                    range=(0.0, 1.0),
                                    key="index_rate",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("index_rate", 0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text(i18n("响度因子")),
                                sg.Slider(
                                    range=(0.0, 1.0),
                                    key="rms_mix_rate",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("rms_mix_rate", 0),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text(i18n("音高算法")),
                                sg.Radio(
                                    "pm",
                                    "f0method",
                                    key="pm",
                                    default=data.get("pm", False),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    "rmvpe",
                                    "f0method",
                                    key="rmvpe",
                                    default=data.get("rmvpe", True),
                                    enable_events=True,
                                ),
                                sg.Radio(
                                    "fcpe",
                                    "f0method",
                                    key="fcpe",
                                    default=data.get("fcpe", False),
                                    enable_events=True,
                                ),
                            ],
                        ],
                        title=i18n("常规设置"),
                    ),
                    sg.Frame(
                        layout=[
                            [
                                sg.Text(i18n("采样长度")),
                                sg.Slider(
                                    range=(0.02, 1.5),
                                    key="block_time",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("block_time", 0.25),
                                    enable_events=True,
                                ),
                            ],
                            # [
                            #     sg.Text("设备延迟"),
                            #     sg.Slider(
                            #         range=(0, 1),
                            #         key="device_latency",
                            #         resolution=0.001,
                            #         orientation="h",
                            #         default_value=data.get("device_latency", 0.1),
                            #         enable_events=True,
                            #     ),
                            # ],
                            [
                                sg.Text(i18n("淡入淡出长度")),
                                sg.Slider(
                                    range=(0.01, 0.15),
                                    key="crossfade_length",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("crossfade_length", 0.05),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Text(i18n("额外推理时长")),
                                sg.Slider(
                                    range=(0.05, 5.00),
                                    key="extra_time",
                                    resolution=0.01,
                                    orientation="h",
                                    default_value=data.get("extra_time", 2.5),
                                    enable_events=True,
                                ),
                            ],
                            [
                                sg.Checkbox(
                                    i18n("输入降噪"),
                                    key="I_noise_reduce",
                                    enable_events=True,
                                ),
                                sg.Checkbox(
                                    i18n("输出降噪"),
                                    key="O_noise_reduce",
                                    enable_events=True,
                                ),
                            ],
                        ],
                        title=i18n("性能设置"),
                    ),
                ],
                [
                    sg.Button(i18n("开始音频转换"), key="start_vc"),
                    sg.Button(i18n("停止音频转换"), key="stop_vc"),
                    sg.Text(
                        i18n("已停止"),
                        key="stream_state",
                        size=(32, 1),
                        text_color="#c0392b",
                    ),
                    sg.Radio(
                        i18n("输入监听"),
                        "function",
                        key="im",
                        default=False,
                        enable_events=True,
                    ),
                    sg.Radio(
                        i18n("输出变声"),
                        "function",
                        key="vc",
                        default=True,
                        enable_events=True,
                    ),
                    sg.Text(i18n("算法延迟(ms):")),
                    sg.Text("0", key="delay_time"),
                    sg.Text(i18n("推理时间(ms):")),
                    sg.Text("0", key="infer_time"),
                ],
            ]
            self.window = sg.Window("RVC - GUI", layout=layout, finalize=True)
            self.toggle_advanced(False)
            self.sync_selection_display()
            self.event_handler()

        def event_handler(self):
            global flag_vc
            while True:
                event, values = self.window.read(timeout=500)
                if event == sg.TIMEOUT_EVENT:
                    # Periodic housekeeping on the UI thread: aggregated
                    # status line + refresh of the inference-time readout.
                    self.report_perf()
                    continue
                if event == sg.WINDOW_CLOSED:
                    # Remember the picked .pth/.index even when the stream was
                    # never restarted, so the next launch does not silently
                    # fall back to the model stored by the last start.
                    self.save_selection(values)
                    self.stop_stream()
                    exit()
                if event == "advanced_paths":
                    self.toggle_advanced(bool(values.get("advanced_paths")))
                    continue
                if event in ("pth_browse", "index_browse"):
                    # FileBrowse has already written the chosen path into the
                    # hidden input; refresh the name display and persist it.
                    self.on_paths_changed()
                    continue
                if event in ("reload_devices", "sg_hostapi"):
                    if event == "sg_hostapi" and (
                        values["sg_hostapi"] == self.gui_config.sg_hostapi
                    ):
                        # Same host API re-selected: do not tear PortAudio down
                        # underneath a running stream for nothing.
                        continue
                    # PortAudio is re-initialised below, so close the stream
                    # first; otherwise it is left dangling and the audio dies
                    # without a trace.
                    self.stop_stream(
                        i18n("重载设备列表")
                        if event == "reload_devices"
                        else i18n("设备类型")
                    )
                    self.gui_config.sg_hostapi = values["sg_hostapi"]
                    self.update_devices(hostapi_name=values["sg_hostapi"])
                    if self.gui_config.sg_hostapi not in self.hostapis:
                        self.gui_config.sg_hostapi = self.hostapis[0]
                    self.window["sg_hostapi"].Update(values=self.hostapis)
                    self.window["sg_hostapi"].Update(value=self.gui_config.sg_hostapi)
                    if (
                        self.gui_config.sg_input_device not in self.input_devices
                        and len(self.input_devices) > 0
                    ):
                        self.gui_config.sg_input_device = self.input_devices[0]
                    self.window["sg_input_device"].Update(values=self.input_devices)
                    self.window["sg_input_device"].Update(
                        value=self.gui_config.sg_input_device
                    )
                    if self.gui_config.sg_output_device not in self.output_devices:
                        self.gui_config.sg_output_device = self.output_devices[0]
                    self.window["sg_output_device"].Update(values=self.output_devices)
                    self.window["sg_output_device"].Update(
                        value=self.gui_config.sg_output_device
                    )
                    continue
                if event == "refresh_models":
                    models = self.list_models()
                    self.window["model_combo"].Update(values=models)
                    self.sync_selection_display()
                    printt(i18n("模型列表已刷新：%d 个"), len(models))
                    continue
                if event == "model_combo":
                    path = self.model_paths.get(values.get("model_combo") or "")
                    if path:
                        index_path = self.find_index_for(path) or self.window[
                            "index_path"
                        ].get()
                        self.window["pth_path"].Update(path)
                        self.window["index_path"].Update(index_path)
                        self.on_paths_changed(path, index_path)
                        printt(
                            i18n("已选择模型：%s（index: %s），点击“开始音频转换”加载"),
                            os.path.basename(path),
                            os.path.basename(index_path) if index_path else "无",
                        )
                    continue
                if event == "start_vc":
                    if flag_vc:
                        # Pressing Start while running means "reload with the
                        # current settings".  Ignoring it (the old behaviour)
                        # left the previous net_g converting silently, which is
                        # exactly how a model switch appeared to do nothing.
                        printt(i18n("重新加载模型并重启音频流……"))
                        self.stop_stream(announce=False)
                    if self.set_values(values) == True:
                        printt(i18n("CUDA可用：%s"), torch.cuda.is_available())
                        self.start_vc()
                        settings = {
                            "pth_path": values["pth_path"],
                            "index_path": values["index_path"],
                            "sg_hostapi": values["sg_hostapi"],
                            "sg_wasapi_exclusive": values["sg_wasapi_exclusive"],
                            "sg_input_device": values["sg_input_device"],
                            "sg_output_device": values["sg_output_device"],
                            "sr_type": ["sr_model", "sr_device"][
                                [
                                    values["sr_model"],
                                    values["sr_device"],
                                ].index(True)
                            ],
                            "threhold": values["threhold"],
                            "pitch": values["pitch"],
                            "rms_mix_rate": values["rms_mix_rate"],
                            "index_rate": values["index_rate"],
                            # "device_latency": values["device_latency"],
                            "block_time": values["block_time"],
                            "crossfade_length": values["crossfade_length"],
                            "extra_time": values["extra_time"],
                            "f0method": ["pm", "rmvpe", "fcpe"][
                                [values["pm"], values["rmvpe"], values["fcpe"]].index(True)
                            ],
                        }
                        with open(realtime_config_path, "w", encoding="utf8") as j:
                            json.dump(settings, j)
                        # Remember what the stream is really built with; the
                        # restart-required controls compare against this.
                        self.applied_settings = dict(settings)
                        if self.stream is not None:
                            self.delay_time = (
                                self.stream.latency[-1]
                                + values["block_time"]
                                + values["crossfade_length"]
                                + 0.01
                            )
                        if values["I_noise_reduce"]:
                            self.delay_time += min(values["crossfade_length"], 0.04)
                        self.window["sr_stream"].update(self.gui_config.samplerate)
                        self.window["delay_time"].update(
                            int(np.round(self.delay_time * 1000))
                        )
                # Parameter hot update
                if event == "threhold":
                    self.gui_config.threhold = values["threhold"]
                elif event == "pitch":
                    self.gui_config.pitch = values["pitch"]
                    if hasattr(self, "rvc"):
                        self.rvc.change_key(values["pitch"])
                elif event == "formant":
                    self.gui_config.formant = values["formant"]
                    if hasattr(self, "rvc"):
                        self.rvc.change_formant(values["formant"])
                elif event == "index_rate":
                    self.gui_config.index_rate = values["index_rate"]
                    if hasattr(self, "rvc"):
                        self.rvc.change_index_rate(values["index_rate"])
                elif event == "rms_mix_rate":
                    self.gui_config.rms_mix_rate = values["rms_mix_rate"]
                elif event in ["pm", "rmvpe", "fcpe"]:
                    self.gui_config.f0method = event
                elif event == "I_noise_reduce":
                    self.gui_config.I_noise_reduce = values["I_noise_reduce"]
                    if self.stream is not None:
                        self.delay_time += (
                            1 if values["I_noise_reduce"] else -1
                        ) * min(values["crossfade_length"], 0.04)
                        self.window["delay_time"].update(
                            int(np.round(self.delay_time * 1000))
                        )
                elif event == "O_noise_reduce":
                    self.gui_config.O_noise_reduce = values["O_noise_reduce"]
                elif event in ["vc", "im"]:
                    self.function = event
                elif event in ("pth_path", "index_path"):
                    # The .pth is only read when a stream is started.  Changing
                    # it here must stop the old stream, otherwise the previous
                    # net_g keeps converting while the UI shows the new model.
                    self.on_paths_changed(
                        values.get("pth_path", ""), values.get("index_path", "")
                    )
                elif event in RESTART_REQUIRED:
                    # These only take effect when the stream is rebuilt, so a
                    # real change has to stop it - and say why.
                    reason = self.restart_reason(event, values)
                    if reason:
                        self.stop_stream(reason)
                elif event == "stop_vc":
                    self.stop_stream()

        def report_perf(self, force=False):
            """One aggregated status line per REPORT_INTERVAL instead of per block."""
            now = time.time()
            elapsed = now - self.perf_last_report
            if elapsed < REPORT_INTERVAL and not force:
                return
            blocks, self.perf_blocks = self.perf_blocks, 0
            slow, self.perf_slow = self.perf_slow, 0
            times = list(self.perf_times)
            solas = list(self.perf_sola)
            self.perf_times.clear()
            self.perf_sola.clear()
            self.perf_last_report = now
            if not blocks or not times:
                return
            times.sort()
            avg_ms = sum(times) / len(times) * 1000.0
            p95_ms = times[min(len(times) - 1, int(len(times) * 0.95))] * 1000.0
            budget_ms = self.gui_config.block_time * 1000.0
            sola_max = getattr(self, "sola_search_frame", 0)
            printt(
                i18n(
                    "[实时] %.0fs / %d 块 | 推理 avg=%.0fms p95=%.0fms（预算 %.0fms，超预算 %d 块）"
                    " | SOLA %d~%d（上限 %d） | 输出 %d Hz / %d 声道"
                ),
                elapsed,
                blocks,
                avg_ms,
                p95_ms,
                budget_ms,
                slow,
                min(solas) if solas else -1,
                max(solas) if solas else -1,
                sola_max,
                getattr(self.gui_config, "samplerate", 0),
                getattr(self.gui_config, "channels", 0),
            )
            if slow > blocks * 0.2:
                printt(
                    i18n(
                        "[实时] 警告：两成以上的块没在预算内完成，会持续爆音/卡顿；"
                        "可增大采样长度、降低 Index Rate 或改用更快的音高算法"
                    )
                )
            try:
                self.window["infer_time"].update(int(round(avg_ms)))
            except Exception:
                pass

        def save_selection(self, values):
            """Persist the .pth/.index picked in the UI without starting a stream."""
            try:
                data = json.loads(read_text(realtime_config_path))
            except Exception:
                data = {}
            data["pth_path"] = values.get("pth_path", data.get("pth_path", ""))
            data["index_path"] = values.get("index_path", data.get("index_path", ""))
            try:
                with open(realtime_config_path, "w", encoding="utf8") as j:
                    json.dump(data, j)
            except Exception:
                printt(traceback.format_exc())

        def set_values(self, values):
            if len(values["pth_path"].strip()) == 0:
                sg.popup(i18n("请选择pth文件"))
                return False
            if len(values["index_path"].strip()) == 0 and values["index_rate"] > 0:
                sg.popup(i18n("请选择index文件"))
                return False
            pattern = re.compile("[^\x00-\x7F]+")
            if pattern.findall(values["pth_path"]):
                sg.popup(i18n("pth文件路径不可包含中文"))
                return False
            if pattern.findall(values["index_path"]):
                sg.popup(i18n("index文件路径不可包含中文"))
                return False
            self.set_devices(values["sg_input_device"], values["sg_output_device"])
            # self.device_latency = values["device_latency"]
            self.gui_config.sg_hostapi = values["sg_hostapi"]
            self.gui_config.sg_wasapi_exclusive = values["sg_wasapi_exclusive"]
            self.gui_config.sg_input_device = values["sg_input_device"]
            self.gui_config.sg_output_device = values["sg_output_device"]
            self.gui_config.pth_path = values["pth_path"]
            self.gui_config.index_path = values["index_path"]
            self.gui_config.sr_type = ["sr_model", "sr_device"][
                [
                    values["sr_model"],
                    values["sr_device"],
                ].index(True)
            ]
            self.gui_config.threhold = values["threhold"]
            self.gui_config.pitch = values["pitch"]
            self.gui_config.formant = values["formant"]
            self.gui_config.block_time = values["block_time"]
            self.gui_config.crossfade_time = values["crossfade_length"]
            self.gui_config.extra_time = values["extra_time"]
            self.gui_config.I_noise_reduce = values["I_noise_reduce"]
            self.gui_config.O_noise_reduce = values["O_noise_reduce"]
            self.gui_config.rms_mix_rate = values["rms_mix_rate"]
            self.gui_config.index_rate = values["index_rate"]
            self.gui_config.f0method = ["pm", "rmvpe", "fcpe"][
                [values["pm"], values["rmvpe"], values["fcpe"]].index(True)
            ]
            return True

        def report_loaded_model(self):
            """Print + show which .pth is really in memory (with a weight fingerprint)."""
            path = self.gui_config.pth_path
            try:
                with torch.no_grad():
                    w = self.rvc.net_g.dec.conv_pre.weight.detach().float().cpu().numpy()
                fingerprint = hashlib.md5(w.tobytes()).hexdigest()[:8]
                speakers = int(self.rvc.net_g.emb_g.weight.shape[0])
            except Exception:
                fingerprint = "?"
                speakers = -1
            self.loaded_fingerprint = fingerprint
            printt(i18n("已加载模型：%s"), os.path.basename(path))
            printt(
                "    path=%s version=%s tgt_sr=%s speakers=%d fingerprint=%s",
                path,
                getattr(self.rvc, "version", "?"),
                getattr(self.rvc, "tgt_sr", "?"),
                speakers,
                fingerprint,
            )
            try:
                self.window.set_title(
                    "RVC - GUI  |  %s  [%s]" % (os.path.basename(path), fingerprint)
                )
            except Exception:
                pass

        def start_vc(self):
            torch.cuda.empty_cache()
            self.rvc = rvc_for_realtime.RVC(
                self.gui_config.pitch,
                self.gui_config.formant,
                self.gui_config.pth_path,
                self.gui_config.index_path,
                self.gui_config.index_rate,
                self.config,
                self.rvc if hasattr(self, "rvc") else None,
            )
            self.report_loaded_model()
            self.gui_config.samplerate = (
                self.rvc.tgt_sr
                if self.gui_config.sr_type == "sr_model"
                else self.get_device_samplerate()
            )
            self.gui_config.channels = self.get_device_channels()
            self.zc = self.gui_config.samplerate // 100
            self.block_frame = (
                int(
                    np.round(
                        self.gui_config.block_time
                        * self.gui_config.samplerate
                        / self.zc
                    )
                )
                * self.zc
            )
            self.block_frame_16k = 160 * self.block_frame // self.zc
            self.crossfade_frame = (
                int(
                    np.round(
                        self.gui_config.crossfade_time
                        * self.gui_config.samplerate
                        / self.zc
                    )
                )
                * self.zc
            )
            self.sola_buffer_frame = min(self.crossfade_frame, 4 * self.zc)
            self.sola_search_frame = self.zc
            self.extra_frame = (
                int(
                    np.round(
                        self.gui_config.extra_time
                        * self.gui_config.samplerate
                        / self.zc
                    )
                )
                * self.zc
            )
            self.input_wav = torch.zeros(
                self.extra_frame
                + self.crossfade_frame
                + self.sola_search_frame
                + self.block_frame,
                device=self.config.device,
                dtype=torch.float32,
            )
            self.input_wav_denoise = self.input_wav.clone()
            self.input_wav_res = torch.zeros(
                160 * self.input_wav.shape[0] // self.zc,
                device=self.config.device,
                dtype=torch.float32,
            )
            self.rms_buffer = np.zeros(4 * self.zc, dtype="float32")
            self.sola_buffer = torch.zeros(
                self.sola_buffer_frame, device=self.config.device, dtype=torch.float32
            )
            self.sola_den_kernel = torch.ones(
                1,
                1,
                self.sola_buffer_frame,
                device=self.config.device,
                dtype=torch.float32,
            )
            self.nr_buffer = self.sola_buffer.clone()
            self.output_buffer = self.input_wav.clone()
            self.skip_head = self.extra_frame // self.zc
            self.return_length = (
                self.block_frame + self.sola_buffer_frame + self.sola_search_frame
            ) // self.zc
            self.fade_in_window = (
                torch.sin(
                    0.5
                    * np.pi
                    * torch.linspace(
                        0.0,
                        1.0,
                        steps=self.sola_buffer_frame,
                        device=self.config.device,
                        dtype=torch.float32,
                    )
                )
                ** 2
            )
            self.fade_out_window = 1 - self.fade_in_window
            self.resampler = tat.Resample(
                orig_freq=self.gui_config.samplerate,
                new_freq=16000,
                dtype=torch.float32,
            ).to(self.config.device)
            if self.rvc.tgt_sr != self.gui_config.samplerate:
                self.resampler2 = tat.Resample(
                    orig_freq=self.rvc.tgt_sr,
                    new_freq=self.gui_config.samplerate,
                    dtype=torch.float32,
                ).to(self.config.device)
            else:
                self.resampler2 = None
            # Bundled torch.istft is not CUDA Graph-capturable, so TorchGate
            # stays eager while resampling and RVC inference still use graphs.
            self.tg = TorchGate(
                sr=self.gui_config.samplerate, n_fft=4 * self.zc, prop_decrease=0.9
            ).to(self.config.device)
            self.prewarm_cuda_graph()
            self.start_stream()

        def prewarm_cuda_graph(self):
            if not cuda_graph_enabled(self.config.device):
                return
            try:
                printt(i18n("正在预热CUDA Graph"))
                samples = self.input_wav_res.shape[0]
                phase = torch.arange(
                    samples, device=self.config.device, dtype=torch.float32
                )
                probe = 0.05 * torch.sin(2 * np.pi * 220.0 * phase / 16000.0)
                self.input_wav_res.copy_(probe)

                if self.gui_config.I_noise_reduce:
                    short = self.input_wav[
                        -self.sola_buffer_frame - self.block_frame :
                    ].unsqueeze(0)
                    self.tg(short, self.input_wav.unsqueeze(0))

                resample_input = self.input_wav[-self.block_frame - 2 * self.zc :]
                run_cuda_graph(
                    self.resampler,
                    "realtime-input-resample",
                    lambda audio: self.resampler(audio),
                    resample_input,
                )

                inferred = self.rvc.infer(
                    self.input_wav_res,
                    self.block_frame_16k,
                    self.skip_head,
                    self.return_length,
                    self.gui_config.f0method,
                )
                if self.resampler2 is not None:
                    inferred = run_cuda_graph(
                        self.resampler2,
                        "realtime-output-resample",
                        lambda audio: self.resampler2(audio),
                        inferred,
                    )
                if self.gui_config.O_noise_reduce:
                    self.tg(inferred.unsqueeze(0), self.output_buffer.unsqueeze(0))
                torch.cuda.synchronize(self.config.device)
                printt(i18n("CUDA Graph预热完成"))
            except Exception:
                printt(traceback.format_exc())
            finally:
                self.input_wav.zero_()
                self.input_wav_denoise.zero_()
                self.input_wav_res.zero_()
                self.output_buffer.zero_()
                self.sola_buffer.zero_()
                self.nr_buffer.zero_()
                self.rvc.cache_pitch.zero_()
                self.rvc.cache_pitchf.zero_()

        def restart_reason(self, event, values):
            """Label of a setting whose new value needs a rebuilt stream.

            Returns None while the control still matches the running stream,
            so clicking a slider without moving it does not stop the audio.
            """
            label = RESTART_REQUIRED.get(event)
            if not label:
                return None
            applied = getattr(self, "applied_settings", None)
            if not applied:
                return i18n(label)
            if event in ("sr_model", "sr_device"):
                wanted = "sr_model" if values.get("sr_model") else "sr_device"
                if wanted == applied.get("sr_type"):
                    return None
            elif event in applied:
                old, new = applied[event], values.get(event)
                if isinstance(old, bool) or isinstance(new, bool):
                    if bool(new) == bool(old):
                        return None
                elif isinstance(old, (int, float)) and isinstance(new, (int, float)):
                    if abs(float(new) - float(old)) < 1e-9:
                        return None
                elif new == old:
                    return None
            return i18n(label)

        def set_stream_state(self, running, reason=""):
            """Visible 运行中/已停止 indicator, naming the setting that stopped it."""
            try:
                if running:
                    self.window["stream_state"].update(
                        value=i18n("运行中"), text_color="#1e8449"
                    )
                elif reason:
                    self.window["stream_state"].update(
                        value=i18n("已停止：%s") % reason,
                        text_color="#c0392b",
                    )
                else:
                    self.window["stream_state"].update(
                        value=i18n("已停止"), text_color="#c0392b"
                    )
            except Exception:
                pass

        def start_stream(self):
            global flag_vc
            if self.stream is not None:
                # Leftover from a half-finished stop: close it instead of
                # silently replacing it below.
                self.stop_stream(announce=False)
            if not flag_vc:
                flag_vc = True
                if (
                    "WASAPI" in self.gui_config.sg_hostapi
                    and self.gui_config.sg_wasapi_exclusive
                ):
                    extra_settings = sd.WasapiSettings(exclusive=True)
                else:
                    extra_settings = None
                self.stream = sd.Stream(
                    callback=self.audio_callback,
                    blocksize=self.block_frame,
                    samplerate=self.gui_config.samplerate,
                    channels=self.gui_config.channels,
                    dtype="float32",
                    extra_settings=extra_settings,
                )
                self.stream.start()
                self.set_stream_state(True)

        def stop_stream(self, reason="", announce=True):
            global flag_vc
            was_running = flag_vc
            flag_vc = False
            stream, self.stream = self.stream, None
            if stream is not None:
                try:
                    stream.abort()
                    stream.close()
                except Exception:
                    printt(traceback.format_exc())
            if not was_running:
                return
            # Flush the last partial interval so a short session still
            # produces one line of numbers.
            self.report_perf(force=True)
            if announce:
                if reason:
                    printt(
                        i18n(
                            "已停止音频转换：%s 已更改，需要重建音频流，"
                            "请重新点击“开始音频转换”"
                        ),
                        reason,
                    )
                else:
                    printt(i18n("已停止音频转换"))
            self.set_stream_state(False, reason)

        def audio_callback(
            self, indata, outdata, frames, times, status
        ):
            """
            音频处理
            """
            global flag_vc
            start_time = time.perf_counter()
            indata = librosa.to_mono(indata.T)
            if self.gui_config.threhold > -60:
                indata = np.append(self.rms_buffer, indata)
                rms = librosa.feature.rms(
                    y=indata, frame_length=4 * self.zc, hop_length=self.zc
                )[:, 2:]
                self.rms_buffer[:] = indata[-4 * self.zc :]
                indata = indata[2 * self.zc - self.zc // 2 :]
                db_threhold = (
                    librosa.amplitude_to_db(rms, ref=1.0)[0] < self.gui_config.threhold
                )
                for i in range(db_threhold.shape[0]):
                    if db_threhold[i]:
                        indata[i * self.zc : (i + 1) * self.zc] = 0
                indata = indata[self.zc // 2 :]
            self.input_wav[: -self.block_frame] = self.input_wav[
                self.block_frame :
            ].clone()
            self.input_wav[-indata.shape[0] :] = torch.from_numpy(indata).to(
                self.config.device
            )
            self.input_wav_res[: -self.block_frame_16k] = self.input_wav_res[
                self.block_frame_16k :
            ].clone()
            # input noise reduction and resampling
            if self.gui_config.I_noise_reduce:
                self.input_wav_denoise[: -self.block_frame] = self.input_wav_denoise[
                    self.block_frame :
                ].clone()
                input_wav = self.input_wav[-self.sola_buffer_frame - self.block_frame :]
                input_wav = self.tg(
                    input_wav.unsqueeze(0), self.input_wav.unsqueeze(0)
                ).squeeze(0)
                input_wav[: self.sola_buffer_frame] *= self.fade_in_window
                input_wav[: self.sola_buffer_frame] += (
                    self.nr_buffer * self.fade_out_window
                )
                self.input_wav_denoise[-self.block_frame :] = input_wav[
                    : self.block_frame
                ]
                self.nr_buffer[:] = input_wav[self.block_frame :]
                resample_input = self.input_wav_denoise[
                    -self.block_frame - 2 * self.zc :
                ]
                self.input_wav_res[-self.block_frame_16k - 160 :] = run_cuda_graph(
                    self.resampler,
                    "realtime-input-resample",
                    lambda audio: self.resampler(audio),
                    resample_input,
                )[160:]
            else:
                resample_input = self.input_wav[-indata.shape[0] - 2 * self.zc :]
                self.input_wav_res[-160 * (indata.shape[0] // self.zc + 1) :] = run_cuda_graph(
                    self.resampler,
                    "realtime-input-resample",
                    lambda audio: self.resampler(audio),
                    resample_input,
                )[160:]
            # infer
            if self.function == "vc":
                infer_wav = self.rvc.infer(
                    self.input_wav_res,
                    self.block_frame_16k,
                    self.skip_head,
                    self.return_length,
                    self.gui_config.f0method,
                )
                if self.resampler2 is not None:
                    infer_wav = run_cuda_graph(
                        self.resampler2,
                        "realtime-output-resample",
                        lambda audio: self.resampler2(audio),
                        infer_wav,
                    )
            elif self.gui_config.I_noise_reduce:
                infer_wav = self.input_wav_denoise[self.extra_frame :].clone()
            else:
                infer_wav = self.input_wav[self.extra_frame :].clone()
            # output noise reduction
            if self.gui_config.O_noise_reduce and self.function == "vc":
                self.output_buffer[: -self.block_frame] = self.output_buffer[
                    self.block_frame :
                ].clone()
                self.output_buffer[-self.block_frame :] = infer_wav[-self.block_frame :]
                infer_wav = self.tg(
                    infer_wav.unsqueeze(0), self.output_buffer.unsqueeze(0)
                ).squeeze(0)
            # volume envelop mixing
            if self.gui_config.rms_mix_rate < 1 and self.function == "vc":
                if self.gui_config.I_noise_reduce:
                    input_wav = self.input_wav_denoise[self.extra_frame :]
                else:
                    input_wav = self.input_wav[self.extra_frame :]
                rms1 = librosa.feature.rms(
                    y=input_wav[: infer_wav.shape[0]].cpu().numpy(),
                    frame_length=4 * self.zc,
                    hop_length=self.zc,
                )
                rms1 = torch.from_numpy(rms1).to(self.config.device)
                rms1 = F.interpolate(
                    rms1.unsqueeze(0),
                    size=infer_wav.shape[0] + 1,
                    mode="linear",
                    align_corners=True,
                )[0, 0, :-1]
                rms2 = librosa.feature.rms(
                    y=infer_wav[:].cpu().numpy(),
                    frame_length=4 * self.zc,
                    hop_length=self.zc,
                )
                rms2 = torch.from_numpy(rms2).to(self.config.device)
                rms2 = F.interpolate(
                    rms2.unsqueeze(0),
                    size=infer_wav.shape[0] + 1,
                    mode="linear",
                    align_corners=True,
                )[0, 0, :-1]
                rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-3)
                infer_wav *= torch.pow(
                    rms1 / rms2, 1.0 - self.gui_config.rms_mix_rate
                )
            # SOLA algorithm from https://github.com/yxlllc/DDSP-SVC
            conv_input = infer_wav[
                None, None, : self.sola_buffer_frame + self.sola_search_frame
            ]
            cor_nom = F.conv1d(conv_input, self.sola_buffer[None, None, :])
            cor_den = torch.sqrt(
                F.conv1d(
                    conv_input**2,
                    self.sola_den_kernel,
                )
                + 1e-8
            )
            if sys.platform == "darwin":
                _, sola_offset = torch.max(cor_nom[0, 0] / cor_den[0, 0])
                sola_offset = sola_offset.item()
            else:
                sola_offset = torch.argmax(cor_nom[0, 0] / cor_den[0, 0])
            sola_offset_value = int(sola_offset)
            if VERBOSE:
                printt(i18n("SOLA偏移：%d"), sola_offset_value)
            infer_wav = infer_wav[sola_offset:]
            infer_wav[: self.sola_buffer_frame] *= self.fade_in_window
            infer_wav[: self.sola_buffer_frame] += (
                self.sola_buffer * self.fade_out_window
            )
            self.sola_buffer[:] = infer_wav[
                self.block_frame : self.block_frame + self.sola_buffer_frame
            ]
            outdata[:] = (
                infer_wav[: self.block_frame]
                .repeat(self.gui_config.channels, 1)
                .t()
                .cpu()
                .numpy()
            )
            total_time = time.perf_counter() - start_time
            # Bookkeeping only: no console or Tk access from the audio
            # thread, both are reported by report_perf() from the UI loop.
            self.perf_times.append(total_time)
            self.perf_sola.append(sola_offset_value)
            self.perf_blocks += 1
            if total_time > self.gui_config.block_time:
                self.perf_slow += 1
            if VERBOSE:
                printt(i18n("推理耗时：%.3f秒"), total_time)

        def update_devices(self, hostapi_name=None):
            """获取设备列表

            PortAudio is terminated and re-initialised here, so callers must
            stop the running stream first (see stop_stream).
            """
            sd._terminate()
            sd._initialize()
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
            for hostapi in hostapis:
                for device_idx in hostapi["devices"]:
                    devices[device_idx]["hostapi_name"] = hostapi["name"]
            self.hostapis = [hostapi["name"] for hostapi in hostapis]
            if hostapi_name not in self.hostapis:
                hostapi_name = self.hostapis[0]
            self.input_devices = [
                d["name"]
                for d in devices
                if d["max_input_channels"] > 0 and d["hostapi_name"] == hostapi_name
            ]
            self.output_devices = [
                d["name"]
                for d in devices
                if d["max_output_channels"] > 0 and d["hostapi_name"] == hostapi_name
            ]
            self.input_devices_indices = [
                d["index"] if "index" in d else d["name"]
                for d in devices
                if d["max_input_channels"] > 0 and d["hostapi_name"] == hostapi_name
            ]
            self.output_devices_indices = [
                d["index"] if "index" in d else d["name"]
                for d in devices
                if d["max_output_channels"] > 0 and d["hostapi_name"] == hostapi_name
            ]

        def set_devices(self, input_device, output_device):
            """设置输出设备"""
            sd.default.device[0] = self.input_devices_indices[
                self.input_devices.index(input_device)
            ]
            sd.default.device[1] = self.output_devices_indices[
                self.output_devices.index(output_device)
            ]
            printt(i18n("输入设备：%s:%s"), str(sd.default.device[0]), input_device)
            printt(i18n("输出设备：%s:%s"), str(sd.default.device[1]), output_device)

        def get_device_samplerate(self):
            return int(
                sd.query_devices(device=sd.default.device[0])["default_samplerate"]
            )

        def get_device_channels(self):
            max_input_channels = sd.query_devices(device=sd.default.device[0])[
                "max_input_channels"
            ]
            max_output_channels = sd.query_devices(device=sd.default.device[1])[
                "max_output_channels"
            ]
            return min(max_input_channels, max_output_channels, 2)

    gui = GUI()
