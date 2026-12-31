"""
MLP 手寫數字辨識 - webcam 介面版 v1.0
日期：2026-12-27

功能：用訓練好的 mnist_mlp_model.keras 即時辨識綠框內的手寫數字
來源：辨識邏輯與門檻照抄 scripts/webcam_digit_recognition.py；另外改了兩處：
      藍框只接受接近矩形的字卡；固定標準沒通過時，再依現場光線判斷一次（measure_by_light）
視窗左邊：即時畫面（只有綠框與卡片藍框），下方是結果、狀態與 Capture（拍照）、Pause（暫停）、Quit（結束）
視窗右邊：C270 相機設定 10 列，平常收起來，按標題列的三角才滑出來；白平衡、曝光另有 Auto（自動）
離開方式：Quit 按鈕、Q 鍵、ESC 鍵、視窗右上角 X
執行位置：Windows，使用 MLP 專案 venv 的 python.exe；正式專案只讀取模型，不寫入
"""

import base64
import ctypes
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

# Keras 快取指向 D 槽，必須在 import keras 之前設定
os.environ["KERAS_HOME"] = r"D:\Apps\ClaudeCodeData\.keras"

import cv2
import keras
import numpy as np

logger = logging.getLogger("webcam_digit_ui")

# ============================================================================
# 路徑設定
# ============================================================================

WORK_DIR = Path(__file__).absolute().parent         # 本程式所在的暫存區，照片與 log 都放這裡
PHOTO_DIR = WORK_DIR / "webcam_digit_photos"
LOG_DIR = WORK_DIR / "webcam_digit_logs"
MODEL_PATH = Path(r"D:\Dev\AI_Projects\MLP\models\mnist_mlp_model.keras")   # 只讀取

# ============================================================================
# 相機設定（羅技 C270）
# ============================================================================

CAM_HW_ID = "vid_046d&pid_0825"     # 用裝置代號找 C270，不會開到另一支鏡頭
FRAME_W = 640                       # C270 最高幀率 30fps 的解析度，ROI 座標以此為準
FRAME_H = 480
FIND_TIMEOUT_SEC = 20.0             # 最多等幾秒找 C270
MAX_READ_FAIL = 30                  # 連續讀取失敗幾次就重新連線
READ_FAIL_WAIT_SEC = 0.03           # 讀取失敗後隔幾秒再讀
STALE_SEC = 3.0                     # 超過幾秒沒有新畫面，視窗顯示提醒
RETRY_WAIT_SEC = 2.0                # 斷線後隔幾秒再連

# ============================================================================
# 辨識設定（除了綠框大小，數值與正式程式相同）
# ============================================================================

ROI_BOX = 300                                       # 畫面上綠框的邊長，鏡頭離字卡越近要越大，最大 300
ROI_SIZE = 200                                      # 辨識用的邊長，綠框內的畫面先縮成這個大小
ROI_X1 = (FRAME_W - ROI_BOX) // 2                   # 水平置中
ROI_Y1 = (FRAME_H - ROI_BOX) // 2 - 40              # 垂直置中後上移 40
ROI_X2 = ROI_X1 + ROI_BOX
ROI_Y2 = ROI_Y1 + ROI_BOX

CARD_MIN_RATIO = 0.03               # 白色比例低於此值：沒有紙卡
CARD_FULL_RATIO = 0.05              # 白色比例達到此值：紙卡足夠
KHAKI_MAX_RATIO = 0.20              # 卡其色比例超過此值：封鎖辨識
CARD_READY_STREAK = 8               # 條件要連續通過幾張畫面才開始辨識
DIGIT_DARK_MIN_RATIO = 0.012        # 深色比例達到此值：有筆跡
DIGIT_MIN_AREA = 150                # 輪廓面積低於此值視為雜訊
DIST_TOO_FAR_RATIO = 0.40           # 數字最長邊低於 40%：太遠
DIST_TOO_CLOSE_RATIO = 0.85         # 數字最長邊高於 85%：太近
DIGIT_MAX_BB_AREA_RATIO = 0.70      # 外接矩形面積超過此比例視為陰影污染
FRAME_ARTIFACT_MAX_BB_RATIO = 0.90  # 外接矩形面積超過此比例視為邊框偽輪廓
BORDER_CLEAR_PX = 14                # 二值化後清除 ROI 最外圈的寬度
CONFIDENT = 0.80                    # 信心度達到此值顯示綠色，否則黃色

LIGHT_MARGIN = 32                   # 現場光線判斷：綠框往外多看幾個像素（縮小後的大小，等於畫面上 48）
LIGHT_GAP = 20                      # 緊鄰綠框的這個寬度不當作周圍，字卡通常會超出綠框一點（等於畫面上 30）
LIGHT_COLOR_DIFF = 0.15             # 偏黃程度比周圍低這麼多，才算白色字卡
LIGHT_INK_RATIO = 0.50              # 亮度低於旁邊紙面的一半，才算筆跡

# ============================================================================
# 視窗設定（顏色都是 BGR）
# ============================================================================

LIVE_WIN = "MLP Digit Recognition"
WIN_FLAGS = cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL       # 可拖曳邊緣調整大小
VIEW_SCALE = 1.5                                    # 只影響顯示，辨識仍用 640x480 原始畫面
VIEW_WIDTH = round(FRAME_W * VIEW_SCALE)            # 960
VIEW_HEIGHT = round(FRAME_H * VIEW_SCALE)           # 720
BAR_HEIGHT = 160                                    # 畫面下方放結果、狀態、判斷數值與按鈕的高度
BUTTONS = {                                         # 按鈕位置：(左, 上, 右, 下)
    "capture": (20, VIEW_HEIGHT + 102, 170, VIEW_HEIGHT + 148),
    "pause": (190, VIEW_HEIGHT + 102, 340, VIEW_HEIGHT + 148),
    "quit": (360, VIEW_HEIGHT + 102, 510, VIEW_HEIGHT + 148),
}
VALUE_TOP = VIEW_HEIGHT + 48                        # 判斷數值那一列的上緣
VALUE_LEFTS = (20, 253, 487, 720)                   # 四個數值方框的左緣
VALUE_WIDTH, VALUE_HEIGHT = 220, 42                 # 數值方框的大小

SETTINGS_WIDTH = 700                # 右邊相機設定的寬度
ROW_TOP = 56                        # 相機設定第一列的起點，上方留給標題
ROW_HEIGHT = 80                     # 相機設定每一列的高度
ROW_SPLIT = 38                      # 每一列的上半部是文字與 Auto，從這裡以下是滑桿或選項按鈕
TRACK_X1, TRACK_X2 = 24, 676        # 滑桿的左右兩端
ITEM_VALUE_X, DEFAULT_X = 275, 405  # 目前值與預設值的位置
AUTO_X = 585                        # Auto 方格的位置
CHOICE_WIDTH = 210                  # 選項按鈕的寬度
SLIDE_SEC = 0.25                    # 相機設定滑出或收回的時間
WIN_BORDER_W, WIN_BORDER_H = 16, 40     # 視窗外框與標題列佔用的大小，螢幕放不下時縮小用

FONT = cv2.FONT_HERSHEY_SIMPLEX
BACK_COLOR = (46, 39, 34)
TEXT_COLOR = (237, 234, 232)
GRAY_COLOR = (140, 130, 120)
LIGHT_GRAY_COLOR = (208, 200, 192)
TRACK_COLOR = (255, 163, 77)
OK_COLOR = (140, 220, 111)
WARN_COLOR = (0, 255, 255)
ALIGN_COLOR = (0, 165, 255)
BAD_COLOR = (128, 128, 255)
BAD_BACK_COLOR = (30, 30, 139)
ROI_COLOR = (0, 255, 0)
CARD_COLOR = (255, 0, 0)

WAIT_KEY_MS = 15                    # 視窗每次等待滑鼠與鍵盤的時間
EXIT_KEYS = (27, ord("q"), ord("Q"))
REDRAW_SEC = 0.1                    # 沒有新畫面時，每隔幾秒更新一次文字
SEND_SEC = 0.08                     # 拖曳滑桿時，每隔幾秒送一次給相機
LOCAL_SEC = 0.9                     # 調整後先顯示用戶設定的值幾秒，再改看相機回報的值
MSG_SHOW_SEC = 2.0                  # 拍照結果顯示幾秒後消失
REPORT_SEC = 10.0                   # 每隔幾秒把辨識狀況寫進 log

CONTROL_LABELS = {                  # C270 可調項目，依照視窗顯示順序
    "Brightness": "Brightness",     # 亮度
    "Contrast": "Contrast",         # 對比
    "Saturation": "Saturation",     # 飽和度
    "Sharpness": "Sharpness",       # 銳利度
    "Gain": "Gain",                 # 增益
    "WhiteBalance": "White Balance",    # 白平衡色溫＋自動
    "Exposure": "Exposure",         # 曝光時間＋自動
    "LowLight": "Low Light FPS",    # 自動曝光降幀
    "Backlight": "Backlight",       # 背光補償
    "PowerLine": "Power Line",      # 電源頻率
}
CHOICES = {                         # 用選項按鈕調整的項目；第幾個選項就是送出的數值
    "LowLight": ("Off", "On"),
    "Backlight": ("Off", "On"),
    "PowerLine": ("Off", "50 Hz", "60 Hz"),
}

# 在 Windows 端調整相機：先回報 C270 是第幾支鏡頭；收到 OPEN 後列出每一項的範圍；
# 之後每收到一行「名稱 數值 模式」就調整一次。模式：1 = 自動，2 = 手動
CONTROL_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

[ComImport, Guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IDeviceEnum {
    [PreserveSig] int CreateClassEnumerator(ref Guid category, out IEnumMoniker list, int flags);
}
[ComImport, Guid("C6E13370-30AC-11d0-A18C-00A0C9118956"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface ILensControl {
    [PreserveSig] int GetRange(int id, out int min, out int max, out int step, out int def, out int modes);
    [PreserveSig] int Set(int id, int value, int mode);
    [PreserveSig] int Get(int id, out int value, out int mode);
}
[ComImport, Guid("C6E13360-30AC-11d0-A18C-00A0C9118956"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
public interface IImageControl {
    [PreserveSig] int GetRange(int id, out int min, out int max, out int step, out int def, out int modes);
    [PreserveSig] int Set(int id, int value, int mode);
    [PreserveSig] int Get(int id, out int value, out int mode);
}
public static class CameraPanel {
    [DllImport("ole32.dll")] static extern int CreateBindCtx(int reserved, out IBindCtx ctx);
    static IMoniker found;
    static ILensControl lens;
    static IImageControl image;
    static readonly Dictionary<string, int> LensIds = new Dictionary<string, int> {
        {"Exposure", 4}, {"LowLight", 19}
    };
    static readonly Dictionary<string, int> ImageIds = new Dictionary<string, int> {
        {"Brightness", 0}, {"Contrast", 1}, {"Saturation", 3}, {"Sharpness", 4},
        {"WhiteBalance", 7}, {"Backlight", 8}, {"Gain", 9}, {"PowerLine", 13}
    };
    public static void Find(string hardwareId) {
        var type = Type.GetTypeFromCLSID(new Guid("62BE5D10-60EB-11d0-BD3B-00A0C911CE86"));
        var devices = (IDeviceEnum)Activator.CreateInstance(type);
        var category = new Guid("860BB310-5D01-11d0-BD3B-00A0C911CE86");
        IEnumMoniker list;
        if (devices.CreateClassEnumerator(ref category, out list, 0) != 0) { Console.WriteLine("FATAL no-camera"); return; }
        var item = new IMoniker[1];
        for (int index = 0; list.Next(1, item, IntPtr.Zero) == 0; index++) {
            IBindCtx ctx; string path;
            CreateBindCtx(0, out ctx);
            item[0].GetDisplayName(ctx, null, out path);
            if (path.ToLowerInvariant().IndexOf(hardwareId) < 0) continue;
            found = item[0];
            Console.WriteLine("INDEX " + index);
            return;
        }
        Console.WriteLine("FATAL no-camera");
    }
    public static void Bind() {
        object filter;
        var filterId = new Guid("56a86895-0ad4-11ce-b03a-0020af0ba770");
        found.BindToObject(null, null, ref filterId, out filter);
        lens = filter as ILensControl;
        image = filter as IImageControl;
        foreach (var p in ImageIds) Describe(p.Key, p.Value, false);
        foreach (var p in LensIds) Describe(p.Key, p.Value, true);
        Console.WriteLine("READY");
    }
    // 相機偶爾會回報「找不到項目」，隔一下再問就正常，所以失敗時重試
    static int Retry(Func<int> call) {
        int hr = call();
        for (int i = 0; i < 5 && hr != 0; i++) { System.Threading.Thread.Sleep(150); hr = call(); }
        return hr;
    }
    static void Describe(string name, int id, bool isLens) {
        int min = 0, max = 0, step = 0, def = 0, modes = 0, value, mode;
        if (isLens ? lens == null : image == null) { Console.WriteLine("NONE " + name + " no-interface"); return; }
        int hr = Retry(() => isLens ? lens.GetRange(id, out min, out max, out step, out def, out modes)
                                    : image.GetRange(id, out min, out max, out step, out def, out modes));
        if (hr != 0) { Console.WriteLine("NONE " + name + " 0x" + hr.ToString("X8")); return; }
        hr = isLens ? lens.Get(id, out value, out mode) : image.Get(id, out value, out mode);
        if (hr != 0) { value = def; mode = 2; }
        Console.WriteLine(string.Join(" ", "RANGE", name, min, max, step, def, modes, value, mode));
    }
    public static void Apply(string line) {
        var parts = line.Trim().Split(' ');
        if (parts.Length != 3) return;
        string name = parts[0];
        int wanted = int.Parse(parts[1]), wantedMode = int.Parse(parts[2]), value, mode;
        bool isLens = LensIds.ContainsKey(name);
        int id = isLens ? LensIds[name] : ImageIds[name];
        int hr = Retry(() => isLens ? lens.Set(id, wanted, wantedMode) : image.Set(id, wanted, wantedMode));
        if (hr != 0) { Console.WriteLine("ERROR " + name + " 0x" + hr.ToString("X8")); return; }
        hr = isLens ? lens.Get(id, out value, out mode) : image.Get(id, out value, out mode);
        if (hr != 0) { value = wanted; mode = wantedMode; }
        Console.WriteLine("VALUE " + name + " " + value + " " + mode);
    }
}
'@
[CameraPanel]::Find('__HW_ID__')
while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ($line.Trim() -eq 'OPEN') { [CameraPanel]::Bind() } else { [CameraPanel]::Apply($line) }
}
"""


# ============================================================================
# 共用狀態：相機執行緒與視窗透過這裡交換畫面與狀態
# ============================================================================

class LiveState:
    """保存最新畫面、辨識結果與視窗狀態；讀寫都要先取得 lock。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.failed = False                 # 程式因錯誤而結束

        self.connected = False
        self.offline_text = "Connecting..."     # 還沒連線時顯示的文字
        self.frame_time = 0.0               # 最後一次收到畫面的時間

        self.view = None                    # 已放大並畫框、給視窗顯示的畫面
        self.view_seq = 0
        self.result = None                  # 與 view 同一張畫面的辨識結果
        self.paused = False
        self.frame_times = deque(maxlen=60)

        self.message = ""
        self.message_ok = True
        self.message_until = 0.0
        self.photo_count = 0

    def request_stop(self, failed=False):
        """通知所有執行緒結束。"""
        with self.lock:
            self.failed = self.failed or failed
        self.stop.set()

    def set_offline(self, text):
        """標示目前沒有連線，並設定視窗上的提醒文字。"""
        with self.lock:
            self.connected, self.offline_text = False, text

    def show_message(self, text, ok):
        """在視窗下方顯示一段英文訊息，MSG_SHOW_SEC 秒後消失。"""
        with self.lock:
            self.message, self.message_ok = text, ok
            self.message_until = time.monotonic() + MSG_SHOW_SEC

    def fps(self, now):
        """最近 2 秒的每秒辨識張數；呼叫前要先取得 lock。"""
        recent = [t for t in self.frame_times if now - t <= 2.0]
        if len(recent) < 2 or recent[-1] == recent[0]:
            return 0.0
        return (len(recent) - 1) / (recent[-1] - recent[0])

    def status(self, now):
        """回傳 (視窗上的狀態文字, 是否正常)；呼叫前要先取得 lock。"""
        if not self.connected:
            return self.offline_text, False
        if now - self.frame_time > STALE_SEC:
            return "No new frames", False
        return ("Connected (paused)" if self.paused else "Connected"), True

    def snapshot(self):
        """整理給視窗使用的資料。"""
        with self.lock:
            now = time.monotonic()
            status, status_ok = self.status(now)
            return {
                "view": self.view,
                "view_seq": self.view_seq,
                "result": self.result,
                "status": status,
                "status_ok": status_ok,
                "fps": self.fps(now),
                "paused": self.paused,
                "message": self.message if now < self.message_until else "",
                "message_ok": self.message_ok,
                "photo_count": self.photo_count,
            }


# ============================================================================
# 相機調整：透過 Pwsh7 找出 C270 並控制亮度、曝光等項目
# ============================================================================

class CameraControls:
    """在背景開一個 Pwsh7，負責找出 C270、讀取與調整相機項目。"""

    def __init__(self, state, pwsh_exe):
        self.state = state
        self.pwsh_exe = pwsh_exe
        self.lock = threading.Lock()
        self.proc = None
        self.index = None                   # C270 是第幾支鏡頭
        self.found = threading.Event()      # 已經知道有沒有找到 C270
        self.items = {}

    def start(self):
        """啟動（或重新啟動）相機調整程式。"""
        self.close()
        script = CONTROL_SCRIPT.replace("__HW_ID__", CAM_HW_ID)
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        proc = subprocess.Popen([self.pwsh_exe, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        found = threading.Event()
        with self.lock:
            self.proc, self.index, self.found, self.items = proc, None, found, {}
        threading.Thread(target=self._read_replies, args=(proc, found), daemon=True).start()

    def _read_replies(self, proc, found):
        """接收 Pwsh7 回報的鏡頭編號、範圍、目前值與錯誤。"""
        for line in proc.stdout:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "INDEX" and len(parts) == 2:
                with self.lock:
                    self.index = int(parts[1])
                found.set()
            elif parts[0] == "RANGE" and len(parts) == 9 and parts[1] in CONTROL_LABELS:
                low, high, step, default, modes, value, mode = map(int, parts[2:])
                with self.lock:
                    self.items[parts[1]] = {
                        "name": parts[1], "min": low, "max": high, "step": max(step, 1), "default": default,
                        "can_auto": bool(modes & 1), "value": value, "auto": bool(mode & 1),
                    }
                logger.info("[相機調整] %s：範圍 %d～%d，間隔 %d，預設 %d，目前 %d（%s）", CONTROL_LABELS[parts[1]],
                            low, high, step, default, value, "自動" if mode & 1 else "手動")
            elif parts[0] == "VALUE" and len(parts) == 4 and parts[1] in self.items:
                with self.lock:
                    self.items[parts[1]].update(value=int(parts[2]), auto=bool(int(parts[3]) & 1))
                logger.info("[相機調整] %s = %s（%s）", CONTROL_LABELS[parts[1]], parts[2],
                            "自動" if int(parts[3]) & 1 else "手動")
            elif parts[0] == "NONE" and len(parts) == 3:
                logger.warning("[相機調整] %s 在 Windows 讀不到（%s），視窗顯示 -",
                               CONTROL_LABELS.get(parts[1], parts[1]), parts[2])
            elif parts[0] == "ERROR" and len(parts) == 3:
                label = CONTROL_LABELS.get(parts[1], parts[1])
                logger.warning("[相機調整] %s 調整失敗（%s）", label, parts[2])
                self.state.show_message(f"{label} failed", ok=False)
            elif parts[0] == "READY":
                logger.info("[相機調整] 可以調整 %d 項", len(self.items))
            elif parts[0] == "FATAL":
                logger.error("[相機] 找不到 C270（%s）", CAM_HW_ID)
                found.set()
            else:
                logger.warning("[相機調整] %s", line.strip())
        found.set()                         # Pwsh7 已結束，不用再等

    def wait_index(self):
        """等 Pwsh7 找出 C270；回傳鏡頭編號，找不到回傳 None。"""
        deadline = time.monotonic() + FIND_TIMEOUT_SEC
        while not self.found.wait(0.2):
            if self.state.stop.is_set():
                return None
            if time.monotonic() > deadline:
                logger.error("[相機] 等待 %.0f 秒仍沒有找到 C270", FIND_TIMEOUT_SEC)
                return None
        with self.lock:
            return self.index

    def _write(self, text):
        """送一行文字給 Pwsh7；呼叫前要先取得 lock。"""
        if self.proc is None or self.proc.poll() is not None:
            return False
        try:
            self.proc.stdin.write(text + "\n")
            self.proc.stdin.flush()
        except OSError:
            return False
        return True

    def open(self):
        """相機開始送畫面後，要求 Pwsh7 列出所有可調整項目。"""
        with self.lock:
            sent = self._write("OPEN")
        if not sent:
            logger.warning("[相機調整] 調整程式沒有在執行，無法調整相機")

    def snapshot(self):
        """依照顯示順序回傳所有可調整項目。"""
        with self.lock:
            return [dict(self.items[name]) for name in CONTROL_LABELS if name in self.items]

    def set(self, name, value, auto):
        """
        調整一個項目；數值會限制在相機回報的範圍內。

        回傳：
            True = 已送出，False = 沒有這個項目或調整程式沒有在執行
        """
        with self.lock:
            item = self.items.get(name)
            if item is None:
                return False
            value = min(max(value, item["min"]), item["max"])
            return self._write(f"{name} {value} {1 if auto and item['can_auto'] else 2}")

    def close(self):
        """結束 Pwsh7。"""
        with self.lock:
            proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.stdin.close()              # 輸入關閉後，Pwsh7 會自己結束
        except OSError:
            pass
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            proc.kill()


# ============================================================================
# 辨識：與正式程式相同的步驟
# ============================================================================

def sort_quad_corners(pts):
    """將四個角點排列為 [左上, 右上, 右下, 左下]。"""
    pts = pts.astype(np.float32)
    sorted_by_y = pts[np.argsort(pts[:, 1])]
    top_two = sorted_by_y[:2]
    bottom_two = sorted_by_y[2:]
    top_left, top_right = top_two[np.argsort(top_two[:, 0])]
    bottom_left, bottom_right = bottom_two[np.argsort(bottom_two[:, 0])]
    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def detect_card_quad(frame, min_area_ratio=0.02):
    """在完整影像中找白色紙卡的四個角點；找不到回傳 None，改用固定綠框。"""
    try:
        min_area = frame.shape[0] * frame.shape[1] * min_area_ratio
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, (0, 0, 150), (180, 50, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(contour) < min_area:
                break
            approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            _, (w, h), _ = cv2.minAreaRect(contour)     # 字卡接近矩形，紙板亮處不是
            is_card = cv2.contourArea(contour) >= 0.85 * w * h and max(w, h) <= 1.4 * min(w, h)
            if len(approx) == 4 and is_card:
                return sort_quad_corners(approx.reshape(4, 2))
        return None
    except Exception:
        logger.exception("[辨識] 尋找紙卡時發生例外，本張改用固定綠框")
        return None


def white_balance_white_patch(roi_bgr, bright_percentile=80, bright_floor=120, min_pixels=200):
    """以最亮的白區為基準校正色偏，只供紙卡判斷使用；無法校正時原樣回傳。"""
    try:
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        thresh = max(np.percentile(gray, bright_percentile), bright_floor)
        bright_mask = gray >= thresh
        if np.count_nonzero(bright_mask) < min_pixels:
            return roi_bgr
        b_mean = roi_bgr[:, :, 0][bright_mask].mean()
        g_mean = roi_bgr[:, :, 1][bright_mask].mean()
        r_mean = roi_bgr[:, :, 2][bright_mask].mean()
        if b_mean <= 0 or g_mean <= 0 or r_mean <= 0:
            return roi_bgr
        target = max(b_mean, g_mean, r_mean)
        balanced = roi_bgr.astype(np.float32)
        balanced[:, :, 0] *= target / b_mean
        balanced[:, :, 1] *= target / g_mean
        balanced[:, :, 2] *= target / r_mean
        return np.clip(balanced, 0, 255).astype(np.uint8)
    except Exception:
        logger.exception("[辨識] 白平衡校正發生例外，本張使用原始影像")
        return roi_bgr


def mask_ratio(hsv, low, high):
    """符合 HSV 範圍的像素佔全部的比例。"""
    mask = cv2.inRange(hsv, low, high)
    return np.sum(mask > 0) / mask.size


def crop_box(frame, margin=0):
    """裁切綠框，縮成辨識用的大小；margin 是縮小後要往外多留的像素。"""
    extra = margin * ROI_BOX // ROI_SIZE                # 換算成畫面上的像素
    region = frame[ROI_Y1 - extra:ROI_Y2 + extra, ROI_X1 - extra:ROI_X2 + extra]
    side = ROI_SIZE + margin * 2
    return cv2.resize(region, (side, side), interpolation=cv2.INTER_AREA)


def measure_by_light(frame):
    """
    依現場光線量綠框內的白色、卡其色、深色比例；以綠框周圍的紙板為標準，不用固定顏色。

    同樣的光線下，白色字卡一定比紙板不黃，有陰影時也一樣。沒有字卡時框內與周圍相同，白色會接近 0。
    """
    region = crop_box(frame, LIGHT_MARGIN)
    inside = slice(LIGHT_MARGIN, LIGHT_MARGIN + ROI_SIZE)
    blurred = cv2.GaussianBlur(region, (5, 5), 0).astype(np.float32) + 1.0
    yellow = np.log(blurred[:, :, 2] / blurred[:, :, 0])        # 偏黃程度：紅色與藍色的比，不受明暗影響
    around = np.ones(yellow.shape, dtype=bool)
    around[LIGHT_MARGIN - LIGHT_GAP:LIGHT_GAP - LIGHT_MARGIN, LIGHT_MARGIN - LIGHT_GAP:LIGHT_GAP - LIGHT_MARGIN] = False
    is_card = yellow[inside, inside] < np.median(yellow[around]) - LIGHT_COLOR_DIFF

    gray = cv2.cvtColor(region[inside, inside], cv2.COLOR_BGR2GRAY)
    paper = cv2.dilate(cv2.medianBlur(gray, 5), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((gray < LIGHT_INK_RATIO * paper).astype(np.uint8))
    is_digit = np.zeros(count, dtype=bool)
    for i in range(1, count):               # 碰到框邊的深色是字卡外的紙板或陰影，不算筆跡
        x, y, w, h = stats[i, :4]
        is_digit[i] = x > 0 and y > 0 and x + w < ROI_SIZE and y + h < ROI_SIZE
    ink = is_digit[labels]
    white = float(np.mean(is_card | ink))
    return white, 1.0 - white, float(np.mean(ink))


def binarize_roi(roi_color):
    """把彩色 ROI 轉成黑底白字：背景正規化 → 自適應二值化 → 清除外圈 → 膨脹。"""
    roi_gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    pad = bg_kernel.shape[0] // 2
    padded = cv2.copyMakeBorder(roi_gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    background = cv2.dilate(padded, bg_kernel)[pad:pad + roi_gray.shape[0], pad:pad + roi_gray.shape[1]]
    normalized = cv2.divide(roi_gray, background, scale=255)
    binary = cv2.adaptiveThreshold(normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 5)
    binary[:BORDER_CLEAR_PX, :] = 0
    binary[-BORDER_CLEAR_PX:, :] = 0
    binary[:, :BORDER_CLEAR_PX] = 0
    binary[:, -BORDER_CLEAR_PX:] = 0
    return cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)


def pad_to_square(image):
    """短邊兩側補黑色，變成正方形。"""
    h, w = image.shape
    if h > w:
        left = (h - w) // 2
        return cv2.copyMakeBorder(image, 0, 0, left, h - w - left, cv2.BORDER_CONSTANT, value=0)
    if w > h:
        top = (w - h) // 2
        return cv2.copyMakeBorder(image, top, w - h - top, 0, 0, cv2.BORDER_CONSTANT, value=0)
    return image


class DigitRecognizer:
    """辨識一張畫面；紙卡連續通過的張數會保留到下一張。"""

    def __init__(self, model):
        self.model = model
        self.card_ready_streak = 0

    def run(self, frame):
        """
        辨識一張 640x480 的畫面，不會改動傳入的影像。

        回傳：
            字典：mode、card_quad、card_state、digit_present、digit、confidence、
            white、khaki、dark、by_light、streak、distance、edge_ratio
        """
        card_quad = detect_card_quad(frame)
        if card_quad is not None:           # 找到紙卡：拉正成 200x200
            mode, edge = "warp", ROI_SIZE - 1
            target = np.array([[0, 0], [edge, 0], [edge, edge], [0, edge]], dtype=np.float32)
            matrix = cv2.getPerspectiveTransform(card_quad, target)
            roi_color = cv2.warpPerspective(frame, matrix, (ROI_SIZE, ROI_SIZE))
        else:                               # 找不到紙卡：直接裁切固定綠框
            mode = "fixed"
            roi_color = crop_box(frame)

        result = {"mode": mode, "card_quad": card_quad, "digit_present": False, "digit": None,
                  "confidence": 0.0, "distance": None, "edge_ratio": 0.0}
        self.check_card(frame, roi_color, result)

        binary = binarize_roi(roi_color)
        white_ratio = np.sum(binary == 255) / binary.size
        if 0.03 <= white_ratio <= 0.90 and result["card_state"] == "card_ready":
            result["digit_present"] = self.read_digit(binary, result)
        return result

    def check_card(self, frame, roi_color, result):
        """判斷紙卡狀態：no_card、partial_card、card_ready，並寫入 result。"""
        hsv = cv2.cvtColor(white_balance_white_patch(roi_color), cv2.COLOR_BGR2HSV)
        white = mask_ratio(hsv, (0, 0, 140), (180, 40, 255))
        khaki = mask_ratio(hsv, (10, 40, 120), (25, 130, 200))
        dark = mask_ratio(cv2.cvtColor(roi_color, cv2.COLOR_BGR2HSV), (0, 0, 0), (180, 255, 80))    # 筆跡用原始影像量

        by_light = False
        if result["mode"] == "fixed" and not self.values_pass(white, khaki, dark):
            measured = measure_by_light(frame)      # 固定標準沒通過，再依現場光線判斷；也沒通過就維持原本的數值
            by_light = self.values_pass(*measured)
            if by_light:
                white, khaki, dark = measured

        if white < CARD_MIN_RATIO:
            self.card_ready_streak = 0
            card_state = "no_card"
        elif khaki > KHAKI_MAX_RATIO:
            self.card_ready_streak = 0
            card_state = "partial_card"
        elif white >= CARD_FULL_RATIO and dark >= DIGIT_DARK_MIN_RATIO:
            self.card_ready_streak += 1
            card_state = "card_ready" if self.card_ready_streak >= CARD_READY_STREAK else "partial_card"
        else:
            self.card_ready_streak = 0
            card_state = "partial_card"
        result.update(card_state=card_state, white=white, khaki=khaki, dark=dark, by_light=by_light,
                      streak=self.card_ready_streak)

    @staticmethod
    def values_pass(white, khaki, dark):
        """白色、卡其色、深色三項都通過回傳 True。"""
        return white >= CARD_FULL_RATIO and khaki <= KHAKI_MAX_RATIO and dark >= DIGIT_DARK_MIN_RATIO

    def read_digit(self, binary, result):
        """
        找出最大的輪廓，置中後送進模型，結果寫入 result。

        回傳：
            True = 有辨識結果，False = 沒有有效的數字
        """
        pad = 20
        padded = cv2.copyMakeBorder(binary, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return False
        roi_area = ROI_SIZE ** 2
        non_frame = [c for c in contours
                     if cv2.boundingRect(c)[2] * cv2.boundingRect(c)[3] / roi_area <= FRAME_ARTIFACT_MAX_BB_RATIO]
        largest = max(non_frame or contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(largest)

        edge_ratio = max(bw, bh) / ROI_SIZE
        if edge_ratio < DIST_TOO_FAR_RATIO:
            distance = "too_far"
        elif edge_ratio > DIST_TOO_CLOSE_RATIO:
            distance = "too_close"
        else:
            distance = "perfect"
        result.update(distance=distance, edge_ratio=edge_ratio)

        if cv2.contourArea(largest) < DIGIT_MIN_AREA:
            return False
        if bw * bh / roi_area > DIGIT_MAX_BB_AREA_RATIO and distance != "too_close":
            return False

        digit_image = pad_to_square(padded[by - pad:by + bh + pad, bx - pad:bx + bw + pad])
        small = cv2.resize(digit_image, (28, 28), interpolation=cv2.INTER_AREA).astype("float32") / 255.0
        scores = np.array(self.model(small.reshape(1, 28, 28, 1), training=False))[0]
        digit = int(np.argmax(scores))
        result.update(digit=digit, confidence=float(scores[digit]))
        return True


# ============================================================================
# 相機：讀取畫面並辨識（同一個背景執行緒）
# ============================================================================

def open_camera(state, index):
    """開啟 C270 並確認解析度是 640x480；失敗回傳 None。"""
    logger.info("[相機] 開啟 C270（DirectShow 第 %d 支）", index)
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        for _ in range(MAX_READ_FAIL):      # 剛開啟時可能還沒有畫面，多試幾次
            ok, frame = cap.read()
            if ok:
                height, width = frame.shape[:2]
                if (width, height) == (FRAME_W, FRAME_H):
                    logger.info("[相機] 已連線，解析度 %dx%d", width, height)
                    return cap
                logger.error("[相機] 解析度是 %dx%d，需要 %dx%d", width, height, FRAME_W, FRAME_H)
                break
            if state.stop.wait(READ_FAIL_WAIT_SEC):
                break
        else:
            logger.error("[相機] 已開啟但讀不到畫面，可能被其他程式占用")
    else:
        logger.error("[相機] 無法開啟，可能被其他程式占用")
    cap.release()
    return None


def draw_view(frame, result):
    """把畫面等比例放大，畫上綠框與紙卡藍框；不在影像上寫字。"""
    view = cv2.resize(frame, (VIEW_WIDTH, VIEW_HEIGHT), interpolation=cv2.INTER_LINEAR)
    if result["card_quad"] is not None:
        corners = np.round(result["card_quad"] * VIEW_SCALE).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(view, [corners], True, CARD_COLOR, 3)
    cv2.rectangle(view, (round(ROI_X1 * VIEW_SCALE), round(ROI_Y1 * VIEW_SCALE)),
                  (round(ROI_X2 * VIEW_SCALE), round(ROI_Y2 * VIEW_SCALE)), ROI_COLOR, 3)
    return view


def read_loop(state, cap, recognizer):
    """持續讀取、辨識並更新畫面，直到程式結束或連續讀取失敗。"""
    fails = done = 0
    report_at = time.monotonic() + REPORT_SEC
    while not state.stop.is_set():
        ok, frame = cap.read()
        if not ok:
            fails += 1
            if fails >= MAX_READ_FAIL:
                logger.error("[相機] 連續 %d 次讀不到畫面", fails)
                return
            state.stop.wait(READ_FAIL_WAIT_SEC)
            continue
        if fails:
            logger.warning("[相機] 讀取失敗 %d 次後恢復", fails)
            fails = 0
        with state.lock:
            state.frame_time = time.monotonic()
            paused = state.paused
        if paused:
            continue

        result = recognizer.run(frame)
        view = draw_view(frame, result)
        done += 1
        now = time.monotonic()
        with state.lock:
            state.frame_times.append(now)
            fps = state.fps(now)
            if not state.paused:            # 辨識途中按了暫停，保留暫停當下的畫面
                state.view, state.result = view, result
                state.view_seq += 1
        if now >= report_at:
            logger.info("[辨識] 最近處理 %d 張，每秒 %.1f 張，目前：%s，%s，%s", done, fps,
                        result_text(result)[0], mode_text(result), diag_text(result))
            report_at, done = now + REPORT_SEC, 0


def camera_loop(state, controls, recognizer):
    """找出 C270 → 開啟 → 辨識；中斷時隔幾秒重新連線。"""
    while not state.stop.is_set():
        controls.start()
        index = controls.wait_index()
        if index is None:
            state.set_offline("C270 not found")
        else:
            cap = open_camera(state, index)
            if cap is None:
                state.set_offline("Cannot open C270")
            else:
                try:
                    with state.lock:
                        state.connected, state.frame_time = True, time.monotonic()
                    controls.open()
                    read_loop(state, cap, recognizer)
                finally:
                    cap.release()
                    state.set_offline("Reconnecting...")
                    logger.info("[相機] 已釋放")
        if not state.stop.is_set():
            logger.warning("[相機] %.0f 秒後重新連線", RETRY_WAIT_SEC)
            state.stop.wait(RETRY_WAIT_SEC)


# ============================================================================
# 顯示文字
# ============================================================================

def result_text(result):
    """回傳 (辨識結果或操作提示, 顏色)。"""
    if result["card_state"] == "card_ready" and result["digit_present"]:
        color = OK_COLOR if result["confidence"] >= CONFIDENT else WARN_COLOR
        return f"Digit: {result['digit']} ({result['confidence'] * 100:.1f}%)", color
    if result["card_state"] == "card_ready":
        return "Place digit in box", WARN_COLOR
    if result["card_state"] == "partial_card":
        return "Align card fully in box", ALIGN_COLOR
    return "Place card in box", WARN_COLOR


def mode_text(result):
    """回傳目前是紙卡拉正（Warp）或固定綠框（Fixed）。"""
    return "Mode: Warp" if result["mode"] == "warp" else "Mode: Fixed"


def diag_text(result):
    """回傳寫進 log 的判斷數值，文字與視窗相同；依現場光線通過時另外註明。"""
    return " ".join(text for text, _ in value_items(result)) + ("（現場光線判斷）" if result["by_light"] else "")


def value_items(result):
    """回傳視窗顯示的四個判斷數值：(文字, 是否通過)，通過條件與 check_card 相同。"""
    white, khaki, dark = result["white"], result["khaki"], result["dark"]
    streak = min(result["streak"], CARD_READY_STREAK)
    return [        # White 與 Dark 捨去尾數，避免差一點沒通過時看起來像已達到條件
        (f"White {int(white * 100)}%", white >= CARD_FULL_RATIO),
        (f"Khaki {khaki * 100:.0f}%", khaki <= KHAKI_MAX_RATIO),
        (f"Dark {int(dark * 1000) / 10:.1f}%", dark >= DIGIT_DARK_MIN_RATIO),
        (f"Streak {streak}/{CARD_READY_STREAK}", streak >= CARD_READY_STREAK),
    ]


def distance_text(result):
    """回傳 (距離提示, 顏色)；只有固定綠框且有辨識結果時才顯示。"""
    if result["mode"] != "fixed" or not result["digit_present"]:
        return "", TEXT_COLOR
    percent = f"({result['edge_ratio'] * 100:.0f}%)"
    if result["distance"] == "too_far":
        return f"Too far - move closer {percent}", BAD_COLOR
    if result["distance"] == "too_close":
        return f"Too close - move back {percent}", BAD_COLOR
    return f"Perfect distance {percent}", OK_COLOR


# ============================================================================
# 視窗：左邊即時畫面，右邊相機設定（OpenCV 視窗，文字用英文）
# ============================================================================

def blank_canvas(width):
    """回傳填滿底色的畫布，高度與視窗內容相同；用 cv2 填色比 np.full 快很多，滑出時才順。"""
    canvas = np.empty((VIEW_HEIGHT + BAR_HEIGHT, width, 3), np.uint8)
    cv2.rectangle(canvas, (0, 0), (width, canvas.shape[0]), BACK_COLOR, -1)
    return canvas


def put_text(image, text, x, y, color=TEXT_COLOR, scale=0.6, bold=2):
    """在指定位置寫一段英文字；(x, y) 是文字左下角。"""
    cv2.putText(image, text, (x, y), FONT, scale, color, bold, cv2.LINE_AA)


def draw_label_box(image, box, text, color, scale=0.8):
    """畫一個填滿顏色的方框，文字放在正中央；用於按鈕與提醒。"""
    x1, y1, x2, y2 = box
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 2)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, -1)
    put_text(image, text, (x1 + x2 - tw) // 2, (y1 + y2 + th) // 2, scale=scale)


def draw_values(image, result):
    """畫出四個判斷數值，每個一個方框：綠色是通過，紅色是沒通過。"""
    for left, (text, passed) in zip(VALUE_LEFTS, value_items(result), strict=True):
        color = OK_COLOR if passed else BAD_COLOR
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.8, 2)
        cv2.rectangle(image, (left, VALUE_TOP), (left + VALUE_WIDTH, VALUE_TOP + VALUE_HEIGHT), color, 2)
        put_text(image, text, left + (VALUE_WIDTH - tw) // 2, VALUE_TOP + (VALUE_HEIGHT + th) // 2, color, 0.8)


def screen_area():
    """回傳螢幕扣掉工作列後的 (左, 上, 寬, 高)；查不到回傳 None。"""
    rect = wintypes.RECT()
    if not ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):    # SPI_GETWORKAREA
        return None
    return rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top


def window_open(name):
    """視窗還開著回傳 True；用戶按右上角 X 關掉後回傳 False。"""
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:                       # 視窗關掉後再詢問，OpenCV 可能直接回報錯誤
        return False


def close_windows():
    """關閉所有視窗。"""
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)                      # 讓視窗真正關掉
    except cv2.error as e:
        logger.warning("[視窗] 關閉視窗時發生錯誤：%s", e)


def take_photo(snap, canvas):
    """把整個視窗的內容（畫面、結果、判斷數值與相機設定）存成 PNG；回傳是否成功。"""
    if snap["view"] is None:
        logger.error("[拍照] 還沒有畫面，無法拍照")
        return False
    result = snap["result"]
    now = datetime.now()
    path = PHOTO_DIR / f"{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}.png"
    try:
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        ok, data = cv2.imencode(".png", canvas)
        if not ok:
            logger.error("[拍照] 無法轉成 PNG")
            return False
        path.write_bytes(data.tobytes())
    except (OSError, cv2.error) as e:
        logger.error("[拍照] 存檔失敗：%s", e)
        return False
    logger.info("[拍照] 已存檔：%s，%s，%s，%s", path, result_text(result)[0], mode_text(result), diag_text(result))
    return True


class MouseCursor:
    """滑鼠圖案：可以按的地方是人手，其餘地方是 Windows 基本箭頭（OpenCV 預設是 +）。"""

    ARROW_ID, HAND_ID = 32512, 32649        # Windows 內建圖案 IDC_ARROW、IDC_HAND
    CLASS_CURSOR = -12                      # GCLP_HCURSOR：視窗預設的滑鼠圖案

    def __init__(self):
        self.user32 = user32 = ctypes.WinDLL("user32", use_last_error=True)
        handle, text = wintypes.HANDLE, wintypes.LPCWSTR        # 控制代碼是 64 位元，型別要先指定
        user32.FindWindowW.argtypes, user32.FindWindowW.restype = (text, text), handle
        user32.FindWindowExW.argtypes, user32.FindWindowExW.restype = (handle, handle, text, text), handle
        user32.LoadCursorW.argtypes, user32.LoadCursorW.restype = (handle, ctypes.c_void_p), handle
        user32.SetCursor.argtypes, user32.SetCursor.restype = (handle,), handle
        user32.SetClassLongPtrW.argtypes = handle, ctypes.c_int, handle
        user32.SetClassLongPtrW.restype = handle

        self.is_hand = None
        self.arrow = user32.LoadCursorW(None, self.ARROW_ID)
        self.hand = user32.LoadCursorW(None, self.HAND_ID)
        frame = user32.FindWindowW("Main HighGUI class", LIVE_WIN)      # 外框；畫面是外框裡的子視窗
        self.view = user32.FindWindowExW(frame, None, None, None) if frame else None
        if not (self.view and self.arrow and self.hand):
            self.view = None
            logger.warning("[視窗] 無法設定滑鼠圖案，維持 OpenCV 預設的 +")
            return
        self.show(False)
        logger.info("[視窗] 滑鼠圖案：可以按的地方是人手，其餘是箭頭")

    def show(self, is_hand):
        """is_hand 是 True 顯示人手，False 顯示箭頭；圖案沒有改變就不動作。"""
        if self.view is None or is_hand == self.is_hand:
            return
        cursor = self.hand if is_hand else self.arrow
        ctypes.set_last_error(0)
        if not self.user32.SetClassLongPtrW(self.view, self.CLASS_CURSOR, cursor) and ctypes.get_last_error():
            logger.warning("[視窗] 設定滑鼠圖案失敗，錯誤碼 %d", ctypes.get_last_error())
            self.view = None                # 不再重試，避免一直寫 log
            return
        if self.is_hand is not None:        # 開啟視窗時滑鼠不一定在畫面上，只設定預設圖案
            self.user32.SetCursor(cursor)
        self.is_hand = is_hand


class ButtonClass(ctypes.Structure):
    """Windows 的 WNDCLASSW：登記三角按鍵這種視窗用。"""

    _fields_ = [("style", wintypes.UINT), ("proc", ctypes.c_void_p), ("class_extra", ctypes.c_int),
                ("window_extra", ctypes.c_int), ("instance", wintypes.HANDLE), ("icon", wintypes.HANDLE),
                ("cursor", wintypes.HANDLE), ("background", wintypes.HANDLE), ("menu", wintypes.LPCWSTR),
                ("name", wintypes.LPCWSTR)]


class TitleBarInfo(ctypes.Structure):
    """Windows 的 TITLEBARINFOEX：標題列各按鍵的位置，buttons[2] 是縮小。"""

    _fields_ = [("bytes", wintypes.DWORD), ("bar", wintypes.RECT), ("states", wintypes.DWORD * 6),
                ("buttons", wintypes.RECT * 6)]


class TitleBar:
    """
    視窗標題列：在縮小按鍵的左邊加上三角按鍵，並負責改變視窗寬度。

    系統的標題列不能直接加按鍵，所以三角是一個透明的小視窗，貼在標題列上，跟著程式視窗移動。
    用戶按下後 clicked 變成 True，由 LiveWindow 處理。ready 是 False 代表沒有建立成功。
    """

    WINDOW_PROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
    MOVED_PROC = ctypes.WINFUNCTYPE(None, wintypes.HANDLE, wintypes.DWORD, wintypes.HWND, wintypes.LONG,
                                    wintypes.LONG, wintypes.DWORD, wintypes.DWORD)

    def __init__(self):
        self.clicked = self.ready = self.is_open = False
        self.box = None                     # 三角按鍵目前的 (左, 上, 寬, 高)
        self.user32, self.gdi32 = self.load_functions()
        self.window_proc = self.WINDOW_PROC(self.on_message)        # 要一直保留，否則 Windows 呼叫時會出錯
        self.moved_proc = self.MOVED_PROC(self.on_moved)
        self.frame = self.user32.FindWindowW("Main HighGUI class", LIVE_WIN)
        if not self.frame:
            logger.warning("[視窗] 找不到程式視窗，標題列沒有三角按鍵，相機設定會一直顯示")
            return
        name = "MLP Title Button"
        button = ButtonClass(proc=ctypes.cast(self.window_proc, ctypes.c_void_p), name=name,
                             cursor=self.user32.LoadCursorW(None, MouseCursor.HAND_ID))
        self.user32.RegisterClassW(ctypes.byref(button))
        style = 0x08000000 | 0x00080000 | 0x80      # 不搶焦點、可透明、不出現在工作列
        self.button = self.user32.CreateWindowExW(style, name, None, 0x80000000, 0, 0, 1, 1, self.frame,
                                                  None, None, None)
        self.ready = bool(self.button) and self.place()
        if not self.ready:
            logger.warning("[視窗] 無法建立三角按鍵，錯誤碼 %d，相機設定會一直顯示", ctypes.get_last_error())
            return
        kernel32 = ctypes.windll.kernel32           # 移動視窗時主迴圈會暫停，靠這個通知讓三角跟著走
        self.user32.SetWinEventHook(0x800B, 0x800B, None, self.moved_proc, kernel32.GetCurrentProcessId(),
                                    kernel32.GetCurrentThreadId(), 0)
        logger.info("[視窗] 標題列的三角按鍵：按下後滑出或收回相機設定")

    @staticmethod
    def load_functions():
        """載入 Windows 功能並指定型別；控制代碼是 64 位元，不指定會被截斷。"""
        user32, gdi32 = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("gdi32", use_last_error=True)
        handle, text, number, address = wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_int, ctypes.c_void_p
        for function, result, types in (
            (user32.FindWindowW, handle, (text, text)),
            (user32.LoadCursorW, handle, (handle, address)),
            (user32.RegisterClassW, wintypes.ATOM, (address,)),
            (user32.CreateWindowExW, handle, (wintypes.DWORD, text, text, wintypes.DWORD, number, number, number,
                                              number, handle, handle, handle, address)),
            (user32.DefWindowProcW, ctypes.c_ssize_t, (handle, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)),
            (user32.SendMessageW, ctypes.c_ssize_t, (handle, wintypes.UINT, wintypes.WPARAM, address)),
            (user32.SetWinEventHook, handle, (wintypes.UINT, wintypes.UINT, handle, address, wintypes.DWORD,
                                              wintypes.DWORD, wintypes.UINT)),
            (user32.SetWindowPos, wintypes.BOOL, (handle, handle, number, number, number, number, wintypes.UINT)),
            (user32.GetWindowRect, wintypes.BOOL, (handle, address)),
            (user32.IsZoomed, wintypes.BOOL, (handle,)),
            (user32.IsIconic, wintypes.BOOL, (handle,)),
            (user32.GetDC, handle, (handle,)),
            (user32.ReleaseDC, number, (handle, handle)),
            (user32.UpdateLayeredWindow, wintypes.BOOL, (handle, handle, address, address, handle, address,
                                                         wintypes.DWORD, address, wintypes.DWORD)),
            (gdi32.CreateCompatibleDC, handle, (handle,)),
            (gdi32.CreateDIBSection, handle, (handle, address, wintypes.UINT, address, handle, wintypes.DWORD)),
            (gdi32.SelectObject, handle, (handle, handle)),
            (gdi32.DeleteObject, wintypes.BOOL, (handle,)),
            (gdi32.DeleteDC, wintypes.BOOL, (handle,)),
        ):
            function.restype, function.argtypes = result, types
        return user32, gdi32

    def on_message(self, window, message, wparam, lparam):
        """三角按鍵收到的 Windows 訊息：按下左鍵時記下來；按的時候不搶走程式視窗的焦點。"""
        if message == 0x0201:               # WM_LBUTTONDOWN
            self.clicked = True
            return 0
        if message == 0x0021:               # WM_MOUSEACTIVATE
            return 3                        # MA_NOACTIVATE
        return self.user32.DefWindowProcW(window, message, wparam, lparam)

    def on_moved(self, _hook, _event, window, item, _child, _thread, _time):
        """程式視窗移動或改變大小時，讓三角按鍵跟著走。"""
        if window == self.frame and item == 0:
            self.place()

    def place(self):
        """把三角按鍵放到縮小按鍵的左邊；位置沒有改變就不動作。回傳是否成功。"""
        if self.user32.IsIconic(self.frame):        # 縮到最小化時，三角會跟著隱藏
            return True
        info = TitleBarInfo(bytes=ctypes.sizeof(TitleBarInfo))
        self.user32.SendMessageW(self.frame, 0x033F, 0, ctypes.byref(info))     # WM_GETTITLEBARINFOEX
        minimize = info.buttons[2]
        width, height = minimize.right - minimize.left, minimize.bottom - minimize.top
        if width <= 0 or height <= 0:
            return False
        box = minimize.left - width, minimize.top, width, height
        if box == self.box:
            return True
        resized = self.box is None or box[2:] != self.box[2:]
        self.box = box
        self.user32.SetWindowPos(self.button, None, *box, 0x0010 | 0x0004 | 0x0040)     # 不搶焦點、不改前後順序、顯示
        return self.paint() if resized else True

    def set_open(self, is_open):
        """相機設定打開時三角朝左，收起來時朝右。"""
        self.is_open = is_open
        if self.ready:
            self.paint()

    def paint(self):
        """畫出三角：黑色加白邊，標題列是深色或淺色都看得到；其餘透明但可以按。回傳是否成功。"""
        _, _, width, height = self.box
        zoom = 8                            # 先放大畫再縮小，邊緣才平滑
        half_w, half_h = height * zoom * 0.22, height * zoom * 0.27
        side = -1 if self.is_open else 1
        center = np.array([width * zoom / 2, height * zoom / 2])
        points = center + np.array([[-half_w * side, -half_h], [half_w * side, 0], [-half_w * side, half_h]])
        points = np.round(points).astype(np.int32)
        black = np.zeros((height * zoom, width * zoom), np.uint8)
        cv2.fillPoly(black, [points], 255)
        outer = cv2.polylines(black.copy(), [points], True, 255, zoom * 3)
        black, outer = (cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA) for mask in (black, outer))
        white = outer - np.minimum(black, outer)
        image = np.dstack([white, white, white, np.maximum(outer, 1)])      # 透明度 1：看不到，但按得到

        header = np.array([40, width, -height, 1 | 32 << 16, 0, 0, 0, 0, 0, 0], np.int32).tobytes()
        size, origin, bits = wintypes.SIZE(width, height), wintypes.POINT(0, 0), ctypes.c_void_p()
        blend = (ctypes.c_ubyte * 4)(0, 0, 255, 1)          # 使用每個像素自己的透明度
        screen = self.user32.GetDC(None)
        memory = self.gdi32.CreateCompatibleDC(screen)
        bitmap = self.gdi32.CreateDIBSection(memory, header, 0, ctypes.byref(bits), None, 0)
        done = False
        if bitmap:
            ctypes.memmove(bits, image.tobytes(), image.nbytes)
            previous = self.gdi32.SelectObject(memory, bitmap)
            done = self.user32.UpdateLayeredWindow(self.button, screen, None, ctypes.byref(size), memory,
                                                   ctypes.byref(origin), 0, blend, 2)
            self.gdi32.SelectObject(memory, previous)
            self.gdi32.DeleteObject(bitmap)
        self.gdi32.DeleteDC(memory)
        self.user32.ReleaseDC(None, screen)
        return bool(done)

    def is_normal(self):
        """程式視窗不是最大化也不是最小化，才可以改變寬度。"""
        return not self.user32.IsZoomed(self.frame) and not self.user32.IsIconic(self.frame)

    def rect(self):
        """回傳程式視窗在螢幕上的 (左, 上, 右, 下)。"""
        rect = wintypes.RECT()
        self.user32.GetWindowRect(self.frame, ctypes.byref(rect))
        return rect.left, rect.top, rect.right, rect.bottom

    def move(self, rect):
        """把程式視窗移到 (左, 上, 右, 下)。"""
        left, top, right, bottom = rect
        self.user32.SetWindowPos(self.frame, None, left, top, right - left, bottom - top, 0x0010 | 0x0004)


class LiveWindow:
    """程式的視窗：左上是即時畫面，左下是結果、狀態與按鈕；右邊的相機設定平常收起來，按標題列的三角滑出。"""

    def __init__(self, state, controls):
        self.state = state
        self.settings = SettingsPanel(state, controls)
        self.shown = None                   # 視窗目前顯示的 (資料, 整張圖)，拍照時存檔用
        self.shown_seq = -1
        self.redraw_at = 0.0
        self.scale = 1.0                    # 目前的顯示比例，隨視窗大小改變
        self.offset = 0, 0                  # 畫面在視窗中的起點，隨視窗大小改變
        self.is_open = False                # 用戶要相機設定打開或收起來
        self.slide = 0.0                    # 相機設定目前滑出多少：0 完全收起，1 完全打開
        self.slide_time = time.monotonic()
        self.is_wide = False                # 視窗已經加寬，放得下相機設定
        self.rects = None                   # 加寬前、加寬後的視窗位置，收回時還原用
        width, height = VIEW_WIDTH + SETTINGS_WIDTH, VIEW_HEIGHT + BAR_HEIGHT      # 以打開時的大小決定比例
        cv2.namedWindow(LIVE_WIN, WIN_FLAGS)
        area = screen_area()
        if area is not None:
            left, top, area_w, area_h = area
            self.scale = min(1.0, (area_w - WIN_BORDER_W) / width, (area_h - WIN_BORDER_H) / height)
            cv2.moveWindow(LIVE_WIN, left, top)
        self.size = round(VIEW_WIDTH * self.scale), round(height * self.scale)
        cv2.resizeWindow(LIVE_WIN, *self.size)
        self.cursor = MouseCursor()
        self.title_bar = TitleBar()
        if not self.title_bar.ready:        # 沒有三角按鍵時，相機設定一直打開
            self.is_open, self.slide, self.is_wide = True, 1.0, True
            self.size = round(width * self.scale), round(height * self.scale)
            cv2.resizeWindow(LIVE_WIN, *self.size)
        cv2.setMouseCallback(LIVE_WIN, self.on_mouse)
        logger.info("[視窗] 已開啟：%dx%d，顯示比例 %.2f，螢幕可用範圍：%s", *self.size, self.scale, area)

    def show(self):
        """送出相機調整；有新畫面、正在拖曳滑桿或正在滑出收回就更新，其餘時間每 REDRAW_SEC 秒更新一次。"""
        self.settings.send()
        now = time.monotonic()
        moved = self.move_settings(now)
        snap = self.state.snapshot()
        if snap["view_seq"] == self.shown_seq and self.settings.drag is None and not moved and now < self.redraw_at:
            return
        self.shown_seq, self.redraw_at = snap["view_seq"], now + REDRAW_SEC
        canvas = np.hstack([self.draw(snap), self.settings.draw(self.settings.items())])
        self.shown = snap, canvas           # 相機設定收起來時，照片仍有完整的內容
        cv2.imshow(LIVE_WIN, self.fit(self.slide_settings(canvas)))

    def move_settings(self, now):
        """處理三角按鍵，並依時間滑出或收回相機設定；回傳畫面是否需要更新。"""
        if not self.title_bar.ready:
            return False
        if self.title_bar.clicked:
            self.title_bar.clicked = False
            self.is_open = not self.is_open
            self.settings.drag = None
            self.title_bar.set_open(self.is_open)
            logger.info("[視窗] 相機設定：%s", "打開" if self.is_open else "收起來")
        self.title_bar.place()
        step = min(now - self.slide_time, 0.05) / SLIDE_SEC         # 畫面卡住時也不會一次跳完
        self.slide_time = now
        before = self.slide
        self.slide = min(before + step, 1.0) if self.is_open else max(before - step, 0.0)
        wide = self.is_open or self.slide > 0       # 先加寬再滑出；完全收回後才變窄
        resized = wide != self.is_wide and self.title_bar.is_normal()
        if resized:
            self.widen() if wide else self.narrow()
            self.is_wide = wide
        return resized or self.slide != before

    def widen(self):
        """視窗往右加寬，放得下相機設定；超出螢幕右邊時往左移。"""
        left, top, right, bottom = before = self.title_bar.rect()
        _, _, win_w, win_h = cv2.getWindowImageRect(LIVE_WIN)
        right += round(SETTINGS_WIDTH * min(win_w / VIEW_WIDTH, win_h / (VIEW_HEIGHT + BAR_HEIGHT)))
        area = screen_area()
        if area is not None and right > area[0] + area[2]:
            shift = min(right - area[0] - area[2], max(left - area[0], 0))
            left, right = left - shift, min(right - shift, area[0] + area[2])
        self.title_bar.move((left, top, right, bottom))
        self.rects = before, self.title_bar.rect()

    def narrow(self):
        """視窗變窄；加寬後用戶沒有動過視窗就還原到原本的位置，有動過就只減掉相機設定的寬度。"""
        left, top, right, bottom = rect = self.title_bar.rect()
        if self.rects is not None and rect == self.rects[1]:
            self.title_bar.move(self.rects[0])
            return
        _, _, win_w, win_h = cv2.getWindowImageRect(LIVE_WIN)
        width = VIEW_WIDTH + SETTINGS_WIDTH
        right -= round(SETTINGS_WIDTH * min(win_w / width, win_h / (VIEW_HEIGHT + BAR_HEIGHT)))
        self.title_bar.move((left, top, right, bottom))

    def slide_settings(self, canvas):
        """依照滑出的程度，回傳視窗要顯示的部分：收起來時只有左邊，滑動途中相機設定從畫面右緣出來。"""
        if self.slide >= 1.0:
            return canvas
        if self.slide <= 0.0:
            return canvas[:, :VIEW_WIDTH]
        moving = blank_canvas(canvas.shape[1])
        moving[:, :VIEW_WIDTH] = canvas[:, :VIEW_WIDTH]
        part = max(1, round(SETTINGS_WIDTH * self.slide))
        moving[:, VIEW_WIDTH:VIEW_WIDTH + part] = canvas[:, -part:]
        return moving

    def fit(self, canvas):
        """把畫面等比例縮放到目前的視窗大小並置中，多出來的地方補底色；記下比例與起點，供滑鼠換算位置。"""
        _, _, win_w, win_h = cv2.getWindowImageRect(LIVE_WIN)
        if win_w > 0 and win_h > 0 and (win_w, win_h) != self.size:     # 縮到最小化時沒有大小，沿用之前的
            self.size = win_w, win_h
            logger.info("[視窗] 大小改為：%dx%d", win_w, win_h)
        win_w, win_h = self.size
        height, width = canvas.shape[:2]
        self.scale = min(win_w / width, win_h / height)
        new_w, new_h = max(1, round(width * self.scale)), max(1, round(height * self.scale))
        left, top = (win_w - new_w) // 2, (win_h - new_h) // 2
        self.offset = left, top
        if (new_w, new_h) != (width, height):
            method = cv2.INTER_AREA if self.scale < 1.0 else cv2.INTER_LINEAR
            canvas = cv2.resize(canvas, (new_w, new_h), interpolation=method)
        return cv2.copyMakeBorder(canvas, top, win_h - new_h - top, left, win_w - new_w - left,
                                  cv2.BORDER_CONSTANT, value=BACK_COLOR)

    @staticmethod
    def draw(snap):
        """把即時畫面、結果、狀態文字與按鈕組成一張圖。"""
        canvas = blank_canvas(VIEW_WIDTH)
        canvas[:VIEW_HEIGHT] = 0 if snap["view"] is None else snap["view"]
        if not snap["status_ok"]:           # 沒有連線或沒有畫面時，在畫面中央提醒
            cx, cy = VIEW_WIDTH // 2, VIEW_HEIGHT // 2
            draw_label_box(canvas, (cx - 190, cy - 35, cx + 190, cy + 35), snap["status"], BAD_BACK_COLOR)

        y = VIEW_HEIGHT + 33
        put_text(canvas, f"FPS {snap['fps']:.1f}", 540, y)
        put_text(canvas, f"Status: {snap['status']}", 660, y, OK_COLOR if snap["status_ok"] else BAD_COLOR)
        put_text(canvas, f"Photos: {snap['photo_count']}", 540, y + 85)
        hint, hint_color = "", TEXT_COLOR
        if snap["result"] is not None:
            text, color = result_text(snap["result"])
            put_text(canvas, text, 20, y, color, 0.8)
            put_text(canvas, mode_text(snap["result"]), 400, y)
            draw_values(canvas, snap["result"])
            hint, hint_color = distance_text(snap["result"])
        if snap["message"]:                 # 拍照或調整的訊息優先，之後恢復距離提示
            hint, hint_color = snap["message"], OK_COLOR if snap["message_ok"] else BAD_COLOR
        if hint:
            put_text(canvas, hint, 540, y + 111, hint_color)

        draw_label_box(canvas, BUTTONS["capture"], "Capture", (87, 139, 46))
        draw_label_box(canvas, BUTTONS["pause"], "Resume" if snap["paused"] else "Pause", (124, 96, 72))
        draw_label_box(canvas, BUTTONS["quit"], "Quit", (42, 42, 163))
        return canvas

    @staticmethod
    def button_at(x, y):
        """回傳 (x, y) 所在的按鈕名稱；不在按鈕上回傳 None。"""
        return next((name for name, (x1, y1, x2, y2) in BUTTONS.items()
                     if x1 <= x <= x2 and y1 <= y <= y2), None)

    def on_mouse(self, event, x, y, _flags, _param):
        """右邊交給相機設定處理；左邊用滑鼠左鍵按到哪個按鈕，就執行哪個動作。移到可以按的地方時顯示人手。"""
        x, y = round((x - self.offset[0]) / self.scale), round((y - self.offset[1]) / self.scale)
        pressing = event == cv2.EVENT_LBUTTONDOWN
        width = VIEW_WIDTH + (SETTINGS_WIDTH if self.slide >= 1.0 else 0)       # 完全打開後才可以調整
        inside = 0 <= x < width and 0 <= y < VIEW_HEIGHT + BAR_HEIGHT
        if event == cv2.EVENT_MOUSEMOVE:
            target = self.settings.hit(x - VIEW_WIDTH, y) if x >= VIEW_WIDTH else self.button_at(x, y)
            self.cursor.show(self.settings.drag is not None or (inside and target is not None))
        if pressing and not inside:
            self.settings.drag = None       # 按在畫面外的底色，不執行動作
            return
        if x >= VIEW_WIDTH or (self.settings.drag and not pressing):    # 拖曳滑桿時滑到左邊，仍算在拖曳
            self.settings.on_mouse(event, x - VIEW_WIDTH, y)
            return
        if not pressing:
            return
        self.settings.drag = None           # 在視窗外放開滑鼠時收不到通知，按下按鈕就結束拖曳
        pressed = self.button_at(x, y)
        state = self.state
        if pressed == "capture":
            saved = self.shown is not None and take_photo(*self.shown)
            state.show_message("Photo saved" if saved else "Photo failed", ok=saved)
            if saved:
                with state.lock:
                    state.photo_count += 1
        elif pressed == "pause":
            with state.lock:
                state.paused = paused = not state.paused
            logger.info("[視窗] %s", "暫停" if paused else "繼續")
        elif pressed == "quit":
            logger.info("[視窗] 用戶按下 Quit")
            state.request_stop()


class SettingsPanel:
    """視窗右邊的相機設定：每一項一列，用滑桿或選項按鈕調整；可以自動的項目右邊有 Auto 方格。"""

    def __init__(self, state, controls):
        self.state = state
        self.controls = controls
        self.send_at = 0.0
        self.drag = None                    # 正在拖曳的項目名稱
        self.pending = {}                   # 等待送給相機：名稱 → (數值, 是否自動)
        self.local = {}                     # 用戶剛調整的值：名稱 → (數值, 是否自動, 顯示到何時)

    def items(self):
        """回傳 名稱 → 項目；用戶剛調整的值優先顯示，避免滑桿跳回舊的位置。"""
        now = time.monotonic()
        self.local = {name: kept for name, kept in self.local.items() if now < kept[2]}
        items = {item["name"]: item for item in self.controls.snapshot()}
        for name, (value, auto, _) in self.local.items():
            if name in items:
                items[name].update(value=value, auto=auto)
        return items

    def adjust(self, name, value, auto):
        """記下用戶的調整，等 send() 送出。"""
        self.pending[name] = (value, auto)
        self.local[name] = (value, auto, time.monotonic() + LOCAL_SEC)

    def send(self):
        """每 SEND_SEC 秒最多送一次；拖曳途中只送最新的值，相機才跟得上。"""
        now = time.monotonic()
        if not self.pending or now < self.send_at:
            return
        self.send_at = now + SEND_SEC
        for name, (value, auto) in self.pending.items():
            if not self.controls.set(name, value, auto):
                logger.warning("[相機調整] %s 沒有送出，調整程式沒有在執行", CONTROL_LABELS[name])
                self.state.show_message(f"{CONTROL_LABELS[name]} failed", ok=False)
        self.pending = {}

    @staticmethod
    def draw(items):
        """畫出標題與所有項目，高度與左邊相同，字體放大給投影機看；相機沒有回報的項目顯示 -。"""
        canvas = blank_canvas(SETTINGS_WIDTH)
        cv2.line(canvas, (0, 0), (0, canvas.shape[0]), GRAY_COLOR, 2)       # 與左邊的分隔線
        put_text(canvas, "Camera Settings - C270", TRACK_X1, 37, scale=1.0, bold=3)
        for row, (name, label) in enumerate(CONTROL_LABELS.items()):
            text_y = ROW_TOP + row * ROW_HEIGHT + 32
            put_text(canvas, label, TRACK_X1, text_y, scale=1.0, bold=3)
            item = items.get(name)
            if item is None:
                put_text(canvas, "-", ITEM_VALUE_X, text_y, LIGHT_GRAY_COLOR, 1.15)
            elif name in CHOICES:
                SettingsPanel.draw_choices(canvas, item, CHOICES[name], text_y)
            else:
                SettingsPanel.draw_slider(canvas, item, text_y)
        return canvas

    @staticmethod
    def draw_choices(canvas, item, options, text_y):
        """畫出選項按鈕，綠底是目前的選項。"""
        if 0 <= item["default"] < len(options):
            put_text(canvas, f"default {options[item['default']]}", DEFAULT_X, text_y, LIGHT_GRAY_COLOR, 0.8)
        for i, option in enumerate(options):
            left = TRACK_X1 + i * CHOICE_WIDTH
            color = (87, 139, 46) if i == item["value"] else (90, 80, 72)
            draw_label_box(canvas, (left, text_y + 8, left + CHOICE_WIDTH - 10, text_y + 44), option, color, 0.9)

    @staticmethod
    def draw_slider(canvas, item, text_y):
        """畫出目前值、預設值、Auto 方格與滑桿。"""
        put_text(canvas, str(item["value"]), ITEM_VALUE_X, text_y, scale=1.15, bold=3)
        put_text(canvas, f"default {item['default']}", DEFAULT_X, text_y, LIGHT_GRAY_COLOR, 0.8)
        if item["can_auto"]:                # 綠色填滿 = 自動，空心 = 手動
            cv2.rectangle(canvas, (AUTO_X, text_y - 20), (AUTO_X + 22, text_y + 2),
                          OK_COLOR if item["auto"] else TEXT_COLOR, -1 if item["auto"] else 2)
            put_text(canvas, "Auto", AUTO_X + 32, text_y, scale=0.8)
        track_y = text_y + 26
        span = item["max"] - item["min"]
        ratio = (item["value"] - item["min"]) / span if span else 0.0
        knob_x = TRACK_X1 + round(ratio * (TRACK_X2 - TRACK_X1))
        cv2.line(canvas, (TRACK_X1, track_y), (TRACK_X2, track_y), GRAY_COLOR, 12, cv2.LINE_AA)
        cv2.line(canvas, (TRACK_X1, track_y), (knob_x, track_y), TRACK_COLOR, 12, cv2.LINE_AA)     # 左邊填滿，遠看也清楚
        cv2.circle(canvas, (knob_x, track_y), 16, TEXT_COLOR, -1, cv2.LINE_AA)

    def hit(self, x, y):
        """回傳 (x, y) 可以調整的 (名稱, 項目, 部位)，部位是 choice、slider 或 auto；不能按的地方回傳 None。"""
        row, row_y = divmod(y - ROW_TOP, ROW_HEIGHT)
        if not 0 <= row < len(CONTROL_LABELS):
            return None
        name = list(CONTROL_LABELS)[row]
        item = self.items().get(name)
        if item is None:
            return None
        if name in CHOICES:
            on_choice = row_y >= ROW_SPLIT and 0 <= (x - TRACK_X1) // CHOICE_WIDTH < len(CHOICES[name])
            return (name, item, "choice") if on_choice else None
        if row_y >= ROW_SPLIT:              # 每一列的下半部是滑桿
            return name, item, "slider"
        return (name, item, "auto") if item["can_auto"] and x >= AUTO_X - 6 else None

    def on_mouse(self, event, x, y):
        """按 Auto 切換自動／手動；按選項按鈕或拖曳滑桿調整數值。(x, y) 以相機設定的左上角為原點。"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = None
            target = self.hit(x, y)
            if target is None:
                return
            name, item, part = target
            if part == "choice":
                self.adjust(name, (x - TRACK_X1) // CHOICE_WIDTH, False)
            elif part == "slider":
                self.drag = name
                self.slide(x)
            else:
                self.adjust(name, item["value"], not item["auto"])
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.slide(x)
        elif event == cv2.EVENT_LBUTTONUP and self.drag:
            self.slide(x)
            self.drag = None

    def slide(self, x):
        """把滑鼠位置換算成數值（依照相機的間隔），並改為手動。"""
        item = self.items().get(self.drag)
        if item is None:
            return
        low, high, step = item["min"], item["max"], item["step"]
        ratio = min(max((x - TRACK_X1) / (TRACK_X2 - TRACK_X1), 0.0), 1.0)
        value = min(low + round(ratio * (high - low) / step) * step, high)
        if value != item["value"] or item["auto"]:
            self.adjust(self.drag, value, False)


def run_window(state, live):
    """視窗主迴圈：更新視窗並接收滑鼠與鍵盤，直到程式要結束。OpenCV 視窗只能在主執行緒操作。"""
    while not state.stop.is_set():
        live.show()
        key = cv2.waitKey(WAIT_KEY_MS)
        if key != -1 and key & 0xFF in EXIT_KEYS:
            logger.info("[視窗] 用戶按下 Q 或 ESC")
            state.request_stop()
        elif not window_open(LIVE_WIN):
            logger.info("[視窗] 用戶關閉視窗")
            state.request_stop()


# ============================================================================
# 主流程
# ============================================================================

def setup_logging():
    """log 同時顯示在終端機並存成檔案，沒有被處理到的例外也寫進 log；回傳檔案路徑。"""
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / f"webcam_digit_{datetime.now():%Y%m%d_%H%M%S}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s", force=True,
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")])
    sys.excepthook = lambda *error: logger.critical("發生未處理的例外", exc_info=error)
    threading.excepthook = lambda args: logger.critical(
        "背景工作發生未處理的例外", exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
    return path


def start_worker(state, func, *args):
    """在背景執行一個工作；發生例外就寫進 log 並結束整個程式，不會無聲停住。"""
    def worker():
        try:
            func(*args)
        except Exception:
            logger.exception("背景工作發生例外，程式即將結束")
            state.request_stop(failed=True)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return thread


def main():
    """
    載入模型 → 開啟視窗 → 連接 C270 → 即時辨識，直到用戶離開。

    回傳：
        0 = 正常結束，1 = 失敗
    """
    log_path = setup_logging()
    logger.info("=" * 60)
    logger.info("MLP 手寫數字辨識 - webcam 介面版 v1.0")
    logger.info("=" * 60)
    logger.info("Python：%s", sys.executable)
    logger.info("OpenCV：%s，Keras：%s，NumPy：%s", cv2.__version__, keras.__version__, np.__version__)
    logger.info("模型：%s", MODEL_PATH)
    logger.info("相機：C270（%s），%dx%d", CAM_HW_ID, FRAME_W, FRAME_H)
    logger.info("綠框：%dx%d，縮成 %dx%d 辨識", ROI_BOX, ROI_BOX, ROI_SIZE, ROI_SIZE)
    logger.info("照片存放：%s", PHOTO_DIR)
    logger.info("log 存放：%s", log_path)

    if sys.platform != "win32":
        logger.error("這支程式要用 Windows 的 python.exe 執行")
        return 1
    pwsh_exe = shutil.which("pwsh")
    if pwsh_exe is None:
        logger.error("找不到 Pwsh7（pwsh.exe）")
        return 1
    logger.info("Pwsh7：%s", pwsh_exe)
    if not MODEL_PATH.is_file():
        logger.error("找不到模型：%s", MODEL_PATH)
        return 1

    model = keras.models.load_model(MODEL_PATH)
    model(np.zeros((1, 28, 28, 1), np.float32), training=False)     # 先跑一次，第一張畫面才不會卡住
    logger.info("模型載入完成")

    state = LiveState()
    controls = CameraControls(state, pwsh_exe)
    try:                                    # 先確定視窗開得起來，才去連接相機
        live = LiveWindow(state, controls)
    except cv2.error:
        logger.exception("[視窗] 無法開啟視窗")
        return 1
    camera_thread = start_worker(state, camera_loop, state, controls, DigitRecognizer(model))

    try:
        run_window(state, live)
    except KeyboardInterrupt:
        logger.info("用戶按下 Ctrl+C")
    except Exception:
        logger.exception("[視窗] 顯示發生錯誤，程式即將結束")
        state.request_stop(failed=True)
    finally:
        state.request_stop()
        close_windows()
        camera_thread.join(5)
        controls.close()
        logger.info("本次共拍 %d 張，程式結束%s", state.photo_count, "（因錯誤）" if state.failed else "")
    return 1 if state.failed else 0


if __name__ == "__main__":
    sys.exit(main())
