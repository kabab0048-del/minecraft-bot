"""Minecraft bot (Windows): records your gameplay, trains a neural network on it, then plays by itself."""
import ctypes
import glob
import os
import shutil
import sys
import threading
import time
import tkinter as tk
import traceback
from ctypes import wintypes
from tkinter import ttk

import mss
import numpy as np
import psutil
import pydirectinput
import torch
import torch.nn as nn
import torch.nn.functional as F
import win32api
import win32gui
import win32process

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
MODEL = os.path.join(HERE, "model.pt")
OLD_MODELS = os.path.join(HERE, "models")  # previous models are kept here

DT = 0.1            # one decision every 100 ms
W, H = 128, 72      # size of the image the network sees
STACK = 4           # how many recent frames it sees at once (so it can perceive motion)
THRESHOLD = 0.4     # lower this if the bot rarely clicks or jumps
KEYS = [("w", 0x57), ("a", 0x41), ("s", 0x53), ("d", 0x44),
        ("space", 0x20), ("shiftleft", 0xA0), ("ctrlleft", 0xA2),
        ("e", 0x45), ("q", 0x51), ("f", 0x46), ("tab", 0x09)] + [(str(i), 0x30 + i) for i in range(1, 10)]
BUTTONS = [("left", 0x01), ("right", 0x02), ("middle", 0x04)]
N_HOLD = len(KEYS) + len(BUTTONS)
BINS = [-200, -100, -50, -25, -10, -3, 0, 3, 10, 25, 50, 100, 200]  # mouse movement bins
GAME_EXES = {"javaw.exe", "java.exe", "minecraft.windows.exe"}
VK_F8 = 0x77
MOUSE_STEPS = 5  # each mouse move is split into this many pieces so the camera turns smoothly
VK_F9, VK_F10 = 0x78, 0x79  # good and bad score
NEURONS = [256, 512, 1024, 2048]  # hidden layer sizes
DEFAULT_NEURONS = 1024
NET_LAYERS = [6, 8, 9, 7]                # number of nodes per column in the panel diagram
NET_OUT = [k for k, _ in KEYS] + [b for b, _ in BUTTONS]  # all keys and buttons
NET_SHORT = {"space": "spc", "shiftleft": "sh", "ctrlleft": "ct", "left": "LMB", "right": "RMB", "middle": "MMB"}
NET_BG, NET_DIM = "#0d1a24", "#8fb8c8"  # NET_DIM: circle color when there is no activity (always visible)
NET_LINE, NET_GLOW = "#a9dbe8", "#1f4a5a"
NAMES = [k for k, _ in KEYS] + [b for b, _ in BUTTONS]  # key names; stored inside each recording


def mix(c1, c2, t):
    """Color between c1 and c2 (both like #rrggbb), t between 0 and 1."""
    a, b = [[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (c1, c2)]
    return "#%02x%02x%02x" % tuple(int(x + (y - x) * t) for x, y in zip(a, b))


pydirectinput.PAUSE = 0
pydirectinput.FAILSAFE = False  # emergency stop is F8; failsafe could leave keys stuck


# ---------- Windows ----------
def list_windows():
    found = []

    def visit(hwnd, _):
        title = win32gui.GetWindowText(hwnd)
        if not title or not win32gui.IsWindowVisible(hwnd):
            return
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        try:
            exe = psutil.Process(pid).name()
        except psutil.Error:
            return
        if exe.lower() in GAME_EXES or title == "Minecraft":
            found.append((hwnd, f"{exe} (PID {pid}) - {title}"))

    win32gui.EnumWindows(visit, None)
    return found


def down(vk):
    return bool(win32api.GetAsyncKeyState(vk) & 0x8001)  # currently held, or just pressed


def running(stop):
    if down(VK_F8):
        stop.set()
    return not stop.is_set()


def focused(win):
    return win32gui.GetForegroundWindow() == win


def load_actions(actions, names=None):
    """Converts recordings from any version to the current format. New recordings carry key names and are
    remapped by name, so they keep working when the key list changes."""
    if names is not None:
        names = [str(n) for n in names]
        new = np.zeros((len(actions), N_HOLD + 3), np.int16)
        for i, name in enumerate(NAMES):
            if name in names:
                new[:, i] = actions[:, names.index(name)]
        rest = actions[:, len(names):len(names) + 3]  # dx, dy, wheel
        new[:, N_HOLD:N_HOLD + rest.shape[1]] = rest
        return new
    if actions.shape[1] == N_HOLD + 3:
        return actions
    new = np.zeros((len(actions), N_HOLD + 3), np.int16)
    new[:, :7] = actions[:, :7]
    new[:, len(KEYS):len(KEYS) + 2] = actions[:, 7:9]
    new[:, N_HOLD:N_HOLD + 2] = actions[:, 9:11]
    return new


def frames_of(record_):
    """Frames of a recording; resized if they differ from the current size."""
    frames = torch.from_numpy(record_["frames"])
    if frames.shape[-2:] != (H, W):
        frames = F.interpolate(frames.float(), (H, W), mode="area").round().byte()
    return frames


def grab(sct, win):
    _, _, width, height = win32gui.GetClientRect(win)
    left, top = win32gui.ClientToScreen(win, (0, 0))
    img = np.array(sct.grab({"left": left, "top": top, "width": width, "height": height}))[:, :, :3]
    img = torch.from_numpy(img).permute(2, 0, 1)[None].float()
    frame = F.interpolate(img, (H, W), mode="area")[0].byte().numpy()
    flags, _, (x, y) = win32gui.GetCursorInfo()
    x, y = x - left, y - top
    if flags == 1 and 0 <= x < width and 0 <= y < height:  # screenshots don't include the cursor (inventory)
        x, y = x * W // width, y * H // height
        frame[:, max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] = np.array([255, 0, 255], np.uint8)[:, None, None]
    return frame


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [("usUsagePage", ctypes.c_uint16), ("usUsage", ctypes.c_uint16),
                ("dwFlags", ctypes.c_uint32), ("hwndTarget", ctypes.c_void_p)]


class RAWINPUT(ctypes.Structure):  # header + RAWMOUSE
    _fields_ = [("dwType", ctypes.c_uint32), ("dwSize", ctypes.c_uint32),
                ("hDevice", ctypes.c_void_p), ("wParam", ctypes.c_size_t),
                ("usFlags", ctypes.c_uint16), ("ulButtons", ctypes.c_uint32),
                ("ulRawButtons", ctypes.c_uint32), ("lLastX", ctypes.c_int32),
                ("lLastY", ctypes.c_int32), ("ulExtraInformation", ctypes.c_uint32)]


class RawMouse:
    """Raw mouse movement; this is what Minecraft reads (the in-game cursor position is useless)."""

    def __init__(self):
        self.user32 = ctypes.windll.user32
        self.hwnd = win32gui.CreateWindowEx(0, "STATIC", "", 0, 0, 0, 0, 0, 0, 0, 0, None)
        device = RAWINPUTDEVICE(1, 2, 0x100, self.hwnd)  # mouse, even when we don't have focus
        if not self.user32.RegisterRawInputDevices(ctypes.byref(device), 1, ctypes.sizeof(device)):
            raise ctypes.WinError()

    def read(self):
        """Total movement and scroll since the last call."""
        msg, raw, dx, dy, wheel = wintypes.MSG(), RAWINPUT(), 0, 0, 0
        while self.user32.PeekMessageW(ctypes.byref(msg), self.hwnd, 0xFF, 0xFF, 1):  # WM_INPUT
            size = ctypes.c_uint32(ctypes.sizeof(raw))
            got = self.user32.GetRawInputData(ctypes.c_void_p(msg.lParam), 0x10000003, ctypes.byref(raw),
                                              ctypes.byref(size), RAWINPUT.usFlags.offset)
            if got > 0 and raw.dwType == 0:
                if raw.ulButtons & 0x0800:  # mouse wheel
                    wheel += ctypes.c_int16(raw.ulButtons >> 16).value
                if not raw.usFlags & 1:  # relative movement
                    dx, dy = dx + raw.lLastX, dy + raw.lLastY
            self.user32.DispatchMessageW(ctypes.byref(msg))
        return dx, dy, int(np.sign(wheel))

    def close(self):
        win32gui.DestroyWindow(self.hwnd)


# ---------- Neural network ----------
class Net(nn.Module):
    def __init__(self, neurons=DEFAULT_NEURONS):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3 * STACK, 32, 5, 2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 3 * 6, neurons), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(neurons, N_HOLD + 2 * len(BINS) + 3))

    def forward(self, x):
        return self.layers(x.float() / 255)

    def think(self, x):
        """Network output together with neuron activity (for the panel)."""
        x = x.float() / 255
        self.acts = []  # mean activity of each channel in the three conv layers (for the panel)
        for i, layer in enumerate(self.layers[:11]):
            x = layer(x)
            if i in (1, 3, 5):
                self.acts.append(x[0].detach().mean((1, 2)))
        return self.layers[11:](x), x


def stack_index(length):
    """For each frame, its own index and the ones before it (oldest to newest)."""
    return (torch.arange(length)[:, None] + torch.arange(1 - STACK, 1)).clamp(min=0)


def loss_fn(out, actions, reward=None):
    logits = out[:, :N_HOLD]
    pressed = actions[:, :N_HOLD].float()
    keys = F.binary_cross_entropy_with_logits(logits, pressed, reduction="none").mean(1)
    bins = torch.tensor(BINS, device=actions.device)
    target = (actions[:, N_HOLD:N_HOLD + 2, None] - bins).abs().argmin(-1)
    moves = out[:, N_HOLD:-3].view(-1, 2, len(BINS))
    mouse = F.cross_entropy(moves.transpose(1, 2), target, reduction="none").mean(1)
    scroll = F.cross_entropy(out[:, -3:], actions[:, N_HOLD + 2].long() + 1, reduction="none")
    loss = keys + mouse + scroll
    if reward is not None:  # negative score: lower the probability of those same actions
        chosen = moves.softmax(-1).gather(2, target[..., None])[..., 0]
        bad = (F.softplus(logits) * pressed).mean(1) - (1 - chosen).clamp(min=1e-3).log().mean(1)
        loss = torch.where(reward > 0, loss, 0.3 * bad)
    return loss.mean()


def save_clip(clip, reward):
    """Saves the bot's last few seconds of play together with its score."""
    os.makedirs(DATA, exist_ok=True)
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-{'good' if reward > 0 else 'bad'}.npz"
    np.savez_compressed(os.path.join(DATA, name), frames=np.stack([f for f, _ in clip]),
                        actions=np.array([a for _, a in clip], np.int16), reward=reward,
                        names=np.array(NAMES))


# ---------- Stream ----------
def build_memory(net, log):
    """Recorded frames and their 'fingerprint' in the network, used to find the most similar scene."""
    log("Preparing recording memory...")
    frames, features = [], []
    files = glob.glob(os.path.join(DATA, "*.npz"))
    for path in files:
        record_ = np.load(path)
        if "reward" in record_ and record_["reward"] < 0:
            continue
        x = frames_of(record_)
        picked = stack_index(len(x))[::max(5, len(files) // 10)]
        for batch in picked.split(64):
            with torch.no_grad():
                hidden = net.think(x[batch].flatten(1, 2))[1]
            features.append(F.normalize(hidden, dim=1))
            frames.append(x[batch[:, -1]])
    if not frames:
        return None, None
    return torch.cat(frames).numpy(), torch.cat(features)


def stream_views(net, images, frame):
    """Heat map plus several other views of what the network sees (all RGB, shape (3, H, W)).
    Order: heat map, network input, motion, edges (layer 1), deep layer."""
    with torch.no_grad():
        x = images.float() / 255
        maps = {}
        for i, layer in enumerate(net.layers[:8]):  # one pass; views are picked up along the way
            x = layer(x)
            if i in (1, 5, 7):
                maps[i] = x

    def up(act):  # scale an activation map up to image size and normalize to 0..1
        act = F.interpolate(act, (H, W), mode="bilinear", align_corners=False)[0, 0]
        return ((act - act.min()) / (act.max() - act.min() + 1e-6)).numpy()

    def colorize(act):  # blue = low, red = high
        return np.stack([act * 2, act * 2 - 1, 1 - act * 2]).clip(0, 1) * 255

    rgb = frame[::-1]
    heat = colorize(up(maps[5].mean(1, keepdim=True))) * 0.65 + rgb * 0.35
    edges = colorize(up(maps[1].amax(1, keepdim=True)))
    deep = colorize(up(maps[7].amax(1, keepdim=True))) * 0.65 + rgb * 0.35
    img = images[0].float()  # frames go oldest to newest; newest minus oldest = motion
    diff = ((img[-3:] - img[:3]).abs().mean(0) / 255 * 4).clip(0, 1).numpy()
    motion = np.stack([diff, diff * 0.9, diff * 0.3]) * 255
    return [v.astype(np.uint8) for v in (heat, rgb, motion, edges, deep)]


def to_photo(rgb):
    big = rgb.transpose(1, 2, 0).repeat(2, 0).repeat(2, 1)
    header = f"P6 {big.shape[1]} {big.shape[0]} 255 ".encode()
    return tk.PhotoImage(data=header + big.tobytes(), format="PPM")


def gather_data(log):
    """Your recordings, all converted to the current format."""
    xs, ys, idx, rew, offset = [], [], [], [], 0
    for path in glob.glob(os.path.join(DATA, "*.npz")):
        r = np.load(path)
        frames = frames_of(r)
        n = len(frames)
        xs.append(frames)
        ys.append(torch.from_numpy(load_actions(r["actions"], r["names"] if "names" in r else None)))
        idx.append(stack_index(n) + offset)  # frames from two recordings must not mix
        rew.append(torch.full((n,), int(r["reward"]) if "reward" in r else 1))
        offset += n
    if not xs:
        raise RuntimeError("Record your own gameplay first")
    return torch.cat(xs), torch.cat(ys), torch.cat(idx), torch.cat(rew)


def load_net():
    if not os.path.exists(MODEL):
        raise RuntimeError("Train the model first")
    state = torch.load(MODEL, map_location="cpu", weights_only=True)
    net = Net(state["layers.9.weight"].shape[0])  # neuron count is read from the model itself
    if state["layers.12.weight"].shape[0] != N_HOLD + 2 * len(BINS) + 3:
        raise RuntimeError("This model is outdated; train it again first")
    if state["layers.0.weight"].shape[1] != 3 * STACK:
        raise RuntimeError("This model is outdated; train it again first")
    net.load_state_dict(state)
    return net.eval()


# ---------- The three main jobs ----------
def record(win, log, stop):
    frames, actions = [], []
    mouse = RawMouse()
    try:
        with mss.MSS() as sct:
            while running(stop):
                if not focused(win):
                    log("Waiting for you to click the Minecraft window...")
                    time.sleep(DT)
                    continue
                mouse.read()  # movement before this frame is discarded
                frame = grab(sct, win)
                time.sleep(DT)
                if not focused(win):
                    continue
                held = [down(vk) for _, vk in KEYS + BUTTONS]
                frames.append(frame)
                actions.append(held + list(mouse.read()))
                log(f"Recording: {len(frames)} frames (stop: F8)")
    finally:
        mouse.close()
        if frames:
            os.makedirs(DATA, exist_ok=True)
            path = os.path.join(DATA, time.strftime("%Y%m%d-%H%M%S") + ".npz")
            np.savez_compressed(path, frames=np.stack(frames), actions=np.array(actions, np.int16),
                                names=np.array(NAMES))
            log(f"Saved: {len(frames)} frames")


def train(_win, log, stop, show, neurons, epochs=20):
    log("Reading recordings...")
    x, y, index, reward = gather_data(log)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net(neurons).to(device).train()
    if os.path.exists(MODEL):  # continue learning from the previous model, not from scratch
        state = torch.load(MODEL, map_location=device, weights_only=True)
        if state["layers.9.weight"].shape[0] == neurons:
            current = net.state_dict()  # the output layer of old models has a different size
            net.load_state_dict({k: v if v.shape == current[k].shape else current[k]
                                 for k, v in state.items()})
            log("Continuing training from the previous model")
            time.sleep(2)
        else:
            log("Neuron count changed; training from scratch")
            time.sleep(2)
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4)
    log(f"Training on {device} with {len(x)} frames and {neurons} neurons...")
    for epoch in range(epochs):
        total = 0.0
        for batch in torch.randperm(len(x)).split(64):
            if not running(stop):
                log("Training stopped")
                return
            images = x[index[batch]].flatten(1, 2).to(device).float()
            images = images * (0.8 + 0.4 * torch.rand(len(batch), 1, 1, 1, device=device))  # random brightness
            out, hidden = net.think(images.clamp(0, 255))
            show(hidden[0], out[0], net.acts)
            loss = loss_fn(out, y[batch].to(device), reward[batch].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        if epoch == 0 and os.path.exists(MODEL):  # before the first overwrite, back up the previous model
            os.makedirs(OLD_MODELS, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(MODEL)))
            shutil.copy2(MODEL, os.path.join(OLD_MODELS, f"model-{stamp}.pt"))
        torch.save(net.state_dict(), MODEL)
        log(f"Training {epoch + 1}/{epochs} - loss: {total / len(x):.3f}")
    log("Training finished; now press the play button")


def play(win, log, stop, show, stream, click_threshold):
    net = load_net()
    memory, features = build_memory(net, log)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)  # leave CPU for Minecraft itself
    mouse = np.zeros(2)
    held = [False] * N_HOLD
    recent = []  # last few frames
    clip, score = [], 0  # last 3 seconds, used for scoring
    down(VK_F9), down(VK_F10)  # clear previous key presses

    def apply(wanted):
        for i, on in enumerate(wanted):
            if on == held[i]:
                continue
            if i < len(KEYS):
                (pydirectinput.keyDown if on else pydirectinput.keyUp)(KEYS[i][0])
            else:
                (pydirectinput.mouseDown if on else pydirectinput.mouseUp)(button=BUTTONS[i - len(KEYS)][0])
            held[i] = on

    try:
        with mss.MSS() as sct:
            while running(stop):
                started = time.perf_counter()
                if not focused(win):  # never type into another app
                    apply([False] * N_HOLD)
                    recent.clear()
                    clip.clear()
                    log("Paused: the Minecraft window is not focused")
                    time.sleep(DT)
                    continue
                with torch.no_grad():
                    frame = torch.from_numpy(grab(sct, win))
                    recent[:] = (recent or [frame] * STACK)[1:] + [frame]
                    out, hidden = net.think(torch.cat(recent)[None])
                    out = out[0]
                    show(hidden[0], out, net.acts)
                    now = frame.numpy()
                    similar, match = None, 0.0
                    if memory is not None:
                        scores = features @ F.normalize(hidden, dim=1)[0]
                        best = int(scores.argmax())
                        similar, match = memory[best][::-1], float(scores[best])
                    views = stream_views(net, torch.cat(recent)[None], now)
                    stream(views[0], similar, match, views[1:])
                chance = out[:N_HOLD].sigmoid().tolist()
                intent = [c > (click_threshold() if i >= len(KEYS) else THRESHOLD) for i, c in enumerate(chance)]
                # Attacking means repeated clicks; it only holds the button when very sure (breaking a block)
                apply([on and not (i >= len(KEYS) and held[i] and chance[i] < 0.6)
                       for i, on in enumerate(intent)])
                probs = out[N_HOLD:-3].view(2, -1).softmax(-1) ** 2  # sharpen, without random jitter
                wanted = (probs / probs.sum(-1, keepdim=True)) @ torch.tensor(BINS, dtype=torch.float32)
                mouse = 0.4 * mouse + 0.6 * wanted.numpy()
                dx, dy = (int(v) for v in np.round(mouse))
                wheel = torch.multinomial(out[-3:].softmax(-1), 1).item() - 1
                if wheel:
                    ctypes.windll.user32.mouse_event(0x0800, 0, 0, ctypes.c_int(wheel * 120), 0)
                clip.append((frame.numpy(), intent + [dx, dy, wheel]))
                del clip[:-30]
                for vk, reward in ((VK_F9, 1), (VK_F10, -1)):
                    if down(vk) and clip:
                        save_clip(clip, reward)
                        clip.clear()
                        score += reward
                log(f"Left click {chance[len(KEYS)]:.0%}, right {chance[len(KEYS) + 1]:.0%} | score: {score} (F8 = stop)")
                left = max(started + DT - time.perf_counter(), 0)
                sent = np.zeros(2, int)
                for step in range(1, MOUSE_STEPS + 1):
                    move = np.round(mouse * step / MOUSE_STEPS).astype(int) - sent
                    if move.any() and focused(win):
                        pydirectinput.moveRel(int(move[0]), int(move[1]), relative=True)
                    sent += move
                    time.sleep(left / MOUSE_STEPS)
    finally:
        apply([False] * N_HOLD)
        torch.set_num_threads(threads)
    log("Bot stopped")


# ---------- User interface ----------
class App:
    def __init__(self, root):
        self.root, self.worker, self.windows = root, None, []
        self.stop = threading.Event()
        self.status = "Select the Minecraft window"
        root.title("Minecraft Bot")
        self.build_stream()
        self.combo = ttk.Combobox(root, state="readonly", width=70)
        self.combo.pack(padx=10, pady=10)
        for text, command in [("Refresh list", self.refresh),
                              ("1. Record my gameplay", lambda: self.start(record)),
                              ("2. Train network", self.start_train),
                              ("3. Let the bot play", lambda: self.start(
                                  lambda w, log, stop: play(w, log, stop, self.show, self.stream, lambda: self.click_value))),
                              ("Stop (F8)", self.stop.set)]:
            ttk.Button(root, text=text, command=command).pack(fill="x", padx=10, pady=2)
        self.label = ttk.Label(root)
        self.label.pack(pady=10)
        self.click_value = 0.15
        ttk.Label(root, text="Mouse click threshold (lower = clicks more)").pack()
        slider = ttk.Scale(root, from_=0.02, to=0.6,
                           command=lambda v: setattr(self, "click_value", float(v)))
        slider.set(self.click_value)
        slider.pack(fill="x", padx=10)
        self.build_panel()
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()
        self.tick()

    def log(self, text):  # called from the worker thread; only the main thread touches Tk
        self.status = text

    def tick(self):
        self.label["text"] = self.status
        self.draw_stream()
        self.ticks += 1
        if self.ticks % 3 == 0:
            self.draw_panel()
        self.root.after(100, self.tick)

    # ---------- Stream ----------
    def build_stream(self):
        panel = ttk.LabelFrame(self.root, text="Stream")
        panel.pack(side="right", fill="y", padx=(0, 10), pady=10)
        self.screens = []
        titles = ("Heat map", "Most similar scene from recordings", "Network input (what it sees)",
                  "Motion (frame difference)", "Edges (layer 1)", "Deep layer (whole scene)")
        for k, title in enumerate(titles):  # three columns
            cell = ttk.Frame(panel)
            cell.grid(row=k // 3, column=k % 3, padx=5, pady=5)
            label = ttk.Label(cell, text=title)
            label.pack(pady=(5, 0))
            blank = to_photo(np.zeros((3, H, W), np.uint8))
            screen = tk.Label(cell, image=blank)
            screen.image = blank  # otherwise the image gets garbage-collected
            screen.pack(padx=5, pady=5)
            self.screens.append((screen, label))
        self.views, self.ticks = None, 0

    def stream(self, heat, similar, match, extra=()):  # from the worker thread
        self.views = (heat, similar, match, extra)

    def draw_stream(self):
        if self.views is None:
            return
        (heat, similar, match, extra), self.views = self.views, None
        for (screen, _), rgb in zip(self.screens, (heat, similar, *extra)):
            if rgb is not None:
                screen.image = to_photo(rgb)
                screen["image"] = screen.image
        if similar is not None:
            self.screens[1][1]["text"] = f"Most similar scene from recordings ({max(match, 0):.0%})"

    # ---------- Neuron panel ----------
    def build_panel(self):
        panel = ttk.LabelFrame(self.root, text="Neuron panel")
        panel.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Label(panel, text="Neuron count (for the next training):").pack(pady=(5, 0))
        self.neurons = ttk.Combobox(panel, state="readonly", width=10, values=NEURONS)
        self.neurons.set(DEFAULT_NEURONS)
        self.neurons.pack(pady=5)
        self.info = ttk.Label(panel, text="Neurons light up here during training or play")
        self.info.pack()
        self.canvas = tk.Canvas(panel, width=560, height=400, bg=NET_BG, highlightthickness=0)
        self.canvas.pack(padx=5, pady=5)
        self.build_net()
        self.outputs = tk.Canvas(panel, width=528, height=70, highlightthickness=0)
        self.outputs.pack(padx=5, pady=(0, 5))
        self.activity = None

    def build_net(self):
        """Draws the network as a node diagram: ringed circles with lines between them."""
        c = self.canvas
        cy = 200
        self.pos = [[(x, cy + (j - (n - 1) / 2) * 34) for j in range(n)]
                    for x, n in zip([45, 135, 225, 315], NET_LAYERS)]
        half = (len(NET_OUT) + 1) // 2  # outputs in two columns: all keys and buttons
        outs = []
        for x, n, start in ((420, half, 0), (505, len(NET_OUT) - half, half)):
            outs += [(x, cy + (j - (n - 1) / 2) * 31) for j in range(n)]
        self.pos.append(outs)
        self.links = []  # (layer, source node, target node, item, current color)
        for l in range(len(self.pos) - 1):
            for i, (x1, y1) in enumerate(self.pos[l]):
                for j, (x2, y2) in enumerate(self.pos[l + 1]):
                    self.links.append([l, i, j, c.create_line(x1, y1, x2, y2, fill=mix(NET_BG, NET_LINE, 0.3), width=1), None])
        self.nodes = []  # per column: (outer glow, ring, current color)
        for l, layer in enumerate(self.pos):
            r = 12
            col = []
            for (x, y) in layer:
                glow = c.create_oval(x - r - 4, y - r - 4, x + r + 4, y + r + 4, outline=NET_GLOW, width=2)
                ring = c.create_oval(x - r, y - r, x + r, y + r, outline="#e9f7ff", width=3, fill=NET_DIM)
                col.append([glow, ring, None])
            self.nodes.append(col)
        self.out_text = [c.create_text(x, y, text=NET_SHORT.get(n, n), fill="#e9f7ff", font=("Segoe UI", 7, "bold"))
                         for n, (x, y) in zip(NET_OUT, self.pos[-1])]

    def show(self, hidden, out, acts=None):  # from the worker thread; only stores the data
        self.activity = (hidden.detach().cpu().numpy().copy(),
                         out[:N_HOLD].detach().sigmoid().cpu().numpy().copy(),
                         None if acts is None else [a.cpu().numpy().copy() for a in acts])

    def draw_panel(self):
        if self.activity is None:
            return
        (values, keys, acts), self.activity = self.activity, None
        c = self.canvas

        def pool(v, n):  # merge several neurons into one node and scale to 0..1
            g = np.array([chunk.mean() for chunk in np.array_split(v, n)])
            return g / max(g.max(), 1e-6)

        names = [k for k, _ in KEYS] + [b for b, _ in BUTTONS]
        levels = [pool(a, n) for a, n in zip(acts, NET_LAYERS)] if acts else [np.zeros(n) for n in NET_LAYERS[:3]]
        levels.append(pool(values, NET_LAYERS[3]))
        levels.append(np.array([keys[names.index(n)] for n in NET_OUT]))
        for l, (col, lv) in enumerate(zip(self.nodes, levels)):
            for k, (node, a) in enumerate(zip(col, lv)):
                q = int(a * 8)
                if q == node[2]:
                    continue
                node[2] = q
                a = q / 8
                if l == len(self.nodes) - 1:  # output: green when the bot presses that key
                    on = keys[names.index(NET_OUT[k])] > THRESHOLD
                    fill, glow = ("#8fe9b0", "#3fae6a") if on else ("#2a3a46", NET_GLOW)
                    c.itemconfig(self.out_text[k], fill="#0d1a24" if on else "#e9f7ff")
                else:
                    fill, glow = mix(NET_DIM, "#f4fcff", a), mix(NET_GLOW, "#6fd0e0", a)
                c.itemconfig(node[1], fill=fill)
                c.itemconfig(node[0], outline=glow)
        for link in self.links:
            l, i, j, item, old = link
            q = int((levels[l][i] * levels[l + 1][j]) ** 0.5 * 8)
            if q != old:
                link[4] = q
                c.itemconfig(item, fill=mix(NET_BG, NET_LINE, 0.3 + 0.7 * q / 8))
        self.info["text"] = f"{len(values)} neurons - active: {(values > 0).sum()}"
        self.outputs.delete("all")
        names = [k for k, _ in KEYS] + ["LMB", "RMB", "MMB"]
        short = {"space": "spc", "shiftleft": "sh", "ctrlleft": "ct"}
        for i, (name, p) in enumerate(zip(names, keys)):
            x = i * 24 + 2
            self.outputs.create_rectangle(x, 50 - p * 45, x + 20, 50, width=0,
                                          fill="#2e9e44" if p > THRESHOLD else "#999999")
            self.outputs.create_text(x + 10, 60, text=short.get(name, name), font=("Segoe UI", 7))

    def start_train(self):
        neurons = int(self.neurons.get())  # widgets are only read by the main thread
        self.start(lambda w, log, stop: train(w, log, stop, self.show, neurons), needs_window=False)

    def refresh(self):
        self.windows = list_windows()
        self.combo["values"] = [name for _, name in self.windows]
        self.combo.set("")
        if self.windows:
            self.combo.current(0)
        else:
            self.log("Minecraft not found; open it and refresh the list")

    def start(self, job, needs_window=True):
        if self.worker and self.worker.is_alive():
            return self.log("A job is already running; press Stop first")
        win = None
        if needs_window:
            if self.combo.current() < 0:
                return self.log("Select a window first")
            win = self.windows[self.combo.current()][0]
            try:
                win32gui.SetForegroundWindow(win)
            except win32gui.error:
                pass  # the user clicks the window themselves during the countdown
        self.stop.clear()
        down(VK_F8)  # clear the previous F8 press

        def run():
            try:
                if win:
                    for n in (3, 2, 1):
                        self.log(f"{n}... switch to the game")
                        time.sleep(1)
                job(win, self.log, self.stop)
            except Exception as error:
                traceback.print_exc()
                self.log(f"Error: {error}")

        self.worker = threading.Thread(target=run)
        self.worker.start()

    def close(self):
        self.stop.set()
        if self.worker:
            self.worker.join()  # so keys get released and the recording gets saved
        self.root.destroy()


def selftest():
    """python mcbot.py --selftest : checks the install and the network, without opening the game."""
    assert ctypes.sizeof(RAWINPUT) == 48, "64-bit Python is required"
    torch.manual_seed(0)
    net = Net().eval()
    x = torch.randint(0, 256, (8, 3 * STACK, H, W), dtype=torch.uint8)
    y = torch.zeros((8, N_HOLD + 3), dtype=torch.int16)
    y[:, 0], y[:, len(KEYS)], y[:, N_HOLD], y[:, N_HOLD + 1], y[:, N_HOLD + 2] = 1, 1, 25, -3, -1
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-3)
    first = loss_fn(net(x), y).item()
    for _ in range(20):
        optimizer.zero_grad()
        loss_fn(net(x), y).backward()
        optimizer.step()
    assert loss_fn(net(x), y).item() < first / 2
    old = np.zeros((2, 4), np.int16)  # recording made with an older key list
    old[:, 1], old[:, 2] = 1, 5
    assert load_actions(old, ["w", "left"])[0, NAMES.index("left")] == 1
    print("OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        ctypes.windll.user32.SetProcessDPIAware()  # real coordinates under Windows scaling
        root = tk.Tk()
        App(root)
        root.mainloop()
