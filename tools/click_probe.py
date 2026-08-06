"""Check whether synthetic mouse clicks reach apps on this machine at all.

Opens a window with a counter, then pyautogui clicks it: once as a plain
click, once as press-hold-release, once as a drag ending on the button.
The counter tells you what actually arrived, isolating the input path from
any browser or chess site.

    python tools/click_probe.py

Counter reaches 3   -> synthetic input works; if a board still ignores it,
                       the problem is that site's move-method handling.
Counter stays at 0  -> clicks are being blocked before any app sees them:
                       an elevated foreground window (run this same probe
                       from an *admin* terminal to compare), antivirus
                       "input protection", or remote-desktop policies.
Window doesn't even open under your venv -> tkinter missing; use the
                       system python for the probe.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk


def poke(root: tk.Tk, status: tk.StringVar) -> None:
    import pyautogui

    time.sleep(1.0)  # let the window finish appearing
    x = root.winfo_rootx() + root.winfo_width() // 2
    y = root.winfo_rooty() + root.winfo_height() // 2

    status.set("1/3: plain click...")
    pyautogui.moveTo(x, y, duration=0.2)
    pyautogui.click()
    time.sleep(0.8)

    status.set("2/3: press-hold-release...")
    pyautogui.mouseDown()
    time.sleep(0.05)
    pyautogui.mouseUp()
    time.sleep(0.8)

    status.set("3/3: drag ending on the button...")
    pyautogui.moveTo(x - 120, y, duration=0.2)
    pyautogui.mouseDown()
    time.sleep(0.06)
    pyautogui.moveTo(x, y, duration=0.25)
    pyautogui.mouseUp()
    time.sleep(0.8)

    status.set("done -- 3 = all good, 0 = input is being blocked")


def main() -> int:
    root = tk.Tk()
    root.title("click probe")
    root.geometry("420x260+120+120")
    root.attributes("-topmost", True)

    count = tk.IntVar(root, 0)
    status = tk.StringVar(root, "hands off the mouse for ~5 seconds...")
    button = tk.Button(root, textvariable=count, font=("Segoe UI", 48),
                       command=lambda: count.set(count.get() + 1))
    button.pack(fill="both", expand=True, padx=16, pady=(16, 4))
    tk.Label(root, textvariable=status, font=("Segoe UI", 11)).pack(pady=(0, 12))

    threading.Thread(target=poke, args=(root, status), daemon=True).start()
    root.mainloop()
    print(f"clicks received: {count.get()} of 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
