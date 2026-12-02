"""Create "Pitch Trace" shortcuts (Start menu + desktop) that run live.py straight from this folder.

The shortcut runs the source with pythonw (no console window), so every code change shows up the next time
you open it: nothing to rebuild. It carries the same AppUserModelID that live.py sets, so the running window
groups with the pinned taskbar icon instead of showing up as a separate Python icon.

To pin: open Start, type Pitch Trace, right-click > Pin to taskbar (or right-click the desktop shortcut).
Needs pywin32 (pip install pywin32). Run once; run again only if you move the folder.
"""
import os
import sys

import pythoncom
from PIL import Image, ImageDraw
from win32com.propsys import propsys, pscon
from win32com.shell import shell

HERE = os.path.dirname(os.path.abspath(__file__))
APP_ID = "PitchTrace.Live"  # must match live.py
ICON = os.path.join(HERE, "pitch-trace.ico")


def make_icon():
    s = 256
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((8, 8, s - 8, s - 8), radius=52, fill=(21, 23, 28, 255))
    ref = [(28, 170), (70, 170), (100, 120), (150, 120), (175, 80), (228, 80)]  # the original's pitch, grey
    you = [(28, 182), (70, 176), (100, 132), (150, 126), (175, 92), (228, 88)]  # yours, orange
    d.line(ref, fill=(154, 160, 172, 255), width=14, joint="curve")
    d.line(you, fill=(242, 161, 84, 255), width=18, joint="curve")
    img.save(ICON, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def make_link(path):
    pythonw = os.path.join(HERE, ".venv", "Scripts", "pythonw.exe")
    if not os.path.exists(pythonw):
        pythonw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    link = pythoncom.CoCreateInstance(shell.CLSID_ShellLink, None, pythoncom.CLSCTX_INPROC_SERVER, shell.IID_IShellLink)
    link.SetPath(pythonw)
    link.SetArguments(f'"{os.path.join(HERE, "live.py")}"')
    link.SetWorkingDirectory(HERE)
    link.SetIconLocation(ICON, 0)
    link.SetDescription("Pitch Trace: sing along and compare your voice")
    store = link.QueryInterface(propsys.IID_IPropertyStore)
    store.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType(APP_ID))
    store.Commit()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    link.QueryInterface(pythoncom.IID_IPersistFile).Save(path, 0)
    print("wrote", path)


if __name__ == "__main__":
    make_icon()
    make_link(os.path.join(os.environ["APPDATA"], r"Microsoft\Windows\Start Menu\Programs\Pitch Trace.lnk"))
    make_link(os.path.join(shell.SHGetFolderPath(0, 0x0010, None, 0), "Pitch Trace.lnk"))  # desktop
