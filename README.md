<div align="center">

# 🌸 Purple Orchid

**A cinematic 3D orchid that draws itself, blooms in bold purple and then sheds its petals, built entirely in Python.**

<img src="assets/preview.gif" width="320" alt="Purple orchid animation">

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-3D%20math-013243?logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-rendering-5C3EE8?logo=opencv&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-video-007808?logo=ffmpeg&logoColor=white)

**Developed by [Suhail Khan](https://github.com/suhailxhan)**

</div>

---

## ✨ Features
- Five parametric orchid blooms with sepals, petals, patterned lip, column and tendrils
- Arching flower spike with buds and broad leaves
- Glowing wireframe → colour fill → bloom sequence
- Finale where petals detach, tumble and fall, with soft-focus petals passing the lens
- Light beams, bokeh, glow, vignette and a moving camera
- 1440 × 2560 (QHD) vertical video, 30 fps, 18 seconds

## 📋 Requirements
| Tool | Purpose |
|---|---|
| Python 3.10 or newer | Runs the project |
| FFmpeg (on PATH) | Encodes the MP4 |
| NumPy, OpenCV | Installed from `requirements.txt` |
| VS Code (optional) | Plays the video inside the editor |

## ⚡ Quick setup (Windows)
```powershell
git clone https://github.com/suhailxhan/purple-orchid.git
cd purple-orchid
.\setup.bat
```
`setup.bat` creates a virtual environment, installs the libraries, renders the video and, if VS Code is available, installs the player and opens it.

## 🛠️ Manual setup

### Windows
```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```
Reopen the terminal, then:
```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe orchid.py
```

### Linux / macOS
Install FFmpeg with your package manager, then:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python orchid.py
```

## ▶️ Usage (Windows)
| Command | Result |
|---|---|
| `.\.venv\Scripts\python.exe orchid.py` | Renders `orchid.mp4` |
| `.\.venv\Scripts\python.exe orchid.py --preview` | Saves four still frames |
| `.\.venv\Scripts\python.exe play.py` | Opens the video in VS Code |
| `.\.venv\Scripts\python.exe terminal_play.py` | Plays inside the terminal |

### VS Code player (no video controls)
```powershell
code --install-extension blue-rose-player.vsix --force
```
Then press `Ctrl + Shift + P` → **Reload Window**. The same player handles both the rose and the orchid.

## 📁 Project structure
```text
purple-orchid/
├── orchid.py                # 3D model and renderer
├── play.py                  # play in VS Code
├── terminal_play.py         # play in the terminal
├── blue-rose-player.vsix    # VS Code player extension
├── setup.bat                # one-click Windows setup
├── requirements.txt
├── assets/preview.gif
└── README.md
```

## 🧠 How it works
1. Each petal, leaf and stem is a parametric surface built with NumPy.
2. A virtual camera projects the 3D points onto the screen.
3. Surfaces are depth-sorted and painted back to front with custom lighting.
4. Falling petals rotate around their own centres while drifting under simulated gravity.
5. Frames are drawn at 2× resolution, downscaled and piped into FFmpeg.

## 🩹 Troubleshooting
| Problem | Fix |
|---|---|
| `ffmpeg` not found | Reopen the terminal, or add FFmpeg to PATH |
| `.venv\Scripts\python.exe` not found | Create the virtual environment again |
| `No module named cv2` | Use the Python inside `.venv` |
| Computer lags while rendering | Change `mp.Pool(os.cpu_count(), ...)` to `mp.Pool(4, ...)` |

---
<div align="center">Developed by <b>Suhail Khan</b></div>
