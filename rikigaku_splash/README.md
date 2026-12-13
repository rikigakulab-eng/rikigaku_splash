# Rikigaku Splash (力学水撃場)

[日本語版 README はこちら](./README.ja.md)

A real-time **WebGL2 x Python 2.5D multiphysics splash simulator** that automatically estimates 3D-like surface geometry from a single illustration and lets you interact with it using a water gun, water balloons, a bucket, and a towel wipe.



https://github.com/user-attachments/assets/ec584119-b64d-46ca-b883-8661110c945c



---

## Features

### 1. Four Interactive Modes
* **Water Gun (`jet`)**
  * Real-time continuous jet, gravity drop, and impact splash simulation.
  * Three nozzle shapes: `circle` (standard), `slit` (flat fan), and `burst` (erratic multi-stream).
* **Water Balloon (`balloon`)**
  * 3D parabolic throw with Rayleigh surface-tension oscillations during flight.
  * Models rubber rupture energy on impact along with spray droplets and shock waves.
* **Bucket (`bucket`)**
  * Centrifugal outflow and Weber-number breakup driven by mouse drag path and swing speed.
* **Towel Wipe (`wipe`)**
  * Wipes away droplets and rivulets while applying elastic FSI wobble based on push strength.

### 2. 2.5D Depth Estimation & Elastic FSI
* Automatically analyzes contours, skin, hair, shading relief, and seam barriers from the loaded image.
* Rivulets flow along body slopes and contour boundaries.
* Fluid-structure interaction (FSI) makes the image wobble elastically under impact and towel pressure.

### 3. Five Fluid Materials & Custom Color
* Switch between **water, lotion, carbonated water, paint, and slime** with distinct viscosity, surface tension, elasticity, and refractive index (IOR).
* Override liquid color and opacity using the color picker.

---

## Controls

| Input | Action |
| :--- | :--- |
| **Left click / drag** | **Water Gun**: continuous stream<br>**Water Balloon**: throw toward target<br>**Bucket**: swing along drag path<br>**Towel Wipe**: wipe and wobble along stroke |
| **Right click / drag** | Move and pin the nozzle origin (`◎`) |
| **Load illustration** | Load any PNG / JPG image and rebuild 2.5D terrain |
| **Custom sprites (gun / towel)** | Replace the pointer or towel with a custom PNG image |
| **Dry all (reset)** | Clear all liquid and elastic displacement |

---

## Setup & Usage

### Requirements
* Python 3.10 or later
* WebGL2-capable browser (Chrome, Edge, Firefox, etc.)

### Install & Run
```bash
pip install -r requirements.txt
python -m splash.bridge_server
```
A local server starts and automatically opens `http://127.0.0.1:xxxxx` in your browser.

---

## Directory Structure

```text
Rikigaku_Splash/
├── splash/
│   ├── bridge_server.py        # HTTP / WebGL2 bridge server
│   ├── fluid_solver.py         # 2.5D fluid, rivulet, and elastic FSI solver
│   ├── water_gun.py            # Water gun nozzle and flight physics
│   ├── balloon.py              # 3D balloon throw, Rayleigh oscillation, and burst
│   ├── bucket.py               # Bucket swing outflow and spray physics
│   ├── surface_extractor.py    # Combined 2.5D depth, normal, and mask builder
│   ├── terrain/                # 2.5D image analysis modules
│   │   ├── __init__.py
│   │   ├── body_context.py     # Face, skin, and hair region estimation
│   │   ├── micro_terrain.py    # Micro relief and structure tensor analysis
│   │   └── structural_context.py # Foreground split, shading depth, and seam barriers
│   ├── materials.py            # Fluid material property database
│   └── config.py               # Physics simulation configuration
├── web/
│   └── index.html              # WebGL2 shader renderer and UI frontend
├── requirements.txt            # Python dependencies
├── README.md                   # English documentation
└── README.ja.md                # Japanese documentation
```
