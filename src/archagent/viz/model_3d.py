"""100% offline Three.js 3D interactive floor plan extrusion renderer."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from archagent.schemas import FloorPlanLayout
from archagent.viz.svg_renderer import ROOM_COLORS

ASSETS_DIR = Path(__file__).resolve().parent / "assets"


@lru_cache(maxsize=1)
def _load_three_assets() -> tuple[str, str]:
    """Load locally vendored Three.js r147 + OrbitControls (zero external CDN calls)."""
    three_path = ASSETS_DIR / "three.min.js"
    orbit_path = ASSETS_DIR / "OrbitControls.js"
    if not three_path.exists() or not orbit_path.exists():
        raise FileNotFoundError(
            f"Missing offline Three.js assets in {ASSETS_DIR}. "
            "Expected three.min.js and OrbitControls.js."
        )
    three_js = three_path.read_text(encoding="utf-8").replace("</script>", "<\\/script>")
    orbit_js = orbit_path.read_text(encoding="utf-8").replace("</script>", "<\\/script>")
    return three_js, orbit_js


def render_threejs_html(layout: FloorPlanLayout, height_px: int = 620) -> str:
    """Generate a self-contained offline HTML document rendering the layout in Three.js 3D."""
    three_js, orbit_js = _load_three_assets()

    payload = {
        "plotWidth": layout.plot_width_ft,
        "plotLength": layout.plot_length_ft,
        "facing": layout.facing,
        "floors": layout.floors,
        "ceilingHeight": layout.ceiling_height_ft,
        "slabThickness": layout.slab_thickness_ft,
        "staircaseFootprint": layout.staircase_footprint.model_dump() if layout.staircase_footprint else None,
        "compassDeg": layout.compass_north_angle_deg,
        "buildable": layout.active_envelope.model_dump(),
        "rooms": [
            {
                "id": r.id,
                "name": r.name,
                "room_type": r.room_type,
                "floor": r.floor,
                "x": r.x,
                "y": r.y,
                "width": r.width,
                "height": r.height,
                "area": r.area_sqft,
                "color": ROOM_COLORS.get(r.room_type, "#F1F5F9"),
            }
            for r in layout.rooms
        ],
        "walls": [w.model_dump() for w in layout.walls],
        "doors": [d.model_dump() for d in layout.doors],
        "windows": [win.model_dump() for win in layout.windows],
    }
    data_json = json.dumps(payload).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ArchAgent 3D Model — Offline Three.js</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Segoe UI", system-ui, Arial, sans-serif;
    background: #eef3f8;
    color: #0f172a;
    overflow: hidden;
  }}
  #viewport {{
    width: 100vw;
    height: {height_px}px;
    position: relative;
  }}
  #hud {{
    position: absolute;
    top: 10px;
    left: 10px;
    right: 10px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
    justify-content: space-between;
    pointer-events: none;
    z-index: 10;
  }}
  .panel {{
    background: rgba(255, 255, 255, 0.90);
    backdrop-filter: blur(8px);
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 6px 10px;
    display: flex;
    gap: 6px;
    align-items: center;
    pointer-events: auto;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
    font-size: 12px;
  }}
  button {{
    border: 1px solid #cbd5e1;
    background: #f8fafc;
    color: #0f172a;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
  }}
  button:hover {{ background: #e2e8f0; }}
  button.active {{
    background: #0f766e;
    color: #ffffff;
    border-color: #0f766e;
  }}
  label.ctrl {{
    display: flex;
    align-items: center;
    gap: 5px;
    font-weight: 600;
    color: #334155;
  }}
  input[type="range"] {{ width: 92px; accent-color: #0f766e; }}
  #footer {{
    position: absolute;
    bottom: 10px;
    left: 12px;
    background: rgba(255, 255, 255, 0.85);
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px 9px;
    font-size: 11px;
    color: #334155;
    pointer-events: none;
  }}
  #compass {{
    position: absolute;
    bottom: 12px;
    right: 12px;
    width: 64px;
    height: 64px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.94);
    border: 1.5px solid #64748b;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 11px;
    color: #dc2626;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.14);
    pointer-events: none;
  }}
  #compass-dial {{
    position: absolute;
    width: 100%;
    height: 100%;
    border-radius: 50%;
    will-change: transform;
  }}
  .compass-n {{
    position: absolute;
    top: 3px;
    left: 50%;
    transform: translateX(-50%);
    display: flex;
    flex-direction: column;
    align-items: center;
    line-height: 1;
  }}
  #compass-tip-n {{
    width: 0;
    height: 0;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-bottom: 15px solid #dc2626;
    margin-bottom: 1px;
  }}
  #compass-tip-s {{
    position: absolute;
    bottom: 10px;
    left: 50%;
    transform: translateX(-50%);
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 13px solid #94a3b8;
  }}
  .compass-card {{
    position: absolute;
    font-size: 8.5px;
    font-weight: 700;
    color: #64748b;
    line-height: 1;
  }}
  .compass-e {{ right: 5px; top: 50%; transform: translateY(-50%); }}
  .compass-w {{ left: 5px; top: 50%; transform: translateY(-50%); }}
  .compass-s {{ bottom: 2px; left: 50%; transform: translateX(-50%); }}
  #compass-dot {{
    position: absolute;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #334155;
  }}
</style>
</head>
<body>
<div id="viewport">
  <div id="hud">
    <div class="panel">
      <strong>ArchAgent 3D</strong>
      <button id="btn-persp" class="active">Perspective</button>
      <button id="btn-top">Top Plan</button>
      <button id="btn-front">Front</button>
      <button id="btn-iso">Iso Back</button>
    </div>
    <div class="panel">
      <label class="ctrl">Wall Ht: <span id="ht-val">{layout.ceiling_height_ft:.1f}</span>'
        <input id="wall-slider" type="range" min="2" max="{layout.ceiling_height_ft:.1f}" step="0.5" value="{layout.ceiling_height_ft:.1f}" />
      </label>
      <label class="ctrl">Fence: <span id="fence-val">5.0</span>'
        <input id="fence-slider" type="range" min="0" max="6" step="0.5" value="5" />
      </label>
      <button id="btn-fence" class="active">Fence</button>
      <button id="btn-labels" class="active">Labels</button>
      <button id="btn-glass" class="active">Glass</button>
      <button id="btn-wire">Wireframe</button>
      <button id="btn-spin">Orbit</button>
    </div>
  </div>
  <div id="footer">Drag: Rotate &bull; Scroll: Zoom &bull; Right-drag: Pan &bull; 100% Offline Three.js</div>
  <div id="compass" title="Compass rotates live with 3D camera">
    <div id="compass-dial">
      <div class="compass-n">
        <span id="compass-n-lbl">N</span>
        <div id="compass-tip-n"></div>
      </div>
      <div id="compass-tip-s"></div>
      <span class="compass-card compass-e" id="compass-e-lbl">E</span>
      <span class="compass-card compass-w" id="compass-w-lbl">W</span>
      <span class="compass-card compass-s" id="compass-s-lbl">S</span>
    </div>
    <div id="compass-dot"></div>
  </div>
</div>

<script>{three_js}</script>
<script>{orbit_js}</script>
<script>
(() => {{
  const DATA = {data_json};
  const container = document.getElementById("viewport");
  const W = container.clientWidth || window.innerWidth;
  const H = container.clientHeight || {height_px};

  const compassDial = document.getElementById("compass-dial");
  const compassLabels = [
    document.getElementById("compass-n-lbl"),
    document.getElementById("compass-e-lbl"),
    document.getElementById("compass-w-lbl"),
    document.getElementById("compass-s-lbl"),
  ];
  let lastCompassDeg = null;
  const updateCompass = () => {{
    // Rotate dial live with OrbitControls azimuth so North always tracks the actual 3D house view.
    const azDeg = controls.getAzimuthalAngle() * (180 / Math.PI);
    const dialDeg = DATA.compassDeg + azDeg;
    if (lastCompassDeg !== null && Math.abs(dialDeg - lastCompassDeg) < 0.05) return;
    lastCompassDeg = dialDeg;
    compassDial.style.transform = `rotate(${{dialDeg.toFixed(2)}}deg)`;
    const inv = `rotate(${{(-dialDeg).toFixed(2)}}deg)`;
    compassLabels.forEach((el) => {{ if (el) el.style.transform = inv; }});
  }};

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xdbe4ee);
  scene.fog = new THREE.Fog(0xdbe4ee, 130, 280);

  const camera = new THREE.PerspectiveCamera(42, W / H, 0.1, 400);
  const renderer = new THREE.WebGLRenderer({{ antialias: true }});
  renderer.setSize(W, H);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  container.appendChild(renderer.domElement);

  const controls = new THREE.OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI / 2 - 0.03;

  // Balanced architectural lighting (prevents overexposed white blowout)
  const hemi = new THREE.HemisphereLight(0xf8fafc, 0x94a3b8, 0.52);
  hemi.position.set(0, 60, 0);
  scene.add(hemi);

  const sun = new THREE.DirectionalLight(0xfff4e0, 0.62);
  sun.position.set(35, 55, 40);
  sun.castShadow = true;
  sun.shadow.mapSize.width = 2048;
  sun.shadow.mapSize.height = 2048;
  sun.shadow.camera.near = 10;
  sun.shadow.camera.far = 160;
  const sBound = Math.max(DATA.plotWidth, DATA.plotLength) * 1.15;
  sun.shadow.camera.left = -sBound;
  sun.shadow.camera.right = sBound;
  sun.shadow.camera.top = sBound;
  sun.shadow.camera.bottom = -sBound;
  sun.shadow.bias = -0.0005;
  scene.add(sun);

  const fill = new THREE.DirectionalLight(0xbfdbfe, 0.22);
  fill.position.set(-30, 25, -30);
  scene.add(fill);

  // Coordinate mapping: 2D (x, y) -> 3D (x - pw/2, height, pl/2 - y)
  // Front/road edge (y=0) sits at +Z facing the viewer.
  const cx = DATA.plotWidth / 2;
  const cz = DATA.plotLength / 2;
  const to3 = (x, y) => [x - cx, cz - y];

  // Outer ground plane & plot grass pad
  const groundMat = new THREE.MeshStandardMaterial({{ color: 0xcbd5e1, roughness: 0.96 }});
  const ground = new THREE.Mesh(new THREE.PlaneGeometry(240, 240), groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.position.y = -0.45;
  ground.receiveShadow = true;
  scene.add(ground);

  const plotPad = new THREE.Mesh(
    new THREE.BoxGeometry(DATA.plotWidth, 0.35, DATA.plotLength),
    new THREE.MeshStandardMaterial({{ color: 0xbbe0b5, roughness: 0.94 }})
  );
  plotPad.position.set(0, -0.275, 0);
  plotPad.receiveShadow = true;
  scene.add(plotPad);

  // Road strip in front (+Z edge)
  const roadStrip = new THREE.Mesh(
    new THREE.BoxGeometry(DATA.plotWidth + 12, 0.12, 7.0),
    new THREE.MeshStandardMaterial({{ color: 0x475569, roughness: 0.95 }})
  );
  roadStrip.position.set(0, -0.38, DATA.plotLength / 2 + 4.0);
  roadStrip.receiveShadow = true;
  scene.add(roadStrip);

  // Plot boundary outline
  const pEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(DATA.plotWidth, 0.06, DATA.plotLength));
  const pLine = new THREE.LineSegments(pEdges, new THREE.LineBasicMaterial({{ color: 0x334155 }}));
  pLine.position.set(0, -0.08, 0);
  scene.add(pLine);

  // Foundation plinth matching buildable/enclosed footprint
  const b = DATA.buildable;
  const [bx, bz] = to3(b.x + b.width / 2, b.y + b.height / 2);
  const plinth = new THREE.Mesh(
    new THREE.BoxGeometry(b.width + 0.8, 0.4, b.height + 0.8),
    new THREE.MeshStandardMaterial({{ color: 0x94a3b8, roughness: 0.85 }})
  );
  plinth.position.set(bx, -0.05, bz);
  plinth.receiveShadow = true;
  scene.add(plinth);

  // Garden Walkway from Front Gate -> Main Entry Door + Low-Poly Trees & Shrubs in unused plot area!
  const gardenGroup = new THREE.Group();
  const mainDoor = DATA.doors.find((d) => d.is_main_entrance);
  const gateX2d = mainDoor ? mainDoor.x : DATA.plotWidth / 2;
  const [gateX, gateZ] = to3(gateX2d, 0);
  if (b.y > 1.5) {{
    const [wx, wz] = to3(gateX2d, b.y / 2);
    const walk = new THREE.Mesh(
      new THREE.BoxGeometry(Math.min(5.0, (mainDoor ? mainDoor.width_ft : 3.5) + 1.4), 0.14, b.y + 0.6),
      new THREE.MeshStandardMaterial({{ color: 0xc8c0b4, roughness: 0.9 }})
    );
    walk.position.set(wx, -0.04, wz);
    walk.receiveShadow = true;
    gardenGroup.add(walk);
  }}
  const trunkMat = new THREE.MeshStandardMaterial({{ color: 0x7c5a3b, roughness: 0.9 }});
  const leafMat1 = new THREE.MeshStandardMaterial({{ color: 0x3b8f4a, roughness: 0.85 }});
  const leafMat2 = new THREE.MeshStandardMaterial({{ color: 0x52a85f, roughness: 0.85 }});
  const addTree = (x2d, y2d, scale = 1.0) => {{
    // Only place strictly outside the house footprint with comfortable margin
    if (x2d > b.x - 1.8 && x2d < b.x + b.width + 1.8 && y2d > b.y - 1.8 && y2d < b.y + b.height + 1.8) return;
    const [tx, tz] = to3(x2d, y2d);
    const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.22 * scale, 0.3 * scale, 2.8 * scale, 8), trunkMat);
    trunk.position.set(tx, 1.3 * scale - 0.1, tz);
    trunk.castShadow = true;
    gardenGroup.add(trunk);
    const crown = new THREE.Mesh(new THREE.SphereGeometry(1.7 * scale, 10, 8), scale > 0.9 ? leafMat1 : leafMat2);
    crown.position.set(tx, 3.3 * scale, tz);
    crown.castShadow = true;
    gardenGroup.add(crown);
  }};
  const addShrub = (x2d, y2d) => {{
    if (x2d > b.x - 1.2 && x2d < b.x + b.width + 1.2 && y2d > b.y - 1.2 && y2d < b.y + b.height + 1.2) return;
    const [sx, sz] = to3(x2d, y2d);
    const bush = new THREE.Mesh(new THREE.DodecahedronGeometry(0.85, 0), leafMat2);
    bush.position.set(sx, 0.5, sz);
    bush.castShadow = true;
    gardenGroup.add(bush);
  }};
  // Corner & side garden planting when open plot space surrounds the house
  const rearSpace = DATA.plotLength - (b.y + b.height);
  if (rearSpace > 5.0) {{
    addTree(4.0, DATA.plotLength - 4.0, 1.05);
    addTree(DATA.plotWidth - 4.0, DATA.plotLength - 4.0, 0.95);
    if (DATA.plotWidth > 32) addTree(DATA.plotWidth * 0.5, DATA.plotLength - 4.5, 0.85);
    addShrub(DATA.plotWidth * 0.25, DATA.plotLength - 2.5);
    addShrub(DATA.plotWidth * 0.75, DATA.plotLength - 2.5);
  }}
  if (b.x > 4.5) {{
    addShrub(2.2, b.y + b.height * 0.3);
    addShrub(2.2, b.y + b.height * 0.7);
  }}
  if (DATA.plotWidth - (b.x + b.width) > 4.5) {{
    addShrub(DATA.plotWidth - 2.2, b.y + b.height * 0.3);
    addShrub(DATA.plotWidth - 2.2, b.y + b.height * 0.7);
  }}
  if (b.y > 5.0) {{
    addShrub(Math.max(2.5, gateX2d - 5.5), 2.2);
    addShrub(Math.min(DATA.plotWidth - 2.5, gateX2d + 5.5), 2.2);
  }}
  scene.add(gardenGroup);

  // Collapsible / Emerging Perimeter Compound Wall / Fence with Front Entrance Gate!
  const fenceGroup = new THREE.Group();
  const fenceMat = new THREE.MeshStandardMaterial({{ color: 0x9ca3af, roughness: 0.78 }});
  const pillarMat = new THREE.MeshStandardMaterial({{ color: 0x64748b, roughness: 0.65 }});
  const gateMat = new THREE.MeshStandardMaterial({{ color: 0x334155, metalness: 0.55, roughness: 0.4 }});
  const fenceThick = 0.45;
  const maxFenceH = 6.0;
  const gateW = Math.min(8.0, Math.max(5.0, DATA.plotWidth * 0.2));
  const halfPW = DATA.plotWidth / 2;
  const halfPL = DATA.plotLength / 2;

  const addFenceSeg = (xMid, zMid, sx, sz, mat) => {{
    if (sx <= 0.1 || sz <= 0.1) return;
    const m = new THREE.Mesh(new THREE.BoxGeometry(sx, maxFenceH, sz), mat);
    m.position.set(xMid, maxFenceH / 2 - 0.1, zMid);
    m.castShadow = true;
    m.receiveShadow = true;
    fenceGroup.add(m);
  }};
  // Rear, left, right full compound walls
  addFenceSeg(0, -halfPL, DATA.plotWidth, fenceThick, fenceMat);
  addFenceSeg(-halfPW, 0, fenceThick, DATA.plotLength, fenceMat);
  addFenceSeg(halfPW, 0, fenceThick, DATA.plotLength, fenceMat);
  // Front wall split around entrance gate
  const gLeft = Math.max(0, (gateX2d - gateW / 2));
  const gRightStart = Math.min(DATA.plotWidth, (gateX2d + gateW / 2));
  if (gLeft > 0.5) addFenceSeg(-halfPW + gLeft / 2, halfPL, gLeft, fenceThick, fenceMat);
  if (DATA.plotWidth - gRightStart > 0.5) {{
    const rw = DATA.plotWidth - gRightStart;
    addFenceSeg(-halfPW + gRightStart + rw / 2, halfPL, rw, fenceThick, fenceMat);
  }}
  // Gate leaves (slightly lower metallic look)
  const gateMesh = new THREE.Mesh(new THREE.BoxGeometry(gateW, maxFenceH * 0.86, 0.18), gateMat);
  gateMesh.position.set(gateX, (maxFenceH * 0.86) / 2 - 0.1, gateZ);
  gateMesh.castShadow = true;
  fenceGroup.add(gateMesh);
  // Corner & gate pillars
  [
    [-halfPW, -halfPL],
    [halfPW, -halfPL],
    [-halfPW, halfPL],
    [halfPW, halfPL],
    [gateX - gateW / 2, halfPL],
    [gateX + gateW / 2, halfPL],
  ].forEach(([px, pz]) => {{
    const p = new THREE.Mesh(new THREE.BoxGeometry(0.9, maxFenceH + 0.4, 0.9), pillarMat);
    p.position.set(px, (maxFenceH + 0.4) / 2 - 0.1, pz);
    p.castShadow = true;
    fenceGroup.add(p);
  }});
  scene.add(fenceGroup);

  let fenceTargetScale = 5.0 / maxFenceH;
  let fenceCurrentScale = fenceTargetScale;
  fenceGroup.scale.y = fenceCurrentScale;

  // Room floor tiles + floating labels
  const labelGroup = new THREE.Group();
  const makeLabelSprite = (name, sub) => {{
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 96;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "rgba(255,255,255,0.86)";
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.roundRect ? ctx.roundRect(6, 8, 244, 80, 12) : ctx.rect(6, 8, 244, 80);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 24px Segoe UI, Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(name.length > 16 ? name.slice(0, 15) + "…" : name, 128, 44);
    ctx.fillStyle = "#475569";
    ctx.font = "19px Segoe UI, Arial, sans-serif";
    ctx.fillText(sub, 128, 72);
    const tex = new THREE.CanvasTexture(canvas);
    const mat = new THREE.SpriteMaterial({{ map: tex, transparent: true, depthTest: false }});
    const sprite = new THREE.Sprite(mat);
    sprite.scale.set(6.2, 2.3, 1);
    sprite.renderOrder = 20;
    return sprite;
  }};

  const totalStories = Math.max(1, DATA.floors || 1);
  const storyStride = DATA.ceilingHeight + (DATA.slabThickness || 0.5);
  const floorGroups = {{}};
  const floorLabelGroups = {{}};
  const floorGlassGroups = {{}};
  const floorClipPlanes = {{}};
  const floorWallMats = {{}};
  const floorIntMats = {{}};
  const floorCapMats = {{}};
  const floorGlassMats = {{}};
  const floorDoorMats = {{}};
  const H_WALL = DATA.ceilingHeight;
  const DOOR_H = Math.min(7.0, H_WALL - 1.0);
  const floorY = 0.29;
  const tol = 0.12;
  const isTerraceRoom = (rm) => {{
    const nm = (rm.name || "").toLowerCase();
    const id = (rm.id || "").toLowerCase();
    return nm.includes("terrace") || id.includes("terrace");
  }};
  const PARAPET_H = Math.min(3.2, H_WALL - 0.5);
  const floorParapetMats = {{}};
  const floorCopingMats = {{}};
  const allWallMaterials = [];

  for (let f = 0; f < totalStories; f++) {{
    floorGroups[f] = new THREE.Group();
    floorLabelGroups[f] = new THREE.Group();
    floorGlassGroups[f] = new THREE.Group();
    floorGroups[f].add(floorGlassGroups[f]);
    scene.add(floorGroups[f]);
    scene.add(floorLabelGroups[f]);
    // Independent per-floor clip plane so the Wall Ht slider stays 2.0-10.0 ft and cuts EVERY floor simultaneously!
    const cp = new THREE.Plane(new THREE.Vector3(0, -1, 0), floorY + f * storyStride + H_WALL + 0.15);
    floorClipPlanes[f] = cp;
    floorWallMats[f] = new THREE.MeshStandardMaterial({{ color: 0xe7e5e4, roughness: 0.72, clippingPlanes: [cp] }});
    floorIntMats[f] = new THREE.MeshStandardMaterial({{ color: 0xcbd5e1, roughness: 0.78, clippingPlanes: [cp] }});
    floorCapMats[f] = new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.55, clippingPlanes: [cp] }});
    floorDoorMats[f] = new THREE.MeshStandardMaterial({{ color: 0x92400e, roughness: 0.55, clippingPlanes: [cp] }});
    floorParapetMats[f] = new THREE.MeshStandardMaterial({{ color: 0xd6d3d1, roughness: 0.78, clippingPlanes: [cp] }});
    floorCopingMats[f] = new THREE.MeshStandardMaterial({{ color: 0x64748b, metalness: 0.35, roughness: 0.45, clippingPlanes: [cp] }});
    floorGlassMats[f] = new THREE.MeshStandardMaterial({{
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.38,
      roughness: 0.1,
      metalness: 0.2,
      clippingPlanes: [cp],
    }});
    allWallMaterials.push(floorWallMats[f], floorIntMats[f], floorCapMats[f], floorDoorMats[f], floorParapetMats[f], floorCopingMats[f]);
  }}
  const slabMat = new THREE.MeshStandardMaterial({{ color: 0x9ca3af, roughness: 0.85 }});
  const stairMat = new THREE.MeshStandardMaterial({{ color: 0xc48b52, roughness: 0.62 }});
  const treadTopMat = new THREE.MeshStandardMaterial({{ color: 0xd8a872, roughness: 0.58 }});
  const riserMat = new THREE.MeshStandardMaterial({{ color: 0xf1f5f9, roughness: 0.8 }});
  const landingMat = new THREE.MeshStandardMaterial({{ color: 0xe2e8f0, roughness: 0.72 }});
  const railMat = new THREE.MeshStandardMaterial({{ color: 0x1e293b, metalness: 0.45, roughness: 0.4 }});
  const treadEdgeMat = new THREE.LineBasicMaterial({{ color: 0x5c3d22 }});

  let activeFloor = -1;
  let labelsEnabled = true;
  let glassEnabled = true;

  DATA.rooms.forEach((r) => {{
    const fIdx = r.floor || 0;
    const fBaseY = fIdx * storyStride;
    const fGroup = floorGroups[fIdx] || floorGroups[0];
    const fLabelGroup = floorLabelGroups[fIdx] || floorLabelGroups[0];
    const [rx, rz] = to3(r.x + r.width / 2, r.y + r.height / 2);
    if (r.room_type === "staircase") {{
      const rx2 = r.x + r.width;
      const ry2 = r.y + r.height;
      if (fIdx < totalStories - 1) {{
        // Architect-grade open staircase with FLAT ENTRY LANDING (unblocked doorway!),
        // warm oak treads + crisp white risers + edge trim climbing away from the entry door!
        const alongY = r.height >= r.width;
        const span = alongY ? r.height : r.width;
        const stairWidth = Math.max(2.2, (alongY ? r.width : r.height) - 0.6);
        const landingFt = Math.min(2.8, span * 0.24);
        const runTotal = Math.max(2.5, span - 2.0 * landingFt);
        const steps = 11;
        const rise = storyStride / (steps + 1);
        const stepRun = runTotal / steps;

        // Detect which end of the stairwell has the floor's door/open_arch so the LOW landing always sits at the door!
        const cross = alongY ? r.width : r.height;
        const useDogleg = totalStories > 1 && cross >= 5.5;
        let reverseDir = false;
        const stDoor = DATA.doors.find((d) => (d.floor || 0) === fIdx && (d.room_a === r.id || d.room_b === r.id));
        if (stDoor) {{
          const dCoord = alongY ? stDoor.y : stDoor.x;
          const rMid = alongY ? (r.y + r.height / 2) : (r.x + r.width / 2);
          reverseDir = dCoord > rMid;
        }}
        const dirSign = reverseDir ? -1 : 1;

        if (useDogleg) {{
          // Two-flight U-turn (dog-leg) staircase: Flight 1 climbs to mid-landing at far end;
          // Flight 2 returns UP to arrival landing beside entry — NEVER blocks next floor's entry!
          const halfW = Math.max(1.8, (cross - 0.55) / 2);
          const stepsHalf = 6;
          const midRise = storyStride / 2;
          const stepRise = midRise / (stepsHalf + 1);
          const stepRunH = runTotal / stepsHalf;
          const entryPos = reverseDir ? (alongY ? ry2 - landingFt / 2 : rx2 - landingFt / 2) : (alongY ? r.y + landingFt / 2 : r.x + landingFt / 2);
          const midPos = reverseDir ? (alongY ? r.y + landingFt / 2 : r.x + landingFt / 2) : (alongY ? ry2 - landingFt / 2 : rx2 - landingFt / 2);

          if (alongY) {{
            const [ex, ez] = to3(r.x + r.width / 2, entryPos);
            const botLand = new THREE.Mesh(new THREE.BoxGeometry(r.width - 0.1, 0.22, landingFt), landingMat);
            botLand.position.set(ex, fBaseY + 0.24, ez);
            fGroup.add(botLand);

            const [mx, mz] = to3(r.x + r.width / 2, midPos);
            const midLand = new THREE.Mesh(new THREE.BoxGeometry(r.width - 0.1, 0.26, landingFt), landingMat);
            midLand.position.set(mx, fBaseY + midRise, mz);
            midLand.castShadow = true;
            midLand.receiveShadow = true;
            fGroup.add(midLand);

            const [ax, az] = to3(r.x + r.width * 0.75, entryPos);
            const topLand = new THREE.Mesh(new THREE.BoxGeometry(halfW + 0.15, 0.28, landingFt), landingMat);
            topLand.position.set(ax, fBaseY + storyStride - 0.14, az);
            topLand.receiveShadow = true;
            fGroup.add(topLand);

            // Flight 1 (low -> mid) along x + 0.25*width; Flight 2 (mid -> top) along x + 0.75*width
            for (let s = 0; s < stepsHalf; s++) {{
              const d1 = landingFt + (s + 0.5) * stepRunH;
              const c1 = reverseDir ? (ry2 - d1) : (r.y + d1);
              const [sx1, sz1] = to3(r.x + r.width * 0.25, c1);
              const y1 = fBaseY + 0.22 + (s + 1) * stepRise;
              const tg1 = new THREE.BoxGeometry(halfW, 0.22, stepRunH * 1.02);
              const tr1 = new THREE.Mesh(tg1, s % 2 === 0 ? stairMat : treadTopMat);
              tr1.position.set(sx1, y1, sz1);
              tr1.castShadow = true;
              fGroup.add(tr1);
              const te1 = new THREE.LineSegments(new THREE.EdgesGeometry(tg1), treadEdgeMat);
              te1.position.copy(tr1.position);
              fGroup.add(te1);

              const c2 = reverseDir ? (r.y + d1) : (ry2 - d1);
              const [sx2, sz2] = to3(r.x + r.width * 0.75, c2);
              const y2 = fBaseY + midRise + (s + 1) * stepRise;
              const tr2 = new THREE.Mesh(tg1, s % 2 === 0 ? stairMat : treadTopMat);
              tr2.position.set(sx2, y2, sz2);
              tr2.castShadow = true;
              fGroup.add(tr2);
              const te2 = new THREE.LineSegments(new THREE.EdgesGeometry(tg1), treadEdgeMat);
              te2.position.copy(tr2.position);
              fGroup.add(te2);
            }}
            // Sleek modern steel center divider rail (not a heavy dark wall)
            const [dvx, dvz] = to3(r.x + r.width / 2, r.y + r.height / 2);
            const divMat = new THREE.MeshStandardMaterial({{ color: 0x64748b, roughness: 0.4, metalness: 0.5 }});
            const div = new THREE.Mesh(new THREE.BoxGeometry(0.12, storyStride * 0.46, runTotal), divMat);
            div.position.set(dvx, fBaseY + midRise * 0.85, dvz);
            fGroup.add(div);
          }} else {{
            const [ex, ez] = to3(entryPos, r.y + r.height / 2);
            const botLand = new THREE.Mesh(new THREE.BoxGeometry(landingFt, 0.22, r.height - 0.1), landingMat);
            botLand.position.set(ex, fBaseY + 0.24, ez);
            fGroup.add(botLand);

            const [mx, mz] = to3(midPos, r.y + r.height / 2);
            const midLand = new THREE.Mesh(new THREE.BoxGeometry(landingFt, 0.26, r.height - 0.1), landingMat);
            midLand.position.set(mx, fBaseY + midRise, mz);
            midLand.castShadow = true;
            fGroup.add(midLand);

            const [ax, az] = to3(entryPos, r.y + r.height * 0.75);
            const topLand = new THREE.Mesh(new THREE.BoxGeometry(landingFt, 0.28, halfW + 0.15), landingMat);
            topLand.position.set(ax, fBaseY + storyStride - 0.14, az);
            fGroup.add(topLand);

            for (let s = 0; s < stepsHalf; s++) {{
              const d1 = landingFt + (s + 0.5) * stepRunH;
              const c1 = reverseDir ? (rx2 - d1) : (r.x + d1);
              const [sx1, sz1] = to3(c1, r.y + r.height * 0.25);
              const y1 = fBaseY + 0.22 + (s + 1) * stepRise;
              const tg1 = new THREE.BoxGeometry(stepRunH * 1.02, 0.22, halfW);
              const tr1 = new THREE.Mesh(tg1, s % 2 === 0 ? stairMat : treadTopMat);
              tr1.position.set(sx1, y1, sz1);
              fGroup.add(tr1);
              const te1 = new THREE.LineSegments(new THREE.EdgesGeometry(tg1), treadEdgeMat);
              te1.position.copy(tr1.position);
              fGroup.add(te1);

              const c2 = reverseDir ? (r.x + d1) : (rx2 - d1);
              const [sx2, sz2] = to3(c2, r.y + r.height * 0.75);
              const y2 = fBaseY + midRise + (s + 1) * stepRise;
              const tr2 = new THREE.Mesh(tg1, s % 2 === 0 ? stairMat : treadTopMat);
              tr2.position.set(sx2, y2, sz2);
              fGroup.add(tr2);
              const te2 = new THREE.LineSegments(new THREE.EdgesGeometry(tg1), treadEdgeMat);
              te2.position.copy(tr2.position);
              fGroup.add(te2);
            }}
          }}
          const stairLight = new THREE.PointLight(0xfff4df, 0.55, 22);
          stairLight.position.set(rx, fBaseY + storyStride * 0.72, rz);
          fGroup.add(stairLight);
        }} else {{
          // 1. Flat open entry landing (height = 0, NEVER blocks doorway!) + top arrival landing slab
          const startPos = reverseDir ? (alongY ? ry2 - landingFt / 2 : rx2 - landingFt / 2) : (alongY ? r.y + landingFt / 2 : r.x + landingFt / 2);
          const endPos = reverseDir ? (alongY ? r.y + landingFt / 2 : r.x + landingFt / 2) : (alongY ? ry2 - landingFt / 2 : rx2 - landingFt / 2);
          if (alongY) {{
            const [lx, lz] = to3(r.x + r.width / 2, startPos);
            const botLand = new THREE.Mesh(new THREE.BoxGeometry(r.width - 0.1, 0.22, landingFt), landingMat);
            botLand.position.set(lx, fBaseY + 0.24, lz);
            botLand.receiveShadow = true;
            fGroup.add(botLand);

            const [tx, tz] = to3(r.x + r.width / 2, endPos);
            const topLand = new THREE.Mesh(new THREE.BoxGeometry(r.width - 0.1, 0.3, landingFt), landingMat);
            topLand.position.set(tx, fBaseY + storyStride - 0.15, tz);
            topLand.castShadow = true;
            topLand.receiveShadow = true;
            fGroup.add(topLand);
          }} else {{
            const [lx, lz] = to3(startPos, r.y + r.height / 2);
            const botLand = new THREE.Mesh(new THREE.BoxGeometry(landingFt, 0.22, r.height - 0.1), landingMat);
            botLand.position.set(lx, fBaseY + 0.24, lz);
            botLand.receiveShadow = true;
            fGroup.add(botLand);

            const [tx, tz] = to3(endPos, r.y + r.height / 2);
            const topLand = new THREE.Mesh(new THREE.BoxGeometry(landingFt, 0.3, r.height - 0.1), landingMat);
            topLand.position.set(tx, fBaseY + storyStride - 0.15, tz);
            topLand.castShadow = true;
            topLand.receiveShadow = true;
            fGroup.add(topLand);
          }}

          // 2. Crisp warm-oak treads + bright white vertical risers + edge outlines (unmistakable from any angle!)
          for (let s = 0; s < steps; s++) {{
            const yStep = fBaseY + 0.22 + (s + 1) * rise;
            const distFromStart = landingFt + (s + 0.5) * stepRun;
            const coord2d = reverseDir
              ? ((alongY ? ry2 : rx2) - distFromStart)
              : ((alongY ? r.y : r.x) + distFromStart);
            const riserCoord2d = coord2d - dirSign * (stepRun * 0.45);
            if (alongY) {{
              const [sx, sz] = to3(r.x + r.width / 2, coord2d);
              const tGeo = new THREE.BoxGeometry(stairWidth, 0.24, stepRun * 1.02);
              const tread = new THREE.Mesh(tGeo, s % 2 === 0 ? stairMat : treadTopMat);
              tread.position.set(sx, yStep, sz);
              tread.castShadow = true;
              tread.receiveShadow = true;
              fGroup.add(tread);
              const tEdge = new THREE.LineSegments(new THREE.EdgesGeometry(tGeo), treadEdgeMat);
              tEdge.position.copy(tread.position);
              fGroup.add(tEdge);

              const [, rzRiser] = to3(r.x + r.width / 2, riserCoord2d);
              const riser = new THREE.Mesh(new THREE.BoxGeometry(stairWidth - 0.04, rise, 0.12), riserMat);
              riser.position.set(sx, yStep - rise / 2, rzRiser);
              riser.receiveShadow = true;
              fGroup.add(riser);
            }} else {{
              const [sx, sz] = to3(coord2d, r.y + r.height / 2);
              const tGeo = new THREE.BoxGeometry(stepRun * 1.02, 0.24, stairWidth);
              const tread = new THREE.Mesh(tGeo, s % 2 === 0 ? stairMat : treadTopMat);
              tread.position.set(sx, yStep, sz);
              tread.castShadow = true;
              tread.receiveShadow = true;
              fGroup.add(tread);
              const tEdge = new THREE.LineSegments(new THREE.EdgesGeometry(tGeo), treadEdgeMat);
              tEdge.position.copy(tread.position);
              fGroup.add(tEdge);

              const [rxRiser] = to3(riserCoord2d, r.y + r.height / 2);
              const riser = new THREE.Mesh(new THREE.BoxGeometry(0.12, rise, stairWidth - 0.04), riserMat);
              riser.position.set(rxRiser, yStep - rise / 2, sz);
              riser.receiveShadow = true;
              fGroup.add(riser);
            }}
          }}

          // 3. Diagonal central stringer spine + soft interior stairwell light so treads pop in shadow!
          const strLen = Math.hypot(runTotal, storyStride - rise);
          const slope = Math.atan2(storyStride - rise, runTotal) * dirSign;
          const stringer = new THREE.Mesh(new THREE.BoxGeometry(alongY ? 0.3 : strLen, 0.45, alongY ? strLen : 0.3), railMat);
          stringer.position.set(rx, fBaseY + storyStride / 2 - 0.25, rz);
          if (alongY) stringer.rotation.x = slope;
          else stringer.rotation.z = -slope;
          stringer.castShadow = true;
          fGroup.add(stringer);

          const stairLight = new THREE.PointLight(0xfff4df, 0.55, 22);
          stairLight.position.set(rx, fBaseY + storyStride * 0.72, rz);
          fGroup.add(stairLight);
        }}
      }} else {{
        // Top floor: NO stairs climbing into the sky — sleek glass/steel safety guard around open stairwell void!
        const barH = 2.8;
        const barT = 0.14;
        const guardMat = new THREE.MeshStandardMaterial({{ color: 0x94a3b8, transparent: true, opacity: 0.28 }});
        const rim = new THREE.LineSegments(
          new THREE.EdgesGeometry(new THREE.BoxGeometry(r.width - 0.15, 0.12, r.height - 0.15)),
          new THREE.LineBasicMaterial({{ color: 0x334155 }})
        );
        rim.position.set(rx, fBaseY + 0.22, rz);
        fGroup.add(rim);
        [
          [rx, rz - r.height / 2 + barT, r.width - 0.2, barT],
          [rx, rz + r.height / 2 - barT, r.width - 0.2, barT],
          [rx - r.width / 2 + barT, rz, barT, r.height - 0.2],
          [rx + r.width / 2 - barT, rz, barT, r.height - 0.2],
        ].forEach(([gmX, gmZ, gsx, gsz]) => {{
          const g = new THREE.Mesh(new THREE.BoxGeometry(gsx, barH, gsz), guardMat);
          g.position.set(gmX, fBaseY + 0.22 + barH / 2, gmZ);
          fGroup.add(g);
          const cap = new THREE.Mesh(new THREE.BoxGeometry(gsx, 0.14, gsz), railMat);
          cap.position.set(gmX, fBaseY + 0.22 + barH, gmZ);
          fGroup.add(cap);
        }});
      }}
    }} else if (isTerraceRoom(r)) {{
      // Outdoor Open Terrace: warm paved stone deck + crisp tile grid lines!
      const deck = new THREE.Mesh(
        new THREE.BoxGeometry(r.width - 0.04, 0.18, r.height - 0.04),
        new THREE.MeshStandardMaterial({{ color: 0xd6cfc2, roughness: 0.85 }})
      );
      deck.position.set(rx, fBaseY + 0.24, rz);
      deck.receiveShadow = true;
      fGroup.add(deck);
      const gridPts = [];
      const tStep = 2.5;
      const yGrid = fBaseY + 0.34;
      for (let gx = r.x + tStep; gx < r.x + r.width - 0.1; gx += tStep) {{
        const [xA, zA] = to3(gx, r.y);
        const [xB, zB] = to3(gx, r.y + r.height);
        gridPts.push(xA, yGrid, zA, xB, yGrid, zB);
      }}
      for (let gy = r.y + tStep; gy < r.y + r.height - 0.1; gy += tStep) {{
        const [xA, zA] = to3(r.x, gy);
        const [xB, zB] = to3(r.x + r.width, gy);
        gridPts.push(xA, yGrid, zA, xB, yGrid, zB);
      }}
      if (gridPts.length) {{
        const gGeo = new THREE.BufferGeometry();
        gGeo.setAttribute("position", new THREE.Float32BufferAttribute(gridPts, 3));
        fGroup.add(new THREE.LineSegments(gGeo, new THREE.LineBasicMaterial({{ color: 0xb0a698 }})));
      }}
    }} else {{
      const tile = new THREE.Mesh(
        new THREE.BoxGeometry(r.width - 0.04, 0.14, r.height - 0.04),
        new THREE.MeshStandardMaterial({{ color: new THREE.Color(r.color), roughness: 0.72 }})
      );
      tile.position.set(rx, fBaseY + 0.22, rz);
      tile.receiveShadow = true;
      fGroup.add(tile);
    }}

    if (r.room_type === "courtyard") {{
      // Subtle courtyard planter glow
      const treeTrunk = new THREE.Mesh(
        new THREE.CylinderGeometry(0.18, 0.24, 2.8, 8),
        new THREE.MeshStandardMaterial({{ color: 0x7c5a3b, roughness: 0.9 }})
      );
      treeTrunk.position.set(rx, fBaseY + 1.6, rz);
      treeTrunk.castShadow = true;
      fGroup.add(treeTrunk);
      const canopy = new THREE.Mesh(
        new THREE.SphereGeometry(Math.min(1.6, Math.min(r.width, r.height) * 0.28), 14, 10),
        new THREE.MeshStandardMaterial({{ color: 0x4ade80, roughness: 0.8 }})
      );
      canopy.position.set(rx, fBaseY + 3.2, rz);
      canopy.castShadow = true;
      fGroup.add(canopy);
    }}

    const sp = makeLabelSprite(r.name, `${{r.width.toFixed(1)}}'×${{r.height.toFixed(1)}}' • ${{Math.round(r.area)}} sf`);
    sp.position.set(rx, fBaseY + DATA.ceilingHeight + 1.05, rz);
    fLabelGroup.add(sp);
  }});

  // Upper floor slabs fitted STRICTLY to each floor's actual placed rooms (zero phantom slab over garden!)
  // with clean rectangular stairwell cutout so you can climb and look straight through G <-> 1F <-> 2F!
  if (totalStories > 1) {{
    const st = DATA.staircaseFootprint;
    for (let f = 1; f < totalStories; f++) {{
      const fRooms = DATA.rooms.filter((rm) => (rm.floor || 0) === f);
      if (!fRooms.length) continue;
      const fx0 = Math.min(...fRooms.map((rm) => rm.x));
      const fy0 = Math.min(...fRooms.map((rm) => rm.y));
      const fx1 = Math.max(...fRooms.map((rm) => rm.x + rm.width));
      const fy1 = Math.max(...fRooms.map((rm) => rm.y + rm.height));
      const env = {{ x: fx0, y: fy0, width: fx1 - fx0, height: fy1 - fy0 }};
      const sy = f * storyStride - 0.12;
      const fg = floorGroups[f];
      const addSlabRect = (x0, y0, w, h) => {{
        if (w <= 0.1 || h <= 0.1) return;
        const [sx, sz] = to3(x0 + w / 2, y0 + h / 2);
        const slab = new THREE.Mesh(new THREE.BoxGeometry(w, DATA.slabThickness || 0.5, h), slabMat);
        slab.position.set(sx, sy, sz);
        slab.castShadow = true;
        slab.receiveShadow = true;
        fg.add(slab);
      }};
      if (st) {{
        // Clamp stairwell cutout cleanly inside this floor's actual bounding box
        const hx0 = Math.max(env.x, st.x);
        const hy0 = Math.max(env.y, st.y);
        const hx1 = Math.min(env.x + env.width, st.x + st.width);
        const hy1 = Math.min(env.y + env.height, st.y + st.height);
        if (hx1 > hx0 + 0.1 && hy1 > hy0 + 0.1) {{
          addSlabRect(env.x, env.y, hx0 - env.x, env.height);
          addSlabRect(hx1, env.y, (env.x + env.width) - hx1, env.height);
          addSlabRect(hx0, env.y, hx1 - hx0, hy0 - env.y);
          addSlabRect(hx0, hy1, hx1 - hx0, (env.y + env.height) - hy1);
        }} else {{
          addSlabRect(env.x, env.y, env.width, env.height);
        }}
      }} else {{
        addSlabRect(env.x, env.y, env.width, env.height);
      }}
    }}
  }}

  // Wall & opening builder using per-floor clip-enabled materials
  const wallGroup = new THREE.Group();
  const glassGroup = new THREE.Group();
  const glassMat = floorGlassMats[0];

  const addBox = (parent, xMid, yBot, zMid, sx, sy, sz, mat) => {{
    if (sx <= 0.03 || sy <= 0.03 || sz <= 0.03) return;
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
    mesh.position.set(xMid, yBot + sy / 2, zMid);
    mesh.castShadow = mat !== glassMat && !Object.values(floorGlassMats).includes(mat);
    mesh.receiveShadow = true;
    parent.add(mesh);
  }};

  // Build each wall segment sliced cleanly by doors & windows on its own floor!
  // Exterior walls bordering ONLY an Open Terrace render as low 3.2 ft parapet walls + coping rail (no windows).
  const ptInRoomList = (mx, my, list) =>
    list.some((rm) => mx >= rm.x - 0.15 && mx <= rm.x + rm.width + 0.15 && my >= rm.y - 0.15 && my <= rm.y + rm.height + 0.15);

  DATA.walls.forEach((w) => {{
    const wf = w.floor || 0;
    const wfBaseY = floorY + wf * storyStride;
    const targetWallGroup = floorGroups[wf] || wallGroup;
    const isHoriz = Math.abs(w.y1 - w.y2) < 1e-3;
    const mat = w.is_exterior ? (floorWallMats[wf] || floorWallMats[0]) : (floorIntMats[wf] || floorIntMats[0]);
    const parapetMat = floorParapetMats[wf] || floorParapetMats[0];
    const copingMat = floorCopingMats[wf] || floorCopingMats[0];
    const doorFrameMat = floorDoorMats[wf] || floorDoorMats[0];
    const wfGlassMat = floorGlassMats[wf] || floorGlassMats[0];
    const thick = w.thickness_ft;
    const sMin = isHoriz ? Math.min(w.x1, w.x2) : Math.min(w.y1, w.y2);
    const sMax = isHoriz ? Math.max(w.x1, w.x2) : Math.max(w.y1, w.y2);
    const fixed = isHoriz ? w.y1 : w.x1;

    const wfRooms = DATA.rooms.filter((rm) => (rm.floor || 0) === wf);
    const wfTerraces = wfRooms.filter((rm) => isTerraceRoom(rm));
    const wfEnclosed = wfRooms.filter((rm) => !isTerraceRoom(rm));

    const placeSpan = (a, b2, y0, y1, m, targetGroup, customThick) => {{
      const len = b2 - a;
      if (len <= 0.04 || y1 <= y0) return;
      const mid = (a + b2) / 2;
      const tUse = customThick || thick;
      if (isHoriz) {{
        const [tx, tz] = to3(mid, fixed);
        addBox(targetGroup, tx, wfBaseY + y0, tz, len, y1 - y0, tUse, m);
      }} else {{
        const [tx, tz] = to3(fixed, mid);
        addBox(targetGroup, tx, wfBaseY + y0, tz, tUse, y1 - y0, len, m);
      }}
    }};

    // If this exterior wall borders any terrace on this floor, split at terrace/enclosed boundaries!
    const subSpans = [];
    if (w.is_exterior && wfTerraces.length) {{
      const cutSet = new Set([sMin, sMax]);
      wfRooms.forEach((rm) => {{
        const lo = isHoriz ? rm.x : rm.y;
        const hi = isHoriz ? rm.x + rm.width : rm.y + rm.height;
        if (lo > sMin + 0.02 && lo < sMax - 0.02) cutSet.add(lo);
        if (hi > sMin + 0.02 && hi < sMax - 0.02) cutSet.add(hi);
      }});
      const cuts = Array.from(cutSet).sort((p, q) => p - q);
      for (let i = 0; i < cuts.length - 1; i++) {{
        const a = cuts[i];
        const bSeg = cuts[i + 1];
        if (bSeg - a <= 0.04) continue;
        const midS = (a + bSeg) / 2;
        const mx = isHoriz ? midS : fixed;
        const my = isHoriz ? fixed : midS;
        const isParapet = ptInRoomList(mx, my, wfTerraces) && !ptInRoomList(mx, my, wfEnclosed);
        subSpans.push({{ a, b: bSeg, isParapet }});
      }}
    }} else {{
      subSpans.push({{ a: sMin, b: sMax, isParapet: false }});
    }}

    subSpans.forEach((seg) => {{
      if (seg.isParapet) {{
        // Low 3.2 ft stone parapet + top coping rail (zero windows on open terrace!)
        placeSpan(seg.a, seg.b, 0, PARAPET_H, parapetMat, targetWallGroup, Math.max(0.5, thick * 0.78));
        placeSpan(seg.a, seg.b, PARAPET_H, PARAPET_H + 0.18, copingMat, targetWallGroup, Math.max(0.62, thick * 0.96));
        return;
      }}

      const openings = [];
      DATA.doors.filter((d) => (d.floor || 0) === wf).forEach((d) => {{
        const isGarageGate = d.opening_type === "open_arch" && !d.room_b && !d.is_main_entrance;
        const topH = isGarageGate
          ? Math.max(8.5, H_WALL - 1.2)
          : (d.opening_type === "open_arch" ? Math.max(DOOR_H, H_WALL - 1.2) : DOOR_H);
        if (isHoriz && d.orientation === "horizontal" && Math.abs(d.y - fixed) <= tol && d.x >= seg.a - 0.1 && d.x <= seg.b + 0.1) {{
          openings.push({{ kind: "door", a: Math.max(seg.a, d.x - d.width_ft / 2), b: Math.min(seg.b, d.x + d.width_ft / 2), y0: 0, y1: topH, main: d.is_main_entrance, garage: isGarageGate }});
        }} else if (!isHoriz && d.orientation === "vertical" && Math.abs(d.x - fixed) <= tol && d.y >= seg.a - 0.1 && d.y <= seg.b + 0.1) {{
          openings.push({{ kind: "door", a: Math.max(seg.a, d.y - d.width_ft / 2), b: Math.min(seg.b, d.y + d.width_ft / 2), y0: 0, y1: topH, main: d.is_main_entrance, garage: isGarageGate }});
        }}
      }});
      DATA.windows.filter((win) => (win.floor || 0) === wf).forEach((win) => {{
        if (isHoriz && win.orientation === "horizontal" && Math.abs(win.y - fixed) <= tol && win.x >= seg.a - 0.1 && win.x <= seg.b + 0.1) {{
          openings.push({{ kind: "window", a: Math.max(seg.a, win.x - win.width_ft / 2), b: Math.min(seg.b, win.x + win.width_ft / 2), y0: win.sill_height_ft, y1: Math.min(H_WALL - 0.6, win.sill_height_ft + win.height_ft) }});
        }} else if (!isHoriz && win.orientation === "vertical" && Math.abs(win.x - fixed) <= tol && win.y >= seg.a - 0.1 && win.y <= seg.b + 0.1) {{
          openings.push({{ kind: "window", a: Math.max(seg.a, win.y - win.width_ft / 2), b: Math.min(seg.b, win.y + win.width_ft / 2), y0: win.sill_height_ft, y1: Math.min(H_WALL - 0.6, win.sill_height_ft + win.height_ft) }});
        }}
      }});

      openings.sort((o1, o2) => o1.a - o2.a);

      let cursor = seg.a;
      openings.forEach((op) => {{
        if (op.a > cursor + 0.03) {{
          placeSpan(cursor, op.a, 0, H_WALL, mat, targetWallGroup);
        }}
        if (op.y0 > 0.05) {{
          placeSpan(op.a, op.b, 0, op.y0, mat, targetWallGroup);
        }}
        if (H_WALL > op.y1 + 0.05) {{
          placeSpan(op.a, op.b, op.y1, H_WALL, mat, targetWallGroup);
        }}
        if (op.kind === "window") {{
          const mid = (op.a + op.b) / 2;
          const targetGlassGroup = floorGlassGroups[wf] || glassGroup;
          if (isHoriz) {{
            const [tx, tz] = to3(mid, fixed);
            addBox(targetGlassGroup, tx, wfBaseY + op.y0, tz, op.b - op.a, op.y1 - op.y0, 0.14, wfGlassMat);
          }} else {{
            const [tx, tz] = to3(fixed, mid);
            addBox(targetGlassGroup, tx, wfBaseY + op.y0, tz, 0.14, op.y1 - op.y0, op.b - op.a, wfGlassMat);
          }}
        }} else if (op.garage) {{
          // Crisp dark-metal garage portal frame & lintel for exterior Car Parking entry
          placeSpan(op.a, op.a + 0.3, 0, op.y1, floorCopingMats[wf] || copingMat, targetWallGroup);
          placeSpan(op.b - 0.3, op.b, 0, op.y1, floorCopingMats[wf] || copingMat, targetWallGroup);
          placeSpan(op.a, op.b, op.y1 - 0.3, op.y1, floorCopingMats[wf] || copingMat, targetWallGroup);
        }} else if (op.main) {{
          placeSpan(op.a, op.a + 0.25, 0, op.y1, doorFrameMat, targetWallGroup);
          placeSpan(op.b - 0.25, op.b, 0, op.y1, doorFrameMat, targetWallGroup);
          placeSpan(op.a, op.b, op.y1 - 0.25, op.y1, doorFrameMat, targetWallGroup);
        }}
        cursor = Math.max(cursor, op.b);
      }});

      if (seg.b > cursor + 0.03) {{
        placeSpan(cursor, seg.b, 0, H_WALL, mat, targetWallGroup);
      }}
    }});
  }});

  // Concrete driveway apron connecting exterior Car Parking gate toward the road!
  DATA.doors
    .filter((d) => (d.floor || 0) === 0 && d.opening_type === "open_arch" && !d.room_b && !d.is_main_entrance)
    .forEach((gd) => {{
      if (gd.orientation === "horizontal" && gd.y > 0.2) {{
        const apronLen = gd.y + 0.2;
        const [ax, az] = to3(gd.x, gd.y / 2);
        const apron = new THREE.Mesh(
          new THREE.BoxGeometry(gd.width_ft, 0.1, apronLen),
          new THREE.MeshStandardMaterial({{ color: 0xcbd5e1, roughness: 0.92 }})
        );
        apron.position.set(ax, 0.11, az);
        apron.receiveShadow = true;
        gardenGroup.add(apron);
      }}
    }});

  scene.add(wallGroup);
  scene.add(glassGroup);

  // Enable local clipping planes — slider ALWAYS represents SINGLE-FLOOR wall height (2.0..H_WALL)!
  // Dragging it adjusts BOTH Ground & First Floor wall heights simultaneously inside each story.
  renderer.localClippingEnabled = true;

  const slider = document.getElementById("wall-slider");
  const htVal = document.getElementById("ht-val");
  const applyPerFloorWallHeight = (val) => {{
    htVal.textContent = val.toFixed(1);
    for (let f = 0; f < totalStories; f++) {{
      floorClipPlanes[f].constant = floorY + f * storyStride + val + 0.08;
      floorLabelGroups[f].children.forEach((sp) => {{
        sp.position.y = f * storyStride + Math.max(val, 2.5) + 1.05;
      }});
    }}
  }};

  slider.min = "1.5";
  slider.max = String(H_WALL.toFixed(1));
  slider.value = String(H_WALL.toFixed(1));
  applyPerFloorWallHeight(H_WALL);

  // Dynamic HUD floor selector for multi-floor duplex / triplex models
  if (totalStories > 1) {{
    const fp = document.createElement("div");
    fp.className = "panel";
    const mkBtn = (lbl, val, act) => {{
      const bt = document.createElement("button");
      bt.textContent = lbl;
      if (act) bt.classList.add("active");
      bt.onclick = () => {{
        activeFloor = val;
        fp.querySelectorAll("button").forEach((x) => x.classList.remove("active"));
        bt.classList.add("active");
        for (let f = 0; f < totalStories; f++) {{
          const show = val === -1 || f <= val;
          floorGroups[f].visible = show;
          floorGlassGroups[f].visible = show && glassEnabled;
          floorLabelGroups[f].visible = labelsEnabled && (val === -1 || f === val);
        }}
        applyPerFloorWallHeight(parseFloat(slider.value));
      }};
      fp.appendChild(bt);
    }};
    mkBtn("All", -1, true);
    for (let f = 0; f < totalStories; f++) mkBtn(f === 0 ? "G" : `${{f}}F`, f, false);
    document.getElementById("hud").appendChild(fp);
  }}

  // Camera presets
  const maxDim = Math.max(DATA.plotWidth, DATA.plotLength);
  const setCameraPreset = (mode) => {{
    document.querySelectorAll("#hud .panel:first-child button").forEach((el) => el.classList.remove("active"));
    if (mode === "persp") {{
      camera.position.set(maxDim * 0.85, maxDim * 0.72, maxDim * 0.95);
      document.getElementById("btn-persp").classList.add("active");
    }} else if (mode === "top") {{
      camera.position.set(0, maxDim * 1.45, 0.01);
      document.getElementById("btn-top").classList.add("active");
    }} else if (mode === "front") {{
      camera.position.set(0, maxDim * 0.36, maxDim * 1.25);
      document.getElementById("btn-front").classList.add("active");
    }} else if (mode === "iso") {{
      camera.position.set(-maxDim * 0.85, maxDim * 0.78, -maxDim * 0.92);
      document.getElementById("btn-iso").classList.add("active");
    }}
    controls.target.set(0, 2.0, 0);
    controls.update();
  }};
  setCameraPreset("persp");

  document.getElementById("btn-persp").onclick = () => setCameraPreset("persp");
  document.getElementById("btn-top").onclick = () => setCameraPreset("top");
  document.getElementById("btn-front").onclick = () => setCameraPreset("front");
  document.getElementById("btn-iso").onclick = () => setCameraPreset("iso");

  slider.oninput = () => {{
    applyPerFloorWallHeight(parseFloat(slider.value));
  }};

  const toggleBtn = (id, fn) => {{
    const btn = document.getElementById(id);
    btn.onclick = () => {{
      const active = btn.classList.toggle("active");
      fn(active);
    }};
  }};
  const fenceSlider = document.getElementById("fence-slider");
  const fenceVal = document.getElementById("fence-val");
  const fenceBtn = document.getElementById("btn-fence");
  fenceSlider.oninput = () => {{
    const val = parseFloat(fenceSlider.value);
    fenceVal.textContent = val.toFixed(1);
    fenceTargetScale = val / maxFenceH;
    fenceBtn.classList.toggle("active", val > 0.05);
  }};
  fenceBtn.onclick = () => {{
    const emerging = fenceTargetScale < 0.05;
    const nextFt = emerging ? 5.0 : 0.0;
    fenceSlider.value = String(nextFt);
    fenceVal.textContent = nextFt.toFixed(1);
    fenceTargetScale = nextFt / maxFenceH;
    fenceBtn.classList.toggle("active", emerging);
  }};

  toggleBtn("btn-labels", (on) => {{
    labelsEnabled = on;
    for (let f = 0; f < totalStories; f++) {{
      floorLabelGroups[f].visible = on && (activeFloor === -1 || f === activeFloor);
    }}
  }});
  toggleBtn("btn-glass", (on) => {{
    glassEnabled = on;
    for (let f = 0; f < totalStories; f++) {{
      floorGlassGroups[f].visible = on && (activeFloor === -1 || f <= activeFloor);
    }}
  }});
  toggleBtn("btn-wire", (on) => {{ allWallMaterials.forEach((m) => {{ m.wireframe = on; }}); }});
  toggleBtn("btn-spin", (on) => {{ controls.autoRotate = on; controls.autoRotateSpeed = 1.2; }});

  window.addEventListener("resize", () => {{
    const nw = container.clientWidth || window.innerWidth;
    const nh = container.clientHeight || {height_px};
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    renderer.setSize(nw, nh);
  }});

  const animate = () => {{
    requestAnimationFrame(animate);
    controls.update();
    // Smoothly collapse / emerge the compound fence & gate
    if (Math.abs(fenceCurrentScale - fenceTargetScale) > 0.002) {{
      fenceCurrentScale += (fenceTargetScale - fenceCurrentScale) * 0.14;
      fenceGroup.scale.y = Math.max(0.001, fenceCurrentScale);
      fenceGroup.visible = fenceCurrentScale > 0.015;
    }} else {{
      fenceGroup.visible = fenceTargetScale > 0.015;
    }}
    updateCompass();
    renderer.render(scene, camera);
  }};
  updateCompass();
  animate();
}})();
</script>
</body>
</html>
"""
