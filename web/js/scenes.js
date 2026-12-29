// All 7 interactive 3D acts for the Crosstalk Causal Observatory (Three.js r170).
import * as THREE from "three";
import {
  createBioCoreMaterial,
  createDatumFloorMaterial,
  createGlowPointMaterial,
  createManifoldMaterial,
} from "./shaders.js";

const COLORS = {
  cyan: new THREE.Color("#38bdf8"),
  emerald: new THREE.Color("#10b981"),
  amber: new THREE.Color("#f59e0b"),
  crimson: new THREE.Color("#f43f5e"),
  violet: new THREE.Color("#a78bfa"),
  pearl: new THREE.Color("#f8fafc"),
  slate: new THREE.Color("#64748b"),
};

/** Camera presets & Swiss editorial narrations for all 7 acts + Director Tour. */
export const ACT_DEFS = [
  {
    id: 0,
    key: "theatre",
    short: "Theatre",
    title: "Act I · Causal Interference Theatre",
    copy: "Three clinical AI models share one patient physiology core. Model A's alerts trigger care that changes Model B's outcomes — creating an apparent accuracy drop even when B's true skill is intact.",
    camPos: [0, 10.2, 26.8],
    camTarget: [0, 1.5, 0],
  },
  {
    id: 1,
    key: "river",
    short: "River",
    title: "Act II · Counterfactual Twin River",
    copy: "Common Random Numbers pair the same patients across parallel worlds: g_on (upper glass stratum) vs g_off (lower stratum). Emerald vertical tethers mark prevented 14-day mortalities.",
    camPos: [2.8, 7.6, 26.0],
    camTarget: [0, 0.8, 0],
  },
  {
    id: 2,
    key: "coverage",
    short: "Coverage",
    title: "Act III · Doubly Robust Coverage Manifold & RD Cliff",
    copy: "Cross-fitted AIPW hugs the emerald [0.90, 0.97] acceptance band across sample sizes while confounded Naive monitoring collapses. Right: local-linear RD recovers the jump at threshold τ_A.",
    camPos: [-0.4, 11.4, 27.2],
    camTarget: [0, 1.3, 0],
  },
  {
    id: 3,
    key: "gate",
    short: "Gate",
    title: "Act IV · Retraining Gate & Always-Valid E-Process",
    copy: "A 12-blade mechanical iris stays LOCKED (emerald) when apparent drop is explained by Model A, and OPENS (crimson) only for true drift. Flanking ribbons compare fixed-sample vs betting e-process false alarms.",
    camPos: [0, 5.8, 22.8],
    camTarget: [0, 1.9, 0],
  },
  {
    id: 4,
    key: "shapley",
    short: "Shapley",
    title: "Act V · Exact 2^K Shapley Attribution Prism",
    copy: "When Model A (AKI) and Model C (Sepsis) run concurrently alongside Model B, exact coalition evaluation decomposes B's shift into upstream Shapley attributions φ_A and φ_C plus any non-additivity gap.",
    camPos: [9.5, 7.2, 18.8],
    camTarget: [0, 1.6, 0],
  },
  {
    id: 5,
    key: "seismometer",
    short: "Seismo",
    title: "Act VI · Seismometer vs Crosstalk & Power/MDE Surface",
    copy: "Left: single-model monitoring (Epic Seismometer schema) fires on raw drop; Crosstalk attributes upstream Δ_app. Right: MDE landscape marks ELAIA-1 (n=6,030) and ELAIA-2 (n=5,060) detection limits.",
    camPos: [0.0, 9.8, 27.2],
    camTarget: [0, 1.3, 0],
  },
  {
    id: 6,
    key: "elaia",
    short: "ELAIA",
    title: "Act VII · Pre-Registered ELAIA Track & CDS Hooks Stream",
    copy: "Hospital-stratified forest sculpture (clearly marked SYNTHETIC DRY-RUN — pending real Dryad download). Fire Accept/Override cards to stream real HL7 CDS Hooks v2.0.1 feedback packets.",
    camPos: [0, 6.2, 22.2],
    camTarget: [0, 1.5, 0],
  },
];

function makeGlassMaterial(tint, opacity = 0.24, roughness = 0.14) {
  return new THREE.MeshPhysicalMaterial({
    color: tint,
    emissive: tint,
    emissiveIntensity: 0.18,
    metalness: 0.08,
    roughness,
    transmission: 0.72,
    ior: 1.48,
    thickness: 1.1,
    transparent: true,
    opacity,
    clearcoat: 1.0,
    clearcoatRoughness: 0.08,
  });
}

function makeTitaniumMaterial(color = "#1e293b") {
  return new THREE.MeshStandardMaterial({
    color,
    metalness: 0.86,
    roughness: 0.26,
  });
}

/** Create curved particle stream along a Cubic/Quadratic Bezier curve. */
function buildCurveStream(curve, count, colorHex, size = 8.5, speed = 0.24) {
  const geo = new THREE.BufferGeometry();
  const pos = new Float32Array(count * 3);
  const col = new Float32Array(count * 3);
  const scales = new Float32Array(count);
  const phases = new Float32Array(count);
  const c = new THREE.Color(colorHex);

  for (let i = 0; i < count; i++) {
    const t = i / count;
    phases[i] = t + Math.random() * 0.04;
    const p = curve.getPoint(t);
    pos[i * 3] = p.x;
    pos[i * 3 + 1] = p.y;
    pos[i * 3 + 2] = p.z;
    const jitter = 0.85 + 0.3 * Math.random();
    col[i * 3] = Math.min(1, c.r * jitter);
    col[i * 3 + 1] = Math.min(1, c.g * jitter);
    col[i * 3 + 2] = Math.min(1, c.b * jitter);
    scales[i] = 0.65 + 0.85 * Math.random();
  }
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geo.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
  geo.setAttribute("aScale", new THREE.BufferAttribute(scales, 1));
  const mat = createGlowPointMaterial(size, 0.88);
  const pts = new THREE.Points(geo, mat);

  // Subtle glowing guide filament
  const tubeGeo = new THREE.TubeGeometry(curve, 64, 0.022, 8, false);
  const tubeMat = new THREE.MeshBasicMaterial({
    color: colorHex,
    transparent: true,
    opacity: 0.24,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  const tube = new THREE.Mesh(tubeGeo, tubeMat);

  const group = new THREE.Group();
  group.add(tube, pts);
  return {
    group,
    curve,
    pts,
    tube,
    phases,
    speed,
    count,
    strength: 1.0,
    update(time, activeStrength) {
      this.strength = activeStrength;
      const arr = geo.attributes.position.array;
      const s = Math.max(0.0, activeStrength);
      pts.material.uniforms.uOpacity.value = Math.min(0.95, 0.1 + s * 0.85);
      tube.material.opacity = Math.min(0.38, 0.04 + s * 0.28);
      for (let i = 0; i < count; i++) {
        const u = (phases[i] + time * speed * (0.4 + 0.8 * s)) % 1.0;
        const p = curve.getPoint(u);
        arr[i * 3] = p.x;
        arr[i * 3 + 1] = p.y;
        arr[i * 3 + 2] = p.z;
      }
      geo.attributes.position.needsUpdate = true;
    },
  };
}

/** Build a sculpted floating model monolith tower with halo rings. */
function buildModelMonolith(colorHex, height = 3.6) {
  const g = new THREE.Group();
  const baseRing = new THREE.Mesh(
    new THREE.TorusGeometry(1.15, 0.045, 16, 64),
    new THREE.MeshStandardMaterial({
      color: colorHex,
      emissive: colorHex,
      emissiveIntensity: 1.15,
      roughness: 0.2,
      metalness: 0.7,
    })
  );
  baseRing.rotation.x = Math.PI / 2;
  baseRing.position.y = 0.08;

  const plinth = new THREE.Mesh(
    new THREE.CylinderGeometry(0.92, 1.12, 0.26, 6),
    makeTitaniumMaterial("#0f172a")
  );
  plinth.position.y = 0.13;

  const crystal = new THREE.Mesh(
    new THREE.OctahedronGeometry(0.78, 0),
    makeGlassMaterial(colorHex, 0.36, 0.08)
  );
  crystal.scale.set(0.92, height * 0.44, 0.92);
  crystal.position.y = height * 0.52 + 0.25;

  const innerCore = new THREE.Mesh(
    new THREE.CylinderGeometry(0.14, 0.14, height * 0.62, 16),
    new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
    })
  );
  innerCore.position.y = height * 0.52 + 0.25;

  const wire = new THREE.LineSegments(
    new THREE.EdgesGeometry(crystal.geometry),
    new THREE.LineBasicMaterial({ color: colorHex, transparent: true, opacity: 0.48 })
  );
  wire.scale.copy(crystal.scale);
  wire.position.copy(crystal.position);

  const halo = new THREE.Mesh(
    new THREE.TorusGeometry(1.22, 0.032, 12, 72),
    new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: 0.8,
      blending: THREE.AdditiveBlending,
    })
  );
  halo.rotation.x = Math.PI / 2;
  halo.position.y = height * 0.56 + 0.25;

  const outerHalo = new THREE.Mesh(
    new THREE.TorusGeometry(1.52, 0.022, 12, 72),
    new THREE.MeshBasicMaterial({
      color: "#10b981",
      transparent: true,
      opacity: 0.55,
      blending: THREE.AdditiveBlending,
    })
  );
  outerHalo.rotation.x = Math.PI / 2;
  outerHalo.position.y = height * 0.56 + 0.25;

  g.add(baseRing, plinth, crystal, innerCore, wire, halo, outerHalo);
  return { group: g, crystal, wire, halo, outerHalo, innerCore, baseRing };
}

/** Build a continuous 3D heightfield surface geometry from a 2D matrix z[row][col]. */
function buildHeightfield(matrix, width, depth, yScale, yOffset = 0, subX = 48, subZ = 36) {
  const rows = matrix.length;
  const cols = matrix[0].length;
  const geo = new THREE.PlaneGeometry(width, depth, subX, subZ);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const u = (x / width + 0.5) * (cols - 1);
    const v = (z / depth + 0.5) * (rows - 1);
    const c0 = Math.max(0, Math.min(cols - 2, Math.floor(u)));
    const r0 = Math.max(0, Math.min(rows - 2, Math.floor(v)));
    const fu = Math.max(0, Math.min(1, u - c0));
    const fv = Math.max(0, Math.min(1, v - r0));
    const z00 = matrix[r0][c0];
    const z10 = matrix[r0][c0 + 1];
    const z01 = matrix[r0 + 1][c0];
    const z11 = matrix[r0 + 1][c0 + 1];
    const val =
      z00 * (1 - fu) * (1 - fv) +
      z10 * fu * (1 - fv) +
      z01 * (1 - fu) * fv +
      z11 * fu * fv;
    pos.setY(i, val * yScale + yOffset);
  }
  geo.computeVertexNormals();
  return geo;
}

export class ObservatoryScenes {
  constructor(scene, labelLayer) {
    this.scene = scene;
    this.labelLayer = labelLayer;
    this.groups = [];
    this.labels = []; // { el, obj3d or pos: THREE.Vector3, act: number }
    this.pickables = []; // for Act 2 twin raycasting
    this.worldMode = "on"; // "on" | "off" | "delta"
    this.timeCursor = 0.55;
    this.cdsPackets = []; // flying CDS Hooks packet meshes

    // Shared calibrated datum floor + deep parallax ambient clinical dust
    this.datumMat = createDatumFloorMaterial();
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(58, 58), this.datumMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.02;
    this.scene.add(floor);

    this._buildAmbientDust();
    this._buildAct1Theatre();
    this._buildAct2River();
    this._buildAct3CoverageAndRD();
    this._buildAct4RetrainingGate();
    this._buildAct5ShapleyPrism();
    this._buildAct6SeismometerAndMDE();
    this._buildAct7ElaiaAndCDS();

    this.setAct(0);
  }

  _regLabel(act, pos, title, sub = "", tone = "") {
    const el = document.createElement("div");
    el.className = `scene-label ${tone}`;
    el.innerHTML = `${title}${sub ? `<span class="sub">${sub}</span>` : ""}`;
    this.labelLayer.appendChild(el);
    const entry = { act, pos: pos.clone(), el, title, sub };
    this.labels.push(entry);
    return entry;
  }

  _buildAmbientDust() {
    const count = 420;
    const pos = new Float32Array(count * 3);
    const col = new Float32Array(count * 3);
    const sc = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const r = 10 + Math.random() * 28;
      const theta = Math.random() * Math.PI * 2;
      pos[i * 3] = Math.cos(theta) * r;
      pos[i * 3 + 1] = -1 + Math.random() * 14;
      pos[i * 3 + 2] = Math.sin(theta) * r;
      const c = i % 3 === 0 ? COLORS.cyan : i % 3 === 1 ? COLORS.emerald : COLORS.violet;
      col[i * 3] = c.r * 0.55;
      col[i * 3 + 1] = c.g * 0.55;
      col[i * 3 + 2] = c.b * 0.55;
      sc[i] = 0.35 + Math.random() * 0.7;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("aColor", new THREE.BufferAttribute(col, 3));
    geo.setAttribute("aScale", new THREE.BufferAttribute(sc, 1));
    this.dust = new THREE.Points(geo, createGlowPointMaterial(4.0, 0.42));
    this.scene.add(this.dust);
  }

  // ── Act I: Causal Interference Theatre ────────────────────────────────────
  _buildAct1Theatre() {
    const g = new THREE.Group();
    this.scene.add(g);
    this.groups.push(g);

    // Central Patient Physiology Bio-Core + precision gyroscope gimbals
    this.bioCoreMat = createBioCoreMaterial();
    this.bioCore = new THREE.Mesh(new THREE.IcosahedronGeometry(1.42, 6), this.bioCoreMat);
    this.bioCore.position.set(0, 2.05, 0);
    g.add(this.bioCore);

    this.bioShell = new THREE.Mesh(
      new THREE.IcosahedronGeometry(1.66, 2),
      new THREE.MeshBasicMaterial({
        color: "#7dd3fc",
        wireframe: true,
        transparent: true,
        opacity: 0.14,
      })
    );
    this.bioShell.position.set(0, 2.05, 0);
    g.add(this.bioShell);

    this.gimbalA = new THREE.Mesh(
      new THREE.TorusGeometry(2.02, 0.018, 12, 96),
      new THREE.MeshBasicMaterial({ color: "#38bdf8", transparent: true, opacity: 0.42 })
    );
    this.gimbalA.position.set(0, 2.05, 0);
    this.gimbalA.rotation.x = Math.PI * 0.34;
    this.gimbalB = new THREE.Mesh(
      new THREE.TorusGeometry(2.62, 0.014, 12, 96),
      new THREE.MeshBasicMaterial({ color: "#10b981", transparent: true, opacity: 0.28 })
    );
    this.gimbalB.position.set(0, 2.05, 0);
    this.gimbalB.rotation.y = Math.PI * 0.25;
    g.add(this.gimbalA, this.gimbalB);

    // Clinician Adherence Gate Ring
    this.adherenceRing = new THREE.Mesh(
      new THREE.TorusGeometry(2.35, 0.055, 20, 96),
      new THREE.MeshStandardMaterial({
        color: "#38bdf8",
        emissive: "#0ea5e9",
        emissiveIntensity: 0.9,
        metalness: 0.85,
        roughness: 0.18,
      })
    );
    this.adherenceRing.rotation.x = Math.PI / 2;
    this.adherenceRing.position.set(0, 2.05, 0);
    g.add(this.adherenceRing);

    // Capacity Pool expanding ring (Channel 3)
    this.capacityRing = new THREE.Mesh(
      new THREE.TorusGeometry(3.45, 0.04, 16, 128),
      new THREE.MeshBasicMaterial({
        color: "#f43f5e",
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
      })
    );
    this.capacityRing.rotation.x = Math.PI / 2;
    this.capacityRing.position.set(0, 0.25, 0);
    g.add(this.capacityRing);

    // Alert Fatigue wave ring (Channel 2)
    this.fatigueRing = new THREE.Mesh(
      new THREE.TorusGeometry(1.9, 0.032, 16, 96),
      new THREE.MeshBasicMaterial({
        color: "#f59e0b",
        transparent: true,
        opacity: 0.0,
        blending: THREE.AdditiveBlending,
      })
    );
    this.fatigueRing.rotation.x = Math.PI / 2;
    this.fatigueRing.position.set(-5.2, 2.1, 2.4);
    g.add(this.fatigueRing);

    // Three monumental Model Monoliths
    this.monoA = buildModelMonolith("#38bdf8", 3.5);
    this.monoA.group.position.set(-5.2, 0, 2.4);
    this.monoB = buildModelMonolith("#10b981", 4.1);
    this.monoB.group.position.set(5.2, 0, 0.4);
    this.monoC = buildModelMonolith("#a78bfa", 3.2);
    this.monoC.group.position.set(-1.3, 0, -5.0);
    g.add(this.monoA.group, this.monoB.group, this.monoC.group);

    // Curved GPU Particle Streams for all 5 interaction channels
    const pA = new THREE.Vector3(-5.2, 2.15, 2.4);
    const pCore = new THREE.Vector3(0, 2.05, 0);
    const pB = new THREE.Vector3(5.2, 2.5, 0.4);
    const pC = new THREE.Vector3(-1.3, 1.9, -5.0);

    this.streamTreatAC = buildCurveStream(
      new THREE.QuadraticBezierCurve3(pA, new THREE.Vector3(-2.6, 4.1, 2.5), pCore),
      110, "#38bdf8", 8.5, 0.28
    );
    this.streamTreatCB = buildCurveStream(
      new THREE.QuadraticBezierCurve3(pCore, new THREE.Vector3(2.8, 3.6, 0.8), pB),
      110, "#10b981", 8.5, 0.26
    );
    this.streamSepsis = buildCurveStream(
      new THREE.QuadraticBezierCurve3(pC, new THREE.Vector3(-0.4, 3.8, -2.5), pCore),
      75, "#a78bfa", 7.2, 0.22
    );
    this.streamScoreChain = buildCurveStream(
      new THREE.QuadraticBezierCurve3(pA, new THREE.Vector3(0.1, 5.4, -0.5), pB),
      70, "#f59e0b", 7.5, 0.34
    );
    this.streamDocDrift = buildCurveStream(
      new THREE.QuadraticBezierCurve3(
        new THREE.Vector3(-3.0, 0.7, 4.5),
        new THREE.Vector3(1.2, 0.9, 4.4),
        pB
      ),
      65, "#ec4899", 6.5, 0.16
    );
    g.add(
      this.streamTreatAC.group,
      this.streamTreatCB.group,
      this.streamSepsis.group,
      this.streamScoreChain.group,
      this.streamDocDrift.group
    );

    // Floating crisp telemetry labels
    this.lblA = this._regLabel(0, new THREE.Vector3(-5.2, 4.5, 2.4), "MODEL A · AKI ALERT", "S_A > τ_A", "cyan");
    this.lblB = this._regLabel(0, new THREE.Vector3(5.2, 5.1, 0.4), "MODEL B · 14D MORTALITY", "Target Monitor", "emerald");
    this.lblC = this._regLabel(0, new THREE.Vector3(-1.3, 4.2, -5.0), "MODEL C · SEPSIS ESC.", "Concurrent Model", "violet");
    this.lblCore = this._regLabel(0, new THREE.Vector3(0, 4.0, 0), "PATIENT CORE & CLINICIAN GATE", "H_t → T_t → Y", "");
  }

  // ── Act II: Counterfactual Twin River ─────────────────────────────────────
  _buildAct2River() {
    const g = new THREE.Group();
    this.scene.add(g);
    this.groups.push(g);
    this.riverGroup = new THREE.Group();
    g.add(this.riverGroup);

    // Twin translucent parallel universe strata
    const plateMat = (colorHex) =>
      new THREE.MeshBasicMaterial({
        color: colorHex,
        transparent: true,
        opacity: 0.06,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
    const upper = new THREE.Mesh(new THREE.PlaneGeometry(15.5, 8.2), plateMat("#38bdf8"));
    upper.rotation.x = -Math.PI / 2;
    upper.position.y = 2.6;
    const lower = new THREE.Mesh(new THREE.PlaneGeometry(15.5, 8.2), plateMat("#64748b"));
    lower.rotation.x = -Math.PI / 2;
    lower.position.y = -0.3;
    const upperEdge = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(15.5, 8.2)),
      new THREE.LineBasicMaterial({ color: "#38bdf8", transparent: true, opacity: 0.35 })
    );
    upperEdge.rotation.x = -Math.PI / 2;
    upperEdge.position.y = 2.6;
    const lowerEdge = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.PlaneGeometry(15.5, 8.2)),
      new THREE.LineBasicMaterial({ color: "#94a3b8", transparent: true, opacity: 0.28 })
    );
    lowerEdge.rotation.x = -Math.PI / 2;
    lowerEdge.position.y = -0.3;

    g.add(upper, lower, upperEdge, lowerEdge);

    // Sweeping Time Laser Curtain (t = 0 → 12)
    this.timeCurtain = new THREE.Mesh(
      new THREE.PlaneGeometry(8.5, 4.4),
      new THREE.MeshBasicMaterial({
        color: "#38bdf8",
        transparent: true,
        opacity: 0.14,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
    );
    this.timeCurtain.rotation.y = Math.PI / 2;
    this.timeCurtain.position.set(0, 1.3, 0);
    g.add(this.timeCurtain);

    this._regLabel(1, new THREE.Vector3(-6.2, 3.6, 0), "STRATUM g_on", "Model A Deployed", "cyan");
    this._regLabel(1, new THREE.Vector3(-6.2, 0.35, 0), "STRATUM g_off", "Model A Silent", "");
    this.lblRiverTethers = this._regLabel(1, new THREE.Vector3(6.2, 1.5, 0), "CRN TWIN TETHERS", "Emerald = Prevented Death", "emerald");
  }

  rebuildRiver(twins) {
    this.riverGroup.clear();
    this.pickables = [];
    if (!twins || !twins.length) return;

    const maxDraw = Math.min(110, twins.length);
    const tetherPos = [];
    const tetherCol = [];
    const preventedCount = twins.filter((d) => d.y_off === 1 && d.y_on === 0).length;
    this.lblRiverTethers.el.innerHTML = `CRN TWIN TETHERS<span class="sub">${preventedCount} sample lives saved (emerald)</span>`;

    // Animated flow pulses gliding along patient trajectories
    this.riverPulseGroup = new THREE.Group();
    this.riverPulseData = [];
    this.riverGroup.add(this.riverPulseGroup);

    const nodeGeo = new THREE.SphereGeometry(0.1, 10, 10);
    const pulseGeo = new THREE.SphereGeometry(0.065, 8, 8);
    for (let i = 0; i < maxDraw; i++) {
      const d = twins[i];
      const z = ((i / maxDraw) - 0.5) * 7.2;
      const ptsOn = [];
      const ptsOff = [];
      const steps = d.sb_on.length;
      for (let t = 0; t < steps; t++) {
        const x = (t / Math.max(1, steps - 1) - 0.5) * 14.0;
        ptsOn.push(new THREE.Vector3(x, 2.6 + (d.sb_on[t] - 0.35) * 2.1, z));
        ptsOff.push(new THREE.Vector3(x, -0.3 + (d.sb_off[t] - 0.35) * 2.1, z));
      }
      const saved = d.y_off === 1 && d.y_on === 0;
      const deadBoth = d.y_off === 1 && d.y_on === 1;
      const colOn = saved ? "#10b981" : deadBoth ? "#f43f5e" : "#38bdf8";
      const opOn = saved ? 0.85 : deadBoth ? 0.55 : 0.22;

      const lineOn = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(ptsOn),
        new THREE.LineBasicMaterial({ color: colOn, transparent: true, opacity: opOn })
      );
      const lineOff = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(ptsOff),
        new THREE.LineBasicMaterial({ color: d.y_off === 1 ? "#f59e0b" : "#475569", transparent: true, opacity: d.y_off === 1 ? 0.42 : 0.14 })
      );
      this.riverGroup.add(lineOn, lineOff);

      if (saved || deadBoth || i % 4 === 0) {
        const pMesh = new THREE.Mesh(
          pulseGeo,
          new THREE.MeshBasicMaterial({ color: colOn, transparent: true, opacity: 0.92 })
        );
        this.riverPulseGroup.add(pMesh);
        this.riverPulseData.push({
          mesh: pMesh,
          curve: new THREE.CatmullRomCurve3(ptsOn),
          phase: (i * 0.17) % 1.0,
          speed: 0.12 + (saved ? 0.08 : 0.03),
        });
      }

      // Interactive endpoint orb on g_on plane
      const endOn = ptsOn[ptsOn.length - 1];
      const endOff = ptsOff[ptsOff.length - 1];
      if (saved || deadBoth || i % 3 === 0) {
        const orb = new THREE.Mesh(
          nodeGeo,
          new THREE.MeshBasicMaterial({ color: colOn })
        );
        orb.position.copy(endOn);
        orb.userData = { twin: d, saved };
        this.riverGroup.add(orb);
        this.pickables.push(orb);
      }

      if (saved) {
        tetherPos.push(endOn.x, endOn.y, endOn.z, endOff.x, endOff.y, endOff.z);
        tetherCol.push(0.06, 0.72, 0.5, 0.96, 0.62, 0.04);
      }
    }

    if (tetherPos.length > 0) {
      const tg = new THREE.BufferGeometry();
      tg.setAttribute("position", new THREE.Float32BufferAttribute(tetherPos, 3));
      tg.setAttribute("color", new THREE.Float32BufferAttribute(tetherCol, 3));
      this.riverGroup.add(
        new THREE.LineSegments(
          tg,
          new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.72 })
        )
      );
    }
  }

  // ── Act III: Coverage Manifold + RD Positivity Cliff ──────────────────────
  _buildAct3CoverageAndRD() {
    const g = new THREE.Group();
    this.scene.add(g);
    this.groups.push(g);
    this.covGroup = new THREE.Group();
    this.rdGroup = new THREE.Group();
    this.covGroup.position.set(-4.3, 0.2, 0);
    this.rdGroup.position.set(4.8, 0.2, 0);
    g.add(this.covGroup, this.rdGroup);

    this.lblCov = this._regLabel(2, new THREE.Vector3(-4.3, 4.4, 0), "AIPW vs NAIVE COVERAGE MANIFOLD", "Target Band [0.90, 0.97]", "emerald");
    this.lblRD = this._regLabel(2, new THREE.Vector3(4.8, 4.4, 0), "REGRESSION DISCONTINUITY CLIFF", "Positivity Fallback at τ_A", "amber");
  }

  rebuildCoverageAndRD(manifold, rd) {
    this.covGroup.clear();
    this.rdGroup.clear();

    if (manifold && manifold.coverage_aipw) {
      const gAipw = buildHeightfield(manifold.coverage_aipw, 7.2, 5.4, 3.2, 0.0);
      this.covAipwMat = createManifoldMaterial("#0ea5e9", "#10b981", 0.88);
      this.covAipwMat.uniforms.uMinY.value = 1.6;
      this.covAipwMat.uniforms.uMaxY.value = 3.2;
      this.covGroup.add(new THREE.Mesh(gAipw, this.covAipwMat));

      const gNaive = buildHeightfield(manifold.coverage_naive, 7.2, 5.4, 3.2, 0.0);
      this.covGroup.add(
        new THREE.Mesh(
          gNaive,
          new THREE.MeshBasicMaterial({
            color: "#f43f5e",
            wireframe: true,
            transparent: true,
            opacity: 0.42,
          })
        )
      );

      // Horizontal emerald acceptance band [0.90, 0.97]
      const band = new THREE.Mesh(
        new THREE.BoxGeometry(7.4, 0.224, 5.6),
        new THREE.MeshBasicMaterial({
          color: "#10b981",
          transparent: true,
          opacity: 0.14,
          depthWrite: false,
        })
      );
      band.position.y = 0.935 * 3.2;
      const bandEdge = new THREE.LineSegments(
        new THREE.EdgesGeometry(band.geometry),
        new THREE.LineBasicMaterial({ color: "#34d399", transparent: true, opacity: 0.45 })
      );
      bandEdge.position.copy(band.position);
      this.covGroup.add(band, bandEdge);
    }

    if (rd && rd.bins && rd.bins.length) {
      // Cutoff glass threshold plane
      const cutX = 0;
      const cutPlane = new THREE.Mesh(
        new THREE.PlaneGeometry(3.2, 3.6),
        new THREE.MeshBasicMaterial({
          color: "#f59e0b",
          transparent: true,
          opacity: 0.2,
          side: THREE.DoubleSide,
          depthWrite: false,
        })
      );
      cutPlane.rotation.y = Math.PI / 2;
      cutPlane.position.set(cutX, 1.8, 0);
      this.rdGroup.add(cutPlane);

      rd.bins.forEach((b) => {
        const rel = (b.score_mid - rd.threshold) / 0.36;
        const x = rel * 3.2;
        const h = Math.max(0.15, b.y_mean * 4.5);
        const bar = new THREE.Mesh(
          new THREE.BoxGeometry(0.28, h, 0.6),
          new THREE.MeshStandardMaterial({
            color: b.side > 0.5 ? "#38bdf8" : "#94a3b8",
            emissive: b.side > 0.5 ? "#0284c7" : "#1e293b",
            emissiveIntensity: b.side > 0.5 ? 0.55 : 0.2,
            metalness: 0.5,
            roughness: 0.25,
          })
        );
        bar.position.set(x, h / 2, 0);
        this.rdGroup.add(bar);
      });
      this.lblRD.el.innerHTML = `REGRESSION DISCONTINUITY CLIFF<span class="sub">τ̂ = ${rd.tau_local_effect.toFixed(3)} (oracle ${(rd.oracle_local_jump ?? 0).toFixed(3)})</span>`;
    }
  }

  // ── Act IV: Mechanical Retraining Gate & Always-Valid E-Process ───────────
  _buildAct4RetrainingGate() {
    const g = new THREE.Group();
    this.scene.add(g);
    this.groups.push(g);

    this.irisGroup = new THREE.Group();
    this.irisGroup.position.set(0, 2.55, 0);
    g.add(this.irisGroup);

    // Outer titanium stator frame
    const stator = new THREE.Mesh(
      new THREE.TorusGeometry(2.38, 0.14, 24, 96),
      makeTitaniumMaterial("#1e293b")
    );
    const statorAccent = new THREE.Mesh(
      new THREE.TorusGeometry(2.58, 0.032, 12, 96),
      new THREE.MeshBasicMaterial({ color: "#10b981", transparent: true, opacity: 0.72 })
    );
    this.irisAccent = statorAccent;
    this.irisGroup.add(stator, statorAccent);

    // 12 precision shutter blades strictly contained inside the titanium stator ring
    this.irisBlades = [];
    const bladeGeo = new THREE.BoxGeometry(0.95, 0.34, 0.075);
    const bladeMat = makeTitaniumMaterial("#334155");
    for (let i = 0; i < 12; i++) {
      const pivot = new THREE.Group();
      const ang = (i / 12) * Math.PI * 2;
      pivot.position.set(Math.cos(ang) * 2.04, Math.sin(ang) * 2.04, 0);
      pivot.rotation.z = ang + Math.PI / 2;
      const blade = new THREE.Mesh(bladeGeo, bladeMat);
      blade.position.set(0.32, -0.34, (i % 2) * 0.032 - 0.016);
      pivot.add(blade);
      this.irisGroup.add(pivot);
      this.irisBlades.push({ pivot, baseAng: ang + Math.PI / 2 });
    }

    // Volumetric GLSL holographic energy core + inner sapphire gimbal inside the iris
    this.gateCoreMat = createBioCoreMaterial();
    this.gateCoreMat.uniforms.uColorA.value.set("#0ea5e9");
    this.gateCoreMat.uniforms.uColorB.value.set("#10b981");
    this.gateCore = new THREE.Mesh(new THREE.IcosahedronGeometry(1.02, 5), this.gateCoreMat);
    this.gateGimbal = new THREE.Mesh(
      new THREE.TorusGeometry(1.38, 0.024, 12, 72),
      new THREE.MeshBasicMaterial({ color: "#34d399", transparent: true, opacity: 0.55 })
    );
    this.gateGimbal.rotation.x = Math.PI * 0.35;
    this.irisGroup.add(this.gateCore, this.gateGimbal);

    // Vernier optical tick ring around the titanium iris
    for (let i = 0; i < 48; i++) {
      const a = (i / 48) * Math.PI * 2;
      const major = i % 4 === 0;
      const tick = new THREE.Mesh(
        new THREE.BoxGeometry(major ? 0.22 : 0.1, 0.025, 0.025),
        new THREE.MeshBasicMaterial({ color: major ? "#94a3b8" : "#334155", transparent: true, opacity: major ? 0.78 : 0.4 })
      );
      const rad = 2.82;
      tick.position.set(Math.cos(a) * rad, Math.sin(a) * rad, 0);
      tick.rotation.z = a;
      this.irisGroup.add(tick);
    }

    this.eprocRibbons = new THREE.Group();
    g.add(this.eprocRibbons);

    this.lblGate = this._regLabel(3, new THREE.Vector3(0, 5.45, 0), "RETRAINING GATE APERTURE", "HOLD — LOCKED", "emerald");
    this._regLabel(3, new THREE.Vector3(-5.8, 3.0, 0), "FIXED-SAMPLE FALSE ALARMS", "Inflated under repeated looks", "crimson");
    this._regLabel(3, new THREE.Vector3(5.8, 2.3, 0), "BETTING E-PROCESS", "Always-valid α ≤ 0.05", "emerald");
  }

  rebuildGateRibbons(eprocBench) {
    this.eprocRibbons.clear();
    if (!eprocBench) return;
    const makeCurve = (arr, xShift, colorHex) => {
      const pts = arr.map((v, i) => {
        const z = ((i / Math.max(1, arr.length - 1)) - 0.5) * 6.4;
        return new THREE.Vector3(xShift, 0.35 + v * 9.0, z);
      });
      const curve = new THREE.CatmullRomCurve3(pts);
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 64, 0.09, 10, false),
        new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 0.85 })
      );
      this.eprocRibbons.add(tube);
    };
    makeCurve(eprocBench.fixed_cumulative_curve, -5.8, "#f43f5e");
    makeCurve(eprocBench.eprocess_cumulative_curve, 5.8, "#10b981");
  }

  // ── Act V: Exact 2^K Shapley Attribution Prism ────────────────────────────
  _buildAct5ShapleyPrism() {
    const g = new THREE.Group();
    this.scene.add(g);
    this.groups.push(g);
    this.shapleyGroup = new THREE.Group();
    g.add(this.shapleyGroup);

    this.lblShapA = this._regLabel(4, new THREE.Vector3(-3.8, 3.4, 1.5), "φ_A · MODEL A (AKI)", "", "cyan");
    this.lblShapC = this._regLabel(4, new THREE.Vector3(3.8, 3.4, 1.5), "φ_C · MODEL C (SEPSIS)", "", "violet");
    this.lblShapB = this._regLabel(4, new THREE.Vector3(0, 4.4, -1.8), "COALITION {A, C} → B", "", "emerald");
  }

  rebuildShapley(shap) {
    this.shapleyGroup.clear();
    if (!shap) return;

    // Glass tetrahedron shell
    const prism = new THREE.Mesh(
      new THREE.CylinderGeometry(3.4, 3.4, 0.14, 3),
      makeGlassMaterial("#38bdf8", 0.25)
    );
    prism.position.set(0, 0.2, 0);
    this.shapleyGroup.add(prism);

    const nodes = [
      { key: "empty", pos: new THREE.Vector3(0, 0.9, 2.8), col: "#94a3b8" },
      { key: "A", pos: new THREE.Vector3(-3.4, 2.2, 0.6), col: "#38bdf8" },
      { key: "C", pos: new THREE.Vector3(3.4, 2.2, 0.6), col: "#a78bfa" },
      { key: "A+C", pos: new THREE.Vector3(0, 3.2, -2.0), col: "#10b981" },
    ];
    nodes.forEach((n) => {
      const m = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.45, 0),
        new THREE.MeshStandardMaterial({
          color: n.col,
          emissive: n.col,
          emissiveIntensity: 0.95,
          metalness: 0.5,
          roughness: 0.15,
        })
      );
      m.position.copy(n.pos);
      this.shapleyGroup.add(m);
    });

    const phiA = shap.shapley_app.model_a_aki_alert || 0;
    const phiC = shap.shapley_app.model_c_sepsis_alert || 0;
    const addBeam = (p0, p1, radius, colorHex) => {
      const dir = new THREE.Vector3().subVectors(p1, p0);
      const len = dir.length();
      const cyl = new THREE.Mesh(
        new THREE.CylinderGeometry(radius, radius, len, 14),
        new THREE.MeshBasicMaterial({
          color: colorHex,
          transparent: true,
          opacity: 0.68,
          blending: THREE.AdditiveBlending,
        })
      );
      cyl.position.copy(p0).add(p1).multiplyScalar(0.5);
      cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
      this.shapleyGroup.add(cyl);
    };
    const rA = Math.max(0.05, Math.min(0.42, Math.abs(phiA) * 5.0));
    const rC = Math.max(0.05, Math.min(0.42, Math.abs(phiC) * 5.0));
    addBeam(nodes[1].pos, nodes[3].pos, rA, "#38bdf8");
    addBeam(nodes[2].pos, nodes[3].pos, rC, "#a78bfa");
    addBeam(nodes[0].pos, nodes[1].pos, 0.04, "#64748b");
    addBeam(nodes[0].pos, nodes[2].pos, 0.04, "#64748b");

    this.lblShapA.el.innerHTML = `φ_A · MODEL A (AKI)<span class="sub">Δ = ${phiA >= 0 ? "+" : ""}${phiA.toFixed(4)} AUROC</span>`;
    this.lblShapC.el.innerHTML = `φ_C · MODEL C (SEPSIS)<span class="sub">Δ = ${phiC >= 0 ? "+" : ""}${phiC.toFixed(4)} AUROC</span>`;
    this.lblShapB.el.innerHTML = `COALITION {A, C} → B<span class="sub">Total Δ = ${shap.total_shift_app.toFixed(4)} | Gap ${shap.additivity_gap_app.toFixed(4)}</span>`;
  }

  // ── Act VI: Seismometer vs Crosstalk + MDE Landscape ──────────────────────
  _buildAct6SeismometerAndMDE() {
    const g = new THREE.Group();
    this.scene.add(g);
    this.groups.push(g);
    this.seisGroup = new THREE.Group();
    this.mdeGroup = new THREE.Group();
    this.seisGroup.position.set(-4.6, 0, 0);
    this.mdeGroup.position.set(4.2, 0, 0);
    g.add(this.seisGroup, this.mdeGroup);

    this._regLabel(5, new THREE.Vector3(-4.6, 4.4, 0), "SEISMOMETER vs CROSSTALK", "Single-model vs Attributed", "amber");
    this.lblSeisNaive = this._regLabel(5, new THREE.Vector3(-6.3, 3.2, 0), "NAIVE SHIFT", "—", "crimson");
    this.lblSeisAipw = this._regLabel(5, new THREE.Vector3(-4.6, 2.7, 0), "AIPW Δ_app", "—", "cyan");
    this.lblSeisResid = this._regLabel(5, new THREE.Vector3(-2.9, 1.4, 0), "RESIDUAL DRIFT", "—", "emerald");
    this._regLabel(5, new THREE.Vector3(4.2, 4.6, 0), "POWER / MDE LANDSCAPE", "ELAIA-1 (6,030) & ELAIA-2 (5,060)", "cyan");
  }

  rebuildSeismometerAndMDE(seisComp, mdeSurf) {
    this.seisGroup.clear();
    this.mdeGroup.clear();

    if (seisComp) {
      const sVal = Math.abs(seisComp.seismometer_single_model_view.observed_shift);
      const aVal = Math.abs(seisComp.crosstalk_interaction_adjusted_view.attributed_to_model_a);
      const rVal = Math.abs(seisComp.crosstalk_interaction_adjusted_view.residual_true_drift);
      const bars = [
        { x: -1.7, h: Math.max(0.25, sVal * 55), col: "#f43f5e" },
        { x: 0.0, h: Math.max(0.25, aVal * 55), col: "#38bdf8" },
        { x: 1.7, h: Math.max(0.18, rVal * 55), col: "#10b981" },
      ];
      bars.forEach((b) => {
        const hh = Math.min(4.2, b.h);
        const mesh = new THREE.Mesh(
          new THREE.BoxGeometry(0.95, hh, 0.95),
          makeGlassMaterial(b.col, 0.56, 0.1)
        );
        mesh.position.set(b.x, hh / 2, 0);
        const edges = new THREE.LineSegments(
          new THREE.EdgesGeometry(mesh.geometry),
          new THREE.LineBasicMaterial({ color: b.col, transparent: true, opacity: 0.72 })
        );
        edges.position.copy(mesh.position);
        this.seisGroup.add(mesh, edges);
      });
      this.lblSeisNaive.el.innerHTML = `NAIVE SHIFT<span class="sub">${seisComp.seismometer_single_model_view.observed_shift.toFixed(4)} (${seisComp.seismometer_single_model_view.single_model_alarm ? "ALARM" : "OK"})</span>`;
      this.lblSeisNaive.pos.y = Math.min(4.2, bars[0].h) + 0.55;
      this.lblSeisAipw.el.innerHTML = `AIPW Δ_app<span class="sub">${seisComp.crosstalk_interaction_adjusted_view.attributed_to_model_a.toFixed(4)}</span>`;
      this.lblSeisAipw.pos.y = Math.min(4.2, bars[1].h) + 0.55;
      this.lblSeisResid.el.innerHTML = `RESIDUAL DRIFT<span class="sub">${seisComp.crosstalk_interaction_adjusted_view.residual_true_drift.toFixed(4)} (${seisComp.crosstalk_interaction_adjusted_view.retraining_gate_status})</span>`;
      this.lblSeisResid.pos.y = Math.min(4.2, bars[2].h) + 0.55;
    }

    if (mdeSurf && mdeSurf.mde_matrix) {
      const geo = buildHeightfield(mdeSurf.mde_matrix, 7.2, 5.4, 15.0, 0.0);
      const mat = createManifoldMaterial("#10b981", "#f43f5e", 0.85);
      mat.uniforms.uMinY.value = 0.4;
      mat.uniforms.uMaxY.value = 4.2;
      this.mdeGroup.add(new THREE.Mesh(geo, mat));

      // Pearl laser beacons marking ELAIA-1 & ELAIA-2
      [-0.35, 0.35].forEach((offsetX, idx) => {
        const beacon = new THREE.Mesh(
          new THREE.CylinderGeometry(0.035, 0.035, 4.4, 10),
          new THREE.MeshBasicMaterial({ color: idx === 0 ? "#f8fafc" : "#38bdf8", transparent: true, opacity: 0.85 })
        );
        beacon.position.set(offsetX, 2.2, -1.2);
        this.mdeGroup.add(beacon);
      });
    }
  }

  // ── Act VII: ELAIA-1/2 Forest Sculpture + Live CDS Hooks Packets ────────────
  _buildAct7ElaiaAndCDS() {
    const g = new THREE.Group();
    this.scene.add(g);
    this.groups.push(g);
    this.elaiaGroup = new THREE.Group();
    g.add(this.elaiaGroup);

    this.packetGroup = new THREE.Group();
    this.scene.add(this.packetGroup);

    // Amber-bordered glass plinth emphasizing SYNTHETIC DRY-RUN honesty
    const plinth = new THREE.Mesh(
      new THREE.BoxGeometry(11.4, 0.16, 4.8),
      makeGlassMaterial("#f59e0b", 0.16)
    );
    plinth.position.set(0, 0.12, 0);
    const edge = new THREE.LineSegments(
      new THREE.EdgesGeometry(plinth.geometry),
      new THREE.LineBasicMaterial({ color: "#f59e0b", transparent: true, opacity: 0.5 })
    );
    edge.position.copy(plinth.position);
    g.add(plinth, edge);

    this._regLabel(6, new THREE.Vector3(0, 4.7, 0), "ELAIA-1 HOSPITAL-STRATIFIED FOREST", "SYNTHETIC DRY-RUN · PENDING REAL DRYAD CSV", "amber");
  }

  rebuildElaia(elaia1) {
    this.elaiaGroup.clear();
    if (!elaia1 || !elaia1.hospital_strata) return;

    // Zero reference line
    const zeroPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(3.6, 3.6),
      new THREE.MeshBasicMaterial({ color: "#64748b", transparent: true, opacity: 0.15, side: THREE.DoubleSide })
    );
    zeroPlane.rotation.y = Math.PI / 2;
    zeroPlane.position.set(0, 2.0, 0);
    this.elaiaGroup.add(zeroPlane);

    elaia1.hospital_strata.forEach((h, idx) => {
      const y = 0.8 + idx * 0.55;
      const x = Math.max(-4.5, Math.min(4.5, h.delta_auroc * 45));
      const col = h.delta_auroc < 0 ? "#38bdf8" : "#f59e0b";
      const dMesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.18, 0),
        new THREE.MeshStandardMaterial({ color: col, emissive: col, emissiveIntensity: 0.9 })
      );
      dMesh.position.set(x, y, 0);
      const rail = new THREE.Mesh(
        new THREE.CylinderGeometry(0.02, 0.02, 2.2, 8),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.6 })
      );
      rail.rotation.z = Math.PI / 2;
      rail.position.set(x, y, 0);
      this.elaiaGroup.add(dMesh, rail);
    });
  }

  spawnCDSPacket(outcome) {
    const isAccept = outcome === "accepted";
    const start = new THREE.Vector3(isAccept ? -6.5 : 6.5, 4.5, 5.2);
    const end = new THREE.Vector3(0, 2.05, 0);
    const mid = new THREE.Vector3(isAccept ? -2.2 : 2.2, 4.8, 2.5);
    const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
    const card = new THREE.Mesh(
      new THREE.BoxGeometry(0.45, 0.28, 0.06),
      new THREE.MeshBasicMaterial({ color: isAccept ? "#10b981" : "#f59e0b" })
    );
    this.packetGroup.add(card);
    this.cdsPackets.push({ mesh: card, curve, t: 0 });
  }

  setAct(actIdx) {
    this.activeAct = actIdx;
    this.groups.forEach((g, i) => {
      g.visible = i === actIdx;
    });
    this.labels.forEach((l) => {
      l.el.style.display = l.act === actIdx ? "block" : "none";
    });
  }

  setWorldMode(mode) {
    this.worldMode = mode;
  }

  setTimeCursor(frac) {
    this.timeCursor = frac;
    this.timeCurtain.position.x = (frac - 0.5) * 14.0;
  }

  applyLiveState(data, params, dataChanged = true) {
    const oracle = data.oracle;
    const est = data.estimators.aipw;
    const gate = data.gate;
    if (!oracle || !est || !gate) return;

    // Update Act I monolith labels & visual gap between Apparent and True AUROC
    const dApp = est.delta_app_estimate;
    const dTrue = oracle.delta_true.auroc;
    const absDrop = Math.min(1, Math.abs(dApp) / 0.12);

    this.monoB.halo.scale.setScalar(Math.max(0.55, 1.0 - absDrop * 0.35));
    const bHealthy = Math.abs(dTrue) < 0.02;
    this.monoB.halo.material.color.set(
      dApp < -0.015 ? (bHealthy ? "#f59e0b" : "#f43f5e") : "#10b981"
    );
    this.monoB.outerHalo.material.color.set(bHealthy ? "#10b981" : "#f43f5e");
    this.bioCoreMat.uniforms.uStress.value = Math.min(1, absDrop * 1.4 + (params.true_drift_b || 0) * 0.45);
    this.bioCoreMat.uniforms.uColorB.value.set(
      params.true_drift_b > 0.25 ? "#f43f5e" : "#10b981"
    );

    this.lblA.el.innerHTML = `MODEL A · AKI ALERT<span class="sub">Adherence ${(oracle.mean_adherence_a * 100).toFixed(0)}% · Alert ${(oracle.alert_rate_a * 100).toFixed(0)}%</span>`;
    this.lblB.el.innerHTML = `MODEL B · 14D MORTALITY<span class="sub">App Δ ${dApp >= 0 ? "+" : ""}${dApp.toFixed(4)} | True Δ ${dTrue >= 0 ? "+" : ""}${dTrue.toFixed(4)}</span>`;

    // Store active channel strengths for animation loop
    this.channelState = {
      treat: this.worldMode === "off" ? 0.04 : Math.max(0.08, params.p_adherence),
      sepsis: this.worldMode === "off" ? 0.25 : 0.65,
      fatigue: this.worldMode === "off" ? 0 : params.fatigue_strength,
      capacity: oracle.capacity_overflow_rate > 0 ? Math.min(1, params.capacity_strength) : 0,
      scoreChain: this.worldMode === "off" ? 0 : params.score_chain_strength,
      docDrift: this.worldMode === "off" ? 0 : params.doc_drift_strength,
    };

    // Update Act IV iris aperture status (GLSL holographic core + dynamic label border!)
    this.targetGateOpen = gate.status === "retrain_recommended" ? 1.0 : gate.status === "review_positivity" ? 0.45 : 0.0;
    const gCol =
      gate.status === "retrain_recommended"
        ? "#f43f5e"
        : gate.status === "review_positivity"
        ? "#f59e0b"
        : "#10b981";
    const gTone =
      gate.status === "retrain_recommended"
        ? "crimson"
        : gate.status === "review_positivity"
        ? "amber"
        : "emerald";
    this.irisAccent.material.color.set(gCol);
    this.gateCoreMat.uniforms.uColorB.value.set(gCol);
    this.gateCoreMat.uniforms.uColorA.value.set(
      gate.status === "retrain_recommended" ? "#991b1b" : "#0ea5e9"
    );
    this.gateCoreMat.uniforms.uStress.value = gate.status === "retrain_recommended" ? 0.95 : 0.25;
    this.gateGimbal.material.color.set(gCol);
    const labelTxt =
      gate.status === "retrain_recommended"
        ? "RETRAIN RECOMMENDED — OPEN"
        : gate.status === "review_positivity"
        ? "REVIEW POSITIVITY — HALF"
        : "HOLD — LOCKED (EXPLAINED BY A)";
    this.lblGate.el.className = `scene-label ${gTone}`;
    this.lblGate.el.innerHTML = `RETRAINING GATE APERTURE<span class="sub">${labelTxt}</span>`;

    if (dataChanged && data.twin_sample) this.rebuildRiver(data.twin_sample);
    if (dataChanged && data.rd) this.rebuildCoverageAndRD(this.cachedManifold, data.rd);
  }

  update(time, dt, camera, width, height) {
    this.datumMat.uniforms.uTime.value = time;
    this.dust.rotation.y = time * 0.015;

    // Update CDS Hooks flying packets
    for (let i = this.cdsPackets.length - 1; i >= 0; i--) {
      const p = this.cdsPackets[i];
      p.t += dt * 0.85;
      if (p.t >= 1) {
        this.packetGroup.remove(p.mesh);
        this.cdsPackets.splice(i, 1);
      } else {
        p.mesh.position.copy(p.curve.getPoint(p.t));
        p.mesh.rotation.y += dt * 6;
        p.mesh.rotation.x += dt * 3;
      }
    }

    if (this.activeAct === 0) {
      this.bioCoreMat.uniforms.uTime.value = time;
      this.bioShell.rotation.y = -time * 0.08;
      this.bioShell.rotation.x = time * 0.05;
      this.gimbalA.rotation.z = time * 0.22;
      this.gimbalB.rotation.x = time * 0.16;
      this.adherenceRing.rotation.z = time * 0.25;
      const isDelta = this.worldMode === "delta";
      this.monoA.crystal.material.opacity = isDelta ? 0.18 : 0.36;
      this.monoB.crystal.material.opacity = isDelta ? 0.20 : 0.36;
      this.monoB.outerHalo.material.opacity = isDelta ? 0.95 : 0.55;
      this.monoB.halo.material.opacity = isDelta ? 1.0 : 0.8;
      this.monoA.crystal.rotation.y = time * 0.35;
      this.monoB.crystal.rotation.y = -time * 0.28;
      this.monoC.crystal.rotation.y = time * 0.22;
      this.monoA.wire.rotation.y = this.monoA.crystal.rotation.y;
      this.monoB.wire.rotation.y = this.monoB.crystal.rotation.y;
      this.monoC.wire.rotation.y = this.monoC.crystal.rotation.y;

      const ch = this.channelState || { treat: 0.65, sepsis: 0.5, fatigue: 0.15, capacity: 0, scoreChain: 0, docDrift: 0 };
      const pulse = 0.5 + 0.5 * Math.sin(time * 2.2);
      this.fatigueRing.material.opacity = ch.fatigue > 0 ? Math.min(0.65, ch.fatigue * 0.5 * (0.5 + 0.5 * pulse)) : 0;
      this.fatigueRing.scale.setScalar(1.0 + 0.55 * ((time * 0.5) % 1.0));
      this.capacityRing.material.opacity = ch.capacity > 0 ? Math.min(0.6, ch.capacity * 0.45 * pulse) : 0;
      this.capacityRing.scale.setScalar(1.0 + 0.12 * Math.sin(time * 1.8));

      this.streamTreatAC.update(time, ch.treat);
      this.streamTreatCB.update(time, ch.treat);
      this.streamSepsis.update(time, ch.sepsis);
      this.streamScoreChain.update(time, ch.scoreChain);
      this.streamDocDrift.update(time, ch.docDrift);
    }

    if (this.activeAct === 1 && this.riverPulseData) {
      for (const p of this.riverPulseData) {
        const u = (p.phase + time * p.speed) % 1.0;
        p.mesh.position.copy(p.curve.getPoint(u));
      }
    }

    if (this.activeAct === 2 && this.covAipwMat) {
      this.covAipwMat.uniforms.uTime.value = time;
    }

    if (this.activeAct === 3) {
      const target = this.targetGateOpen ?? 0;
      this.currentGateOpen = THREE.MathUtils.lerp(this.currentGateOpen ?? 0, target, dt * 3.5);
      this.irisBlades.forEach((b) => {
        // Fan inward when locked, fold tangentially flush inside stator when open
        b.pivot.rotation.z = b.baseAng + (1.0 - this.currentGateOpen) * 0.62 - 0.14;
      });
      this.gateCoreMat.uniforms.uTime.value = time;
      this.gateCore.rotation.y = time * (0.4 + this.currentGateOpen * 1.4);
      this.gateGimbal.rotation.y = time * 0.55;
      this.gateGimbal.rotation.z = -time * 0.32;
      this.gateCore.scale.setScalar(0.86 + 0.18 * this.currentGateOpen + 0.03 * Math.sin(time * 3));
    }

    // Project 3D floating labels cleanly into screen space (clamped clear of side rails)
    const v = new THREE.Vector3();
    const minX = width > 860 ? 290 : 54;
    const maxX = width > 860 ? width - 294 : width - 54;
    for (const l of this.labels) {
      if (l.act !== this.activeAct) continue;
      v.copy(l.pos).project(camera);
      if (v.z > 1) {
        l.el.style.opacity = "0";
      } else {
        const sx = Math.max(minX, Math.min(maxX, (v.x * 0.5 + 0.5) * width));
        const sy = Math.max(82, Math.min(height - 122, (-v.y * 0.5 + 0.5) * height));
        l.el.style.left = `${sx}px`;
        l.el.style.top = `${sy}px`;
        l.el.style.opacity = "1";
      }
    }
  }
}
