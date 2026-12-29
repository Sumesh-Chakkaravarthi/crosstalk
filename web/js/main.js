// Crosstalk 3D Causal Observatory — Main Controller (Three.js r170 + FastAPI).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { OpticalAudio } from "./audio.js";
import { ACT_DEFS, ObservatoryScenes } from "./scenes.js";

const PRESETS = {
  false_drift_gate_trap: {
    label: "False-Drift Trap",
    p_adherence: 0.80,
    threshold_a: 0.48,
    treatment_effect_outcome: -2.10,
    fatigue_strength: 0.18,
    capacity_strength: 0.0,
    score_chain_strength: 0.0,
    doc_drift_strength: 0.0,
    true_drift_b: 0.0,
    deterministic_alert: false,
  },
  true_drift_plus_interaction: {
    label: "True Drift",
    p_adherence: 0.60,
    threshold_a: 0.50,
    treatment_effect_outcome: -1.20,
    fatigue_strength: 0.15,
    capacity_strength: 0.0,
    score_chain_strength: 0.0,
    doc_drift_strength: 0.0,
    true_drift_b: 0.85,
    deterministic_alert: false,
  },
  null_check: {
    label: "Null Check (p=0)",
    p_adherence: 0.0,
    threshold_a: 0.55,
    treatment_effect_outcome: -1.45,
    fatigue_strength: 0.0,
    capacity_strength: 0.0,
    score_chain_strength: 0.0,
    doc_drift_strength: 0.0,
    true_drift_b: 0.0,
    deterministic_alert: false,
  },
  multi_channel_stress: {
    label: "All 5 Channels",
    p_adherence: 0.72,
    threshold_a: 0.48,
    treatment_effect_outcome: -1.65,
    fatigue_strength: 0.45,
    capacity_strength: 0.40,
    score_chain_strength: 0.35,
    doc_drift_strength: 0.30,
    true_drift_b: 0.0,
    deterministic_alert: false,
  },
  deterministic_positivity_fail: {
    label: "Positivity Fail",
    p_adherence: 0.94,
    threshold_a: 0.50,
    treatment_effect_outcome: -1.75,
    fatigue_strength: 0.0,
    capacity_strength: 0.0,
    score_chain_strength: 0.0,
    doc_drift_strength: 0.0,
    true_drift_b: 0.0,
    deterministic_alert: true,
  },
  treatment_core: {
    label: "Treatment Core",
    p_adherence: 0.65,
    threshold_a: 0.50,
    treatment_effect_outcome: -1.60,
    fatigue_strength: 0.0,
    capacity_strength: 0.0,
    score_chain_strength: 0.0,
    doc_drift_strength: 0.0,
    true_drift_b: 0.0,
    deterministic_alert: false,
  },
};

class CrosstalkApp {
  constructor() {
    this.canvas = document.getElementById("scene-canvas");
    this.labelLayer = document.getElementById("label-layer");
    this.tooltip = document.getElementById("tooltip");
    this.toastEl = document.getElementById("toast");

    this.audio = new OpticalAudio();
    this.bundle = null;
    this.activeScenario = "false_drift_gate_trap";
    this.params = { ...PRESETS[this.activeScenario] };
    this.currentData = null;
    this.activeAct = 0;
    this.paused = false;
    this.tourActive = false;
    this.tourTimer = null;
    this.drawerTab = "memo";
    this.cardCounter = 1;
    this.cdsSummary = null;

    // Camera transition state
    this.camDesiredPos = new THREE.Vector3(...ACT_DEFS[0].camPos);
    this.camDesiredTarget = new THREE.Vector3(...ACT_DEFS[0].camTarget);
    this.camLerpActive = true;

    this._initRenderer();
    this._initControlsAndInput();
    this._initUI();
    this._loadData();
    this._animate();
  }

  _initRenderer() {
    this.renderer = new THREE.WebGLRenderer({
      canvas: this.canvas,
      antialias: true,
      powerPreference: "high-performance",
      alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(window.innerWidth, window.innerHeight);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color("#03060c");
    this.scene.fog = new THREE.FogExp2("#03060c", 0.0175);

    // Physical PBR environment reflections
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    // Precision multi-point lighting rig
    this.scene.add(new THREE.HemisphereLight("#7dd3fc", "#060b16", 0.65));
    const key = new THREE.DirectionalLight("#e0f2fe", 1.85);
    key.position.set(8, 16, 12);
    this.scene.add(key);

    const rimA = new THREE.PointLight("#38bdf8", 12, 26, 1.5);
    rimA.position.set(-7, 5, 4);
    const rimB = new THREE.PointLight("#10b981", 11, 24, 1.5);
    rimB.position.set(7, 5, 2);
    const rimC = new THREE.PointLight("#a78bfa", 9, 22, 1.6);
    rimC.position.set(-2, 6, -8);
    this.scene.add(rimA, rimB, rimC);

    this.camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 140);
    this.camera.position.copy(this.camDesiredPos);

    // Post-processing: subtle clinical UnrealBloomPass + OutputPass
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloomPass = new UnrealBloomPass(
      new THREE.Vector2(window.innerWidth, window.innerHeight),
      0.34, // refined, non-gaudy optical glow
      0.55,
      0.62
    );
    this.composer.addPass(this.bloomPass);
    this.composer.addPass(new OutputPass());

    this.scenes = new ObservatoryScenes(this.scene, this.labelLayer);
    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-99, -99);
    this.clock = new THREE.Clock();
  }

  _initControlsAndInput() {
    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.minDistance = 5.5;
    this.controls.maxDistance = 32;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.target.copy(this.camDesiredTarget);
    this.controls.addEventListener("start", () => {
      this.camLerpActive = false;
    });

    window.addEventListener("resize", () => {
      const w = window.innerWidth;
      const h = window.innerHeight;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(w, h);
      this.composer.setSize(w, h);
      this.bloomPass.setSize(w, h);
    });

    window.addEventListener("pointermove", (e) => {
      this.pointer.x = (e.clientX / window.innerWidth) * 2 - 1;
      this.pointer.y = -(e.clientY / window.innerHeight) * 2 + 1;
      this._handleRaycast(e.clientX, e.clientY);
    });

    window.addEventListener("keydown", (e) => {
      if (e.target && ["INPUT", "TEXTAREA"].includes(e.target.tagName)) return;
      if (e.key >= "1" && e.key <= "7") this.switchAct(Number(e.key) - 1);
      else if (e.key === " ") { e.preventDefault(); this.paused = !this.paused; this.toast(this.paused ? "Paused" : "Flow Resumed"); }
      else if (e.key.toLowerCase() === "r") this.resetCamera();
      else if (e.key.toLowerCase() === "d") this.toggleTour();
      else if (e.key.toLowerCase() === "h") document.body.classList.toggle("hud-hidden");
      else if (e.key.toLowerCase() === "g") this._cycleWorldMode();
    });
  }

  _initUI() {
    // Populate 7 act tabs
    const nav = document.getElementById("act-nav");
    ACT_DEFS.forEach((def, idx) => {
      const btn = document.createElement("button");
      btn.className = `act-btn${idx === 0 ? " active" : ""}`;
      btn.innerHTML = `<span class="act-num">0${idx + 1}</span>${def.short}`;
      btn.addEventListener("click", () => this.switchAct(idx));
      nav.appendChild(btn);
    });

    // Populate preset buttons
    const pg = document.getElementById("preset-grid");
    Object.entries(PRESETS).forEach(([key, preset]) => {
      const b = document.createElement("button");
      b.className = `preset-btn${key === this.activeScenario ? " active" : ""}`;
      b.dataset.preset = key;
      b.textContent = preset.label;
      b.addEventListener("click", () => this.selectPreset(key));
      pg.appendChild(b);
    });

    // World split toggle
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.scenes.setWorldMode(btn.dataset.world);
        this.toast(`World view: ${btn.textContent}`);
        this.audio.playChime(620, 0.02, 0.12);
      });
    });

    // Sliders
    const sliderKeys = [
      ["p_adherence", (v) => `${Math.round(v * 100)}%`],
      ["threshold_a", (v) => Number(v).toFixed(2)],
      ["treatment_effect_outcome", (v) => Number(v).toFixed(2)],
      ["fatigue_strength", (v) => Number(v).toFixed(2)],
      ["capacity_strength", (v) => Number(v).toFixed(2)],
      ["score_chain_strength", (v) => Number(v).toFixed(2)],
      ["doc_drift_strength", (v) => Number(v).toFixed(2)],
      ["true_drift_b", (v) => Number(v).toFixed(2)],
    ];
    sliderKeys.forEach(([key, fmt]) => {
      const el = document.getElementById(`sl-${key}`);
      const valEl = document.getElementById(`val-${key}`);
      if (!el) return;
      el.addEventListener("input", () => {
        const v = Number(el.value);
        this.params[key] = v;
        if (valEl) valEl.textContent = fmt(v);
        if (this.currentData) this.scenes.applyLiveState(this.currentData, this.params, false);
      });
    });

    const detEl = document.getElementById("tog-deterministic");
    if (detEl) {
      detEl.addEventListener("change", () => {
        this.params.deterministic_alert = detEl.checked;
      });
    }

    document.getElementById("btn-recompute").addEventListener("click", () => this.recomputeLive());
    document.getElementById("btn-tour").addEventListener("click", () => this.toggleTour());
    document.getElementById("btn-controls").addEventListener("click", () => {
      document.getElementById("left-rail").classList.toggle("collapsed");
    });
    document.getElementById("btn-inspector").addEventListener("click", () => {
      document.getElementById("inspector-drawer").classList.toggle("open");
      this.renderDrawer();
    });
    document.getElementById("btn-close-drawer").addEventListener("click", () => {
      document.getElementById("inspector-drawer").classList.remove("open");
    });
    document.getElementById("btn-audio").addEventListener("click", (e) => {
      const on = this.audio.toggle();
      e.currentTarget.classList.toggle("active", on);
      e.currentTarget.textContent = on ? "♪ On" : "♪ Off";
    });
    document.getElementById("scrubber-time").addEventListener("input", (e) => {
      const v = Number(e.target.value);
      this.scenes.setTimeCursor(v / 12);
      document.getElementById("lbl-time").textContent = `T = ${v} / 12`;
    });

    document.querySelectorAll(".drawer-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".drawer-tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        this.drawerTab = tab.dataset.tab;
        this.renderDrawer();
      });
    });

    // Live CDS Hooks v2.0.1 buttons
    document.getElementById("btn-cds-accept").addEventListener("click", () => this.sendCDSFeedback("accepted"));
    document.getElementById("btn-cds-override").addEventListener("click", () => this.sendCDSFeedback("overridden"));
  }

  _syncSliders() {
    Object.entries({
      p_adherence: (v) => `${Math.round(v * 100)}%`,
      threshold_a: (v) => Number(v).toFixed(2),
      treatment_effect_outcome: (v) => Number(v).toFixed(2),
      fatigue_strength: (v) => Number(v).toFixed(2),
      capacity_strength: (v) => Number(v).toFixed(2),
      score_chain_strength: (v) => Number(v).toFixed(2),
      doc_drift_strength: (v) => Number(v).toFixed(2),
      true_drift_b: (v) => Number(v).toFixed(2),
    }).forEach(([key, fmt]) => {
      const el = document.getElementById(`sl-${key}`);
      const valEl = document.getElementById(`val-${key}`);
      if (el) el.value = String(this.params[key]);
      if (valEl) valEl.textContent = fmt(this.params[key]);
    });
    const det = document.getElementById("tog-deterministic");
    if (det) det.checked = Boolean(this.params.deterministic_alert);
  }

  async _loadData() {
    this.isLocalApi = ["127.0.0.1", "localhost"].includes(window.location.hostname);
    if (this.isLocalApi) {
      try {
        const res = await fetch("/api/bundle");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        this.bundle = await res.json();
      } catch {
        this.isLocalApi = false;
      }
    }
    if (!this.bundle) {
      try {
        const res = await fetch("./data/crosstalk_bundle.json");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        this.bundle = await res.json();
      } catch (err) {
        this.toast("Could not load benchmark bundle — run `make reproduce`");
        console.error(err);
      }
    }

    if (this.bundle) {
      this.scenes.cachedManifold = this.bundle.coverage.manifold;
      this.scenes.rebuildGateRibbons(this.bundle.eprocess_benchmark);
      this.scenes.rebuildShapley(this.bundle.shapley.multi_channel_stress);
      this.scenes.rebuildSeismometerAndMDE(this.bundle.seismometer_comparison, this.bundle.mde_surface);
      this.scenes.rebuildElaia(this.bundle.elaia_synthetic_dry_run.elaia1);
      this.selectPreset(this.activeScenario, false);
    }

    this._refreshCDSAdherence();
    setTimeout(() => {
      document.getElementById("boot-curtain").classList.add("hidden");
    }, 520);
  }

  selectPreset(name, withToast = true) {
    if (!PRESETS[name]) return;
    this.activeScenario = name;
    this.params = { ...PRESETS[name] };
    this._syncSliders();
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === name);
    });
    if (this.bundle && this.bundle.scenarios[name]) {
      this.currentData = this.bundle.scenarios[name];
      this.scenes.applyLiveState(this.currentData, this.params);
      this._updateTelemetry(this.currentData);
      this.renderDrawer();
      if (withToast) this.toast(`Loaded scenario: ${PRESETS[name].label}`);
      this.audio.playGateStatus(this.currentData.gate.status);
    }
  }

  async recomputeLive() {
    const btn = document.getElementById("btn-recompute");
    btn.disabled = true;
    btn.textContent = "Computing AIPW + Bootstrap…";
    try {
      const payload = {
        p_adherence: Number(this.params.p_adherence),
        threshold_a: Number(this.params.threshold_a),
        treatment_effect_outcome: Number(this.params.treatment_effect_outcome),
        fatigue_strength: Number(this.params.fatigue_strength),
        capacity_strength: Number(this.params.capacity_strength),
        score_chain_strength: Number(this.params.score_chain_strength),
        doc_drift_strength: Number(this.params.doc_drift_strength),
        true_drift_b: Number(this.params.true_drift_b),
        deterministic_alert: Boolean(this.params.deterministic_alert),
        n_patients: 1200,
        n_bootstrap: 100,
        seed: 20261228,
      };
      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`API HTTP ${res.status}`);
      this.currentData = await res.json();
      this.scenes.applyLiveState(this.currentData, this.params);
      this._updateTelemetry(this.currentData);
      this.renderDrawer();
      this.toast(`Live AIPW updated · Δ_app = ${this.currentData.estimators.aipw.delta_app_estimate.toFixed(4)}`);
      this.audio.playGateStatus(this.currentData.gate.status);
    } catch {
      this.toast("Live API offline — showing precomputed verified bundle");
    } finally {
      btn.disabled = false;
      btn.textContent = "Recompute Live (FastAPI AIPW)";
    }
  }

  async sendCDSFeedback(outcome) {
    this.scenes.spawnCDSPacket(outcome);
    const id = `card-demo-${String(this.cardCounter++).padStart(4, "0")}`;
    const body = {
      feedback: [
        {
          card: id,
          outcome,
          acceptedSuggestions: outcome === "accepted" ? [{ id: `sug-${id}` }] : null,
          overrideReason:
            outcome === "overridden"
              ? { reason: { code: "clinical_judgment", display: "Already addressed clinically" } }
              : null,
          outcomeTimestamp: new Date().toISOString(),
        },
      ],
    };
    if (!this.isLocalApi) {
      // Pure client-side demo state matching FastAPI CDSFeedbackStore Manski bounds
      this.localCDS = this.localCDS || { issued: 120, accepted: 0, overridden: 0 };
      if (outcome === "accepted") this.localCDS.accepted += 1;
      else this.localCDS.overridden += 1;
      const { issued, accepted, overridden } = this.localCDS;
      const ignored = Math.max(0, issued - accepted - overridden);
      const rep = accepted + overridden;
      this.cdsSummary = {
        service_id: "aki-alert-monitor",
        cards_issued: issued,
        cards_accepted: accepted,
        cards_overridden: overridden,
        cards_ignored_missing: ignored,
        observed_acceptance_rate: rep > 0 ? accepted / rep : null,
        lower_bound_acceptance_rate: accepted / issued,
        upper_bound_acceptance_rate: (accepted + ignored) / issued,
      };
      this._updateCDSCard();
      this.toast(`CDS Hooks preview (${outcome.toUpperCase()}) · ${id}`);
      this.audio.playChime(outcome === "accepted" ? 660 : 440, 0.025, 0.14);
      return;
    }
    try {
      const res = await fetch("/cds-services/aki-alert-monitor/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (res.ok) {
        const json = await res.json();
        this.cdsSummary = json.adherence_summary;
        this._updateCDSCard();
        this.toast(`CDS Hooks v2.0.1 logged: ${outcome.toUpperCase()} (${id})`);
        this.audio.playChime(outcome === "accepted" ? 660 : 440, 0.025, 0.14);
      }
    } catch {
      this.toast(`Packet animated (${outcome}) · Start FastAPI to persist`);
    }
  }

  async _refreshCDSAdherence() {
    if (!this.isLocalApi) {
      this.localCDS = this.localCDS || { issued: 120, accepted: 0, overridden: 0 };
      this.cdsSummary = {
        service_id: "aki-alert-monitor",
        cards_issued: 120,
        cards_accepted: 0,
        cards_overridden: 0,
        cards_ignored_missing: 120,
        observed_acceptance_rate: null,
        lower_bound_acceptance_rate: 0.0,
        upper_bound_acceptance_rate: 1.0,
      };
      this._updateCDSCard();
      return;
    }
    try {
      const res = await fetch("/cds-services/aki-alert-monitor/adherence");
      if (res.ok) {
        this.cdsSummary = await res.json();
        this._updateCDSCard();
      }
    } catch {
      // Static mode fallback
    }
  }

  _updateCDSCard() {
    const el = document.getElementById("cds-stats");
    if (!el || !this.cdsSummary) return;
    const s = this.cdsSummary;
    const rate = s.observed_acceptance_rate !== null ? `${(s.observed_acceptance_rate * 100).toFixed(0)}%` : "—";
    const lo = s.lower_bound_acceptance_rate !== null ? (s.lower_bound_acceptance_rate * 100).toFixed(0) : "0";
    const hi = s.upper_bound_acceptance_rate !== null ? (s.upper_bound_acceptance_rate * 100).toFixed(0) : "100";
    el.textContent = `Acc ${s.cards_accepted} · Ovr ${s.cards_overridden} · Ignored ${s.cards_ignored_missing} | Obs ${rate} [Manski ${lo}-${hi}%]`;
  }

  _updateTelemetry(data) {
    const aipw = data.estimators.aipw;
    const naive = data.estimators.naive;
    const oracle = data.oracle;
    const gate = data.gate;

    const fmt = (n) => `${n >= 0 ? "+" : ""}${n.toFixed(4)}`;
    document.getElementById("kpi-delta-app").textContent = fmt(aipw.delta_app_estimate);
    document.getElementById("kpi-delta-ci").textContent =
      `95% CI [${aipw.ci_low.toFixed(3)}, ${aipw.ci_high.toFixed(3)}] · Oracle ${fmt(oracle.delta_app.auroc)}`;
    document.getElementById("kpi-delta-true").textContent = fmt(oracle.delta_true.auroc);
    document.getElementById("kpi-naive-shift").textContent = fmt(aipw.naive_observed_shift);
    document.getElementById("kpi-naive-arm").textContent = fmt(naive.delta_app_estimate);
    document.getElementById("kpi-prevented").textContent = `${oracle.n_prevented_events}`;
    const eTxt = gate.e_value_final >= 1000 ? `${(gate.e_value_final / 1000).toFixed(1)}k` : gate.e_value_final.toFixed(1);
    document.getElementById("kpi-evalue").textContent = `${eTxt} / ${gate.e_threshold}`;
    document.getElementById("kpi-ess").textContent = `${(aipw.overlap_diagnostics.ess_fraction_min * 100).toFixed(0)}%`;
    document.getElementById("kpi-hash").textContent = aipw.provenance_hash;

    const badge = document.getElementById("kpi-gate-badge");
    badge.className = "gate-badge";
    if (gate.status === "do_not_retrain") {
      badge.classList.add("gate-hold");
      badge.innerHTML = `<span class="dot"></span>HOLD · EXPLAINED BY A`;
    } else if (gate.status === "retrain_recommended") {
      badge.classList.add("gate-retrain");
      badge.innerHTML = `<span class="dot"></span>RETRAIN RECOMMENDED`;
    } else if (gate.status === "review_positivity") {
      badge.classList.add("gate-warn");
      badge.innerHTML = `<span class="dot"></span>REVIEW POSITIVITY`;
    } else {
      badge.classList.add("gate-monitor");
      badge.innerHTML = `<span class="dot"></span>MONITOR · WITHIN NOISE`;
    }
    document.getElementById("kpi-gate-sub").textContent =
      `Residual drift: ${fmt(gate.residual_drift)} · Fixed-look fire: ${gate.fixed_sample_would_fire ? "YES" : "NO"}`;
  }

  switchAct(idx) {
    this.activeAct = idx;
    this.scenes.setAct(idx);
    const def = ACT_DEFS[idx];
    this.camDesiredPos.set(...def.camPos);
    this.camDesiredTarget.set(...def.camTarget);
    this.camLerpActive = true;

    document.querySelectorAll(".act-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
    document.getElementById("cap-title").textContent = def.title;
    document.getElementById("cap-copy").textContent = def.copy;
    this.audio.playActSwitch(idx);
  }

  resetCamera() {
    const def = ACT_DEFS[this.activeAct];
    this.camDesiredPos.set(...def.camPos);
    this.camDesiredTarget.set(...def.camTarget);
    this.camLerpActive = true;
    this.toast("Camera reset");
  }

  _cycleWorldMode() {
    const order = ["on", "off", "delta"];
    const next = order[(order.indexOf(this.scenes.worldMode) + 1) % order.length];
    document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.world === next));
    this.scenes.setWorldMode(next);
    this.toast(`World view: ${next.toUpperCase()}`);
  }

  toggleTour() {
    this.tourActive = !this.tourActive;
    const btn = document.getElementById("btn-tour");
    btn.classList.toggle("active", this.tourActive);
    btn.textContent = this.tourActive ? "■ Stop Tour" : "▶ Story";
    if (this.tourActive) {
      let step = this.activeAct;
      this.toast("Director Tour active — press D or Stop to exit");
      this.tourTimer = setInterval(() => {
        step = (step + 1) % ACT_DEFS.length;
        this.switchAct(step);
      }, 6500);
    } else if (this.tourTimer) {
      clearInterval(this.tourTimer);
      this.tourTimer = null;
    }
  }

  _renderSafeMarkdown(md) {
    const esc = (s) =>
      s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const inline = (s) =>
      esc(s)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>");
    const lines = md.split("\n");
    const out = [];
    let inList = false;
    for (const raw of lines) {
      const line = raw.trim();
      if (!line) {
        if (inList) { out.push("</ul>"); inList = false; }
        continue;
      }
      if (line.startsWith("# ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<h1>${inline(line.slice(2))}</h1>`);
      } else if (line.startsWith("## ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<h2>${inline(line.slice(3))}</h2>`);
      } else if (line.startsWith("> ")) {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<blockquote>${inline(line.slice(2))}</blockquote>`);
      } else if (line.startsWith("- ")) {
        if (!inList) { out.push("<ul>"); inList = true; }
        out.push(`<li>${inline(line.slice(2))}</li>`);
      } else {
        if (inList) { out.push("</ul>"); inList = false; }
        out.push(`<p>${inline(line)}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return out.join("");
  }

  renderDrawer() {
    const body = document.getElementById("drawer-body");
    if (!body || !this.currentData) return;
    if (this.drawerTab === "memo") {
      body.classList.add("md-mode");
      body.innerHTML = this._renderSafeMarkdown(this.currentData.memo?.markdown || "No memo generated.");
    } else if (this.drawerTab === "json") {
      body.classList.remove("md-mode");
      body.textContent = JSON.stringify(
        {
          provenance_hash: this.currentData.estimators.aipw.provenance_hash,
          oracle: this.currentData.oracle,
          aipw: this.currentData.estimators.aipw,
          gate: this.currentData.gate,
        },
        null,
        2
      );
    } else if (this.drawerTab === "seis") {
      body.classList.remove("md-mode");
      body.textContent = JSON.stringify(this.bundle?.seismometer_comparison || {}, null, 2);
    } else if (this.drawerTab === "elaia") {
      body.classList.remove("md-mode");
      body.textContent = JSON.stringify(this.bundle?.elaia_synthetic_dry_run || {}, null, 2);
    }
  }

  _handleRaycast(cx, cy) {
    if (this.activeAct !== 1 || !this.scenes.pickables.length) {
      this.tooltip.classList.remove("visible");
      return;
    }
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.scenes.pickables, false);
    if (hits.length > 0) {
      const { twin, saved } = hits[0].object.userData;
      this.tooltip.innerHTML =
        `<strong>Patient #${twin.id}</strong> ${saved ? "· <span style='color:#10b981'>PREVENTED</span>" : ""}<br>` +
        `Model A Score: ${twin.score_a.toFixed(3)} (alert=${twin.alert_a}, tx=${twin.treat_a})<br>` +
        `Outcome Y(g_on): ${twin.y_on} | Y(g_off): ${twin.y_off} | Y(0): ${twin.y_untreated}<br>` +
        `Peak Creatinine: ${Math.max(...twin.creat).toFixed(2)} mg/dL`;
      this.tooltip.style.left = `${cx + 14}px`;
      this.tooltip.style.top = `${cy + 14}px`;
      this.tooltip.classList.add("visible");
    } else {
      this.tooltip.classList.remove("visible");
    }
  }

  toast(msg) {
    this.toastEl.textContent = msg;
    this.toastEl.classList.add("visible");
    clearTimeout(this._toastTimer);
    this._toastTimer = setTimeout(() => this.toastEl.classList.remove("visible"), 2600);
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const dt = Math.min(this.clock.getDelta(), 0.05);
    if (!this.paused) this.elapsed = (this.elapsed || 0) + dt;
    const t = this.elapsed || 0;

    if (this.camLerpActive) {
      this.camera.position.lerp(this.camDesiredPos, dt * 3.2);
      this.controls.target.lerp(this.camDesiredTarget, dt * 3.2);
      if (this.camera.position.distanceTo(this.camDesiredPos) < 0.04) {
        this.camLerpActive = false;
      }
    }
    this.controls.update();
    this.scenes.update(t, dt, this.camera, window.innerWidth, window.innerHeight);
    this.composer.render();
  }
}

window.addEventListener("DOMContentLoaded", () => {
  window.__crosstalk = new CrosstalkApp();
});
