// Custom GLSL shaders powering Crosstalk's volumetric clinical obsidian aesthetic.
import * as THREE from "three";

/** Organic Fresnel vertex-displaced bio-sphere for the central Patient Physiology Core. */
export function createBioCoreMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uColorA: { value: new THREE.Color("#0ea5e9") },
      uColorB: { value: new THREE.Color("#10b981") },
      uPulse: { value: 1.0 },
      uStress: { value: 0.25 },
    },
    vertexShader: /* glsl */ `
      uniform float uTime;
      uniform float uPulse;
      uniform float uStress;
      varying vec3 vNormal;
      varying vec3 vViewPos;
      varying float vDisp;

      float wave(vec3 p, float t) {
        float w1 = sin(p.x * 3.1 + t * 1.45) * cos(p.y * 2.7 - t * 1.15);
        float w2 = sin(p.z * 3.6 + t * 1.9) * 0.55;
        float w3 = cos((p.x + p.y - p.z) * 2.2 + t * 0.9) * 0.45;
        return (w1 + w2 + w3) * 0.5;
      }

      void main() {
        float beat = 1.0 + 0.035 * pow(max(0.0, sin(uTime * 3.14159 * 1.15)), 6.0) * uPulse;
        float d = wave(position, uTime) * (0.055 + 0.075 * uStress);
        vDisp = d;
        vec3 displaced = position * beat + normal * d;
        vec4 mvPos = modelViewMatrix * vec4(displaced, 1.0);
        vViewPos = -mvPos.xyz;
        vNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mvPos;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColorA;
      uniform vec3 uColorB;
      uniform float uStress;
      varying vec3 vNormal;
      varying vec3 vViewPos;
      varying float vDisp;

      void main() {
        vec3 n = normalize(vNormal);
        vec3 v = normalize(vViewPos);
        float ndotv = max(0.0, dot(n, v));
        float fresnel = pow(1.0 - ndotv, 2.35);

        float blend = clamp(0.5 + vDisp * 6.5 + 0.15 * sin(uTime * 0.8), 0.0, 1.0);
        vec3 core = mix(uColorA, uColorB, blend) * (0.35 + 0.65 * (1.0 - ndotv));
        vec3 rim = mix(uColorB, vec3(0.92, 0.98, 1.0), 0.35) * fresnel * (1.55 + 0.45 * uStress);

        // Subtle longitudinal scan band
        float scan = smoothstep(0.92, 1.0, sin(vViewPos.y * 5.0 - uTime * 2.2));
        vec3 col = core + rim + vec3(0.45, 0.85, 1.0) * scan * 0.22;
        float alpha = clamp(0.42 + fresnel * 0.58, 0.35, 0.96);
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}

/** Calibrated polar clinical datum floor with crisp glowing reticle & radar sweep. */
export function createDatumFloorMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uAccent: { value: new THREE.Color("#38bdf8") },
      uOpacity: { value: 1.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      varying vec3 vWorld;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorld = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uAccent;
      uniform float uOpacity;
      varying vec2 vUv;
      varying vec3 vWorld;

      void main() {
        vec2 p = vWorld.xz;
        float r = length(p);
        float fade = smoothstep(26.0, 2.5, r);

        // Concentric precision rings
        float rings = smoothstep(0.955, 0.995, cos(r * 1.5708));
        float majorRings = smoothstep(0.985, 0.998, cos(r * 0.5236));

        // Orthogonal micro-grid
        vec2 g = abs(fract(p * 0.5 - 0.5) - 0.5) / fwidth(p * 0.5);
        float gridLine = 1.0 - min(min(g.x, g.y), 1.0);

        // Subtle sweeping radar arc
        float ang = atan(p.y, p.x);
        float sweep = pow(max(0.0, cos(ang - uTime * 0.35)), 24.0) * smoothstep(14.5, 0.5, r);

        vec3 baseCol = vec3(0.07, 0.14, 0.25);
        vec3 col = baseCol * gridLine * 0.28
          + uAccent * rings * 0.16
          + vec3(0.55, 0.85, 1.0) * majorRings * 0.28
          + uAccent * sweep * 0.18;

        float alpha = (gridLine * 0.16 + rings * 0.22 + majorRings * 0.32 + sweep * 0.2) * fade * uOpacity;
        if (alpha < 0.004) discard;
        gl_FragColor = vec4(col, alpha);
      }
    `,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

/** Anti-aliased glowing contour-isoline surface shader for 3D statistical manifolds. */
export function createManifoldMaterial(lowColor, highColor, opacity = 0.86) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uLowColor: { value: new THREE.Color(lowColor) },
      uHighColor: { value: new THREE.Color(highColor) },
      uMinY: { value: 0.0 },
      uMaxY: { value: 2.6 },
      uOpacity: { value: opacity },
      uTime: { value: 0 },
    },
    vertexShader: /* glsl */ `
      varying vec3 vLocal;
      varying vec3 vNormal;
      varying vec3 vViewPos;
      void main() {
        vLocal = position;
        vNormal = normalize(normalMatrix * normal);
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vViewPos = -mv.xyz;
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 uLowColor;
      uniform vec3 uHighColor;
      uniform float uMinY;
      uniform float uMaxY;
      uniform float uOpacity;
      uniform float uTime;
      varying vec3 vLocal;
      varying vec3 vNormal;
      varying vec3 vViewPos;

      void main() {
        float h = clamp((vLocal.y - uMinY) / max(0.001, uMaxY - uMinY), 0.0, 1.0);
        vec3 base = mix(uLowColor, uHighColor, h);

        // Crisp elevation contour isolines
        float contour = abs(fract(h * 10.0 - 0.5) - 0.5) / max(0.0001, fwidth(h * 10.0));
        float iso = 1.0 - min(contour, 1.0);

        // Light + Fresnel rim
        vec3 n = normalize(gl_FrontFacing ? vNormal : -vNormal);
        vec3 v = normalize(vViewPos);
        vec3 l = normalize(vec3(0.4, 0.85, 0.55));
        float diff = 0.45 + 0.55 * max(0.0, dot(n, l));
        float fres = pow(1.0 - max(0.0, dot(n, v)), 2.8);

        float scan = smoothstep(0.95, 1.0, sin(vLocal.x * 1.4 - uTime * 1.2)) * 0.14;
        vec3 col = base * diff + vec3(0.88, 0.96, 1.0) * iso * 0.34 + base * fres * 0.6 + scan;
        gl_FragColor = vec4(col, clamp(uOpacity + fres * 0.2, 0.0, 0.96));
      }
    `,
    transparent: true,
    side: THREE.DoubleSide,
  });
}

/** Soft-bokeh additive glowing particle shader for deep ambient dust & channel motes. */
export function createGlowPointMaterial(size = 7.0, opacity = 0.72) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uSize: { value: size },
      uOpacity: { value: opacity },
      uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
    },
    vertexShader: /* glsl */ `
      attribute float aScale;
      attribute vec3 aColor;
      varying vec3 vColor;
      uniform float uSize;
      uniform float uPixelRatio;
      void main() {
        vColor = aColor;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp(uSize * aScale * uPixelRatio * (18.0 / max(2.0, -mv.z)), 1.5, 42.0);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vColor;
      uniform float uOpacity;
      void main() {
        vec2 c = gl_PointCoord - 0.5;
        float d = length(c) * 2.0;
        if (d > 1.0) discard;
        float core = exp(-d * d * 4.5);
        float halo = pow(1.0 - d, 2.2) * 0.45;
        gl_FragColor = vec4(vColor * (1.25 + core), (core + halo) * uOpacity);
      }
    `,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
}
