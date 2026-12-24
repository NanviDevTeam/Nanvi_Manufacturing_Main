/**
 * Exact Three.js port of DrawTo3D's 3D viewer materials, photo-studio reflection panorama,
 * lathe-turning groove shader, wood grain shader, and CAD-sketch 3D dimension annotations.
 *
 * Formulas ported verbatim from:
 * - DrawTo3D/core/materials.py
 * - DrawTo3D/app/widgets/materials.py
 * - DrawTo3D/app/widgets/dim_actors.py
 * - DrawTo3D/app/widgets/model_view.py
 */

const INK = "#101418";
const REFERENCE = "#7d8590";
const SKETCH = "#3d9bff";
const CENTRE = "#6fa8dc";
const CUT_HEX = "#ed8c40";

const _envCache = new WeakMap();

/**
 * Build DrawTo3D's exact photo-studio panorama (soft boxes, strip lights, 4 black flags,
 * warm floor / cool ceiling) and compile it to a PMREM environment map for crisp metal reflections.
 */
export function getStudioEnvMap(THREE, renderer) {
  if (_envCache.has(renderer)) return _envCache.get(renderer);
  const h = 256;
  const w = 2 * h;
  const data = new Uint8Array(w * h * 4);

  const edge = (x, a, b, soft) => {
    const q1 = Math.max(0, Math.min(1, (x - a) / soft));
    const q2 = Math.max(0, Math.min(1, (b - x) / soft));
    const q = q1 * q2;
    return q * q * (3 - 2 * q);
  };
  const panel = (u, v, u0, u1, v0, v1, power, soft = 0.03) =>
    power * edge(u, u0, u1, soft) * edge(v, v0, v1, soft);

  const blackFlags = [0.27, 0.47, 0.78, 0.945];

  for (let iy = 0; iy < h; iy++) {
    // v = 1 is ceiling (top), matching DrawTo3D studio_picture
    const v = (iy + 0.5) / h;
    const roomBase = 0.46 + 0.55 * Math.pow(Math.max(0, Math.min(1, (v - 0.25) / 0.75)), 1.3);
    const tintR = 1.02 - 0.05 * v;
    const tintG = 1.0;
    const tintB = 0.97 + 0.06 * v;

    for (let ix = 0; ix < w; ix++) {
      const u = (ix + 0.5) / w;
      const turn = 2 * Math.PI * u;
      let light =
        roomBase *
        (1.0 + 0.28 * Math.sin(turn + 0.6) + 0.22 * Math.sin(2 * turn + 2.1) + 0.10 * Math.sin(5 * turn));

      light += panel(u, v, 0.04, 0.22, 0.42, 0.82, 2.3, 0.05);
      light += panel(u, v, 0.33, 0.40, 0.25, 0.88, 1.9, 0.03);
      light += panel(u, v, 0.53, 0.72, 0.48, 0.80, 2.0, 0.05);
      light += panel(u, v, 0.84, 0.89, 0.25, 0.88, 1.7, 0.03);
      light += panel(u, v, 0.0, 1.0, 0.90, 1.02, 1.3, 0.03);

      for (let k = 0; k < blackFlags.length; k++) {
        const d = (u - blackFlags[k]) / 0.016;
        light *= 1.0 - 0.72 * Math.exp(-(d * d));
      }

      // Soft tone-map linear HDR to sRGB byte for DataTexture compatibility across all WebGL2 drivers
      const toByte = (val) => {
        const lin = Math.max(0, 0.62 * light * val);
        const mapped = lin / (1.0 + 0.28 * lin);
        return Math.max(0, Math.min(255, Math.round(Math.pow(mapped, 1.0 / 2.2) * 255)));
      };

      // Flip Y into Three.js DataTexture bottom-up order
      const row = iy;
      const idx = (row * w + ix) * 4;
      data[idx] = toByte(tintR);
      data[idx + 1] = toByte(tintG);
      data[idx + 2] = toByte(tintB);
      data[idx + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;

  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();
  const envTex = pmrem.fromEquirectangular(tex).texture;
  tex.dispose();
  pmrem.dispose();

  _envCache.set(renderer, envTex);
  return envTex;
}

const WOOD_NOISE_GLSL = /* glsl */ `
varying vec3 vD23LocalPos;
float d23GrainHash(vec3 p) {
  p = fract(p * 0.3183099 + 0.1);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float d23GrainNoise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(d23GrainHash(i), d23GrainHash(i + vec3(1.0, 0.0, 0.0)), f.x),
        mix(d23GrainHash(i + vec3(0.0, 1.0, 0.0)), d23GrainHash(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
    mix(mix(d23GrainHash(i + vec3(0.0, 0.0, 1.0)), d23GrainHash(i + vec3(1.0, 0.0, 1.0)), f.x),
        mix(d23GrainHash(i + vec3(0.0, 1.0, 1.0)), d23GrainHash(i + vec3(1.0, 1.0, 1.0)), f.x), f.y),
    f.z
  );
}
`;

const GROOVES_GLSL = /* glsl */ `
varying vec3 vD23LocalPos;
varying vec3 vD23PartX;
varying vec3 vD23PartY;
varying vec3 vD23PartZ;
float d23MarkHash(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}
float d23MarkNoise(float x) {
  float i = floor(x);
  float f = fract(x);
  return mix(d23MarkHash(i), d23MarkHash(i + 1.0), f * f * (3.0 - 2.0 * f));
}
float d23Marks(float s) {
  float sum = 0.0;
  float f = 95.0;
  float a = 0.30;
  for (int i = 0; i < 4; i++) {
    float w = fwidth(s * f);
    sum += a * (d23MarkNoise(s * f + 17.0 * float(i)) - 0.5) * (1.0 - smoothstep(0.35, 0.9, w));
    f *= 1.9;
    a *= 1.15;
  }
  return 2.0 * sum;
}
`;

/**
 * Create a Three.js PBR material matching DrawTo3D's exact `core.materials.Material`.
 */
export function createDrawTo3DMaterial(THREE, matDef, partSize = 35.0, isCutFace = false, studioEnv = null) {
  if (isCutFace) {
    return new THREE.MeshStandardMaterial({
      color: new THREE.Color(CUT_HEX),
      metalness: 0.0,
      roughness: 0.45,
      envMap: studioEnv || null,
      envMapIntensity: studioEnv ? 0.35 : 0.0,
      side: THREE.DoubleSide,
    });
  }

  const m = matDef || {
    name: "Polished steel",
    group: "Metal",
    color: [0.80, 0.81, 0.83],
    metallic: 1.0,
    roughness: 0.20,
    opacity: 1.0,
    grooves: 0.05,
    wood: null,
    reflect: [0.62, 0.625, 0.64],
    plain: false,
  };

  if (m.plain) {
    return new THREE.MeshStandardMaterial({
      color: new THREE.Color(m.color[0], m.color[1], m.color[2]),
      metalness: 0.04,
      roughness: 0.48,
      emissive: new THREE.Color(0x161b22),
      emissiveIntensity: 0.08,
      envMap: null,
      side: THREE.DoubleSide,
    });
  }

  // Exact DrawTo3D shown_color: metals use measured reflectance directly (linear RGB!)
  const colArr = m.reflect || m.color || [0.8, 0.8, 0.8];
  const color = new THREE.Color();
  if (m.reflect) {
    color.setRGB(colArr[0], colArr[1], colArr[2], THREE.LinearSRGBColorSpace);
  } else {
    color.setRGB(colArr[0], colArr[1], colArr[2], THREE.SRGBColorSpace);
  }

  const isGlass = Number(m.opacity ?? 1.0) < 0.99;
  const mat = new THREE.MeshPhysicalMaterial({
    color,
    metalness: Number(m.metallic ?? 0.0),
    roughness: Number(m.roughness ?? 0.3),
    opacity: Number(m.opacity ?? 1.0),
    transparent: isGlass,
    depthWrite: !isGlass,
    clearcoat: isGlass ? 1.0 : (m.wood ? 0.12 : 0.0),
    clearcoatRoughness: isGlass ? 0.05 : 0.35,
    envMap: studioEnv || null,
    envMapIntensity: isGlass ? 1.35 : (m.metallic > 0.5 ? 1.25 : 0.65),
    side: THREE.DoubleSide,
  });

  const safeSize = Math.max(1.0, Number(partSize) || 35.0);

  if (m.wood && m.wood.length === 2) {
    const [early, late] = m.wood;
    mat.customProgramCacheKey = () => `d23-wood-${m.name}-${safeSize.toFixed(2)}`;
    mat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace("#include <common>", "#include <common>\nvarying vec3 vD23LocalPos;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvD23LocalPos = position;");
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <common>", "#include <common>\n" + WOOD_NOISE_GLSL)
        .replace(
          "#include <color_fragment>",
          `#include <color_fragment>
          {
            vec3 q = vD23LocalPos / ${safeSize.toFixed(5)};
            vec3 p = q + vec3(0.83 + 0.10 * q.z, 0.41 - 0.06 * q.z, 0.0);
            float wob = d23GrainNoise(vec3(p.xy * 2.2, p.z * 0.7)) - 0.5;
            float ring = fract(length(p.xy) * 9.0 + 1.5 * wob);
            float late = smoothstep(0.30, 0.92, ring) * (1.0 - smoothstep(0.92, 1.0, ring));
            float fibre = d23GrainNoise(vec3(p.xy * 85.0, p.z * 3.5));
            float slow = d23GrainNoise(vec3(p.xy * 1.6, p.z * 0.9) + 7.0);
            vec3 c = mix(
              vec3(${early[0].toFixed(4)}, ${early[1].toFixed(4)}, ${early[2].toFixed(4)}),
              vec3(${late[0].toFixed(4)}, ${late[1].toFixed(4)}, ${late[2].toFixed(4)}),
              clamp(0.80 * late + 0.22 * (fibre - 0.5), 0.0, 1.0)
            );
            diffuseColor.rgb = pow(c * (0.80 + 0.22 * fibre + 0.20 * slow), vec3(2.2));
          }`
        );
    };
  } else if (Number(m.grooves || 0) > 0) {
    const grv = Number(m.grooves);
    mat.customProgramCacheKey = () => `d23-grooves-${grv.toFixed(3)}-${safeSize.toFixed(2)}`;
    mat.onBeforeCompile = (shader) => {
      shader.vertexShader = shader.vertexShader
        .replace(
          "#include <common>",
          "#include <common>\nvarying vec3 vD23LocalPos;\nvarying vec3 vD23PartX;\nvarying vec3 vD23PartY;\nvarying vec3 vD23PartZ;"
        )
        .replace(
          "#include <begin_vertex>",
          `#include <begin_vertex>
          vD23LocalPos = position;
          vD23PartX = normalMatrix[0];
          vD23PartY = normalMatrix[1];
          vD23PartZ = normalMatrix[2];`
        );
      shader.fragmentShader = shader.fragmentShader
        .replace("#include <common>", "#include <common>\n" + GROOVES_GLSL)
        .replace(
          "#include <normal_fragment_maps>",
          `#include <normal_fragment_maps>
          {
            float far = max(length(vD23LocalPos.xy), 1e-6);
            vec3 outward = normalize(vD23LocalPos.x * vD23PartX + vD23LocalPos.y * vD23PartY);
            vec3 axis = normalize(vD23PartZ);
            vec3 n0 = normal;
            vec3 around = cross(axis, outward);
            vec3 across = cross(around, n0);
            if (length(across) > 0.2) {
              across = normalize(across);
              float s = abs(dot(n0, axis)) > 0.5 ? far : vD23LocalPos.z;
              normal = normalize(n0 + ${grv.toFixed(4)} * d23Marks(s / ${safeSize.toFixed(5)}) * across);
            }
          }`
        );
    };
  }

  return mat;
}

function makeTextPlane(THREE, text, height, colorHex) {
  const fontPx = 128;
  const font = `${fontPx}px "Segoe UI", Arial, sans-serif`;
  const measureCanvas = document.createElement("canvas");
  const mctx = measureCanvas.getContext("2d");
  mctx.font = font;
  const metrics = mctx.measureText(text);
  const padX = 24;
  const padY = 18;
  const textW = Math.ceil(metrics.width);
  const ascent = Math.ceil(metrics.actualBoundingBoxAscent || fontPx * 0.72);
  const descent = Math.ceil(metrics.actualBoundingBoxDescent || fontPx * 0.22);
  const cw = Math.max(32, textW + padX * 2);
  const ch = Math.max(32, ascent + descent + padY * 2);

  const canvas = document.createElement("canvas");
  canvas.width = cw;
  canvas.height = ch;
  const ctx = canvas.getContext("2d");
  ctx.font = font;
  ctx.fillStyle = colorHex;
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(text, cw * 0.5, padY + ascent);

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  tex.needsUpdate = true;

  // Scale so capital height matches `height` in mm (same exact metric as DrawTo3D text_mesh)
  const capHeightPx = ascent || fontPx * 0.72;
  const worldH = (ch / capHeightPx) * height;
  const worldW = (cw / ch) * worldH;
  const geo = new THREE.PlaneGeometry(worldW, worldH);
  // Shift geometry so local y=0 sits on the text baseline (just like DrawTo3D text_mesh!)
  const baselineOffset = ((ch * 0.5) - (padY + ascent)) / ch * worldH;
  geo.translate(0, -baselineOffset, 0);

  const mat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    alphaTest: 0.08,
    depthTest: false,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geo, mat);
  mesh.renderOrder = 20;
  return mesh;
}

/**
 * Build DrawTo3D's exact CAD-sketch dimension annotations lying in the profile plane `y = 0`
 * (using the exact same `(z, r) -> (r, 0, z + z_shift)` mapping as `app/widgets/dim_actors.py`).
 *
 * Returns `{ group, extent, faceCamera(camera) }`.
 */
export function buildDrawTo3DAnnotations(THREE, layout) {
  const group = new THREE.Group();
  if (!layout || !Array.isArray(layout.shapes)) {
    return { group, extent: [], faceCamera: () => {} };
  }

  const zShift = Number(layout.z_shift || 0);
  const h = Math.max(0.2, Number(layout.text_height || 2.0));
  const to3d = (p) => new THREE.Vector3(Number(p[1]), 0, Number(p[0]) + zShift);

  const addSegments = (polylines, colorHex, renderOrder = 12) => {
    const pts = [];
    for (const poly of polylines || []) {
      for (let i = 0; i < poly.length - 1; i++) {
        pts.push(to3d(poly[i]), to3d(poly[i + 1]));
      }
    }
    if (!pts.length) return;
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({
      color: new THREE.Color(colorHex),
      depthTest: false,
      depthWrite: false,
      transparent: true,
      opacity: 0.96,
    });
    const segs = new THREE.LineSegments(geo, mat);
    segs.renderOrder = renderOrder;
    group.add(segs);
  };

  // 1. Dashed centre line (#6fa8dc)
  const dash = 0.9 * h;
  const skip = 0.5 * h;
  const dashes = [];
  for (const [a, b] of layout.centre_lines || []) {
    const dz = b[0] - a[0];
    const dr = b[1] - a[1];
    const len = Math.hypot(dz, dr);
    if (len <= 1e-6) continue;
    for (let t = 0; t < len; t += dash + skip) {
      const t1 = Math.min(t + dash, len);
      dashes.push([
        [a[0] + (dz * t) / len, a[1] + (dr * t) / len],
        [a[0] + (dz * t1) / len, a[1] + (dr * t1) / len],
      ]);
    }
  }
  addSegments(dashes, CENTRE, 10);

  // 2. Blue half-profile sketch outline (#3d9bff)
  addSegments(layout.profile || [], SKETCH, 11);

  const texts = [];
  const extent = [];

  for (const isRef of [true, false]) {
    const grp = layout.shapes.filter((s) => Boolean(s.reference) === isRef);
    if (!grp.length) continue;
    const col = isRef ? REFERENCE : INK;

    const lines = [];
    const arrowVerts = [];
    for (const s of grp) {
      for (const ln of s.lines || []) {
        lines.push(ln);
        extent.push(to3d(ln[0]), to3d(ln[1]));
      }
      for (const ar of s.arrows || []) {
        const [z, r] = ar.tip;
        const [dz, dr] = ar.dir;
        const bz = z - 1.1 * h * dz;
        const br = r - 1.1 * h * dr;
        const sz = -dr * 0.2 * h;
        const sr = dz * 0.2 * h;
        const p0 = to3d([z, r]);
        const p1 = to3d([bz + sz, br + sr]);
        const p2 = to3d([bz - sz, br - sr]);
        arrowVerts.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
      }
      if (s.label && s.label.text) {
        const mesh = makeTextPlane(THREE, s.label.text, h, col);
        const at = to3d(s.label.at);
        mesh.position.copy(at);
        group.add(mesh);
        texts.push({ mesh, at: at.clone(), vertical: Boolean(s.label.vertical), h });
        extent.push(to3d([s.label.at[0], s.label.at[1] + 1.2 * h]));
      }
    }

    addSegments(lines, col, isRef ? 12 : 14);

    if (arrowVerts.length) {
      const ageo = new THREE.BufferGeometry();
      ageo.setAttribute("position", new THREE.Float32BufferAttribute(arrowVerts, 3));
      const amat = new THREE.MeshBasicMaterial({
        color: new THREE.Color(col),
        depthTest: false,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const amesh = new THREE.Mesh(ageo, amat);
      amesh.renderOrder = isRef ? 13 : 15;
      group.add(amesh);
    }
  }

  for (const [a, b] of layout.centre_lines || []) {
    extent.push(to3d(a), to3d(b));
  }

  const _invMat = new THREE.Matrix4();
  const _camLocal = new THREE.Vector3();
  const _tgtLocal = new THREE.Vector3();
  const _upLocal = new THREE.Vector3();
  const _back = new THREE.Vector3();
  const _right = new THREE.Vector3();
  const _axis = new THREE.Vector3(0, 0, 1);
  const _radial = new THREE.Vector3(1, 0, 0);
  const _normal = new THREE.Vector3();
  const _u = new THREE.Vector3();
  const _v = new THREE.Vector3();
  const _home = new THREE.Vector3();
  const _m = new THREE.Matrix4();

  // Exact port of DrawTo3D DimensionActors.face_camera() in group local CAD space (Z axis, X radial, Y normal)
  const faceCamera = (camera, targetWorld) => {
    if (!texts.length || !group.parent) return;
    group.updateMatrixWorld(true);
    _invMat.copy(group.matrixWorld).invert();
    _camLocal.copy(camera.position).applyMatrix4(_invMat);
    _tgtLocal.copy(targetWorld || new THREE.Vector3()).applyMatrix4(_invMat);
    _upLocal.copy(camera.up).transformDirection(_invMat).normalize();

    _back.subVectors(_camLocal, _tgtLocal).normalize();
    _right.crossVectors(_upLocal, _back).normalize();
    _normal.set(0, _back.y >= 0 ? 1 : -1, 0);

    for (const item of texts) {
      _u.copy(item.vertical ? _radial : _axis);
      let lean = _u.dot(item.vertical ? _upLocal : _right);
      if (Math.abs(lean) < 1e-6) {
        lean = _u.dot(item.vertical ? _right : _upLocal);
      }
      if (lean < 0) _u.negate();
      _v.crossVectors(_normal, _u).normalize();

      // Keep text on its proper side of the dimension line when flipped
      _home.copy(item.vertical ? _axis : _radial);
      if (item.vertical) _home.negate();
      item.mesh.position.copy(item.at);
      if (_v.dot(_home) < 0) {
        item.mesh.position.addScaledVector(_home, item.h);
      }
      _m.makeBasis(_u, _v, _normal);
      item.mesh.quaternion.setFromRotationMatrix(_m);
    }
  };

  return { group, extent, faceCamera };
}
