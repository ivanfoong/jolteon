//! `jolteon-dsl` — Declarative `Jolteon-Pipe` scene/lighting/render DSL, GBNF grammar, and
//! transactional `Session` with O(1) CoW checkpoints & auto-rollback on `--strict` failure.

use jolteon_ir::shader;

use jolteon_bvh::SceneBvh;
use jolteon_cpu::encode::{encode_openexr, encode_png_rgba};
use jolteon_cpu::fixtures::{
    make_box, make_cylinder, make_plane, make_sphere, make_studio_cyclorama, make_torus,
};
use jolteon_cpu::loaders::decode_image_rgba;
use jolteon_cpu::loaders::load_scene_bytes;
#[cfg(not(target_arch = "wasm32"))]
use jolteon_cpu::loaders::load_scene_path;
use jolteon_cpu::oracle::probe_pixel;
use jolteon_cpu::realtime::TemporalHistory;
use jolteon_cpu::{render_contact_sheet, RenderOutput};
use jolteon_ir::{
    kelvin_to_rgb, Camera, DecalAnchor, DecalLayer, DecalPreset, DenoiseMode, DisplaceSpec, EnvPreset,
    GrainKind, Light, LightKind, Mat4, Material, OpenPbrParams, RenderConfig, RenderEngineKind,
    Scene, SceneObject, SurfaceDetail, Texture2D, TextureMapping, ToneMapper, UvTransform, Vec3,
    WearSubstrate, PI,
};
use std::collections::{BTreeMap, BTreeSet};

/// Compact ~340-token language specification (`jolteon spec`).
pub fn spec_text() -> &'static str {
    r#"Jolteon-Pipe v0.1 (Z-up meters; solo or paired with forma/hullyeah .glb/.usda/.obj/.stl/.blend)
Sources:
  import("path.glb|obj|stl|usda|blend", as="hero")
  box(sx, sy, sz, z0=) | sphere(r, z0=) | cyl(r, h, z0=) | torus(R, r, z0=) | plane(size)  # each may open with its name: sphere("hero", r=0.55)
  studio_cyclorama("stage", size=20, color=(0.14,0.15,0.17), rough=0.85) | flag_card("neg", size=(0.4,0.4)) | aim(hero, az=-90, el=20, dist=0.18)
Object Pipe (|):
  mat("preset_or_name", from="existing_material", base=(r,g,b), metallic=, rough=, aniso=, ior=, trans=, dispersion=, bevel_mm=, finish="cast_stipple"|"bead_blast"|"foil_crinkle", bump_mm=, grain_mm=, smudge=, edge_wear=, wear_mm=, wear_bias=(x,y,z), substrate="auto"|"metal"|"polymer", cavity=, joint_grime=, joint_mm=, dust=, dust_color=, scratches=, scratch_mm=, collimated=(ax,ay,az), eyebox_deg=, speckle=, speckle_mm=, normal_map=, disp_map=, disp_mm=, triplanar_mm=, shader="..." or shader_file="path.surface", coat=, coat_rough=, fuzz=, fuzz_color=(r,g,b), irid=, emission=)
  displace(mm=0.03, finish="cast_stipple", grain_mm=0.32, map="height.png", edge_mm=0.6, max_tris=180000)
  decal("anchor_name", map="art.png", preset="foil_sticker"|"silkscreen", peel=0.35, scuff=0.45, crinkle=0.45, thickness_mm=0.08, rough=0.32, opacity=1.0)
  Surface shaders: assignments to base, rough, metallic, coat, ior, dispersion, trans_color, emission; inputs pos, normal, uv. Example: grain=noise(pos*6); rough=0.1+0.5*grain
  place(x=, y=, z=) | place(x, y, z) | place(z) | ground(z=0) | move(x,y,z) | rot(rx,ry,rz) | scale(s)
  shadow_catcher(true|false) | hero(true|false) | camera_visible(true|false)
Lighting & Environment:
  env("studio_soft"|"studio_3point"|"product_dark_rim"|"arch_overcast"|"clear_day_sky"|"golden_hour_sky"|"sky"|"path.exr|.hdr|.png|.jpg", ev=0, rot=0, bg_blur=0, bg_ev=0, sun_el=42, sun_az=35)
  area_light("key", size=(2.5,1.5), ev=4.2 | power=W | lumens=lm | cd=cd, feather=0.6, spread=75, temp=5600, color=(r,g,b), pos=(x,y,z)) | aim(target, az=38, el=42, dist=5)
  sun_light("sun", az=35, el=42, power=5.0 | lux=lx, temp=5800, angle=0.53)
  point_light("fill", pos=(x,y,z), power=100 | lumens=lm | cd=cd, temp=6500, radius=0.1)
  clear_lights()
  Units: 683 lm per render watt of luminance; cd is peak (on-axis) intensity; one intensity unit per light.
Meter:
  incident("name", pos=(x,y,z) | obj, normal=(nx,ny,nz) | facing="light"|"camera"|(x,y,z), bounce=false|true|rays, strata=64)
  -> lux per light + env (+ bounce), EV100 (ISO 2720 flat, C=250), ev_hint (render ev putting 18% grey at 0.18)
Camera & Render:
  focus(parts="a,b", tags="top,side", lineage=(3,7), context_spp=4, dilate=1) | focus(off)  # pt only: full spp where paths touch the focus (Sculta --provenance .glb)
  camera(fov=45, lens=, fstop=0, focus=m|hero, shift=(sx,sy), pos=(x,y,z), target=(x,y,z)) | frame(hero, fill=0.72, az=32, el=22) | focus_on(part)
  render(cam, engine="realtime"|"fast"|"pt", res=(512,512), spp=16, taa=1, csm=3, fxaa=true, rt_scale=1.0, sharpen=0.35, tone="agx"|"agx_punchy"|"pbr_neutral"|"aces"|"standard", denoise="atrous"|"fast"|"off", ev=0, auto_ev=false, bloom=0.03, lens_dirt=0, dispersion=0, ssr=true, ssilvb=true, transparent=false, dark_field=false, crop=false, include_hulls=false, lod=0, seed=42, adaptive=0.02, strict=true)"#
}

/// GBNF grammar for constrained decoding (`jolteon spec --gbnf`).
pub fn gbnf_grammar() -> &'static str {
    r#"root ::= (stmt "\n")*
stmt ::= (ident ws "=" ws)? expr (ws "|" ws call)*
expr ::= call (ws "+" ws call)*
call ::= ident "(" ws arglist? ws ")"
arglist ::= arg (ws "," ws arg)*
arg ::= (ident ws "=" ws)? value
value ::= string | tuple | number | bool | ident
tuple ::= "(" ws number (ws "," ws number)* ws ")"
bool ::= "true" | "false"
string ::= "\"" [^"\n]* "\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
ident ::= [a-zA-Z_][a-zA-Z0-9_]*
ws ::= [ \t]*"#
}

#[derive(Clone, Debug)]
struct SessionSnapshot {
    scene: Scene,
    config: RenderConfig,
    vars: BTreeMap<String, Vec<usize>>,
    cameras: BTreeMap<String, Camera>,
    focus_on: Option<String>,
    lights_with_pos: BTreeSet<usize>,
}

#[derive(Clone, Debug)]
pub struct EvalResult {
    pub ok: bool,
    pub summary: String,
    pub rendered: bool,
}

#[derive(Clone, Debug)]
pub struct Session {
    pub scene: Scene,
    pub config: RenderConfig,
    pub vars: BTreeMap<String, Vec<usize>>,
    pub last_render: Option<RenderOutput>,
    pub last_probe_summary: Option<String>,
    pub temporal: TemporalHistory,
    cached_bvh: Option<(u64, std::sync::Arc<SceneBvh>)>,
    cached_env: Option<(u64, std::sync::Arc<jolteon_cpu::env::BakedEnv>)>,
    history: Vec<SessionSnapshot>,
    checkpoints: BTreeMap<String, SessionSnapshot>,
    #[cfg(not(target_arch = "wasm32"))]
    pub base_dir: Option<std::path::PathBuf>,
    /// `incident()` readings taken by the script being evaluated, appended to its summary.
    meter_notes: Vec<String>,
    /// The cameras a script made, by the variable it bound them to: `cam = camera(...) | frame(...)`,
    /// for `render(cam, ...)`, which renders with that camera wherever a later one stood.
    cameras: BTreeMap<String, Camera>,
    /// The thing `camera(focus=thing)` names; the camera is focused on it once the script has set it
    /// where it stands, before the render, as `frame(...)` moves it after `camera(...)`.
    focus_on: Option<String>,
    /// The lights whose call gave `pos=`, for what `aim` says of them.
    lights_with_pos: BTreeSet<usize>,
    /// Whether `aim` has said of a point in the script being evaluated: it says once a script.
    aim_noted: bool,
}

fn scene_geom_fingerprint(scene: &Scene, cfg: &RenderConfig) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    };
    mix(&mut h, cfg.include_collision_hulls as u64);
    mix(&mut h, cfg.lod_level as u64);
    mix(&mut h, scene.meshes.len() as u64);
    mix(&mut h, scene.objects.len() as u64);
    for m in &scene.meshes {
        mix(&mut h, std::sync::Arc::as_ptr(m) as usize as u64);
        mix(&mut h, m.indices.len() as u64);
    }
    for o in &scene.objects {
        mix(&mut h, o.mesh_idx as u64);
        mix(&mut h, o.visible as u64);
        mix(&mut h, o.is_collision_hull as u64);
        mix(&mut h, o.is_shadow_catcher as u64);
        mix(&mut h, o.lod_level as u64);
        mix(&mut h, o.material_override.unwrap_or(u32::MAX) as u64);
        for &f in &o.transform.cols[0] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[1] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[2] { mix(&mut h, f.to_bits() as u64); }
        for &f in &o.transform.cols[3] { mix(&mut h, f.to_bits() as u64); }
    }
    h
}

fn scene_env_fingerprint(scene: &Scene) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    };
    mix(&mut h, scene.env.exposure_ev.to_bits() as u64);
    mix(&mut h, scene.env.rotation_deg.to_bits() as u64);
    mix(&mut h, scene.env.bg_blur.to_bits() as u64);
    mix(&mut h, scene.env.bg_exposure_ev.to_bits() as u64);
    mix(&mut h, scene.volume.density.to_bits() as u64);
    mix(&mut h, scene.volume.color.x.to_bits() as u64);
    mix(&mut h, scene.volume.color.y.to_bits() as u64);
    mix(&mut h, scene.volume.color.z.to_bits() as u64);
    mix(&mut h, scene.volume.anisotropy.to_bits() as u64);
    mix(&mut h, scene.volume.height_falloff.to_bits() as u64);
    mix(&mut h, scene.volume.height_base.to_bits() as u64);
    mix(&mut h, scene.volume.max_distance.to_bits() as u64);
    mix(&mut h, scene.volume.emission.x.to_bits() as u64);
    mix(&mut h, scene.volume.emission.y.to_bits() as u64);
    mix(&mut h, scene.volume.emission.z.to_bits() as u64);
    match &scene.env.preset {
        EnvPreset::StudioSoft => mix(&mut h, 1),
        EnvPreset::Studio3Point => mix(&mut h, 2),
        EnvPreset::ProductDarkRim => mix(&mut h, 3),
        EnvPreset::ArchOvercast => mix(&mut h, 4),
        EnvPreset::ClearDaySky => mix(&mut h, 5),
        EnvPreset::GoldenHourSky => mix(&mut h, 6),
        EnvPreset::Solid(c) => {
            mix(&mut h, 7);
            mix(&mut h, c.x.to_bits() as u64);
            mix(&mut h, c.y.to_bits() as u64);
            mix(&mut h, c.z.to_bits() as u64);
        }
        EnvPreset::PhysicalSky { sun_elevation_deg, sun_azimuth_deg, air_density, dust_density, ozone_density, altitude_m } => {
            mix(&mut h, 8);
            for f in [*sun_elevation_deg, *sun_azimuth_deg, *air_density, *dust_density, *ozone_density, *altitude_m] {
                mix(&mut h, f.to_bits() as u64);
            }
        }
        EnvPreset::Hdri(t) => {
            mix(&mut h, 9);
            mix(&mut h, std::sync::Arc::as_ptr(&t.rgba8) as usize as u64);
            mix(&mut h, std::sync::Arc::as_ptr(&t.rgba32f) as usize as u64);
        }
    }
    h
}

impl Default for Session {
    fn default() -> Self { Self::new() }
}

impl Session {
    pub fn new() -> Self {
        Self {
            scene: Scene::default(),
            config: RenderConfig::default(),
            vars: BTreeMap::new(),
            last_render: None,
            last_probe_summary: None,
            meter_notes: Vec::new(),
            cameras: BTreeMap::new(),
            focus_on: None,
            lights_with_pos: BTreeSet::new(),
            aim_noted: false,
            temporal: TemporalHistory::new(),
            cached_bvh: None,
            cached_env: None,
            history: Vec::new(),
            checkpoints: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            base_dir: None,
        }
    }

    /// Return a cached `SceneBvh`, rebuilding only when geometry/transforms/LOD change.
    pub fn get_or_build_bvh(&mut self) -> std::sync::Arc<SceneBvh> {
        let key = scene_geom_fingerprint(&self.scene, &self.config);
        if let Some((k, ref b)) = self.cached_bvh {
            if k == key {
                return std::sync::Arc::clone(b);
            }
        }
        let b = std::sync::Arc::new(SceneBvh::build(
            &self.scene,
            self.config.include_collision_hulls,
            self.config.lod_level,
        ));
        self.cached_bvh = Some((key, std::sync::Arc::clone(&b)));
        b
    }

    /// Return a cached `BakedEnv`, rebuilding only when environment settings change.
    pub fn get_or_build_env(&mut self) -> std::sync::Arc<jolteon_cpu::env::BakedEnv> {
        let key = scene_env_fingerprint(&self.scene);
        if let Some((k, ref e)) = self.cached_env {
            if k == key {
                return std::sync::Arc::clone(e);
            }
        }
        let e = std::sync::Arc::new(jolteon_cpu::env::BakedEnv::build(&self.scene.env));
        self.cached_env = Some((key, std::sync::Arc::clone(&e)));
        e
    }

    /// Append this eval's `incident()` readings to its summary.
    fn with_meters(&mut self, summary: String) -> String {
        if self.meter_notes.is_empty() {
            return summary;
        }
        let mut s = summary.trim_end().to_string();
        for note in self.meter_notes.drain(..) {
            s.push('\n');
            s.push_str(&note);
        }
        s.push('\n');
        s
    }

    /// Take an incident meter reading at `pos` facing `normal` with the current scene.
    pub fn incident(&mut self, pos: Vec3, normal: Vec3, opts: jolteon_cpu::photometry::MeterOptions) -> jolteon_cpu::photometry::IncidentReading {
        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        jolteon_cpu::photometry::incident(&self.scene, &bvh, &env, &self.config, pos, normal, opts)
    }

    fn snapshot(&self) -> SessionSnapshot {
        SessionSnapshot {
            scene: self.scene.clone(),
            config: self.config,
            vars: self.vars.clone(),
            cameras: self.cameras.clone(),
            focus_on: self.focus_on.clone(),
            lights_with_pos: self.lights_with_pos.clone(),
        }
    }

    fn restore(&mut self, snap: SessionSnapshot) {
        self.scene = snap.scene;
        self.config = snap.config;
        self.vars = snap.vars;
        self.cameras = snap.cameras;
        self.focus_on = snap.focus_on;
        self.lights_with_pos = snap.lights_with_pos;
    }

    /// Focus the camera on the thing `camera(focus=thing)` named, now that the script has put the camera
    /// where it stands. A name unknown to the scene fails as `focus_on` does.
    fn settle_focus_on(&mut self) -> Result<(), String> {
        if let Some(name) = self.focus_on.clone() {
            self.focus_camera_on(&name, 0.0)?;
        }
        Ok(())
    }

    pub fn checkpoint(&mut self, tag: &str) {
        self.checkpoints.insert(tag.to_string(), self.snapshot());
    }

    pub fn rollback(&mut self, tag: &str) -> Result<(), String> {
        let Some(snap) = self.checkpoints.get(tag).cloned() else {
            return Err(format!("unknown checkpoint '{tag}'"));
        };
        self.restore(snap);
        self.last_render = None;
        self.last_probe_summary = None;
        self.temporal.reset();
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), String> {
        let Some(snap) = self.history.pop() else { return Err("nothing to undo".into()); };
        self.restore(snap);
        self.last_render = None;
        self.last_probe_summary = None;
        self.temporal.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.scene = Scene::default();
        self.config = RenderConfig::default();
        self.vars.clear();
        self.cameras.clear();
        self.focus_on = None;
        self.lights_with_pos.clear();
        self.last_render = None;
        self.last_probe_summary = None;
        self.cached_bvh = None;
        self.cached_env = None;
        self.temporal.reset();
        self.history.clear();
        self.checkpoints.clear();
    }

    /// Load raw bytes (`.glb`, `.gltf`, `.obj`, `.stl`, `.usda`, `.blend`) directly into the session (works in WASM too!).
    pub fn load_bytes(&mut self, alias: &str, ext: &str, bytes: &[u8]) -> Result<String, String> {
        let previous = self.snapshot();
        let objs = load_scene_bytes(&mut self.scene, bytes, ext, alias)?;
        self.history.push(previous);
        self.vars.insert(alias.to_string(), objs.clone());
        let b = self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level);
        if b.is_valid() && !self.scene.camera_from_asset {
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            self.scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, aspect);
        }
        let vis_cnt = objs.iter().filter(|&&i| !self.scene.objects[i].is_collision_hull && self.scene.objects[i].lod_level == 0).count();
        let hull_cnt = objs.iter().filter(|&&i| self.scene.objects[i].is_collision_hull).count();
        Ok(format!("loaded '{alias}' (.{ext}): {vis_cnt} visual objs, {hull_cnt} collision hulls (auto-hidden)"))
    }

    /// Load a scene from a filesystem path (supports external `.gltf` `.bin`/`.jpg`/`.png` resources!).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_path(&mut self, alias: &str, path: &std::path::Path) -> Result<String, String> {
        let previous = self.snapshot();
        let objs = load_scene_path(&mut self.scene, path, alias)?;
        self.history.push(previous);
        self.vars.insert(alias.to_string(), objs.clone());
        let b = self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level);
        if b.is_valid() && !self.scene.camera_from_asset {
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            self.scene.camera.frame_aabb(b, 0.72, 32.0, 22.0, aspect);
        }
        let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("glb");
        let vis_cnt = objs.iter().filter(|&&i| !self.scene.objects[i].is_collision_hull && self.scene.objects[i].lod_level == 0).count();
        let hull_cnt = objs.iter().filter(|&&i| self.scene.objects[i].is_collision_hull).count();
        Ok(format!("loaded '{alias}' (.{ext}): {vis_cnt} visual objs, {hull_cnt} collision hulls (auto-hidden)"))
    }

    /// Evaluate a `Jolteon-Pipe` script; if `strict` is true and render/strict fails, rolls back atomically.
    /// Reuses cached `SceneBvh` and `BakedEnv` across camera/lighting/material edits (0 ms rebuild).
    pub fn eval(&mut self, code: &str, strict: bool) -> EvalResult {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;
        self.meter_notes.clear();
        self.aim_noted = false;

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for (line, stmt) in &statements {
            if let Err(e) = self.exec_stmt(*line, stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false };
            }
        }

        if let Err(e) = self.settle_focus_on() {
            if strict {
                self.restore(prev);
                self.history.pop();
            }
            return EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false };
        }
        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        let out = jolteon_cpu::render_scene_with_cache(&self.scene, &bvh, &env, &self.config, &mut self.temporal);
        let ok = out.audit.strict_pass;
        let summary = self.with_meters(out.summary.clone());
        if !ok && strict {
            self.restore(prev);
            self.history.pop();
            return EvalResult { ok: false, summary, rendered: false };
        }
        self.last_render = Some(out);
        self.last_probe_summary = None;
        EvalResult { ok, summary, rendered: true }
    }

    /// Move 37 Lazy Probe-First Evaluation (~1-2 ms, zero dense framebuffer!):
    /// Runs `oracle::probe_audit()` over the cached BVH + IBL to validate all 9 `--strict` invariants
    /// and compute closed-form `hint: ev`/`fill` diagnostics. Rolls back atomically on strict failure,
    /// and leaves pixel materialization lazy until `export_png()` / `export_exr()` is called.
    pub fn eval_probe(&mut self, code: &str, strict: bool) -> EvalResult {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        match self.probe_script(code, strict, None) {
            Ok(out) => out,
            Err(summary) => {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                EvalResult { ok: false, summary, rendered: false }
            }
        }
    }

    /// Evaluate an independent still from a named checkpoint, with one undo step.
    /// The script frames the resting scene before applying its sampled transforms.
    ///
    /// # Errors
    /// An unknown checkpoint, failed import, script error or failed strict audit
    /// preserves the previously active scene and its exportable image.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_probe_from_checkpoint(
        &mut self,
        tag: &str,
        code: &str,
        strict: bool,
        preload: Option<(&str, &std::path::Path)>,
    ) -> Result<EvalResult, String> {
        self.eval_probe_transaction(Some(tag), code, strict, preload)
    }

    /// Apply the optional preload and all script statements as one undoable MCP eval.
    /// A non-strict audit may commit. Import and script errors always roll back.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_probe_transaction(
        &mut self,
        checkpoint: Option<&str>,
        code: &str,
        strict: bool,
        preload: Option<(&str, &std::path::Path)>,
    ) -> Result<EvalResult, String> {
        let previous = self.snapshot();
        let depth = self.history.len();
        if let Some(tag) = checkpoint {
            let rest = self.checkpoints.get(tag).cloned()
                .ok_or_else(|| format!("unknown checkpoint '{tag}'"))?;
            self.restore(rest);
        }
        let result = (|| {
            if let Some((alias, path)) = preload {
                self.load_path(alias, path).map_err(|e| format!("load_path failed: {e}"))?;
            }
            self.probe_script(code, strict, preload.map(|(_, path)| path))
        })();
        self.history.truncate(depth);
        if result.is_ok() {
            self.history.push(previous);
            if checkpoint.is_some() { self.temporal.reset(); }
        } else {
            self.restore(previous);
        }
        result
    }

    fn probe_script(&mut self, code: &str, strict: bool, preload: Option<&std::path::Path>) -> Result<EvalResult, String> {
        self.config.strict = strict;
        self.meter_notes.clear();
        self.aim_noted = false;
        let mut did_render = false;
        for (line, stmt) in merge_multiline_statements(code) {
            self.exec_stmt(line, &stmt, &mut did_render, preload).map_err(|e| format!("ERR [dsl] {e}"))?;
        }
        self.settle_focus_on().map_err(|e| format!("ERR [dsl] {e}"))?;

        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        let audit = jolteon_cpu::oracle::probe_audit(&self.scene, &bvh, &env, &self.config);
        let ok = audit.strict_pass;
        let summary = self.with_meters(audit.format_summary(&self.scene, &self.config));
        if !ok && strict {
            return Err(summary);
        }
        self.last_render = None;
        self.last_probe_summary = Some(summary.clone());
        Ok(EvalResult { ok, summary, rendered: false })
    }

    /// Evaluate a `Jolteon-Pipe` script and write PNG directly to `out_path`.
    /// Automatically uses the constant-memory (`<32 MB`) streaming tiled PNG renderer for frames over 2MP
    /// (Full HD and up, e.g. 4K) that are neither focused nor take a denoiser, bloom, dispersion or
    /// auto-exposure, and the full-buffer cached renderer for the rest.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn eval_to_png_auto(&mut self, code: &str, strict: bool, out_path: &std::path::Path) -> Result<EvalResult, String> {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;
        self.meter_notes.clear();
        self.aim_noted = false;

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for (line, stmt) in &statements {
            if let Err(e) = self.exec_stmt(*line, stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return Ok(EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false });
            }
        }
        if let Err(e) = self.settle_focus_on() {
            if strict {
                self.restore(prev);
                self.history.pop();
            }
            return Ok(EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false });
        }

        let px = self.config.width as u64 * self.config.height as u64;
        let bvh = self.get_or_build_bvh();
        let env = self.get_or_build_env();
        // Focused path tracing and the `pt` post-fx need the whole frame, so they skip streaming.
        if px > 2_000_000 && self.scene.focus.is_none() && !self.config.pt_needs_whole_frame() {
            let f = std::fs::File::create(out_path)
                .map_err(|e| format!("create '{}': {e}", out_path.display()))?;
            let writer = std::io::BufWriter::with_capacity(65_536, f);
            let (audit, summary) = jolteon_cpu::render_scene_streaming_png(
                &self.scene, &bvh, &env, &self.config, writer,
            )?;
            let summary = self.with_meters(summary);
            let ok = audit.strict_pass;
            if !ok && strict {
                let _ = std::fs::remove_file(out_path);
                self.restore(prev);
                self.history.pop();
                return Ok(EvalResult { ok: false, summary, rendered: false });
            }
            self.last_render = None;
            self.last_probe_summary = Some(summary.clone());
            Ok(EvalResult { ok, summary, rendered: true })
        } else {
            let out = jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            );
            let ok = out.audit.strict_pass;
            let summary = self.with_meters(out.summary.clone());
            if !ok && strict {
                self.restore(prev);
                self.history.pop();
                return Ok(EvalResult { ok: false, summary, rendered: false });
            }
            let png = encode_png_rgba(self.config.width, self.config.height, &out.rgba8);
            std::fs::write(out_path, png)
                .map_err(|e| format!("write '{}': {e}", out_path.display()))?;
            self.last_render = Some(out);
            self.last_probe_summary = None;
            Ok(EvalResult { ok, summary, rendered: true })
        }
    }

    /// Evaluate a `Jolteon-Pipe` script using a custom render backend (e.g. Tier 2 Metal GPU).
    pub fn eval_with<F>(&mut self, code: &str, strict: bool, render_fn: F) -> EvalResult
    where
        F: FnOnce(&Scene, &RenderConfig, &mut TemporalHistory) -> RenderOutput,
    {
        self.try_eval_with(code, strict, |scene, cfg, history| Ok(render_fn(scene, cfg, history)))
    }

    /// Evaluate with a fallible renderer. A backend error participates in strict rollback.
    pub fn try_eval_with<F>(&mut self, code: &str, strict: bool, render_fn: F) -> EvalResult
    where
        F: FnOnce(&Scene, &RenderConfig, &mut TemporalHistory) -> Result<RenderOutput, String>,
    {
        let prev = self.snapshot();
        self.history.push(prev.clone());
        self.config.strict = strict;
        self.meter_notes.clear();
        self.aim_noted = false;

        let statements = merge_multiline_statements(code);
        let mut did_render = false;
        for (line, stmt) in &statements {
            if let Err(e) = self.exec_stmt(*line, stmt, &mut did_render, None) {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false };
            }
        }
        if let Err(e) = self.settle_focus_on() {
            if strict {
                self.restore(prev);
                self.history.pop();
            }
            return EvalResult { ok: false, summary: format!("ERR [dsl] {e}"), rendered: false };
        }

        let out = match render_fn(&self.scene, &self.config, &mut self.temporal) {
            Ok(out) => out,
            Err(summary) => {
                if strict {
                    self.restore(prev);
                    self.history.pop();
                }
                return EvalResult { ok: false, summary, rendered: false };
            }
        };
        let ok = out.audit.strict_pass;
        let summary = self.with_meters(out.summary.clone());
        if !ok && strict {
            self.restore(prev);
            self.history.pop();
            return EvalResult { ok: false, summary, rendered: false };
        }
        self.last_render = Some(out);
        self.last_probe_summary = None;
        EvalResult { ok, summary, rendered: true }
    }

    /// Inspect current scene (reuses cached render or lazy probe summary without forcing dense render;
    /// optional `(u,v)` ray probe using cached BVH).
    pub fn inspect(&mut self, probe_uv: Option<(f32, f32)>) -> String {
        let mut text = if let Some(ref r) = self.last_render {
            r.summary.clone()
        } else if let Some(ref s) = self.last_probe_summary {
            s.clone()
        } else {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            let audit = jolteon_cpu::oracle::probe_audit(&self.scene, &bvh, &env, &self.config);
            let s = audit.format_summary(&self.scene, &self.config);
            self.last_probe_summary = Some(s.clone());
            s
        };
        if let Some((u, v)) = probe_uv {
            let bvh = self.get_or_build_bvh();
            let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
            text.push_str(&probe_pixel(&self.scene, &bvh, u, v, aspect));
            text.push('\n');
        }
        text
    }

    /// Export current scene to PNG file, automatically streaming directly to disk for >2MP resolutions
    /// (Full HD and up) that are neither focused nor take a denoiser, bloom, dispersion or auto-exposure.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_png_to_path(&mut self, path: &std::path::Path) -> Result<usize, String> {
        let px = self.config.width as u64 * self.config.height as u64;
        // Focused path tracing and the `pt` post-fx need the whole frame, as in `eval_to_png_auto`.
        if px > 2_000_000
            && self.last_render.is_none()
            && self.scene.focus.is_none()
            && !self.config.pt_needs_whole_frame()
        {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            let f = std::fs::File::create(path).map_err(|e| e.to_string())?;
            let writer = std::io::BufWriter::with_capacity(65_536, f);
            let (_, summary) = jolteon_cpu::render_scene_streaming_png(
                &self.scene, &bvh, &env, &self.config, writer,
            )?;
            self.last_probe_summary = Some(summary);
            let n = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
            return Ok(n);
        }
        let b = self.export_png();
        let n = b.len();
        std::fs::write(path, b).map_err(|e| e.to_string())?;
        Ok(n)
    }

    pub fn export_png(&mut self) -> Vec<u8> {
        if self.last_render.is_none() {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            self.last_render = Some(jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            ));
        }
        let r = self.last_render.as_ref().unwrap();
        encode_png_rgba(self.config.width, self.config.height, &r.rgba8)
    }

    pub fn export_exr(&mut self) -> Vec<u8> {
        if self.last_render.is_none() {
            let bvh = self.get_or_build_bvh();
            let env = self.get_or_build_env();
            self.last_render = Some(jolteon_cpu::render_scene_with_cache(
                &self.scene, &bvh, &env, &self.config, &mut self.temporal,
            ));
        }
        let r = self.last_render.as_ref().unwrap();
        encode_openexr(&r.buffers, &self.scene)
    }

    pub fn export_contact_sheet(&self, kind: &str) -> Result<Vec<u8>, String> {
        render_contact_sheet(&self.scene, &self.config, kind)
    }

    fn exec_stmt(&mut self, line: usize, stmt: &str, did_render: &mut bool, preload: Option<&std::path::Path>) -> Result<(), String> {
        let s = stmt.trim();
        if s.is_empty() || s.starts_with('#') || s.starts_with("//") { return Ok(()); }

        // Optional `var = rhs`
        let (lhs_var, rhs) = if let Some((l, r)) = split_assignment(s) {
            (Some(l.trim().to_string()), r.trim())
        } else {
            (None, s)
        };

        // Split top-level `+` (e.g. `rig = env(...) + area_light(...) | aim(...) + ...`)
        let add_terms = split_top_level(rhs, '+');
        let mut collected_objs: Vec<usize> = Vec::new();
        let mut camera_var: Option<String> = None;
        for term in add_terms {
            let pipes = split_top_level(term.trim(), '|');
            if pipes.is_empty() { continue; }
            let mut active_target = self.eval_head(line, pipes[0].trim(), lhs_var.as_deref(), did_render, preload)?;
            for stage in &pipes[1..] {
                self.eval_pipe(line, stage.trim(), &mut active_target)?;
            }
            match &active_target {
                PipeTarget::Objects(ids) => collected_objs.extend(ids.iter().copied()),
                // `cam = camera(...) | frame(...)`: the camera as the whole statement leaves it.
                PipeTarget::Camera => camera_var = lhs_var.clone(),
                PipeTarget::None | PipeTarget::Light(_) => {}
            }
        }
        if let Some(vname) = lhs_var {
            if !collected_objs.is_empty() {
                self.vars.insert(vname.clone(), collected_objs);
            }
            if camera_var.as_deref() == Some(vname.as_str()) {
                self.cameras.insert(vname, self.scene.camera);
            }
        }
        Ok(())
    }

    fn eval_head(&mut self, line: usize, expr: &str, lhs_var: Option<&str>, did_render: &mut bool, preload: Option<&std::path::Path>) -> Result<PipeTarget, String> {
        // Existing variable name? e.g. `hero | mat(...) | place(z=0)`
        if !expr.contains('(') {
            if let Some(ids) = self.vars.get(expr).cloned() {
                return Ok(PipeTarget::Objects(ids));
            }
            if let Some(oi) = self.scene.find_object(expr) {
                return Ok(PipeTarget::Objects(vec![oi]));
            }
            return Err(format!("unknown identifier '{expr}'"));
        }

        let (fname, args) = parse_call(expr)?;
        // A source may open with its name, `sphere("hero", r=0.55)`, as the lights do; else it is named by
        // `as=`, by the variable it is bound to, or by the call.
        let name_first = if names_first(fname) { args.take_name() } else { None };
        let name = args.str_kw("as").or(name_first).or(lhs_var).unwrap_or(fname).to_string();
        let var = args.str_kw("as").or(lhs_var).unwrap_or(fname).to_string();
        let out = self.eval_call(line, fname, &args, &name, &var, did_render, preload);
        if out.is_ok() {
            if let Some(unread) = args.unread(fname) {
                return Err(format!("line {line}: {unread}"));
            }
        }
        out
    }

    /// One call at the head of a statement, read through `args`; see `CallArgs` for what is refused after.
    fn eval_call(&mut self, line: usize, fname: &str, args: &CallArgs, name: &str, var: &str, did_render: &mut bool, preload: Option<&std::path::Path>) -> Result<PipeTarget, String> {
        match fname {
            "import" | "load" => {
                let path = args.str_pos(0).or_else(|| args.str_kw("path")).ok_or("import: missing path")?;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let resolved = if let Some(ref bd) = self.base_dir {
                        let p = std::path::Path::new(path);
                        if p.is_absolute() { p.to_path_buf() } else { bd.join(p) }
                    } else {
                        std::path::PathBuf::from(path)
                    };
                    if let Some(first) = preload {
                        let same = first == resolved || first.canonicalize().is_ok_and(|p| {
                            resolved.canonicalize().is_ok_and(|q| p == q)
                        });
                        if same {
                            return Err(format!("'{path}' is already in load_path; omit load_path and retry the import"));
                        }
                    }
                    let objs = load_scene_path(&mut self.scene, &resolved, name)?;
                    self.vars.insert(var.to_string(), objs.clone());
                    Ok(PipeTarget::Objects(objs))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = (path, preload);
                    Err("import(path) requires pre-loading via jolteon_session_load in WASM".into())
                }
            }
            "box" => {
                let sx = args.f32_pos(0).or_else(|| args.f32_kw("sx")).unwrap_or(1.0);
                let sy = args.f32_pos(1).or_else(|| args.f32_kw("sy")).unwrap_or(sx);
                let sz = args.f32_pos(2).or_else(|| args.f32_kw("sz")).unwrap_or(sx);
                let mid = self.scene.add_mesh(make_box(name, sx, sy, sz));
                let oi = self.spawn_obj(name, mid, args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "sphere" => {
                let r = args.f32_pos(0).or_else(|| args.f32_kw("r")).unwrap_or(0.5);
                let segs = args.f32_kw("segs").unwrap_or(32.0) as u32;
                let mid = self.scene.add_mesh(make_sphere(name, r, segs, segs / 2));
                let oi = self.spawn_obj(name, mid, args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "cyl" | "cylinder" => {
                let r = args.f32_pos(0).or_else(|| args.f32_kw("r")).unwrap_or(0.5);
                let h = args.f32_pos(1).or_else(|| args.f32_kw("h")).unwrap_or(1.0);
                let segs = args.f32_kw("segs").unwrap_or(32.0) as u32;
                let mid = self.scene.add_mesh(make_cylinder(name, r, h, segs));
                let oi = self.spawn_obj(name, mid, args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "torus" => {
                let mr = args.f32_pos(0).or_else(|| args.f32_kw("R")).unwrap_or(0.6);
                let tr = args.f32_pos(1).or_else(|| args.f32_kw("r")).unwrap_or(0.2);
                let mid = self.scene.add_mesh(make_torus(name, mr, tr, 36, 20));
                let oi = self.spawn_obj(name, mid, args, true);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "plane" => {
                let sz = args.f32_pos(0).or_else(|| args.f32_kw("size")).unwrap_or(10.0);
                let mid = self.scene.add_mesh(make_plane(name, sz));
                let oi = self.spawn_obj(name, mid, args, false);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "studio_cyclorama" | "cyclorama" => {
                let sz = args.f32_kw("size").or_else(|| args.f32_pos(0)).unwrap_or(20.0);
                let col = args.vec3_kw("color").unwrap_or([0.14, 0.15, 0.17]);
                let rough = args.f32_kw("rough").unwrap_or(0.85);
                let mut pbr = OpenPbrParams::default();
                pbr.base_color = col;
                pbr.specular_roughness = rough;
                pbr.specular_weight = 0.25;
                let mat_id = self.scene.add_material(Material::from_pbr("studio_cyc", pbr));
                let mid = self.scene.add_mesh(make_studio_cyclorama(name, sz));
                let mut obj = SceneObject::new(0, name, mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = false;
                let oi = self.scene.add_object(obj);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "flag_card" | "black_flag" => {
                // Named by its first argument, as the spec writes it, or as the others are.
                let name = args.str_pos(0).unwrap_or(name);
                let sz = args.vec2_kw("size").unwrap_or([0.40, 0.40]);
                let col = args.vec3_kw("color").unwrap_or([0.001, 0.001, 0.001]);
                let rough = args.f32_kw("rough").unwrap_or(0.99);
                let mut pbr = OpenPbrParams::default();
                pbr.base_color = col;
                pbr.specular_roughness = rough.clamp(0.05, 1.0);
                pbr.specular_weight = 0.0;
                let mat_id = self.scene.add_material(Material::from_pbr(&format!("{name}_flag"), pbr));
                let mid = self.scene.add_mesh(make_box(name, sz[0].max(0.01), sz[1].max(0.01), 0.002));
                let mut obj = SceneObject::new(0, name, mid);
                obj.material_override = Some(mat_id);
                obj.is_hero = false;
                obj.visible_camera = args.bool_kw("camera_visible").unwrap_or(false);
                obj.casts_shadow = args.bool_kw("casts_shadow").unwrap_or(true);
                if let Some(at) = args.vec3_kw("pos").or_else(|| args.vec3_kw("at")) {
                    obj.set_transform(Mat4::from_translation(Vec3::from_array(at)));
                }
                let oi = self.scene.add_object(obj);
                Ok(PipeTarget::Objects(vec![oi]))
            }
            "env" => {
                let preset_name = args.str_pos(0).or_else(|| args.str_kw("preset")).unwrap_or("studio_soft");
                // The sun's place is read for every preset, as the spec lists it with `env`, and used by the sky's.
                let sun_el = args.f32_kw("sun_el");
                let sun_az = args.f32_kw("sun_az");
                let preset = match preset_name.to_ascii_lowercase().as_str() {
                    "studio_soft" => EnvPreset::StudioSoft,
                    "studio_3point" => EnvPreset::Studio3Point,
                    "product_dark_rim" => EnvPreset::ProductDarkRim,
                    "arch_overcast" => EnvPreset::ArchOvercast,
                    "clear_day_sky" => EnvPreset::ClearDaySky,
                    "golden_hour_sky" => EnvPreset::GoldenHourSky,
                    "sky" | "physical_sky" => EnvPreset::PhysicalSky {
                        sun_elevation_deg: sun_el.unwrap_or(35.0),
                        sun_azimuth_deg: sun_az.unwrap_or(40.0),
                        air_density: args.f32_kw("air").unwrap_or(1.0),
                        dust_density: args.f32_kw("dust").unwrap_or(1.0),
                        ozone_density: args.f32_kw("ozone").unwrap_or(1.0),
                        altitude_m: args.f32_kw("alt").unwrap_or(0.0),
                    },
                    "solid" => EnvPreset::Solid(Vec3::from_array(args.vec3_kw("color").unwrap_or([0.15, 0.15, 0.16]))),
                    other if jolteon_cpu::env::is_env_image_path(other) => {
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            let p = std::path::Path::new(preset_name);
                            let resolved = if p.is_absolute() || p.exists() {
                                p.to_path_buf()
                            } else if let Some(ref bd) = self.base_dir {
                                bd.join(p)
                            } else {
                                p.to_path_buf()
                            };
                            let bytes = std::fs::read(&resolved)
                                .map_err(|e| format!("env image '{}': {e}", resolved.display()))?;
                            EnvPreset::Hdri(jolteon_cpu::env::load_env_image(preset_name, &bytes)?)
                        }
                        #[cfg(target_arch = "wasm32")]
                        { EnvPreset::StudioSoft }
                    }
                    _ => return Err(format!(
                        "line {line}: env(...): '{preset_name}' is no preset the engine has (studio_soft, studio_3point, product_dark_rim, arch_overcast, clear_day_sky, golden_hour_sky, sky, solid), nor an image"
                    )),
                };
                self.scene.env.preset = preset;
                if let Some(ev) = args.f32_kw("ev") { self.scene.env.exposure_ev = ev; }
                if let Some(rot) = args.f32_kw("rot") { self.scene.env.rotation_deg = rot; }
                if let Some(blur) = args.f32_kw("bg_blur") { self.scene.env.bg_blur = blur.clamp(0.0, 1.0); }
                if let Some(bg_ev) = args.f32_kw("bg_ev") { self.scene.env.bg_exposure_ev = bg_ev; }
                Ok(PipeTarget::None)
            }
            "fog" | "volume" => {
                if let Some(d) = args.f32_pos(0).or_else(|| args.f32_kw("density")) {
                    self.scene.volume.density = d.max(0.0);
                }
                if let Some(c) = args.vec3_kw("color") {
                    self.scene.volume.color = Vec3::from_array(c).clamp(0.0, 1.0);
                }
                if let Some(g) = args.f32_kw("aniso").or_else(|| args.f32_kw("anisotropy")) {
                    self.scene.volume.anisotropy = g.clamp(-0.95, 0.95);
                }
                if let Some(k) = args.f32_kw("height").or_else(|| args.f32_kw("height_falloff")) {
                    self.scene.volume.height_falloff = k.max(0.0);
                }
                if let Some(z0) = args.f32_kw("base").or_else(|| args.f32_kw("height_base")) {
                    self.scene.volume.height_base = z0;
                }
                if let Some(dist) = args.f32_kw("dist").or_else(|| args.f32_kw("max_dist")) {
                    self.scene.volume.max_distance = dist.max(0.0);
                }
                if let Some(em) = args.vec3_kw("emission") {
                    self.scene.volume.emission = Vec3::from_array(em).max(Vec3::ZERO);
                }
                Ok(PipeTarget::None)
            }
            "area_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("area");
                let sz = args.vec2_kw("size").unwrap_or([2.0, 2.0]);
                let col = if let Some(c) = args.vec3_kw("color") {
                    Vec3::from_array(c)
                } else if let Some(k) = args.f32_kw("temp") {
                    kelvin_to_rgb(k)
                } else {
                    Vec3::ONE
                };
                let power = if let Some(p) = args.f32_kw("power") {
                    p
                } else if let Some(ev) = args.f32_kw("ev") {
                    2.0f32.powf(ev) * 18.0
                } else {
                    250.0
                };
                let pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([3.0, -3.0, 4.0]));
                let target = Vec3::from_array(args.vec3_kw("target").unwrap_or([0.0, 0.0, 0.5]));
                let mut light = Light::area_rect(lname, pos, target, sz[0], sz[1], col, power);
                if let Some(f) = args.f32_kw("feather") {
                    light.feather = f.clamp(0.0, 0.98);
                }
                if let Some(sp_deg) = args.f32_kw("spread").or_else(|| args.f32_kw("spread_deg")) {
                    if let LightKind::AreaRect { ref mut spread_rad, .. } = light.kind {
                        *spread_rad = sp_deg.clamp(5.0, 180.0) * (PI / 180.0);
                    }
                }
                if let Some(vc) = args.bool_kw("camera_visible") {
                    light.visible_camera = vc;
                }
                apply_photometric(&mut light, args, &["power", "ev", "lumens", "cd"])?;
                let li = self.scene.lights.len();
                if args.kw.contains_key("pos") {
                    self.lights_with_pos.insert(li);
                }
                self.scene.lights.push(light);
                Ok(PipeTarget::Light(li))
            }
            "sun_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("sun");
                let az = args.f32_kw("az").unwrap_or(35.0) * (PI / 180.0);
                let el = args.f32_kw("el").unwrap_or(42.0) * (PI / 180.0);
                let dir_to_sun = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()).normalize();
                let col = args.vec3_kw("color").map(Vec3::from_array)
                    .or_else(|| args.f32_kw("temp").map(kelvin_to_rgb))
                    .unwrap_or(Vec3::ONE);
                let power = args.f32_kw("power").unwrap_or(4.5);
                let angle = args.f32_kw("angle").unwrap_or(0.53);
                let mut light = Light::sun(lname, dir_to_sun, col, power, angle);
                apply_photometric(&mut light, args, &["power", "lux"])?;
                let li = self.scene.lights.len();
                self.scene.lights.push(light);
                Ok(PipeTarget::Light(li))
            }
            "point_light" => {
                let lname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("point");
                let pos = Vec3::from_array(args.vec3_kw("pos").unwrap_or([2.0, -2.0, 3.0]));
                let col = args.vec3_kw("color").map(Vec3::from_array)
                    .or_else(|| args.f32_kw("temp").map(kelvin_to_rgb))
                    .unwrap_or(Vec3::ONE);
                let power = args.f32_kw("power").unwrap_or(150.0);
                let radius = args.f32_kw("radius").unwrap_or(0.05);
                let mut light = Light::point(lname, pos, col, power, radius);
                apply_photometric(&mut light, args, &["power", "lumens", "cd"])?;
                let li = self.scene.lights.len();
                if args.kw.contains_key("pos") {
                    self.lights_with_pos.insert(li);
                }
                self.scene.lights.push(light);
                Ok(PipeTarget::Light(li))
            }
            "incident" | "meter" => {
                // `incident("label", pos=...)` at a point, `incident("label", thing)` or `incident(thing)` at a thing's centre.
                let label = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("meter").to_string();
                let pos = if let Some(p) = args.vec3_kw("pos") {
                    Vec3::from_array(p)
                } else if let Some(ident) = args.ident_pos(1).or_else(|| args.ident_pos(0)).or_else(|| args.arg("at").and_then(|a| match a { ArgVal::Ident(s) => Some(s.as_str()), _ => None })) {
                    let b = self.resolve_bounds(Some(ident));
                    if !b.is_valid() { return Err(format!("incident: unknown object '{ident}'")); }
                    b.center()
                } else {
                    return Err("incident() needs pos=(x,y,z) or an object to meter at".into());
                };
                let normal = if let Some(n) = args.vec3_kw("normal") {
                    Vec3::from_array(n)
                } else {
                    match args.arg("facing") {
                        Some(ArgVal::Tuple(t)) if t.len() == 3 => Vec3::new(t[0], t[1], t[2]) - pos,
                        Some(ArgVal::Str(name)) | Some(ArgVal::Ident(name)) => {
                            if name == "camera" {
                                self.scene.camera.pos - pos
                            } else if let Some(l) = self.scene.lights.iter().find(|l| l.name == *name) {
                                if matches!(l.kind, LightKind::Sun { .. }) { -l.dir } else { l.pos - pos }
                            } else {
                                return Err(format!("incident: facing='{name}' is neither 'camera' nor a light"));
                            }
                        }
                        Some(_) => return Err("incident: facing= takes a light name, \"camera\" or (x,y,z)".into()),
                        None => Vec3::Z,
                    }
                };
                if normal.len_sq() < 1e-12 { return Err("incident: receptor normal has zero length".into()); }
                let mut opts = jolteon_cpu::photometry::MeterOptions::default();
                if let Some(b) = args.arg("bounce") {
                    opts.bounce_rays = match b {
                        ArgVal::Bool(true) => 4096,
                        ArgVal::Bool(false) => 0,
                        ArgVal::Num(n) if *n >= 0.0 => *n as u32,
                        _ => return Err("incident: bounce= takes true/false or a ray count".into()),
                    };
                }
                if let Some(n) = args.f32_kw("strata") { opts.light_strata = (n as u32).clamp(1, 512); }
                let reading = self.incident(pos, normal, opts);
                self.meter_notes.push(reading.format(&label));
                Ok(PipeTarget::None)
            }
            "clear_lights" => {
                self.scene.lights.clear();
                self.lights_with_pos.clear();
                Ok(PipeTarget::None)
            }
            "decal" => {
                self.apply_decal_call(args, None)?;
                Ok(PipeTarget::None)
            }
            "focus" => {
                if matches!(args.first(), Some(ArgVal::Bool(false))) || args.ident_pos(0) == Some("off") {
                    self.scene.focus = None;
                    return Ok(PipeTarget::None);
                }
                let list = |k: &str| -> Vec<String> {
                    args.str_kw(k)
                        .map(|s| s.split([',', ' ']).map(str::trim).filter(|t| !t.is_empty()).map(String::from).collect())
                        .unwrap_or_default()
                };
                let mut spec = jolteon_ir::FocusSpec { parts: list("parts"), tags: list("tags"), ..Default::default() };
                spec.lineages = match args.arg("lineage") {
                    Some(ArgVal::Tuple(v)) => v.iter().map(|&x| x.max(0.0) as u64).collect(),
                    Some(ArgVal::Num(x)) => vec![x.max(0.0) as u64],
                    _ => Vec::new(),
                };
                if spec.parts.is_empty() && spec.tags.is_empty() && spec.lineages.is_empty() {
                    return Err("focus() needs parts=, tags= or lineage= (or focus(off))".into());
                }
                if let Some(c) = args.f32_kw("context_spp") { spec.context_spp = (c as u32).clamp(1, 4096); }
                if let Some(d) = args.f32_kw("dilate") { spec.dilate = (d as u32).min(16); }
                self.scene.focus = Some(spec);
                Ok(PipeTarget::None)
            }
            "camera" => {
                if let Some(fov) = args.f32_kw("fov") {
                    let clamped = fov.clamp(5.0, 140.0);
                    self.scene.camera.fov_y_deg = clamped;
                    let half_rad = (clamped * 0.5) * (PI / 180.0);
                    let sensor_h = self.scene.camera.sensor_width_mm.max(1.0);
                    self.scene.camera.focal_length_mm = (0.5 * sensor_h / half_rad.tan()).max(1.0);
                }
                if let Some(lens) = args.f32_kw("lens") {
                    let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
                    self.scene.camera.set_lens_mm(lens, args.f32_kw("sensor").unwrap_or(36.0), aspect);
                }
                if let Some(fs) = args.f32_kw("fstop") { self.scene.camera.f_stop = fs; }
                if let Some(sh) = args.vec2_kw("shift") { self.scene.camera.shift_x = sh[0]; self.scene.camera.shift_y = sh[1]; }
                if let Some(p) = args.vec3_kw("pos") { self.scene.camera.pos = Vec3::from_array(p); }
                if let Some(t) = args.vec3_kw("target") { self.scene.camera.target = Vec3::from_array(t); }
                // `focus=` is a distance in metres or the name of a thing to focus on; a thing is focused on
                // once the script has set the camera where it stands, as `frame(...)` moves it after.
                match args.arg("focus") {
                    Some(ArgVal::Num(fd)) => {
                        self.scene.camera.focus_distance = *fd;
                        self.focus_on = None;
                    }
                    Some(ArgVal::Ident(thing) | ArgVal::Str(thing)) => {
                        self.focus_on = Some(thing.clone());
                    }
                    Some(_) => return Err(format!("line {line}: camera(...): '{}' is neither a distance nor a thing's name", args.raw_kw("focus").unwrap_or("focus=?"))),
                    None => {}
                }
                Ok(PipeTarget::Camera)
            }
            "render" => {
                // `render(cam, ...)` renders with the camera bound to `cam`, wherever a later `camera(...)` stood.
                if let Some(v) = args.ident_pos(0) {
                    let Some(cam) = self.cameras.get(v).copied() else {
                        return Err(format!("line {line}: render(...): '{v}' is not a camera the script made with camera(...)"));
                    };
                    self.scene.camera = cam;
                }
                if let Some(eng) = args.str_kw("engine").or_else(|| args.str_kw("mode")) {
                    self.config.engine = match eng.to_ascii_lowercase().as_str() {
                        "pt" | "path" | "cycles" => RenderEngineKind::Path,
                        "realtime" | "rt" | "live" => RenderEngineKind::Realtime,
                        "fast" => RenderEngineKind::Fast,
                        other => return Err(format!("line {line}: render(...): engine='{other}' is none of pt, realtime and fast")),
                    };
                }
                if let Some(res) = args.vec2_kw("res") {
                    self.config.width = (res[0] as u32).clamp(32, 4096);
                    self.config.height = (res[1] as u32).clamp(32, 4096);
                }
                if let Some(w) = args.f32_kw("w") { self.config.width = (w as u32).clamp(32, 4096); }
                if let Some(h) = args.f32_kw("h") { self.config.height = (h as u32).clamp(32, 4096); }
                if let Some(spp) = args.f32_kw("spp") { self.config.spp = (spp as u32).clamp(1, 4096); }
                if let Some(a) = args.f32_kw("adaptive") { self.config.adaptive_threshold = a.max(0.0); }
                if let Some(taa) = args.f32_kw("taa") { self.config.taa_frames = (taa as u32).clamp(1, 32); }
                if let Some(ss) = args.f32_kw("shadow_samples") { self.config.shadow_samples = (ss as u32).clamp(1, 16); }
                if let Some(csm) = args.f32_kw("csm") { self.config.csm_cascades = (csm as u32).clamp(1, 4); }
                if let Some(fxaa) = args.bool_kw("fxaa") { self.config.fxaa_enabled = fxaa; }
                if let Some(sc) = args.f32_kw("rt_scale").or_else(|| args.f32_kw("scale")) {
                    self.config.rt_render_scale = sc.clamp(0.5, 1.0);
                }
                if let Some(sh) = args.f32_kw("sharpen").or_else(|| args.f32_kw("cas")) {
                    self.config.rt_sharpen = sh.clamp(0.0, 1.0);
                }
                if let Some(b) = args.f32_kw("bounces") { self.config.max_bounces = (b as u32).clamp(1, 16); }
                if let Some(t) = args.str_kw("tone") {
                    self.config.tonemap = ToneMapper::from_str_opt(t)
                        .ok_or_else(|| format!("line {line}: render(...): tone='{t}' is not a tone mapper the engine has"))?;
                }
                if let Some(d) = args.str_kw("denoise") {
                    // The engine's own names for its denoisers, as `main` reads them.
                    self.config.denoise = DenoiseMode::from_str_opt(d)
                        .ok_or_else(|| format!("line {line}: render(...): denoise='{d}' is none of the engine's denoisers ({})", denoise_names()))?;
                }
                if let Some(ev) = args.f32_kw("ev") { self.config.exposure_ev = ev; }
                if let Some(ae) = args.bool_kw("auto_ev") { self.config.auto_exposure = ae; }
                if let Some(bl) = args.f32_kw("bloom") { self.config.bloom_strength = bl; }
                if let Some(ld) = args.f32_kw("lens_dirt") { self.config.lens_dirt = ld.clamp(0.0, 1.5); }
                if let Some(ca) = args.f32_kw("dispersion").or_else(|| args.f32_kw("ca")) {
                    self.config.lens_dispersion = ca.clamp(0.0, 1.5);
                }
                if let Some(ssr) = args.bool_kw("ssr") { self.config.ssr_enabled = ssr; }
                if let Some(ss) = args.bool_kw("ssilvb") { self.config.ssilvb_enabled = ss; }
                if let Some(tr) = args.bool_kw("transparent") { self.config.transparent_bg = tr; }
                if let Some(df) = args.bool_kw("dark_field") { self.config.dark_field = df; }
                if let Some(cr) = args.bool_kw("crop").or_else(|| args.bool_kw("allow_crop")) {
                    self.config.allow_crop = cr;
                }
                if let Some(ih) = args.bool_kw("include_hulls") { self.config.include_collision_hulls = ih; }
                if let Some(lod) = args.f32_kw("lod") { self.config.lod_level = lod as u8; }
                if let Some(seed) = args.f32_kw("seed") { self.config.seed = seed as u32; }
                if let Some(st) = args.bool_kw("strict") { self.config.strict = st; }
                *did_render = true;
                Ok(PipeTarget::None)
            }
            other => Err(format!("unknown function '{other}'")),
        }
    }

    fn spawn_obj(&mut self, name: &str, mesh_idx: usize, args: &CallArgs, is_hero: bool) -> usize {
        let mut obj = SceneObject::new(0, name, mesh_idx);
        obj.is_hero = is_hero;
        let mut t = Vec3::from_array(args.vec3_kw("at").unwrap_or([0.0, 0.0, 0.0]));
        if let Some(z0) = args.f32_kw("z0") {
            let b = self.scene.meshes[mesh_idx].bounds;
            t.z = z0 - b.min.z;
        }
        let rot = args.vec3_kw("rot").unwrap_or([0.0, 0.0, 0.0]);
        let m = Mat4::from_translation(t) * Mat4::from_euler_deg(rot[0], rot[1], rot[2]);
        obj.set_transform(m);
        self.scene.add_object(obj)
    }

    fn eval_pipe(&mut self, line: usize, stage: &str, target: &mut PipeTarget) -> Result<(), String> {
        let (fname, args) = parse_call(stage)?;
        let out = self.eval_stage(line, fname, &args, target);
        if out.is_ok() {
            if let Some(unread) = args.unread(fname) {
                return Err(format!("line {line}: {unread}"));
            }
        }
        out
    }

    /// One stage of a pipe, read through `args`; see `CallArgs` for what is refused after.
    fn eval_stage(&mut self, line: usize, fname: &str, args: &CallArgs, target: &mut PipeTarget) -> Result<(), String> {
        match (fname, target) {
            ("mat", PipeTarget::Objects(ids)) => {
                let mname = args.str_pos(0).or_else(|| args.str_kw("name")).unwrap_or("custom");
                let mut mat = if let Some(arg) = args.arg("from") {
                    let ArgVal::Str(name) = arg else { return Err("mat(from=...) requires a quoted material name".into()); };
                    let mut matches = self.scene.materials.iter().filter(|m| m.name == *name);
                    let source = matches.next().ok_or_else(|| format!("unknown material '{name}'"))?;
                    if matches.next().is_some() { return Err(format!("ambiguous material name '{name}'")); }
                    let mut copy = source.clone();
                    copy.name = mname.to_string();
                    copy
                } else {
                    Material::preset(mname)
                };
                if let Some(c) = args.vec3_kw("base").or_else(|| args.vec3_kw("color")) { mat.pbr.base_color = c; }
                if let Some(m) = args.f32_kw("metallic").or_else(|| args.f32_kw("metal")) { mat.pbr.base_metalness = m; }
                if let Some(r) = args.f32_kw("rough").or_else(|| args.f32_kw("roughness")) { mat.pbr.specular_roughness = r; }
                if let Some(dr) = args.f32_kw("diff_rough") { mat.pbr.base_diffuse_roughness = dr; }
                if let Some(sw) = args.f32_kw("spec") { mat.pbr.specular_weight = sw.max(0.0); }
                if let Some(a) = args.f32_kw("aniso") { mat.pbr.specular_anisotropy = a; }
                if let Some(ior) = args.f32_kw("ior") { mat.pbr.specular_ior = ior; }
                if let Some(tr) = args.f32_kw("trans").or_else(|| args.f32_kw("transmission")) { mat.pbr.transmission_weight = tr; }
                if let Some(tc) = args.vec3_kw("trans_color") { mat.pbr.transmission_color = tc; }
                if let Some(co) = args.f32_kw("coat") { mat.pbr.coat_weight = co; }
                if let Some(cr) = args.f32_kw("coat_rough") { mat.pbr.coat_roughness = cr; }
                if let Some(fz) = args.f32_kw("fuzz").or_else(|| args.f32_kw("sheen")) { mat.pbr.fuzz_weight = fz; }
                if let Some(fc) = args.vec3_kw("fuzz_color") { mat.pbr.fuzz_color = fc; }
                if let Some(ir) = args.f32_kw("irid") { mat.pbr.thin_film_weight = ir; }
                if let Some(em) = args.f32_kw("emission") { mat.pbr.emission_luminance = em; }
                if let Some(ec) = args.vec3_kw("emission_color") { mat.pbr.emission_color = ec; }
                if let Some(arg) = args.arg("dispersion") {
                    match arg {
                        ArgVal::Num(d) if d.is_finite() && *d >= 0.0 => mat.pbr.transmission_dispersion = *d,
                        _ => return Err("dispersion must be a finite nonnegative number".into()),
                    }
                }
                if let Some(arg) = args.arg("shader_file") {
                    if args.has("shader") { return Err("choose either shader or shader_file".into()); }
                    let ArgVal::Str(path) = arg else { return Err("shader_file requires a quoted path".into()); };
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        let path = self.base_dir.as_deref().unwrap_or(std::path::Path::new(".")).join(path);
                        let source = std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
                        mat.svm = shader::compile(&source).map_err(|e| format!("{}: {e}", path.display()))?;
                    }
                    #[cfg(target_arch = "wasm32")]
                    return Err(format!("shader_file '{path}' requires a native filesystem; use inline shader source in WASM"));
                }
                if let Some(arg) = args.arg("shader") {
                    let ArgVal::Str(source) = arg else { return Err("shader requires a quoted surface program".into()); };
                    mat.svm = shader::compile(source)?;
                }

                if let Some(b_mm) = args.f32_kw("bevel_mm") {
                    mat.detail.bevel_radius = (b_mm * 0.001).max(0.0);
                } else if let Some(b_m) = args.f32_kw("bevel") {
                    mat.detail.bevel_radius = b_m.max(0.0);
                }
                if let Some(fin) = args.str_kw("finish") {
                    mat.detail.grain_kind = parse_grain_kind(fin)?;
                    if mat.detail.grain_kind != GrainKind::None && mat.detail.bump_amplitude == 0.0
                    {
                        mat.detail.bump_amplitude = match mat.detail.grain_kind {
                            GrainKind::CastStipple => 0.000_038,
                            GrainKind::BeadBlast => 0.000_018,
                            GrainKind::FoilCrinkle => 0.000_022,
                            GrainKind::None => 0.0,
                        };
                    }
                }
                if let Some(bump_mm) = args.f32_kw("bump_mm") {
                    mat.detail.bump_amplitude = bump_mm * 0.001;
                }
                if let Some(g_mm) = args.f32_kw("grain_mm") {
                    if g_mm > 1e-4 {
                        mat.detail.grain_scale = 1000.0 / g_mm;
                    }
                } else if let Some(gs) = args.f32_kw("grain_scale") {
                    mat.detail.grain_scale = gs.max(1e-3);
                }
                if let Some(sm) = args.f32_kw("smudge") {
                    mat.detail.smudge_roughness = sm.clamp(0.0, 0.6);
                }
                if let Some(sm_mm) = args.f32_kw("smudge_mm") {
                    if sm_mm > 1e-3 {
                        mat.detail.smudge_scale = 1000.0 / sm_mm;
                    }
                }
                if let Some(ew) = args.f32_kw("edge_wear") {
                    mat.detail.edge_wear = ew.clamp(0.0, 1.5);
                }
                if let Some(w_mm) = args.f32_kw("wear_mm") {
                    mat.detail.wear_radius = (w_mm * 0.001).max(1e-5);
                }
                if let Some(wc) = args.vec3_kw("wear_color") {
                    mat.detail.wear_color = wc;
                }
                if let Some(wr) = args.f32_kw("wear_rough") {
                    mat.detail.wear_roughness = wr.clamp(0.02, 1.0);
                }
                if let Some(sub) = args.str_kw("substrate") {
                    mat.detail.wear_substrate = parse_wear_substrate(sub)?;
                }
                if let Some(wb) = args.vec3_kw("wear_bias") {
                    mat.detail.wear_bias = wb;
                }
                if let Some(cav) = args
                    .f32_kw("cavity")
                    .or_else(|| args.f32_kw("cavity_dirt"))
                {
                    mat.detail.cavity_dirt = cav.clamp(0.0, 1.5);
                }
                if let Some(jg) = args
                    .f32_kw("joint_grime")
                    .or_else(|| args.f32_kw("joint"))
                {
                    mat.detail.joint_grime = jg.clamp(0.0, 1.5);
                }
                if let Some(j_mm) = args.f32_kw("joint_mm") {
                    mat.detail.joint_radius = (j_mm * 0.001).max(1e-5);
                }
                if let Some(du) = args.f32_kw("dust") {
                    mat.detail.dust = du.clamp(0.0, 1.5);
                }
                if let Some(dc) = args.vec3_kw("dust_color") {
                    mat.detail.dust_color = dc;
                }
                if let Some(sc) = args.f32_kw("scratches") {
                    mat.detail.scratches = sc.clamp(0.0, 2.0);
                }
                if let Some(sc_mm) = args.f32_kw("scratch_mm") {
                    mat.detail.scratch_depth = (sc_mm * 0.001).max(0.0);
                }
                if let Some(col_ax) = args.vec3_kw("collimated") {
                    mat.detail.collimated_axis = col_ax;
                }
                if let Some(eb_deg) = args.f32_kw("eyebox_deg") {
                    mat.detail.eyebox_cos = (eb_deg.clamp(0.5, 89.0) * (PI / 180.0)).cos();
                }
                if let Some(spk) = args.f32_kw("speckle").or_else(|| args.f32_kw("laser_speckle")) {
                    mat.detail.laser_speckle = spk.clamp(0.0, 1.0);
                }
                if let Some(spk_mm) = args.f32_kw("speckle_mm") {
                    if spk_mm > 1e-4 {
                        mat.detail.speckle_scale = 1000.0 / spk_mm;
                    }
                }

                if let Some(uv_s) = args.f32_kw("uv_scale") {
                    mat.textures.uv_transform.scale = [uv_s, uv_s];
                }
                if let Some(tp_mm) = args.f32_kw("triplanar_mm") {
                    if tp_mm > 1e-3 {
                        mat.textures.mapping = TextureMapping::Triplanar {
                            scale: 1000.0 / tp_mm,
                        };
                    }
                } else if let Some(tp_s) = args.f32_kw("triplanar_scale") {
                    mat.textures.mapping = TextureMapping::Triplanar {
                        scale: tp_s.max(1e-4),
                    };
                } else if args.bool_kw("triplanar") == Some(true) {
                    mat.textures.mapping = TextureMapping::Triplanar { scale: 40.0 };
                }
                if let Some(ns) = args.f32_kw("normal_scale") {
                    mat.textures.normal_scale = ns;
                }
                if let Some(os) = args.f32_kw("ao_strength") {
                    mat.textures.occlusion_strength = os.clamp(0.0, 1.0);
                }
                if let Some(p_base) = args.str_kw("base_map") {
                    mat.textures.base_color = Some(self.load_image_texture(p_base, true)?);
                }
                if let Some(p_nrm) = args.str_kw("normal_map") {
                    mat.textures.normal = Some(self.load_image_texture(p_nrm, false)?);
                }
                if let Some(p_mr) = args
                    .str_kw("mr_map")
                    .or_else(|| args.str_kw("rough_map"))
                {
                    mat.textures.metallic_roughness = Some(self.load_image_texture(p_mr, false)?);
                }
                if let Some(p_ao) = args.str_kw("ao_map") {
                    mat.textures.occlusion = Some(self.load_image_texture(p_ao, false)?);
                }
                let mut auto_disp_tex: Option<u32> = None;
                if let Some(p_disp) = args.str_kw("disp_map") {
                    let tid = self.load_image_texture(p_disp, false)?;
                    mat.textures.displacement = Some(tid);
                    auto_disp_tex = Some(tid);
                }
                if let Some(d_mm) = args.f32_kw("disp_mm") {
                    mat.textures.displacement_scale = d_mm * 0.001;
                }

                let mat_detail = mat.detail;
                let mat_mapping = mat.textures.mapping;
                let mat_uv_xform = mat.textures.uv_transform;
                let disp_amp = mat.textures.displacement_scale;
                let disp_edge_m = args.f32_kw("disp_edge_mm").unwrap_or(0.65) * 0.001;

                mat.pbr.recompute_flags();
                let mid = self.scene.add_material(mat);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        o.material_override = Some(mid);
                    }
                }
                if auto_disp_tex.is_some() && disp_amp.abs() > 1e-8 {
                    self.apply_displacement_to_objects(
                        ids,
                        disp_edge_m,
                        200_000,
                        SurfaceDetail::default(),
                        auto_disp_tex,
                        disp_amp,
                        mat_mapping,
                        mat_uv_xform,
                    );
                } else if args.bool_kw("displace_grain") == Some(true)
                    && mat_detail.has_procedural_grain()
                {
                    self.apply_displacement_to_objects(
                        ids,
                        disp_edge_m,
                        200_000,
                        mat_detail,
                        None,
                        0.0,
                        mat_mapping,
                        mat_uv_xform,
                    );
                }
                Ok(())
            }
            ("displace", PipeTarget::Objects(ids)) => {
                let mut det = SurfaceDetail::default();
                if let Some(fin) = args.str_kw("finish").or_else(|| args.str_pos(0)) {
                    det.grain_kind = parse_grain_kind(fin)?;
                }
                let amp_m = args
                    .f32_kw("mm")
                    .or_else(|| args.f32_kw("disp_mm"))
                    .map(|v| v * 0.001)
                    .or_else(|| args.f32_kw("amp"))
                    .unwrap_or(0.000_035);
                if det.grain_kind != GrainKind::None {
                    det.bump_amplitude = amp_m;
                }
                if let Some(g_mm) = args.f32_kw("grain_mm") {
                    if g_mm > 1e-4 {
                        det.grain_scale = 1000.0 / g_mm;
                    }
                } else if let Some(gs) = args.f32_kw("scale") {
                    det.grain_scale = gs.max(1e-3);
                }
                let tex_id =
                    if let Some(p_map) = args.str_kw("map").or_else(|| args.str_kw("disp_map")) {
                        Some(self.load_image_texture(p_map, false)?)
                    } else {
                        None
                    };
                let mapping = if let Some(tp_mm) = args.f32_kw("triplanar_mm") {
                    TextureMapping::Triplanar {
                        scale: 1000.0 / tp_mm.max(1e-3),
                    }
                } else if args.bool_kw("triplanar") == Some(true) {
                    TextureMapping::Triplanar { scale: 40.0 }
                } else {
                    TextureMapping::Uv
                };
                let mut uv_xform = UvTransform::default();
                if let Some(us) = args.f32_kw("uv_scale") {
                    uv_xform.scale = [us, us];
                }
                let edge_m = args.f32_kw("edge_mm").unwrap_or(0.65) * 0.001;
                let max_tris = args.f32_kw("max_tris").unwrap_or(200_000.0).max(100.0) as usize;
                let tex_amp = if tex_id.is_some() { amp_m } else { 0.0 };
                self.apply_displacement_to_objects(
                    ids, edge_m, max_tris, det, tex_id, tex_amp, mapping, uv_xform,
                );
                Ok(())
            }
            ("place" | "ground", PipeTarget::Objects(ids)) => {
                // Compute combined world AABB of target objects
                let mut b = jolteon_ir::Aabb::EMPTY;
                for &oi in ids.iter() { b.grow_aabb(self.scene.object_bounds(oi)); }
                // The positionals are x, y and z, `place(0, 0, 0.55)`; one alone is the height, `place(0.55)`,
                // as `ground(z=0.55)` has it.
                let many = args.given_pos() >= 2;
                let (px, py, pz) = if many { (args.f32_pos(0), args.f32_pos(1), args.f32_pos(2)) } else { (None, None, args.f32_pos(0)) };
                let mut delta = Vec3::ZERO;
                if let Some(x) = args.f32_kw("x").or(px) { delta.x = x - b.center().x; }
                if let Some(y) = args.f32_kw("y").or(py) { delta.y = y - b.center().y; }
                if let Some(z) = args.f32_kw("z").or(pz) { delta.z = z - b.min.z; }
                let tm = Mat4::from_translation(delta);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = tm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("move", PipeTarget::Objects(ids)) => {
                let dx = args.f32_pos(0).or_else(|| args.f32_kw("x")).unwrap_or(0.0);
                let dy = args.f32_pos(1).or_else(|| args.f32_kw("y")).unwrap_or(0.0);
                let dz = args.f32_pos(2).or_else(|| args.f32_kw("z")).unwrap_or(0.0);
                let tm = Mat4::from_translation(Vec3::new(dx, dy, dz));
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = tm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("rot", PipeTarget::Objects(ids)) => {
                let rx = args.f32_pos(0).or_else(|| args.f32_kw("x")).unwrap_or(0.0);
                let ry = args.f32_pos(1).or_else(|| args.f32_kw("y")).unwrap_or(0.0);
                let rz = args.f32_pos(2).or_else(|| args.f32_kw("z")).unwrap_or(0.0);
                let rm = Mat4::from_euler_deg(rx, ry, rz);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = rm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("scale", PipeTarget::Objects(ids)) => {
                let sx = args.f32_pos(0).unwrap_or(1.0);
                let sy = args.f32_pos(1).unwrap_or(sx);
                let sz = args.f32_pos(2).unwrap_or(sx);
                let sm = Mat4::from_scale(Vec3::new(sx, sy, sz));
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        let m = sm * o.transform;
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("shadow_catcher", PipeTarget::Objects(ids)) => {
                let flag = args.bool_pos(0).unwrap_or(true);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        o.is_shadow_catcher = flag;
                        if flag { o.is_hero = false; }
                    }
                }
                Ok(())
            }
            ("hero", PipeTarget::Objects(ids)) => {
                let flag = args.bool_pos(0).unwrap_or(true);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) { o.is_hero = flag; }
                }
                Ok(())
            }
            ("camera_visible", PipeTarget::Objects(ids)) => {
                let flag = args.bool_pos(0).unwrap_or(true);
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) { o.visible_camera = flag; }
                }
                Ok(())
            }
            ("aim", PipeTarget::Objects(ids)) => {
                let (base_c, target_b, _) = self.aim_target(args);
                let center = base_c + Vec3::from_array(args.vec3_kw("offset").unwrap_or([0.0; 3]));
                let az = args.f32_kw("az").unwrap_or(38.0) * (PI / 180.0);
                let el = args.f32_kw("el").unwrap_or(42.0) * (PI / 180.0);
                let dist = args.f32_kw("dist").unwrap_or((target_b.extent().len() * 1.2).max(0.25));
                let offset = Vec3::new(az.sin() * el.cos(), -az.cos() * el.cos(), el.sin()) * dist;
                let pos = center + offset;
                let n = (center - pos).try_normalize().unwrap_or(-Vec3::Z);
                let ref_up = if n.z.abs() > 0.99 { Vec3::Y } else { Vec3::Z };
                let right = ref_up.cross(n).normalize();
                let up = n.cross(right).normalize();
                let m = Mat4 {
                    cols: [
                        [right.x, right.y, right.z, 0.0],
                        [up.x, up.y, up.z, 0.0],
                        [n.x, n.y, n.z, 0.0],
                        [pos.x, pos.y, pos.z, 1.0],
                    ],
                };
                for &oi in ids.iter() {
                    if let Some(o) = self.scene.objects.get_mut(oi) {
                        o.set_transform(m);
                    }
                }
                Ok(())
            }
            ("decal", PipeTarget::Objects(ids)) => {
                let hint_obj = ids.first().copied();
                self.apply_decal_call(args, hint_obj)?;
                Ok(())
            }
            ("aim", PipeTarget::Light(li)) => {
                let (base_c, target_b, aimed_at) = self.aim_target(args);
                let center = base_c + Vec3::from_array(args.vec3_kw("offset").unwrap_or([0.0; 3]));
                let az = args.f32_kw("az").unwrap_or(38.0);
                let el = args.f32_kw("el").unwrap_or(42.0);
                let dist = args.f32_kw("dist").unwrap_or((target_b.extent().len() * 2.2).max(4.0));
                let offset = Vec3::new(az.to_radians().sin() * el.to_radians().cos(), -az.to_radians().cos() * el.to_radians().cos(), el.to_radians().sin()) * dist;
                if let Some(light) = self.scene.lights.get_mut(*li) {
                    light.pos = center + offset;
                    light.dir = (center - light.pos).normalize();
                    if matches!(light.kind, LightKind::Sun { .. }) {
                        light.dir = (-offset).normalize();
                    }
                }
                // A point is not aimed at: the light stands round the hero's centre, or the thing named, at
                // `az`/`el` and `dist`, and its `pos=` is left. Said once a script, as the meters are.
                if let Some(raw) = aimed_at {
                    if !self.aim_noted {
                        self.aim_noted = true;
                        let thing = match args.ident_pos(0) {
                            Some(n) => format!("{n}'s centre"),
                            None if target_b.is_valid() => "the hero's centre".to_string(),
                            None => "the origin".to_string(),
                        };
                        let pos = if self.lights_with_pos.contains(li) { ", its pos= left" } else { "" };
                        self.meter_notes.push(format!(
                            "line {line}: aim({raw}): a point is not aimed at; the light stands {dist:.1} m from {thing} at {az}/{el} degrees{pos}"
                        ));
                    }
                }
                Ok(())
            }
            ("frame", PipeTarget::Camera) => {
                let target_b = self.resolve_bounds(args.ident_pos(0));
                let fill = args.f32_kw("fill").unwrap_or(0.72);
                let az = args.f32_kw("az").unwrap_or(32.0);
                let el = args.f32_kw("el").unwrap_or(22.0);
                let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
                self.scene.camera.frame_aabb(target_b, fill, az, el, aspect);
                if let Some(focus_target) = args.str_kw("focus_on") {
                    self.focus_camera_on(focus_target, args.f32_kw("focus_offset").unwrap_or(0.0))?;
                    self.focus_on = None;
                }
                Ok(())
            }
            ("focus_on" | "focus", PipeTarget::Camera) => {
                let target_name = args
                    .ident_pos(0)
                    .or_else(|| args.str_kw("target"))
                    .ok_or_else(|| "focus_on() requires a target object or variable name".to_string())?;
                let offset = args.f32_kw("offset").unwrap_or(0.0);
                self.focus_camera_on(target_name, offset)?;
                self.focus_on = None;
                Ok(())
            }
            _ => Err(format!("pipe stage '{fname}' not applicable to target")),
        }
    }

    /// Where `aim` points: at the centre of the thing named, `aim(name, ...)`, or else at the hero's centre,
    /// as the bounds are the hero's when nothing is named. A point, `aim((x, y, z), ...)` or
    /// `target=(x, y, z)`, is read and stands as nothing, as it did before: the studio's scores aim their
    /// fill with `target=` and the engine's own example with a point, and aiming at it would move the
    /// lights of frames already filmed.
    fn aim_target(&self, args: &CallArgs) -> (Vec3, jolteon_ir::Aabb, Option<String>) {
        let name = args.ident_pos(0);
        let point = args.vec3_pos(0);
        let target = args.arg("target");
        let target_b = self.resolve_bounds(name);
        let base_c = if target_b.is_valid() { target_b.center() } else { Vec3::ZERO };
        let written = if point.is_some() {
            args.raw_pos(0).map(String::from)
        } else if target.is_some() {
            args.raw_kw("target").map(String::from)
        } else {
            None
        };
        (base_c, target_b, written)
    }

    fn focus_camera_on(&mut self, name: &str, offset_m: f32) -> Result<(), String> {
        let b = self.resolve_bounds(Some(name));
        if !b.is_valid() {
            return Err(format!("focus_on: unknown target '{name}'"));
        }
        let (_, _, cam_fwd) = self.scene.camera.basis();
        let proj = (b.center() - self.scene.camera.pos).dot(cam_fwd) + offset_m;
        self.scene.camera.focus_distance = proj.max(0.003);
        Ok(())
    }

    fn load_image_texture(&mut self, rel_path: &str, is_srgb: bool) -> Result<u32, String> {
        let key = format!("{rel_path}#srgb={is_srgb}");
        if let Some((idx, _)) = self
            .scene
            .textures
            .iter()
            .enumerate()
            .find(|(_, t)| t.name == key)
        {
            return Ok(idx as u32);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let p = std::path::Path::new(rel_path);
            let full = if p.is_absolute() {
                p.to_path_buf()
            } else {
                self.base_dir
                    .as_deref()
                    .unwrap_or(std::path::Path::new("."))
                    .join(p)
            };
            let bytes = std::fs::read(&full)
                .map_err(|e| format!("read texture '{}': {e}", full.display()))?;
            let (w, h, rgba) = decode_image_rgba(&bytes)
                .map_err(|e| format!("decode texture '{}': {e}", full.display()))?;
            let tid = self.scene.textures.len() as u32;
            self.scene
                .textures
                .push(Texture2D::from_rgba8(key, w, h, rgba, is_srgb));
            Ok(tid)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (rel_path, is_srgb);
            Err("external file textures require a native filesystem".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_displacement_to_objects(
        &mut self,
        ids: &[usize],
        max_edge_m: f32,
        max_tris: usize,
        detail: SurfaceDetail,
        tex_id: Option<u32>,
        tex_amplitude_m: f32,
        mapping: TextureMapping,
        uv_transform: UvTransform,
    ) {
        let tex_clone = tex_id.and_then(|id| self.scene.textures.get(id as usize).cloned());
        for &oi in ids {
            let Some(old_mesh_idx) = self.scene.objects.get(oi).map(|o| o.mesh_idx) else {
                continue;
            };
            let world_from_local = self.scene.objects[oi].transform;
            let mut new_mesh = (*self.scene.meshes[old_mesh_idx]).clone();
            let spec = DisplaceSpec {
                max_edge_m,
                max_tris,
                world_from_local,
                detail,
                height_tex: tex_clone.as_ref(),
                tex_amplitude_m,
                mapping,
                uv_transform,
            };
            new_mesh.displace_crack_free(&spec);
            let new_idx = self.scene.add_displaced_mesh_from(old_mesh_idx, new_mesh);
            self.scene.objects[oi].mesh_idx = new_idx;
        }
    }

    fn apply_decal_call(
        &mut self,
        args: &CallArgs,
        piped_obj_idx: Option<usize>,
    ) -> Result<(), String> {
        let anchor_name = args
            .str_pos(0)
            .or_else(|| args.ident_pos(0))
            .or_else(|| args.str_kw("anchor"))
            .or_else(|| args.str_kw("name"))
            .ok_or_else(|| "decal() requires an anchor name as first argument".to_string())?
            .to_string();
        let map_path = args
            .str_kw("map")
            .or_else(|| args.str_pos(1))
            .ok_or_else(|| format!("decal('{anchor_name}'): missing map=\"path.png\""))?;
        let tex_id = self.load_image_texture(map_path, true)?;

        if let Some(at) = args.vec3_kw("at") {
            let sz = if let Some(s3) = args.vec3_kw("size") {
                Vec3::from_array(s3)
            } else if let Some(s2) = args.vec2_kw("size") {
                Vec3::new(s2[0], s2[1], 0.002)
            } else {
                return Err(format!(
                    "decal('{anchor_name}'): inline at=(...) also requires size=(w, h[, d])"
                ));
            };
            let normal = args
                .vec3_kw("normal")
                .map(Vec3::from_array)
                .unwrap_or(Vec3::Z)
                .try_normalize()
                .ok_or_else(|| format!("decal('{anchor_name}'): zero normal"))?;
            let up_hint = args
                .vec3_kw("up")
                .map(Vec3::from_array)
                .unwrap_or_else(|| if normal.z.abs() < 0.99 { Vec3::Z } else { Vec3::Y });
            let right = up_hint
                .cross(normal)
                .try_normalize()
                .ok_or_else(|| format!("decal('{anchor_name}'): up parallel to normal"))?;
            let up = normal.cross(right).normalize();
            let target_part = args.str_kw("part").map(ToString::to_string).or_else(|| {
                piped_obj_idx.and_then(|oi| self.scene.objects.get(oi).map(|o| o.name.clone()))
            });
            let bind_obj_idx = piped_obj_idx.or_else(|| {
                target_part
                    .as_deref()
                    .and_then(|n| self.scene.find_object(n))
            });
            let bind_world_from_local = bind_obj_idx
                .and_then(|oi| self.scene.objects.get(oi).map(|o| o.transform))
                .unwrap_or(Mat4::IDENTITY);
            let inline_preset = args
                .str_kw("preset")
                .or_else(|| args.str_kw("mode"))
                .and_then(DecalPreset::from_str_opt)
                .unwrap_or(DecalPreset::Silkscreen);
            let anc = DecalAnchor {
                name: anchor_name.clone(),
                target_part,
                bind_obj_idx,
                bind_world_from_local,
                origin: Vec3::from_array(at),
                right,
                up,
                normal,
                size: sz,
                default_preset: inline_preset,
            };
            if let Some(ex) = self
                .scene
                .decal_anchors
                .iter_mut()
                .find(|a| a.name == anchor_name)
            {
                *ex = anc;
            } else {
                self.scene.decal_anchors.push(anc);
            }
        }

        let Some(anchor_idx) = self
            .scene
            .decal_anchors
            .iter()
            .position(|a| a.name == anchor_name)
        else {
            let known: Vec<&str> = self
                .scene
                .decal_anchors
                .iter()
                .map(|a| a.name.as_str())
                .collect();
            return Err(format!(
                "decal: unknown anchor '{anchor_name}' (available anchors: {:?})",
                known
            ));
        };
        if let Some(oi) = piped_obj_idx {
            if let Some(anc) = self.scene.decal_anchors.get_mut(anchor_idx) {
                anc.bind_obj_idx = Some(oi);
                anc.bind_world_from_local = self.scene.objects[oi].transform;
            }
        }
        let default_preset = self.scene.decal_anchors[anchor_idx].default_preset;
        let preset = match args.str_kw("preset").or_else(|| args.str_kw("mode")) {
            Some(s) => DecalPreset::from_str_opt(s).ok_or_else(|| {
                format!("decal('{anchor_name}'): unknown preset '{s}' (expected foil_sticker or silkscreen)")
            })?,
            None => default_preset,
        };

        let (def_thick_mm, def_crinkle, def_rough) = match preset {
            DecalPreset::FoilSticker => (0.085, 0.45, 0.30),
            DecalPreset::Silkscreen => (0.0, 0.0, 0.44),
        };
        let layer = DecalLayer {
            anchor_name: anchor_name.clone(),
            anchor_idx,
            texture_id: tex_id,
            preset,
            opacity: args.f32_kw("opacity").unwrap_or(1.0).clamp(0.0, 1.0),
            thickness_m: (args.f32_kw("thickness_mm").unwrap_or(def_thick_mm) * 0.001).max(0.0),
            crinkle: args.f32_kw("crinkle").unwrap_or(def_crinkle).clamp(0.0, 2.0),
            peel: args.f32_kw("peel").unwrap_or(0.0).clamp(0.0, 2.0),
            scuff: args.f32_kw("scuff").unwrap_or(0.0).clamp(0.0, 2.0),
            roughness: args.f32_kw("rough").unwrap_or(def_rough).clamp(0.03, 1.0),
        };
        if let Some(ex) = self
            .scene
            .decals
            .iter_mut()
            .find(|d| d.anchor_name == anchor_name)
        {
            *ex = layer;
        } else {
            self.scene.decals.push(layer);
        }
        Ok(())
    }

    fn resolve_bounds(&self, ident: Option<&str>) -> jolteon_ir::Aabb {
        if let Some(name) = ident {
            if let Some(ids) = self.vars.get(name) {
                let mut b = jolteon_ir::Aabb::EMPTY;
                for &oi in ids {
                    let o = &self.scene.objects[oi];
                    if !o.is_collision_hull && o.lod_level == self.config.lod_level {
                        b.grow_aabb(self.scene.object_bounds(oi));
                    }
                }
                if b.is_valid() { return b; }
            }
            if let Some(oi) = self.scene.find_object(name) {
                return self.scene.object_bounds(oi);
            }
        }
        self.scene.hero_bounds(self.config.include_collision_hulls, self.config.lod_level)
    }
}

enum PipeTarget {
    None,
    Objects(Vec<usize>),
    Light(usize),
    Camera,
}

/// The sources that take their name before their size, as `sphere("hero", r=0.55)`.
fn names_first(fname: &str) -> bool {
    matches!(fname, "box" | "sphere" | "cyl" | "cylinder" | "torus" | "plane" | "studio_cyclorama" | "cyclorama")
}

/// The engine's denoisers by name, as `DenoiseMode::from_str_opt` reads them, for a message.
fn denoise_names() -> String {
    ["off", "none", "fast", "3x3", "atrous", "5x5"].join(", ")
}

// ─────────────────────────────────────────────────────────────────────────────
// Lightweight Zero-Dep DSL Parser Helpers
// ─────────────────────────────────────────────────────────────────────────────

fn parse_grain_kind(s: &str) -> Result<GrainKind, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "off" | "smooth" => Ok(GrainKind::None),
        "cast_stipple" | "stipple" | "cast" | "edm" | "polymer" => Ok(GrainKind::CastStipple),
        "bead_blast" | "bead" | "anodized" | "matte_metal" => Ok(GrainKind::BeadBlast),
        "foil_crinkle" | "crinkle" | "foil" | "sticker" => Ok(GrainKind::FoilCrinkle),
        other => Err(format!(
            "unknown finish '{other}' (expected cast_stipple, bead_blast, foil_crinkle, or none)"
        )),
    }
}

fn parse_wear_substrate(s: &str) -> Result<WearSubstrate, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(WearSubstrate::Auto),
        "metal" | "alloy" | "aluminum" | "steel" | "anodized" => Ok(WearSubstrate::Metal),
        "polymer" | "dielectric" | "plastic" | "composite" => Ok(WearSubstrate::Dielectric),
        other => Err(format!(
            "unknown substrate '{other}' (expected auto, metal, or polymer)"
        )),
    }
}

/// The statements of a script, each with the line it starts on, from 1: a line that starts with `|` or
/// `+` continues the one before it, and `#` ends a line's text.
fn merge_multiline_statements(code: &str) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = Vec::new();
    for (n, raw_line) in code.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() { continue; }
        if (line.starts_with('|') || line.starts_with('+')) && !out.is_empty() {
            let last = out.last_mut().unwrap();
            last.1.push(' ');
            last.1.push_str(line);
        } else {
            out.push((n + 1, line.to_string()));
        }
    }
    out
}

fn split_assignment(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut in_str = false;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            '=' if !in_str && depth == 0 => {
                let lhs = s[..i].trim();
                if !lhs.is_empty() && lhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    return Some((lhs, &s[i + 1..]));
                }
                return None;
            }
            _ => {}
        }
    }
    None
}

fn split_top_level(s: &str, delim: char) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '"' => in_str = !in_str,
            '(' | '[' if !in_str => depth += 1,
            ')' | ']' if !in_str => depth -= 1,
            c if c == delim && !in_str && depth == 0 => {
                out.push(&s[start..i]);
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    out.push(&s[start..]);
    out
}

#[derive(Clone, Debug)]
enum ArgVal {
    Str(String),
    Num(f32),
    Bool(bool),
    Ident(String),
    Tuple(Vec<f32>),
}

/// What a call made of one of its arguments.
#[derive(Clone, Copy, Debug, Default)]
struct ArgRead {
    read: bool,
    /// The first kind the call asked for and the argument is not.
    miss: Option<&'static str>,
}

/// The arguments of one call, and what the call has read of them. A call reads through the accessors,
/// and `unread` names afterwards what was given and not read: an argument the call does not know, or one
/// it read as another kind than it holds. Before, both were dropped without a word and the default
/// stood: `render(eng="pt")` rendered in `fast` and `render(spp=abc)` at 16 samples, each with exit 0.
#[derive(Debug)]
struct CallArgs {
    pos: Vec<ArgVal>,
    kw: BTreeMap<String, ArgVal>,
    /// Each argument as written, for the message.
    raw_pos: Vec<String>,
    raw_kw: BTreeMap<String, String>,
    /// What was read, by key and by position.
    read: std::cell::RefCell<(BTreeMap<String, ArgRead>, Vec<Option<ArgRead>>)>,
    /// Set where the first argument is the call's name: the positionals are then read one further on.
    named: std::cell::Cell<bool>,
}

impl CallArgs {
    /// The name the call's first argument gives it, where that is a string or a name: after it the
    /// positionals are read one further on, and the message of one not read still counts it the first.
    fn take_name(&self) -> Option<&str> {
        let given = match self.pos.first() {
            Some(ArgVal::Str(s) | ArgVal::Ident(s)) => Some(s),
            _ => None,
        };
        if given.is_some() {
            self.note_pos(0, "a name", |a| matches!(a, ArgVal::Str(_) | ArgVal::Ident(_)));
            self.named.set(true);
        }
        given.map(String::as_str)
    }
    /// How many positionals were given.
    fn given_pos(&self) -> usize {
        self.pos.len()
    }
    /// An argument as written, for a message.
    fn raw_pos(&self, i: usize) -> Option<&str> {
        self.raw_pos.get(i).map(String::as_str)
    }
    fn raw_kw(&self, k: &str) -> Option<&str> {
        self.raw_kw.get(k).map(String::as_str)
    }
    fn note_kw(&self, k: &str, kind: &'static str, fits: impl FnOnce(&ArgVal) -> bool) -> Option<&ArgVal> {
        let given = self.kw.get(k);
        if let Some(v) = given {
            let mut read = self.read.borrow_mut();
            let entry = read.0.entry(k.to_string()).or_default();
            if fits(v) {
                entry.read = true;
            } else if entry.miss.is_none() {
                entry.miss = Some(kind);
            }
        }
        given
    }
    fn note_pos(&self, i: usize, kind: &'static str, fits: impl FnOnce(&ArgVal) -> bool) -> Option<&ArgVal> {
        let i = i + usize::from(self.named.get());
        let given = self.pos.get(i);
        if let Some(v) = given {
            let mut read = self.read.borrow_mut();
            if read.1.len() <= i {
                read.1.resize(i + 1, None);
            }
            let entry = read.1[i].get_or_insert_with(ArgRead::default);
            if fits(v) {
                entry.read = true;
            } else if entry.miss.is_none() {
                entry.miss = Some(kind);
            }
        }
        given
    }
    fn str_pos(&self, i: usize) -> Option<&str> {
        match self.note_pos(i, "a string", |a| matches!(a, ArgVal::Str(_)))? { ArgVal::Str(s) => Some(s), _ => None }
    }
    fn ident_pos(&self, i: usize) -> Option<&str> {
        match self.note_pos(i, "a name", |a| matches!(a, ArgVal::Ident(_) | ArgVal::Str(_)))? { ArgVal::Ident(s) | ArgVal::Str(s) => Some(s), _ => None }
    }
    fn f32_pos(&self, i: usize) -> Option<f32> {
        match self.note_pos(i, "a number", |a| matches!(a, ArgVal::Num(_)))? { ArgVal::Num(n) => Some(*n), _ => None }
    }
    fn bool_pos(&self, i: usize) -> Option<bool> {
        match self.note_pos(i, "true or false", |a| matches!(a, ArgVal::Bool(_)))? { ArgVal::Bool(b) => Some(*b), _ => None }
    }
    fn vec3_pos(&self, i: usize) -> Option<[f32; 3]> {
        match self.note_pos(i, "a triple of numbers", |a| matches!(a, ArgVal::Tuple(v) if v.len() >= 3))? { ArgVal::Tuple(v) if v.len() >= 3 => Some([v[0], v[1], v[2]]), _ => None }
    }
    fn str_kw(&self, k: &str) -> Option<&str> {
        match self.note_kw(k, "a name", |a| matches!(a, ArgVal::Str(_) | ArgVal::Ident(_)))? { ArgVal::Str(s) | ArgVal::Ident(s) => Some(s), _ => None }
    }
    fn f32_kw(&self, k: &str) -> Option<f32> {
        match self.note_kw(k, "a number", |a| matches!(a, ArgVal::Num(_)))? { ArgVal::Num(n) => Some(*n), _ => None }
    }
    fn bool_kw(&self, k: &str) -> Option<bool> {
        match self.note_kw(k, "true or false", |a| matches!(a, ArgVal::Bool(_)))? { ArgVal::Bool(b) => Some(*b), _ => None }
    }
    fn vec2_kw(&self, k: &str) -> Option<[f32; 2]> {
        match self.note_kw(k, "a pair of numbers", |a| matches!(a, ArgVal::Tuple(v) if v.len() >= 2))? { ArgVal::Tuple(v) if v.len() >= 2 => Some([v[0], v[1]]), _ => None }
    }
    fn vec3_kw(&self, k: &str) -> Option<[f32; 3]> {
        match self.note_kw(k, "a triple of numbers", |a| matches!(a, ArgVal::Tuple(v) if v.len() >= 3))? { ArgVal::Tuple(v) if v.len() >= 3 => Some([v[0], v[1], v[2]]), _ => None }
    }
    /// An argument of any kind, for a call that reads it itself.
    fn arg(&self, k: &str) -> Option<&ArgVal> {
        self.note_kw(k, "", |_| true)
    }
    fn first(&self) -> Option<&ArgVal> {
        self.note_pos(0, "", |_| true)
    }
    /// Whether the argument is given at all.
    fn has(&self, k: &str) -> bool {
        self.arg(k).is_some()
    }
    /// What was given and not read, for the call `name`: nothing where all was read.
    fn unread(&self, name: &str) -> Option<String> {
        let read = self.read.borrow();
        for (k, raw) in &self.raw_kw {
            let r = read.0.get(k).copied().unwrap_or_default();
            if r.read { continue; }
            return Some(match r.miss {
                Some(kind) => format!("{name}(...): '{raw}' is not {kind}"),
                None => format!("{name}(...): does not read '{raw}'"),
            });
        }
        for (i, raw) in self.raw_pos.iter().enumerate() {
            let r = read.1.get(i).copied().unwrap_or_default().unwrap_or_default();
            if r.read { continue; }
            return Some(match r.miss {
                Some(kind) => format!("{name}(...): '{raw}' is not {kind}"),
                None => format!("{name}(...): does not read a {} argument, '{raw}'", ordinal(i + 1)),
            });
        }
        None
    }
}

/// 1st, 2nd, 3rd, 4th.
fn ordinal(n: usize) -> String {
    let suffix = match n % 100 {
        11..=13 => "th",
        _ => match n % 10 { 1 => "st", 2 => "nd", 3 => "rd", _ => "th" },
    };
    format!("{n}{suffix}")
}

fn parse_call(s: &str) -> Result<(&str, CallArgs), String> {
    let s = s.trim();
    let Some(lp) = s.find('(') else { return Err(format!("expected call 'name(...)', got '{s}'")); };
    if !s.ends_with(')') { return Err(format!("missing closing ')' in '{s}'")); }
    let fname = s[..lp].trim();
    let inner = s[lp + 1..s.len() - 1].trim();
    let mut pos = Vec::new();
    let mut kw = BTreeMap::new();
    let mut raw_pos = Vec::new();
    let mut raw_kw = BTreeMap::new();
    if !inner.is_empty() {
        for raw_arg in split_top_level(inner, ',') {
            let a = raw_arg.trim();
            if a.is_empty() { continue; }
            if let Some((k, v)) = split_assignment(a) {
                kw.insert(k.trim().to_string(), parse_val(v.trim())?);
                raw_kw.insert(k.trim().to_string(), a.to_string());
            } else {
                pos.push(parse_val(a)?);
                raw_pos.push(a.to_string());
            }
        }
    }
    Ok((fname, CallArgs { pos, kw, raw_pos, raw_kw, read: std::cell::RefCell::new((BTreeMap::new(), Vec::new())), named: std::cell::Cell::new(false) }))
}

fn parse_val(s: &str) -> Result<ArgVal, String> {
    if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
        return Ok(ArgVal::Str(s[1..s.len() - 1].to_string()));
    }
    if s == "true" { return Ok(ArgVal::Bool(true)); }
    if s == "false" { return Ok(ArgVal::Bool(false)); }
    if (s.starts_with('(') && s.ends_with(')')) || (s.starts_with('[') && s.ends_with(']')) {
        let inner = &s[1..s.len() - 1];
        let mut nums = Vec::new();
        for part in inner.split(',') {
            let p = part.trim();
            if !p.is_empty() {
                nums.push(p.parse::<f32>().map_err(|_| format!("bad tuple number '{p}'"))?);
            }
        }
        return Ok(ArgVal::Tuple(nums));
    }
    if let Ok(n) = s.parse::<f32>() {
        return Ok(ArgVal::Num(n));
    }
    Ok(ArgVal::Ident(s.to_string()))
}

/// Apply one photometric unit (`lumens=`, `cd=`, `lux=`) to a light, rejecting conflicting
/// intensity units. `allowed` lists the intensity keywords this light accepts, in that order.
fn apply_photometric(light: &mut Light, args: &CallArgs, allowed: &[&str]) -> Result<(), String> {
    const UNITS: [&str; 5] = ["power", "ev", "lumens", "cd", "lux"];
    let given: Vec<&str> = UNITS.iter().copied().filter(|k| args.has(k)).collect();
    if let Some(bad) = given.iter().find(|k| !allowed.contains(k)) {
        return Err(format!("'{}' does not accept {bad}= (use one of {})", light.name,
            allowed.iter().map(|k| format!("{k}=")).collect::<Vec<_>>().join(", ")));
    }
    if given.len() > 1 {
        return Err(format!("'{}' sets {} together; choose one intensity unit",
            light.name, given.iter().map(|k| format!("{k}=")).collect::<Vec<_>>().join(" and ")));
    }
    let value = |k: &str| -> Result<Option<f32>, String> {
        match args.arg(k) {
            None => Ok(None),
            Some(ArgVal::Num(v)) if v.is_finite() && *v >= 0.0 => Ok(Some(*v)),
            Some(_) => Err(format!("{k}= must be a finite nonnegative number")),
        }
    };
    if let Some(lm) = value("lumens")? { light.set_lumens(lm); }
    if let Some(cd) = value("cd")? { light.set_candela(cd); }
    if let Some(lx) = value("lux")? { light.set_lux(lx); }
    Ok(())
}
