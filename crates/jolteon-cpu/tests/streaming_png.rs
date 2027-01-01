//! `render_scene_streaming_png` renders `pt` in bands; what it streams must be the whole-frame picture and reading.

use jolteon_bvh::SceneBvh;
use jolteon_cpu::encode::decode_png_rgba;
use jolteon_cpu::env::BakedEnv;
use jolteon_cpu::fixtures::{make_plane, make_sphere};
use jolteon_cpu::realtime::TemporalHistory;
use jolteon_cpu::{render_scene_with_cache, render_scene_streaming_png};
use jolteon_ir::{
    DenoiseMode, EnvPreset, Mat4, Material, RenderConfig, RenderEngineKind, Scene, SceneObject, Vec3,
};

/// A plane and a sphere under the studio soft environment, so no file is needed.
fn scene() -> Scene {
    let mut scene = Scene::default();
    let floor_mat = scene.add_material(Material::preset("floor"));
    scene.materials[floor_mat as usize].pbr.base_color = [0.6, 0.6, 0.6];
    scene.materials[floor_mat as usize].pbr.specular_roughness = 0.5;
    let mut floor = SceneObject::new(0, "floor", scene.add_mesh(make_plane("floor", 10.0)));
    floor.material_override = Some(floor_mat);
    scene.add_object(floor);

    let ball_mat = scene.add_material(Material::preset("ball"));
    scene.materials[ball_mat as usize].pbr.base_color = [0.8, 0.2, 0.1];
    scene.materials[ball_mat as usize].pbr.specular_roughness = 0.3;
    let mut ball = SceneObject::new(0, "ball", scene.add_mesh(make_sphere("ball", 0.5, 32, 16)));
    ball.is_hero = true;
    ball.set_transform(Mat4::from_translation(Vec3::new(0.0, 0.0, 0.5)));
    ball.material_override = Some(ball_mat);
    scene.add_object(ball);

    scene.env.preset = EnvPreset::StudioSoft;
    scene.camera.pos = Vec3::new(0.0, -4.0, 1.2);
    scene.camera.target = Vec3::new(0.0, 0.0, 0.5);
    scene.camera.fov_y_deg = 40.0;
    scene
}

#[test]
fn streamed_pt_frame_is_the_whole_frame_picture_and_reading() {
    let scene = scene();
    // 150 rows cross three bands, the last of them partial.
    for dark_field in [false, true] {
        let cfg = RenderConfig {
            width: 96,
            height: 150,
            engine: RenderEngineKind::Path,
            spp: 64,
            denoise: DenoiseMode::Off,
            bloom_strength: 0.0,
            seed: 42,
            strict: false,
            dark_field,
            ..RenderConfig::default()
        };
        assert!(!cfg.pt_needs_whole_frame());

        let bvh = SceneBvh::build(&scene, cfg.include_collision_hulls, cfg.lod_level);
        let env = BakedEnv::build(&scene.env);
        let whole = render_scene_with_cache(&scene, &bvh, &env, &cfg, &mut TemporalHistory::new());
        let mut png = Vec::new();
        let (streamed, _) = render_scene_streaming_png(&scene, &bvh, &env, &cfg, &mut png).expect("bands stream to PNG");

        let (w, h, rgba) = decode_png_rgba(&png).expect("streamed PNG decodes");
        assert_eq!((w, h), (cfg.width, cfg.height));
        assert_eq!(rgba, whole.rgba8, "streamed pixels differ from the whole-frame render");
        assert_eq!(streamed.hash, whole.audit.hash);
        // 64 spp leaves this frame unconverged: the streamed reading must say so, to the bit.
        assert!(whole.audit.noise_p95 > 0.0);
        assert_eq!(streamed.noise_p95.to_bits(), whole.audit.noise_p95.to_bits(), "noise_p95 differs");
        assert_eq!(streamed.converged_pct.to_bits(), whole.audit.converged_pct.to_bits());
        assert_eq!(streamed.strict_pass, whole.audit.strict_pass);
    }
}

/// A `pt` frame with post-fx must not reach the bands, which would drop it. A debug build says so.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "would drop the pt post-fx")]
fn bands_refuse_a_pt_frame_with_post_fx_in_a_debug_build() {
    let scene = scene();
    let cfg = RenderConfig {
        width: 32,
        height: 32,
        engine: RenderEngineKind::Path,
        spp: 1,
        denoise: DenoiseMode::Atrous5x5,
        ..RenderConfig::default()
    };
    assert!(cfg.pt_needs_whole_frame());
    let bvh = SceneBvh::build(&scene, cfg.include_collision_hulls, cfg.lod_level);
    let env = BakedEnv::build(&scene.env);
    let _ = render_scene_streaming_png(&scene, &bvh, &env, &cfg, Vec::new());
}
