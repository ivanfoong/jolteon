use jolteon_dsl::{gbnf_grammar, spec_text, Session};

#[test]
fn test_dsl_pipe_session_and_cow_tx() {
    assert!(spec_text().contains("Jolteon-Pipe"));
    assert!(gbnf_grammar().contains("root ::="));

    let mut sess = Session::new();
    let script = r#"
        stage = studio_cyclorama(size=20, color=(0.14, 0.15, 0.17), rough=0.85)
        hero = torus(0.65, 0.22, z0=0.05) | mat("brushed_steel", base=(0.70, 0.74, 0.80), metallic=0.95, rough=0.22, aniso=0.5)
        rig = env("studio_soft", ev=0.0, rot=35)
            + area_light("key", size=(2.5, 1.5), ev=4.0, temp=5600) | aim(hero, az=38, el=42, dist=5)
            + area_light("rim", size=(1.0, 3.0), ev=3.2, temp=7500) | aim(hero, az=-140, el=25, dist=4.5)
        cam = camera(fov=42) | frame(hero, fill=0.68, az=32, el=24)
        render(engine="fast", res=(128, 128), tone="agx", strict=true)
    "#;
    let out = sess.eval(script, true);
    assert!(out.ok, "DSL eval failed:\n{}", out.summary);
    assert!(out.summary.contains("strict=PASS"));

    // Checkpoint, mutate into broken camera (strict rollback), then restore
    sess.checkpoint("good");
    let bad = sess.eval(r#"camera(pos=(0, 0, 100), target=(0, 0, 200))"#, true);
    assert!(!bad.ok, "off-screen camera should fail strict");
    // Auto-rollback preserved the working scene!
    let check = sess.inspect(Some((0.5, 0.5)));
    assert!(check.contains("probe(0.500,0.500):"));

    sess.rollback("good").expect("rollback ok");
    let png = sess.export_png();
    assert_eq!(&png[0..4], &[137, 80, 78, 71]);
    let sheet = sess.export_contact_sheet("4view").expect("4view sheet");
    assert_eq!(&sheet[0..4], &[137, 80, 78, 71]);

    // Move 37 lazy probe-first eval + lazy pixel materialization on export
    let mut probe_sess = Session::new();
    let pr = probe_sess.eval_probe(script, true);
    assert!(pr.ok, "eval_probe failed:\n{}", pr.summary);
    assert!(!pr.rendered, "eval_probe must not allocate dense framebuffer");
    assert!(probe_sess.last_render.is_none());
    let insp = probe_sess.inspect(Some((0.5, 0.5)));
    assert!(insp.contains("probe(0.500,0.500):"));
    assert!(probe_sess.last_render.is_none(), "inspect after eval_probe must stay lazy");
    // Forced strict failure in eval_probe rolls back atomically
    let bad_p = probe_sess.eval_probe(r#"render(engine="fast", res=(128, 128), ev=9.0, strict=true)"#, true);
    assert!(!bad_p.ok, "ev=9.0 should fail strict in eval_probe");
    // Lazy materialization on export_png
    let lazy_png = probe_sess.export_png();
    assert_eq!(&lazy_png[0..4], &[137, 80, 78, 71]);
    assert!(probe_sess.last_render.is_some());
}

#[test]
fn shader_variant_keeps_source_material_and_texture_bindings() {
    use jolteon_ir::Material;
    let mut session = Session::new();
    let mut source = Material::preset("ceramic");
    source.name = "Paint".into();
    source.textures.uv_transform.scale = [2.0, 3.0];
    let original = session.scene.add_material(source);
    let result = session.eval_probe(r#"
        hero = sphere(0.4) | mat("paint_variant", from="Paint", shader="base=base*0.5; rough=x(uv)")
        camera(fov=45) | frame(hero)
    "#, false);
    assert!(!result.summary.starts_with("ERR"), "{}", result.summary);
    let mat_idx = session.scene.objects[session.vars["hero"][0]].material_override.unwrap();
    let material = &session.scene.materials[mat_idx as usize];
    assert_eq!(material.textures.uv_transform.scale, [2.0, 3.0]);
    assert!(!material.svm.is_empty());
    assert!(session.scene.materials[original as usize].svm.is_empty());
}

#[test]
fn a_failed_decode_does_not_install_partial_materials_or_consume_undo() {
    let mut session = Session::new();
    let count = session.scene.materials.len();
    let bytes = br#"{"asset":{"version":"2.0"},"materials":[{"name":"first"},{"extras":{"jolteon_shader":42}}]}"#;
    let error = session.load_bytes("hinge", "gltf", bytes).unwrap_err();
    assert!(error.contains("must be text"), "{error}");
    assert_eq!(session.scene.materials.len(), count);
    assert!(!session.vars.contains_key("hinge"));
    assert!(session.undo().is_err());
}

fn meter_lux(summary: &str, label: &str) -> f32 {
    let line = summary
        .lines()
        .find(|l| l.starts_with(&format!("incident '{label}'")))
        .unwrap_or_else(|| panic!("no reading '{label}' in:\n{summary}"));
    let e = line
        .split("E=")
        .nth(1)
        .unwrap()
        .split(" lx")
        .next()
        .unwrap();
    e.parse().unwrap()
}

#[test]
fn test_photometric_units_round_trip() {
    use jolteon_ir::{kelvin_to_rgb, Light, Vec3};
    let warm = kelvin_to_rgb(3200.0);
    let mut area = Light::area_rect(
        "a",
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::ZERO,
        0.5,
        0.5,
        warm,
        1.0,
    );
    area.set_candela(1000.0);
    assert!((area.candela().unwrap() - 1000.0).abs() < 0.01);
    // A one-sided Lambertian emitter's flux is pi times its peak intensity.
    assert!((area.lumens().unwrap() - 1000.0 * std::f32::consts::PI).abs() < 0.1);
    let mut point = Light::point("p", Vec3::ZERO, warm, 1.0, 0.0);
    point.set_lumens(10_000.0);
    assert!((point.lumens().unwrap() - 10_000.0).abs() < 0.5);
    assert!((point.candela().unwrap() - 10_000.0 / (4.0 * std::f32::consts::PI)).abs() < 0.01);
    let mut spot = Light::spot("s", Vec3::ZERO, -Vec3::Z, Vec3::ONE, 1.0, 0.8, 0.2, 0.0);
    spot.set_lumens(800.0);
    assert!((spot.lumens().unwrap() - 800.0).abs() < 0.1);
    let mut sun = Light::sun("sun", Vec3::Z, warm, 1.0, 0.53);
    sun.set_lux(100_000.0);
    assert!(sun.lumens().is_none() && sun.candela().is_none());
    assert!(
        (sun.color.luminance() * sun.power * jolteon_ir::LUMENS_PER_WATT - 100_000.0).abs() < 1.0
    );
}

#[test]
fn test_photometric_units_reject_conflicts() {
    let mut s = Session::new();
    let both = s.eval(r#"point_light("p", power=100, lumens=800)"#, false);
    assert!(
        !both.ok && both.summary.contains("choose one intensity unit"),
        "{}",
        both.summary
    );
    let sun_cd = s.eval(r#"sun_light("sun", cd=1000)"#, false);
    assert!(
        !sun_cd.ok && sun_cd.summary.contains("does not accept cd="),
        "{}",
        sun_cd.summary
    );
    let area_lux = s.eval(r#"area_light("k", lux=500)"#, false);
    assert!(
        !area_lux.ok && area_lux.summary.contains("does not accept lux="),
        "{}",
        area_lux.summary
    );
}

/// CIE 171:2006 TC 5.2: 1000 cd source 3 m above a horizontal plane, Lambertian distribution.
#[test]
fn test_incident_meter_matches_cie171_point_source() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        env("solid", color=(0,0,0))
        floor = plane(8) | mat("lambert", base=(0.8,0.8,0.8), spec=0)
        iso = point_light("iso", pos=(0,0,3), cd=1000, radius=0)
        incident("A_iso", pos=(0,0,0))
        clear_lights()
        lum = area_light("lum", size=(0.01,0.01), pos=(0,0,3), target=(0,0,0), cd=1000)
        incident("A", pos=(0,0,0), normal=(0,0,1))
        incident("D", pos=(1.5,0,0))
        incident("J", pos=(1.5,1.5,0), facing=(1.5,1.5,1))
        incident("A_tilted", pos=(0,0,0), facing="lum")
        render(engine="fast", res=(32,32))
        "#,
        false,
    );
    assert!(out.rendered, "{}", out.summary);
    for (label, cie) in [
        ("A_iso", 111.11),
        ("A", 111.11),
        ("D", 71.11),
        ("J", 49.39),
        ("A_tilted", 111.11),
    ] {
        let e = meter_lux(&out.summary, label);
        assert!(
            ((e - cie) / cie).abs() < 0.002,
            "{label}: {e} lx vs CIE {cie} lx"
        );
    }
    assert!(out.summary.contains("EV100="), "{}", out.summary);
}

#[test]
fn test_incident_meter_respects_shadows_and_reports_bounce() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        env("solid", color=(0,0,0))
        floor = plane(8) | mat("lambert", base=(0.5,0.5,0.5), spec=0)
        blocker = box(1, 1, 0.1, at=(0,0,1.5), z0=1.5)
        sun = sun_light("sun", az=0, el=90, lux=50000)
        incident("shade", pos=(0,0,0))
        incident("open", pos=(3,0,0))
        incident("under_side", pos=(0,0,1.49), normal=(0,0,-1), bounce=1024)
        render(engine="fast", res=(32,32))
        "#,
        false,
    );
    assert!(meter_lux(&out.summary, "shade") < 1.0, "{}", out.summary);
    assert!(
        (meter_lux(&out.summary, "open") - 50_000.0).abs() < 50.0,
        "{}",
        out.summary
    );
    // The blocker's underside sees no sun, only light bounced off the sunlit floor.
    let bounce = meter_lux(&out.summary, "under_side");
    assert!(
        bounce > 1000.0 && bounce < 25_000.0,
        "bounce {bounce} lx:\n{}",
        out.summary
    );
}

#[test]
fn test_phase3_smooth_bloom_obb_decals_and_schuiten_1_to_5_upgrades() {
    use jolteon_cpu::encode::encode_png_rgba;
    use jolteon_cpu::postfx::apply_dual_kawase_bloom;
    use jolteon_ir::{multi_bounce_ao, specular_ao_lagarde, Texture2D, Vec3};
    use std::collections::HashMap;

    // 1. Sub-texel Jimenez bilinear tent bloom must decay strictly monotonically (zero 2x2 / 16x16 square blocks!)
    let (bw, bh) = (128usize, 128usize);
    let mut hdr = vec![Vec3::ZERO; bw * bh];
    hdr[64 * bw + 64] = Vec3::new(30.0, 8.0, 2.0);
    apply_dual_kawase_bloom(&mut hdr, bw, bh, 0.35);
    let mut prev = hdr[64 * bw + 65].luminance();
    assert!(prev > 0.01, "bloom halo must spread around bright impulse");
    for dx in 2..20 {
        let cur = hdr[64 * bw + (64 + dx)].luminance();
        assert!(
            cur < prev,
            "bloom halo had a block plateau/step at dx={dx}: cur={cur} >= prev={prev}"
        );
        prev = cur;
    }

    // 2. Halo-free straight-alpha decal bilinear interpolation check
    let rgba = vec![
        255, 255, 255, 255, 0, 0, 0, 0, 255, 255, 255, 255, 0, 0, 0, 0,
    ];
    let tex = Texture2D::from_rgba8("test_ink", 2, 2, rgba, true);
    let mid = tex.sample_bilinear_clamped_alpha(0.5, 0.5);
    assert!(
        (mid.w - 0.5).abs() < 1e-3 && mid.x > 0.99 && mid.y > 0.99 && mid.z > 0.99,
        "straight-alpha bilinear sample must preserve pure white ink without dark fringe: {mid:?}"
    );

    // 3. Jimenez (2016) Multi-Bounce Colored AO & Lagarde Specular Occlusion invariants
    assert_eq!(multi_bounce_ao(Vec3::new(0.8, 0.5, 0.2), 1.0), Vec3::ONE);
    let mb = multi_bounce_ao(Vec3::new(0.8, 0.2, 0.1), 0.5);
    assert!(mb.x > 0.5 && mb.x > mb.y && mb.y > mb.z);
    assert_eq!(specular_ao_lagarde(0.5, 1.0, 0.2), 1.0);
    assert!(specular_ao_lagarde(0.9, 0.45, 0.12) > specular_ao_lagarde(0.9, 0.45, 0.75));

    // 4. End-to-end crack-free displace + undisplaced EdgeSegBvh + Schuiten 1-5 + OBB foil_sticker decal
    let tmp_dir = std::env::temp_dir().join("jolteon_phase3_worktree_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let decal_path = tmp_dir.join("caution_test.png");
    let mut sticker = vec![0u8; 32 * 32 * 4];
    for y in 4..28 {
        for x in 4..28 {
            let o = (y * 32 + x) * 4;
            sticker[o] = 220;
            sticker[o + 1] = 195;
            sticker[o + 2] = 45;
            sticker[o + 3] = 255;
        }
    }
    std::fs::write(&decal_path, encode_png_rgba(32, 32, &sticker)).expect("write temp sticker png");

    let mut sess = Session::new();
    sess.base_dir = Some(tmp_dir.clone());
    let script = r#"
        stage = studio_cyclorama(size=1.5, color=(0.12, 0.13, 0.15), rough=0.85)
        deck = box(0.06, 0.06, 0.02, z0=0)
          | displace("cast_stipple", mm=0.03, grain_mm=0.45, edge_mm=5.0)
          | mat("anodized", base=(0.03, 0.035, 0.045), metallic=0.15, rough=0.42, substrate="metal", bevel_mm=0.8, finish="cast_stipple", bump_mm=0.03, grain_mm=0.45, edge_wear=0.9, wear_mm=2.2, joint_grime=0.8, joint_mm=2.5, dust=0.45, scratches=0.75, scratch_mm=0.025)
        boss = box(0.024, 0.032, 0.008, z0=0.02)
          | mat("polymer_box", base=(0.025, 0.028, 0.032), metallic=0.0, rough=0.46, substrate="polymer", bevel_mm=0.6, edge_wear=0.85, wear_mm=1.8, joint_grime=0.7)
          | decal("caution_test", map="caution_test.png", preset="foil_sticker", at=(0.0, 0.0, 0.028), size=(0.018, 0.024, 0.004), normal=(0, 0, 1), up=(0, 1, 0), peel=0.55, crinkle=0.5, thickness_mm=0.09)
        area_light("key", power=8.0, size=(0.25, 0.25)) | aim(deck, az=-125, el=55, dist=0.32)
        env("product_dark_rim", ev=-1.0)
        camera(fov=24, fstop=5.6) | frame(deck, fill=0.78, az=-28, el=52) | focus_on(boss)
        render(engine="pt", res=(80, 80), spp=8, denoise="off", strict=false)
    "#;
    let res = sess.eval(script, false);
    assert!(res.ok && res.rendered, "{}", res.summary);

    let deck_oi = sess.vars["deck"][0];
    let deck_mid = sess.scene.objects[deck_oi].mesh_idx;
    let mesh = &sess.scene.meshes[deck_mid];
    assert!(mesh.indices.len() > 100);
    assert_eq!(sess.scene.mesh_convex_edges[deck_mid].len(), 12);

    let q = |p: Vec3| -> [i64; 3] {
        [
            (p.x as f64 * 1e6).round() as i64,
            (p.y as f64 * 1e6).round() as i64,
            (p.z as f64 * 1e6).round() as i64,
        ]
    };
    let mut edge_counts: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
    for &[i0, i1, i2] in &mesh.indices {
        let (k0, k1, k2) = (
            q(mesh.positions[i0 as usize]),
            q(mesh.positions[i1 as usize]),
            q(mesh.positions[i2 as usize]),
        );
        for (a, b) in [(k0, k1), (k1, k2), (k2, k0)] {
            let ek = if a <= b { (a, b) } else { (b, a) };
            *edge_counts.entry(ek).or_insert(0) += 1;
        }
    }
    assert_eq!(edge_counts.values().filter(|&&c| c != 2).count(), 0);

    let rgba_with_decal = sess.last_render.as_ref().expect("decal render").rgba8.clone();
    sess.scene.decals.clear();
    sess.last_render = None;
    let rgba_no_decal = sess.export_png();
    assert_ne!(rgba_with_decal, rgba_no_decal);
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_phase4_collimated_speckle_softbox_flags_and_dark_field_strict_oracle() {
    use jolteon_ir::{Light, SurfaceDetail, Vec3, PI};

    // 1. Coherent laser-speckle Rayleigh interference + Volume-Bragg eyebox angular cone
    let det = SurfaceDetail {
        collimated_axis: [0.0, -1.0, 0.0],
        eyebox_cos: (14.0_f32 * PI / 180.0).cos(),
        laser_speckle: 1.0,
        speckle_scale: 3800.0,
        ..SurfaceDetail::default()
    };
    assert!(det.is_collimated());
    assert_eq!(det.eval_laser_speckle_gain(Vec3::ZERO, Vec3::Z), 0.0);

    let wo_on = Vec3::new(0.0, -1.0, 0.0);
    let mut sum = 0.0f64;
    let mut min_g = f32::INFINITY;
    let mut max_g = 0.0f32;
    let n_pts = 64usize;
    for iz in 0..n_pts {
        for ix in 0..n_pts {
            let p = Vec3::new(ix as f32 * 0.00011, 0.0, iz as f32 * 0.00011);
            let g = det.eval_laser_speckle_gain(p, wo_on);
            sum += g as f64;
            min_g = min_g.min(g);
            max_g = max_g.max(g);
        }
    }
    let mean_g = sum / (n_pts * n_pts) as f64;
    assert!(
        min_g < 0.06 && max_g > 2.2 && (0.85..=1.18).contains(&mean_g),
        "coherent speckle must have dark destructive voids, bright sparkles, and unit mean: min={min_g:.3}, max={max_g:.3}, mean={mean_g:.3}"
    );

    // 2. Feathered + grid-shaped softbox exact flux conservation
    let mut sb = Light::area_rect("key", Vec3::Z, Vec3::ZERO, 0.3, 0.3, Vec3::ONE, 10.0);
    sb.feather = 0.65;
    let spread_rad = 65.0_f32 * PI / 180.0;
    assert!(sb.eval_rect_shaping(spread_rad, 0.995, 0.995, 1.0) < 0.01);
    let mut spatial_acc = 0.0f64;
    let n_uv = 100usize;
    for iv in 0..n_uv {
        let v = -1.0 + 2.0 * (iv as f32 + 0.5) / n_uv as f32;
        for iu in 0..n_uv {
            let u = -1.0 + 2.0 * (iu as f32 + 0.5) / n_uv as f32;
            spatial_acc += sb.eval_rect_shaping(PI, u, v, 1.0) as f64;
        }
    }
    let spatial_mean = spatial_acc / (n_uv * n_uv) as f64;
    assert!(
        (spatial_mean - 1.0).abs() < 0.01,
        "softbox feather must conserve 100% spatial flux: mean={spatial_mean:.4}"
    );

    let mut hemi_acc = 0.0f64;
    let n_mu = 500usize;
    for i in 0..n_mu {
        let mu = (i as f32 + 0.5) / n_mu as f32;
        // Hemispherical cosine-weighted average: \int_0^1 S(mu) * 2 * mu dmu == 1
        hemi_acc += (Light::eval_spread_shaping(spread_rad, mu) * 2.0 * mu) as f64;
    }
    let hemi_mean = hemi_acc / n_mu as f64;
    assert!(
        (hemi_mean - 1.0).abs() < 0.01,
        "softbox spread grid must conserve 100% hemispherical flux: mean={hemi_mean:.4}"
    );

    // 3. End-to-end unified dark-field strict=true render (on-axis eyebox vs off-axis top view, zero scale hack!)
    let mut sess = Session::new();
    let base_script = r#"
        housing = box(0.055, 0.075, 0.032, z0=0)
          | mat("anodized_gunmetal", base=(0.014, 0.016, 0.020), metallic=0.25, rough=0.40, bevel_mm=0.22)
        reticle = box(0.018, 0.0004, 0.012, at=(0.0, -0.042, 0.018))
          | mat("holo_ret", base=(1.0, 0.18, 0.04), emission=18.0, emission_color=(1.0, 0.16, 0.03), collimated=(0, -1, 0), eyebox_deg=14, speckle=0.90, speckle_mm=0.28)
        flag_card("neg_left", size=(0.30, 0.30)) | aim(housing, az=-92, el=18, dist=0.09)
        area_light("key", power=8.5, size=(0.24, 0.24), feather=0.65, spread=70) | aim(housing, az=-125, el=52, dist=0.30)
        area_light("rim", power=6.0, size=(0.16, 0.28), feather=0.55, spread=75) | aim(housing, az=125, el=36, dist=0.30)
        env("product_dark_rim", ev=-2.5, bg_ev=-20.0)
        camera(fov=26) | frame(housing, fill=0.72, az=0, el=3)
        render(engine="pt", res=(56, 56), spp=24, tone="agx_punchy", bloom=0.12, denoise="atrous", dark_field=true, strict=true)
    "#;
    let r_on = sess.eval(base_script, true);
    assert!(r_on.ok && r_on.rendered, "on-axis dark_field strict render failed:\n{}", r_on.summary);
    let rgba_on = &sess.last_render.as_ref().expect("on-axis output").rgba8;
    // Void corner has zero TPDF noise floor (only at most 1-2 LSB of 6-mip red bloom tail on a 56x56 frame)
    assert!(rgba_on[0] <= 2 && rgba_on[2] == 0, "void corner unexpected noise: {:?}", &rgba_on[0..3]);
    // Center reticle region must show bright AgX red-orange hologram emission
    let has_red_reticle = rgba_on
        .chunks_exact(4)
        .any(|px| px[0] > 180 && px[0] > px[1].saturating_add(25) && px[0] > px[2].saturating_add(45));
    assert!(has_red_reticle, "on-axis view must reconstruct bright red collimated reticle");

    // Off-axis top view using the EXACT SAME reticle (no scale hack!) must hide reticle and pass strict=true
    let r_top = sess.eval(
        r#"
        camera(fov=22) | frame(housing, fill=0.74, az=0, el=86)
        render(engine="pt", res=(56, 56), spp=24, tone="agx_punchy", bloom=0.06, denoise="atrous", dark_field=true, strict=true)
        "#,
        true,
    );
    assert!(r_top.ok && r_top.rendered, "off-axis top dark_field strict render failed:\n{}", r_top.summary);
    let rgba_top = &sess.last_render.as_ref().expect("top output").rgba8;
    assert_eq!(&rgba_top[0..3], &[0, 0, 0], "unbloomed dark-field void corner must remain exact #000000");
    let has_red_leak = rgba_top.chunks_exact(4).any(|px| px[0] > 160 && px[0] > px[1].saturating_mul(3));
    assert!(!has_red_leak, "off-axis top view must not leak collimated reticle outside eyebox");

    // Genuine underexposure (-10 EV) must STILL fail EXP_OK even when dark_field=true
    let r_under = sess.eval(
        r#"
        render(engine="pt", res=(64, 64), spp=16, ev=-10.0, dark_field=true, strict=true)
        "#,
        true,
    );
    assert!(
        !r_under.ok && r_under.summary.contains("EXP_OK"),
        "dark_field=true must still reject underexposed foreground: {}",
        r_under.summary
    );

    // Phase 5: Directional wear_bias=(x,y,z) parses and sets SurfaceDetail::wear_bias cleanly
    let r_bias = sess.eval(
        r#"
        housing | mat("biased", base=(0.01, 0.012, 0.015), metallic=0.3, rough=0.4, edge_wear=0.9, wear_bias=(0.25, -0.75, 0.65))
        "#,
        false,
    );
    assert!(r_bias.ok, "wear_bias DSL should parse cleanly: {}", r_bias.summary);
    let biased_mat = sess.scene.materials.iter().find(|m| m.name == "biased").expect("biased mat");
    assert!((biased_mat.detail.wear_bias[0] - 0.25).abs() < 1e-5);
    assert!((biased_mat.detail.wear_bias[1] + 0.75).abs() < 1e-5);
    assert!((biased_mat.detail.wear_bias[2] - 0.65).abs() < 1e-5);
}

#[test]
fn focus_sets_and_clears_the_question_focus() {
    let mut sess = Session::new();
    let ok = |sess: &mut Session, code: &str| {
        let r = sess.eval(code, false);
        assert!(r.ok, "{code}: {}", r.summary);
    };
    ok(&mut sess, r#"focus(parts="base, pin", tags="top", lineage=(3, 7), context_spp=2, dilate=0)"#);
    let f = sess.scene.focus.clone().expect("focus set");
    assert_eq!(f.parts, vec!["base".to_string(), "pin".to_string()]);
    assert_eq!(f.tags, vec!["top".to_string()]);
    assert_eq!(f.lineages, vec![3, 7]);
    assert_eq!((f.context_spp, f.dilate), (2, 0));

    ok(&mut sess, r#"focus(parts="pin")"#);
    let f = sess.scene.focus.clone().expect("focus set");
    assert_eq!((f.context_spp, f.dilate), (4, 1), "defaults");

    ok(&mut sess, "focus(off)");
    assert!(sess.scene.focus.is_none());

    assert!(!sess.eval("focus(context_spp=2)", false).ok, "a focus needs a selector");
    ok(&mut sess, r#"render(engine="pt", spp=8, adaptive=0)"#);
    assert_eq!(sess.config.adaptive_threshold, 0.0);
}

#[test]
fn png_routes_stream_only_pt_frames_that_bands_can_render() {
    use jolteon_cpu::encode::decode_png_rgba;
    let pixels = |png: &[u8]| decode_png_rgba(png).expect("PNG decodes").2;
    let dir = std::env::temp_dir().join(format!("jolteon-dsl-stream-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let base = r#"
        ball = sphere(0.5, z0=0.5) | mat("ball", base=(0.8, 0.2, 0.1), rough=0.3)
        env("studio_soft")
        camera(pos=(0, -4, 1.2), target=(0, 0, 0.5))
    "#;
    // 2048x1025 is over 2 MP.
    let bands = r#"render(engine="pt", res=(2048, 1025), spp=2, denoise="off", bloom=0, strict=false)"#;
    // `eval --out` takes `eval_to_png_auto`; the MCP `export` tool probes, then calls `export_png_to_path`.
    let write = |tool: &str, script: &str, out: &std::path::Path| -> Session {
        let mut session = Session::new();
        match tool {
            "eval" => {
                let res = session.eval_to_png_auto(script, false, out).expect("eval_to_png_auto succeeds");
                assert!(res.rendered, "{}", res.summary);
            }
            _ => {
                let probed = session.eval_probe(script, false);
                assert!(!probed.rendered && probed.ok, "{}", probed.summary);
                assert!(session.last_render.is_none());
                session.export_png_to_path(out).expect("export_png_to_path succeeds");
            }
        }
        session
    };
    for tool in ["eval", "export"] {
        // A frame in bands leaves no whole-frame render behind; a held one does.
        for (i, (lines, streams)) in [
            (bands, true),
            (r#"render(engine="pt", res=(2048, 1025), spp=2, denoise="fast", bloom=0, strict=false)"#, false),
            (r#"render(engine="pt", res=(2048, 1025), spp=2, denoise="off", auto_ev=true, strict=false)"#, false),
            (r#"render(engine="pt", res=(2048, 1025), spp=2, denoise="off", strict=false)"#, false),
        ]
        .into_iter()
        .enumerate()
        {
            let script = format!("{base}\n{lines}");
            let out = dir.join(format!("{tool}-{i}.png"));
            let mut session = write(tool, &script, &out);
            assert_eq!(session.last_render.is_none(), streams, "{tool}: {lines}");
            if streams {
                let file = pixels(&std::fs::read(&out).unwrap());
                assert!(file == pixels(&session.export_png()), "{tool}: the bands did not draw the whole-frame picture");
            }
        }
        // The bands draw every pixel at full spp, so a focused frame is held: its file is the focused picture.
        let focused = format!("{base}\nfocus(parts=\"ball\", context_spp=1)\n{bands}");
        let out = dir.join(format!("{tool}-focus.png"));
        let session = write(tool, &focused, &out);
        assert!(session.last_render.is_some(), "{tool}: a focused frame streamed");
        let plain = dir.join(format!("{tool}-plain.png"));
        write(tool, &format!("{base}\n{bands}"), &plain);
        let file = pixels(&std::fs::read(&out).unwrap());
        assert!(file != pixels(&std::fs::read(&plain).unwrap()), "{tool}: the focused export is the unfocused picture");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An argument a call does not read, or reads as another kind than it holds, fails the script with its line
/// and the argument named, and nothing renders. Before, it was dropped without a word and the default stood
/// (#3): `eng="pt"` rendered in `fast`, `spp=abc` at 16 samples and `seed=abc` at another seed, each with
/// exit 0. The same lines well-formed render.
#[test]
fn test_an_argument_a_call_does_not_read_fails_the_line() {
    let mut s = Session::new();
    let scene = r#"
        floor = plane(10) | mat("floor", base=(0.6, 0.6, 0.6), rough=0.5)
        ball = sphere(0.5, z0=0.5) | mat("ball", base=(0.8, 0.2, 0.1), rough=0.3)
        env("studio_soft")
    "#;
    for (line, named) in [
        (r#"render(eng="pt", res=(64, 64), spp=1, strict=false)"#, "does not read 'eng=\"pt\"'"),
        (r#"render(engine="pt", res=(64, 64), spp=abc, strict=false)"#, "'spp=abc' is not a number"),
        (r#"render(engine="pt", res=(64, 64), spp=1, seed=abc, strict=false)"#, "'seed=abc' is not a number"),
        (r#"render(engine="pt", res=(64, 64), 64=spp=1=64, strict=false)"#, "does not read '64=spp=1=64'"),
        (r#"render(engine="ptt", res=(64, 64), spp=1, strict=false)"#, "engine='ptt' is none of pt, realtime and fast"),
        (r#"render(engine="pt", res=(64), spp=1, strict=false)"#, "'res=(64)' is not a pair of numbers"),
        (r#"render(engine="pt", res=(64, 64), spp=1, tone="agxx", strict=false)"#, "tone='agxx' is not a tone mapper"),
        (r#"render(engine="pt", res=(64, 64), spp=1, denoise="on", strict=false)"#, "denoise='on' is none of the engine's denoisers (off, none, fast, 3x3, atrous, 5x5)"),
        (r#"env("soft_studio")"#, "is no preset the engine has"),
        (r#"ball | place(0, 1, 0, 5)"#, "does not read a 4th argument, '5'"),
        (r#"sphere(0.5, 0.6)"#, "does not read a 2nd argument, '0.6'"),
        (r#"sphere("hero", "big")"#, "'\"big\"' is not a number"),
        (r#"render(notham, engine="pt", res=(64, 64), spp=1, strict=false)"#, "'notham' is not a camera the script made"),
        (r#"camera(focus=(1, 2, 3))"#, "'focus=(1, 2, 3)' is neither a distance nor a thing's name"),
    ] {
        let out = s.eval(&format!("{scene}{line}\n"), false);
        assert!(!out.ok && !out.rendered, "{line} went through:\n{}", out.summary);
        assert!(out.summary.contains("line 5: "), "{line}: {}", out.summary);
        assert!(out.summary.contains(named), "{line}: {}", out.summary);
    }
    // The same arguments well-formed render: in `pt` at one sample, whatever the strict audit says of the scene.
    let out = s.eval(&format!("{scene}render(engine=\"pt\", res=(64, 64), spp=1, seed=42, strict=false)\n"), false);
    assert!(out.rendered, "{}", out.summary);
    assert!(out.summary.contains(":pt 1spp"), "{}", out.summary);
}

/// The lines the studio's frame scripts are written with pass: a set made not the hero, point lights with
/// their keys, a sphere placed and given a material with its emission, a fill aimed with `target=`, a sky
/// with its exposure, a sun, the render line and the camera as the score writes them.
#[test]
fn test_the_studio_frame_lines_pass() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        set = studio_cyclorama(size=20, color=(0.14, 0.15, 0.17), rough=0.85)
        set | hero(false)
        lamp = point_light("lamp", pos=(1.55, 3.8, 1.75), power=150, temp=2200, radius=0.14)
        lamp_far = point_light("lamp_far", pos=(3.4, 12.0, 1.75), power=70, temp=2200, radius=0.14)
        glass_a = sphere(0.13) | place(x=1.55, y=3.8, z=1.75) | mat("lamp_glass_a", base=(1.0, 0.85, 0.6), emission=8, emission_color=(1.0, 0.74, 0.45), rough=0.3) | hero(false)
        fill = area_light("fill", size=(4, 2), ev=0.5, feather=0.7, spread=80, temp=8000, pos=(0, -3.0, 2.5)) | aim(target=(0.3, 2.8, 0.6))
        sun = sun_light("sun", az=300, el=14, lux=14000, temp=3300, angle=1.2)
        env("studio_soft", ev=-6.0, rot=120, bg_ev=2.2)
        woman = sphere(0.3, z0=0.3)
        woman | hero(true)
        render(engine="pt", res=(64, 64), spp=1, tone="agx", denoise="off", seed=42, strict=false)
        camera(lens=28, fstop=2.8, focus=3.0, pos=(0.0, 0.15, 0.6), target=(0.3, 30.0, 3.0))
        "#,
        false,
    );
    assert!(out.rendered, "{}", out.summary);
}

/// The lines of `spec_text()` pass as it writes them, so that a script written from the spec is not
/// refused: every key it lists for a call is read by it, save the maps and the decal's anchor, which need
/// a file. `aim(target=(x, y, z))` is read and stands as nothing, as before.
#[test]
fn test_the_spec_lines_pass() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        b = box(1, 2, 3, z0=0) | mat("source", base=(0.5, 0.5, 0.5))
        s = sphere(0.5, z0=0.5)
        c = cyl(0.5, 1, z0=0)
        t = torus(1, 0.3, z0=0)
        p = plane(2)
        stage = studio_cyclorama(size=20, color=(0.14, 0.15, 0.17), rough=0.85)
        f = flag_card("neg", size=(0.4, 0.4))
        t | mat("steel", from="source", base=(0.7, 0.74, 0.8), metallic=0.95, rough=0.22, aniso=0.5, ior=1.5, trans=0, dispersion=0, bevel_mm=0, finish="cast_stipple", bump_mm=0, grain_mm=0, smudge=0, edge_wear=0, wear_mm=0, wear_bias=(0, 0, 1), substrate="auto", cavity=0, joint_grime=0, joint_mm=0, dust=0, dust_color=(1, 1, 1), scratches=0, scratch_mm=0, collimated=(0, 1, 0), eyebox_deg=0, speckle=0, speckle_mm=0, coat=0, coat_rough=0, fuzz=0, irid=0, emission=0)
        t | mat("m", shader="base=base*0.5; rough=0.3")
        t | place(x=0, y=0, z=0) | ground(z=0) | move(0, 1, 0) | rot(0, 0, 90) | scale(2) | shadow_catcher(false) | hero(false) | camera_visible(true)
        env("sky", ev=0, rot=0, bg_blur=0, bg_ev=0, sun_el=42, sun_az=35)
        env("studio_soft", ev=0, rot=0, bg_blur=0, bg_ev=0, sun_el=42, sun_az=35)
        env("solid", color=(0.1, 0.1, 0.1))
        key = area_light("key", size=(2.5, 1.5), ev=4.2, feather=0.6, spread=75, temp=5600, pos=(0, 0, 3)) | aim(t, az=38, el=42, dist=5)
        power = area_light("power", size=(2.5, 1.5), power=100)
        lumens = area_light("lumens", size=(2.5, 1.5), lumens=800)
        candela = area_light("cd", size=(2.5, 1.5), cd=100)
        sun = sun_light("sun", az=35, el=42, power=5.0, temp=5800, angle=0.53)
        sun_lux = sun_light("sun_lux", az=35, el=42, lux=1000)
        fill = point_light("fill", pos=(0, 0, 2), power=100, temp=6500, radius=0.1)
        fill_lm = point_light("fill_lm", pos=(0, 0, 2), lumens=800)
        fill_cd = point_light("fill_cd", pos=(0, 0, 2), cd=100)
        incident("m", pos=(0, 0, 1), normal=(0, 0, 1), strata=64)
        incident("n", t, facing="camera", bounce=true)
        focus(parts="a,b", tags="top,side", lineage=(3, 7), context_spp=4, dilate=1)
        focus(off)
        camera(fov=45, lens=50, fstop=2, focus=3, shift=(0, 0), pos=(0, -4, 1), target=(0, 0, 0)) | frame(t, fill=0.72, az=32, el=22)
        camera() | focus_on(t)
        render(engine="pt", res=(64, 64), spp=1, csm=3, fxaa=true, rt_scale=1.0, sharpen=0.35, tone="agx", denoise="off", ev=0, auto_ev=false, bloom=0.0, lens_dirt=0, dispersion=0, ssr=true, ssilvb=true, transparent=false, dark_field=false, crop=false, include_hulls=false, lod=0, seed=42, adaptive=0.02, strict=false)
        "#,
        false,
    );
    assert!(out.rendered, "{}", out.summary);
}

/// Five lines of the engine's own, each dropped without a word on the pin and refused at the first cut of
/// this change, pass as their authors wrote them: `bench/verify_gate.py`'s source named before its size and
/// its `place(0, 0, 0.55)`, `autoresearch/generate_dataset.py`'s `fuzz_color=`, and the research note's
/// `camera(focus=hero)` and `render(cam, ...)`.
#[test]
fn test_the_engines_own_lines_pass_as_written() {
    let mut s = Session::new();
    let out = s.eval(
        r#"
        stage = studio_cyclorama("stage", size=18)
        orb = sphere("hero", r=0.55) | place(0, 0, 0.55) | mat("brushed_steel")
        rig = env("studio_soft") + area_light("key", pos=(2.5, -2.5, 3.0), target=(0,0,0.55), size=(2,1.5), power=240)
        cam = camera(fov=40) | frame("hero", fill=0.65, az=32, el=22)
        render(cam, engine="pt", res=(64, 64), spp=1, strict=false)
        "#,
        false,
    );
    assert!(out.rendered, "{}", out.summary);
    assert!(s.scene.objects.iter().any(|o| o.name == "stage"), "the cyclorama is named stage");
    let hero = s.scene.find_object("hero").expect("the orb is named hero, as the line names it");
    assert!(s.vars.contains_key("orb"), "the orb is bound to its variable");
    let b = s.scene.object_bounds(hero);
    assert!((b.extent().z - 1.1).abs() < 1e-4, "r=0.55 makes a sphere 1.1 m high, got {}", b.extent().z);
    assert!(b.center().x.abs() < 1e-5 && b.center().y.abs() < 1e-5, "place(0, 0, 0.55) centres the orb at x=0, y=0: {:?}", b.center());
    assert!((b.min.z - 0.55).abs() < 1e-4, "and sets its bottom at z=0.55, got {}", b.min.z);

    let mut s = Session::new();
    let out = s.eval(
        r#"
        velvet_box = box(0.65, 0.65, 0.65, z0=0.0)
          | move(-0.15, -0.95, 0.0)
          | rot(0, 0, 25)
          | mat("velvet", base=(0.14, 0.24, 0.56), rough=0.82, fuzz=0.75, fuzz_color=(0.65, 0.75, 1.0))
        env("studio_3point", ev=0.0, rot=25)
        render(engine="pt", res=(64, 64), spp=1, strict=false)
        "#,
        false,
    );
    assert!(out.rendered, "{}", out.summary);
    let mat = &s.scene.materials[s.scene.objects[0].material_override.expect("the box's material") as usize];
    assert_eq!(mat.pbr.fuzz_weight, 0.75);
    assert_eq!(mat.pbr.fuzz_color, [0.65, 0.75, 1.0], "the fuzz takes the colour the line gives it, not the preset's");

    let mut s = Session::new();
    let out = s.eval(
        r#"
        hero = sphere(0.5, z0=0.5) | mat("hero", base=(0.8, 0.2, 0.1), rough=0.3)
        hero | hero(true)
        stage = studio_cyclorama(size=20, color=(0.14,0.15,0.17), rough=0.85)
        rig = env("studio_soft", ev=0.0, rot=35)
            + area_light("key", size=(2.5,1.5), ev=4.2, temp=5600) | aim(hero, az=38, el=42, dist=5)
            + area_light("rim", size=(1.0,3.0), ev=3.5, temp=7500) | aim(hero, az=-140, el=25, dist=4.5)
        cam = camera(fov=45, fstop=4.0, focus=hero) | frame(hero, fill=0.72, az=32, el=22)
        other = camera(fov=90)
        render(cam, engine="pt", res=(64, 64), spp=1, tone="agx", strict=false)
        "#,
        false,
    );
    assert!(out.rendered && out.summary.contains(":pt 1spp"), "{}", out.summary);
    assert!((s.scene.camera.fov_y_deg - 45.0).abs() < 0.2, "the render takes cam's camera, not the one made after it: fov {}", s.scene.camera.fov_y_deg);
    let (_, _, fwd) = s.scene.camera.basis();
    let want = (s.scene.hero_bounds(false, 0).center() - s.scene.camera.pos).dot(fwd);
    assert!((s.scene.camera.focus_distance - want).abs() < 1e-3, "focused on the hero from where `frame` set the camera: {} against {want}", s.scene.camera.focus_distance);
}

/// `aim` with a point on a light does not aim at the point: the light stands round the hero's centre as it
/// did on the pin, where ten of the studio's eleven scripts wrote their fills so, and the summary says so
/// once a script, with the light's place and whether its `pos=` is left. A distance in `focus=` still sets
/// the camera's focus.
#[test]
fn test_aim_at_a_point_on_a_light_says_so_once_and_moves_no_light() {
    let script = |aim: &str| {
        format!(
            r#"
        hero = sphere(0.3, z0=0.3)
        hero | hero(true)
        fill = area_light("fill", size=(4, 2), ev=0.5, pos=(0, -3.5, 2.5)) | {aim}
        rim = area_light("rim", size=(6, 3), ev=3.0, pos=(1.5, 14, 7.0)) | {aim}
        bare = area_light("bare", size=(1, 1), ev=1.0) | {aim}
        env("studio_soft")
        render(engine="pt", res=(64, 64), spp=1, denoise="off", strict=false)
        "#
        )
    };
    let mut aimed = Session::new();
    let with = aimed.eval(&script("aim(target=(0.3, 2.8, 0.6))"), false);
    assert!(with.rendered, "{}", with.summary);
    assert!(
        with.summary.contains("line 4: aim(target=(0.3, 2.8, 0.6)): a point is not aimed at; the light stands 4.0 m from the hero's centre at 38/42 degrees, its pos= left"),
        "{}",
        with.summary
    );
    assert_eq!(with.summary.matches("a point is not aimed at").count(), 1, "said once a script: {}", with.summary);
    let mut plain = Session::new();
    let without = plain.eval(&script("aim()"), false);
    assert!(without.rendered, "{}", without.summary);
    assert!(!without.summary.contains("a point is not aimed at"), "{}", without.summary);
    for (a, b) in aimed.scene.lights.iter().zip(plain.scene.lights.iter()) {
        assert_eq!(a.pos, b.pos, "a light aimed at a point stands where one aimed at nothing does");
        assert_eq!(a.dir, b.dir);
    }
    // A light whose call gave no `pos=` has none to leave, and the note does not say it has.
    let mut bare = Session::new();
    let out = bare.eval(
        r#"
        hero = sphere(0.3, z0=0.3)
        hero | hero(true)
        bare = area_light("bare", size=(1, 1), ev=1.0) | aim((1, 2, 3))
        env("studio_soft")
        render(engine="pt", res=(64, 64), spp=1, denoise="off", strict=false)
        "#,
        false,
    );
    assert!(out.rendered, "{}", out.summary);
    assert!(out.summary.contains("line 4: aim((1, 2, 3)): a point is not aimed at; the light stands 4.0 m from the hero's centre at 38/42 degrees\n"), "{}", out.summary);
}
