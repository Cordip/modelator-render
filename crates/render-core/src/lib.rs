//! Pure Rust CPU renderer core for 3MF assemblies and triangle meshes.
//!
//! This crate intentionally has no Python/PyO3 dependencies so it can be tested,
//! benchmarked, and reused directly from Rust (`cargo test`).

mod bvh;
pub mod camera;
mod font;
mod grid;
pub mod math;
pub mod mesh;
mod meshlet;
mod png_stream;
pub mod rasterizer;
mod simd_rast;
pub mod threemf;
mod tile_rast;

#[cfg(test)]
mod tests {
    use crate::mesh::Scene;
    use crate::rasterizer::{render_blueprint_sheet, render_scene_views, AaMode, RenderOptions};
    use crate::threemf::{export_3mf_bytes, parse_3mf_bytes};

    fn make_unit_cube() -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
            [10.0, 0.0, 10.0],
            [10.0, 10.0, 10.0],
            [0.0, 10.0, 10.0],
        ];
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        (verts, tris)
    }

    #[test]
    fn cube_renders_views_and_blueprint_without_z_fighting() {
        let (verts, tris) = make_unit_cube();
        let scene = Scene::from_owned_mesh(verts, tris, 0, Some("cube".into())).unwrap();
        assert_eq!(scene.vertex_count(), 8);
        assert_eq!(scene.triangle_count(), 12);

        let report = scene.detect_z_fighting(0.15, 12.0, false).unwrap();
        assert_eq!(report.conflict_pairs, 0);

        let opts = RenderOptions {
            width: 128,
            height: 128,
            aa_mode: AaMode::Rgss4,
            show_grid: true,
            ..RenderOptions::default()
        };
        let views = vec!["front".to_string(), "right".to_string(), "top".to_string()];
        let rendered = render_scene_views(&scene, &views, &opts).unwrap();
        assert_eq!(rendered.len(), 3);
        for (_, png) in &rendered {
            assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        }

        let panel_views = [
            "front".to_string(),
            "right".to_string(),
            "top".to_string(),
            "iso".to_string(),
        ];
        let sheet = render_blueprint_sheet(&scene, &panel_views, &opts, true).unwrap();
        assert!(sheet.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn threemf_roundtrip_preserves_geometry() {
        let (verts, tris) = make_unit_cube();
        let scene = Scene::from_owned_mesh(verts, tris, 0, Some("cube".into())).unwrap();
        let bytes = export_3mf_bytes(&scene, true).unwrap();
        let reloaded = parse_3mf_bytes(&bytes).unwrap();
        assert_eq!(reloaded.vertex_count(), scene.vertex_count());
        assert_eq!(reloaded.triangle_count(), scene.triangle_count());
    }

    #[test]
    fn push_transformed_part_is_atomic_on_error() {
        let (verts, tris) = make_unit_cube();
        let mut scene = Scene::from_owned_mesh(verts, tris, 0, Some("cube".into())).unwrap();
        let orig_v = scene.vertex_count();
        let orig_t = scene.triangle_count();
        let orig_p = scene.part_count();
        let orig_min = scene.aabb.min;
        let orig_max = scene.aabb.max;

        // Second triangle references out-of-range vertex index 99 -> must roll back both verts and tris.
        let bad_v = vec![[20.0, 0.0, 0.0], [21.0, 0.0, 0.0], [20.0, 1.0, 0.0]];
        let bad_t = vec![[0, 1, 2], [0, 1, 99]];
        assert!(scene.push_indexed_part(&bad_v, &bad_t, 1, None).is_err());

        assert_eq!(scene.vertex_count(), orig_v);
        assert_eq!(scene.triangle_count(), orig_t);
        assert_eq!(scene.part_count(), orig_p);
        assert_eq!(scene.aabb.min, orig_min);
        assert_eq!(scene.aabb.max, orig_max);
        assert!(scene.validate_structure().is_ok());

        // Subsequent valid part still appends cleanly.
        let good_t = vec![[0, 1, 2]];
        assert!(scene.push_indexed_part(&bad_v, &good_t, 1, Some("ok".into())).is_ok());
        assert_eq!(scene.part_count(), 2);
        assert_eq!(scene.triangle_count(), orig_t + 1);
    }

    #[test]
    fn threemf_parse_limits_reject_oversized_xml_and_raw_unused_geometry() {
        use crate::threemf::{parse_3mf_bytes_with_limits, ParseLimits};

        let (verts, tris) = make_unit_cube();
        let scene = Scene::from_owned_mesh(verts, tris, 0, Some("cube".into())).unwrap();
        let bytes = export_3mf_bytes(&scene, true).unwrap();

        // Tight XML decompressed byte limit rejects cleanly.
        let tiny_xml = ParseLimits {
            max_model_xml_bytes: 128,
            ..ParseLimits::default()
        };
        assert!(parse_3mf_bytes_with_limits(&bytes, tiny_xml).is_err());

        // Tight raw vertex budget rejects before accepting full mesh.
        let tiny_verts = ParseLimits {
            max_raw_vertices: 4,
            ..ParseLimits::default()
        };
        assert!(parse_3mf_bytes_with_limits(&bytes, tiny_verts).is_err());

        // Tight name budget rejects repeated name cloning.
        let tiny_names = ParseLimits {
            max_name_bytes_total: 2,
            ..ParseLimits::default()
        };
        assert!(parse_3mf_bytes_with_limits(&bytes, tiny_names).is_err());

        // Exact boundary passes.
        let exact = ParseLimits {
            max_raw_vertices: 8,
            max_raw_triangles: 12,
            max_total_vertices: 8,
            max_total_triangles: 12,
            ..ParseLimits::default()
        };
        assert!(parse_3mf_bytes_with_limits(&bytes, exact).is_ok());
    }

    #[test]
    fn bvh4_and_raster_backends_both_render_valid_cube_and_guard_band() {
        use crate::camera::{CameraSpec, ProjectionMode};
        use crate::math::Vec3;
        use crate::rasterizer::{render_single_camera, RenderBackend};

        let (verts, tris) = make_unit_cube();
        let scene = Scene::from_owned_mesh(verts, tris, 0, Some("cube".into())).unwrap();
        let cam = CameraSpec::Orbit {
            azimuth_deg: 35.0,
            elevation_deg: 25.0,
            target: None,
            distance: None,
            up: None,
            projection: ProjectionMode::Perspective,
            fov_deg: 45.0,
            zoom: 1.0,
            near: 0.0,
        };
        for aa in [AaMode::None, AaMode::Rgss4, AaMode::Grid4x4] {
            let opts_r = RenderOptions {
                width: 96,
                height: 96,
                aa_mode: aa,
                backend: RenderBackend::Raster,
                ..RenderOptions::default()
            };
            let opts_b = RenderOptions {
                backend: RenderBackend::Bvh4,
                ..opts_r.clone()
            };
            let png_r = render_single_camera(&scene, &cam, &opts_r).unwrap();
            let png_b = render_single_camera(&scene, &cam, &opts_b).unwrap();
            assert!(png_r.starts_with(b"\x89PNG\r\n\x1a\n"));
            assert!(png_b.starts_with(b"\x89PNG\r\n\x1a\n"));
        }

        // Guard-band clipping stress test: huge triangle zoomed 500x beyond +/-16384 px.
        let zoom_cam = CameraSpec::LookAt {
            position: Vec3::new(5.0, -0.05, 5.0),
            target: Some(Vec3::new(5.0, 5.0, 5.0)),
            up: Vec3::new(0.0, 0.0, 1.0),
            projection: ProjectionMode::Orthographic,
            fov_deg: 45.0,
            ortho_half_extent: Some(0.001),
            near: 0.0,
        };
        let opts_zoom = RenderOptions {
            width: 64,
            height: 64,
            aa_mode: AaMode::Rgss4,
            backend: RenderBackend::Raster,
            ..RenderOptions::default()
        };
        let png_zoom = render_single_camera(&scene, &zoom_cam, &opts_zoom).unwrap();
        assert!(png_zoom.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn simd_rast_primitives_handle_extremes_and_depth_tiebreak() {
        use crate::simd_rast::{F32x4, I32x4};

        // A1: IEEE `a < b ? a : b` and `a > b ? a : b` across NaN, +/-0.0, +/-inf.
        let a_vals = [-0.0f32, 0.0, f32::NAN, f32::INFINITY];
        let b_vals = [0.0f32, -0.0, 1.0, f32::NEG_INFINITY];
        let va = F32x4::from_array(a_vals);
        let vb = F32x4::from_array(b_vals);
        let mn = va.min(vb).to_array();
        let mx = va.max(vb).to_array();
        for i in 0..4 {
            let exp_min = if a_vals[i] < b_vals[i] { a_vals[i] } else { b_vals[i] };
            let exp_max = if a_vals[i] > b_vals[i] { a_vals[i] } else { b_vals[i] };
            assert_eq!(mn[i].to_bits(), exp_min.to_bits(), "min lane {i}");
            assert_eq!(mx[i].to_bits(), exp_max.to_bits(), "max lane {i}");
        }

        // I32x4 extremes via all_nonneg3.
        let ia = I32x4::from_array([i32::MIN, -1, 0, i32::MAX]);
        let iz = I32x4::splat(0);
        assert_eq!(I32x4::all_nonneg3(ia, iz, iz).movemask(), 0b1100);

        // S2: depth_wins_u32 strictly breaks equal-Z ties by lower vis_id.
        let new_z = F32x4::from_array([1.0, 2.0, 2.0, 2.0]);
        let old_z = F32x4::from_array([2.0, 2.0, 2.0, 1.0]);
        let old_vis = [10u32, 10, 5, 10];
        let wins = F32x4::depth_wins_u32(new_z, old_z, 7, &old_vis);
        // Lane 0: 1.0 < 2.0 -> win
        // Lane 1: 2.0 == 2.0 && 7 < 10 -> win
        // Lane 2: 2.0 == 2.0 && 7 < 5 (false) -> lose
        // Lane 3: 2.0 > 1.0 -> lose
        assert_eq!(wins.movemask(), 0b0011);
    }

    #[test]
    fn tile_rast_r1_guard_band_nearly_horizontal_no_overflow() {
        use crate::tile_rast::{TileStateRgss4, TriSetup};

        let setup = TriSetup::build(
            42,
            -15_000.0,
            -1_200.0,
            1.0,
            400.0,
            2_000.0,
            1.0,
            15_000.0,
            -1_200.0 + 1.0 / 64.0,
            1.0,
            800,
            800,
            true,
            false,
        )
        .expect("Guard-band nearly-horizontal triangle must build");

        // Verify band_x_span doesn't overflow i32 and covers the full [0, 799] viewport width!
        let (x_lo, x_hi) = setup
            .band_x_span(400, 415)
            .expect("R1: band_x_span returned None due to i32 overflow!");
        assert_eq!((x_lo, x_hi), (0, 799));

        // Rasterize an interior 16x16 tile at (400, 400) — must be 100% covered (256 * 4 samples)!
        let mut tile = TileStateRgss4::new();
        tile.reset(16);
        tile.rasterize_tri(&setup, 400, 400, 16, 16);
        let covered: usize = tile
            .vis
            .iter()
            .flat_map(|lane| lane.iter())
            .filter(|&&v| v == 42)
            .count();
        assert_eq!(
            covered,
            256 * 4,
            "R1: i32 overflow dropped samples in nearly-horizontal triangle!"
        );
    }

    #[test]
    fn tile_rast_r2_steep_depth_early_z_is_conservative() {
        use crate::tile_rast::{TileStateRgss4, TriSetup};

        // Steep triangle with Z ranging from 1.0 to 100.0 across a small screen footprint.
        let steep = TriSetup::build(
            1,
            10.2,
            10.2,
            10.0,
            26.8,
            10.7,
            100.0,
            10.7,
            26.8,
            1.0,
            64,
            64,
            true,
            false,
        )
        .expect("Steep triangle setup");

        let mut tile = TileStateRgss4::new();
        tile.reset(16);
        tile.rasterize_tri(&steep, 8, 8, 16, 16);

        // Verify z_min never exceeds any actually rasterized sample depth.
        for lane in &tile.z {
            for &z in lane {
                if z.is_finite() {
                    assert!(
                        steep.z_min <= z + 1e-4,
                        "R2: z_min ({}) exceeded covered sample depth ({})",
                        steep.z_min,
                        z
                    );
                }
            }
        }
    }

    #[test]
    fn tile_rast_s3_guard_band_clip_reverse_shared_edge_is_watertight() {
        use crate::tile_rast::guard_band_clip_2d;

        let a = [-3.518_437_2e13_f32, -1.759_218_6e13_f32, 1.0_f32];
        let b = [16.0_f32, 16.0_f32, 2.0_f32];
        let c = [16.0_f32, 1.099_511_6e12_f32, 1.5_f32];
        let d = [16.0_f32, -1.099_511_6e12_f32, 1.5_f32];

        let (n1, tris1) = guard_band_clip_2d(a, b, c, 128, 128);
        let (n2, tris2) = guard_band_clip_2d(b, a, d, 128, 128);
        assert!(n1 >= 1 && n2 >= 1);

        let verts1: Vec<[f32; 3]> = tris1[..n1]
            .iter()
            .flat_map(|&(p0, p1, p2)| [p0, p1, p2])
            .collect();
        let verts2: Vec<[f32; 3]> = tris2[..n2]
            .iter()
            .flat_map(|&(p0, p1, p2)| [p0, p1, p2])
            .collect();

        // Both clipped fan sets must share the exact same boundary intersection vertex bit-for-bit!
        let mut shared_boundary_hits = 0usize;
        for &v1 in &verts1 {
            if (v1[0] - b[0]).abs() < 1e-6 && (v1[1] - b[1]).abs() < 1e-6 {
                continue;
            }
            for &v2 in &verts2 {
                if v1[0].to_bits() == v2[0].to_bits()
                    && v1[1].to_bits() == v2[1].to_bits()
                    && v1[2].to_bits() == v2[2].to_bits()
                {
                    shared_boundary_hits += 1;
                }
            }
        }
        assert!(
            shared_boundary_hits >= 1,
            "S3: Reverse shared edge clipped to non-identical boundary vertices!"
        );
    }

    #[test]
    fn scene_m1_mutation_invalidates_accel_and_m2_rejects_bad_part_spans() {
        use crate::mesh::PartSpan;

        // Build > 4096-tri scene so both meshlets and BVH4 are built.
        let mut verts = Vec::new();
        let mut tris = Vec::new();
        for i in 0..4200u32 {
            let x = (i % 64) as f32;
            let y = (i / 64) as f32;
            let base = verts.len() as u32;
            verts.push([x, y, 0.0]);
            verts.push([x + 0.5, y, 0.0]);
            verts.push([x, y + 0.5, 0.0]);
            tris.push([base, base + 1, base + 2]);
        }
        let mut scene = Scene::from_owned_mesh(verts, tris, 0, Some("grid".into())).unwrap();

        let m1 = scene.get_or_build_meshlets().expect("meshlets built");
        let b1 = scene.get_or_build_bvh4().expect("bvh4 built");
        assert_eq!(m1.meshlets.len(), scene.get_or_build_meshlets().unwrap().meshlets.len());
        let ptr_m1 = std::sync::Arc::as_ptr(&m1);
        let ptr_b1 = std::sync::Arc::as_ptr(&b1);

        // M1: Direct Rust mutation without calling invalidate_accel() must STILL auto-invalidate!
        scene.vertices[0] = [500.0, 500.0, 500.0];
        let m2 = scene.get_or_build_meshlets().expect("meshlets rebuilt");
        let b2 = scene.get_or_build_bvh4().expect("bvh4 rebuilt");
        assert_ne!(ptr_m1, std::sync::Arc::as_ptr(&m2), "M1: meshlet cache stayed stale after vertex mutation");
        assert_ne!(ptr_b1, std::sync::Arc::as_ptr(&b2), "M1: BVH4 cache stayed stale after vertex mutation");

        // M2: Overlapping PartSpans must be rejected by validate_structure().
        let (cv, ct) = make_unit_cube();
        let mut bad_overlap = Scene::from_owned_mesh(cv.clone(), ct.clone(), 0, None).unwrap();
        bad_overlap.parts = vec![
            PartSpan { tri_start: 0, tri_end: 6, vert_start: 0, vert_end: 8, part_index: 0, name: None },
            PartSpan { tri_start: 4, tri_end: 12, vert_start: 0, vert_end: 8, part_index: 1, name: None },
        ];
        assert!(bad_overlap.validate_structure().is_err(), "M2: overlapping PartSpans not rejected");

        // M2: Gapped / uncovered PartSpans must also be rejected.
        let mut bad_gap = Scene::from_owned_mesh(cv, ct, 0, None).unwrap();
        bad_gap.parts = vec![
            PartSpan { tri_start: 0, tri_end: 4, vert_start: 0, vert_end: 8, part_index: 0, name: None },
            PartSpan { tri_start: 6, tri_end: 12, vert_start: 0, vert_end: 8, part_index: 1, name: None },
        ];
        assert!(bad_gap.validate_structure().is_err(), "M2: gapped PartSpans not rejected");
    }

    #[test]
    fn raster_s2_multi_strip_equals_single_strip_on_coplanar_triangles() {
        use crate::camera::CameraSpec;
        use crate::rasterizer::verify_strip_count_determinism_test_hook;

        // Build > 16,384 triangles across two coplanar overlapping parts at z = 0.
        let mut scene = Scene::new();
        let mut v0 = Vec::new();
        let mut t0 = Vec::new();
        let mut v1 = Vec::new();
        let mut t1 = Vec::new();
        for i in 0..9000u32 {
            let gx = (i % 100) as f32;
            let gy = (i / 100) as f32;
            let b = v0.len() as u32;
            v0.push([gx, 0.0, gy]);
            v0.push([gx + 1.0, 0.0, gy]);
            v0.push([gx + 1.0, 0.0, gy + 1.0]);
            t0.push([b, b + 1, b + 2]);

            v1.push([gx, 0.0, gy]);
            v1.push([gx + 1.0, 0.0, gy]);
            v1.push([gx + 1.0, 0.0, gy + 1.0]);
            t1.push([b, b + 1, b + 2]);
        }
        scene.push_indexed_part(&v0, &t0, 0, Some("p0".into())).unwrap();
        scene.push_indexed_part(&v1, &t1, 1, Some("p1".into())).unwrap();

        let cam = CameraSpec::Preset {
            name: "front".to_string(),
            zoom: 1.0,
        };
        let opts = RenderOptions {
            width: 128,
            height: 128,
            aa_mode: AaMode::Rgss4,
            color_by_part: true,
            cavity: false,
            ..RenderOptions::default()
        };
        verify_strip_count_determinism_test_hook(&scene, &cam, &opts);
    }
}
