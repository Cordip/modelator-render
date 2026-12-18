//! Pure Rust CPU renderer core for 3MF assemblies and triangle meshes.
//!
//! This crate intentionally has no Python/PyO3 dependencies so it can be tested,
//! benchmarked, and reused directly from Rust (`cargo test`).

#![allow(
    unknown_lints,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::excessive_precision,
    clippy::should_implement_trait,
    clippy::chunks_exact_to_as_chunks,
    clippy::manual_is_multiple_of
)]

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
        assert!(scene
            .push_indexed_part(&bad_v, &good_t, 1, Some("ok".into()))
            .is_ok());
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
            let exp_min = if a_vals[i] < b_vals[i] {
                a_vals[i]
            } else {
                b_vals[i]
            };
            let exp_max = if a_vals[i] > b_vals[i] {
                a_vals[i]
            } else {
                b_vals[i]
            };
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
            1, 10.2, 10.2, 10.0, 26.8, 10.7, 100.0, 10.7, 26.8, 1.0, 64, 64, true, false,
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
        assert_eq!(
            m1.meshlets.len(),
            scene.get_or_build_meshlets().unwrap().meshlets.len()
        );
        let ptr_m1 = std::sync::Arc::as_ptr(&m1);
        let ptr_b1 = std::sync::Arc::as_ptr(&b1);

        // M1: Direct Rust mutation without calling invalidate_accel() must STILL auto-invalidate!
        scene.vertices[0] = [500.0, 500.0, 500.0];
        let m2 = scene.get_or_build_meshlets().expect("meshlets rebuilt");
        let b2 = scene.get_or_build_bvh4().expect("bvh4 rebuilt");
        assert_ne!(
            ptr_m1,
            std::sync::Arc::as_ptr(&m2),
            "M1: meshlet cache stayed stale after vertex mutation"
        );
        assert_ne!(
            ptr_b1,
            std::sync::Arc::as_ptr(&b2),
            "M1: BVH4 cache stayed stale after vertex mutation"
        );

        // M2: Overlapping PartSpans must be rejected by validate_structure().
        let (cv, ct) = make_unit_cube();
        let mut bad_overlap = Scene::from_owned_mesh(cv.clone(), ct.clone(), 0, None).unwrap();
        bad_overlap.parts = vec![
            PartSpan {
                tri_start: 0,
                tri_end: 6,
                vert_start: 0,
                vert_end: 8,
                part_index: 0,
                name: None,
                color: None,
            },
            PartSpan {
                tri_start: 4,
                tri_end: 12,
                vert_start: 0,
                vert_end: 8,
                part_index: 1,
                name: None,
                color: None,
            },
        ];
        assert!(
            bad_overlap.validate_structure().is_err(),
            "M2: overlapping PartSpans not rejected"
        );

        // M2: Gapped / uncovered PartSpans must also be rejected.
        let mut bad_gap = Scene::from_owned_mesh(cv, ct, 0, None).unwrap();
        bad_gap.parts = vec![
            PartSpan {
                tri_start: 0,
                tri_end: 4,
                vert_start: 0,
                vert_end: 8,
                part_index: 0,
                name: None,
                color: None,
            },
            PartSpan {
                tri_start: 6,
                tri_end: 12,
                vert_start: 0,
                vert_end: 8,
                part_index: 1,
                name: None,
                color: None,
            },
        ];
        assert!(
            bad_gap.validate_structure().is_err(),
            "M2: gapped PartSpans not rejected"
        );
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
        scene
            .push_indexed_part(&v0, &t0, 0, Some("p0".into()))
            .unwrap();
        scene
            .push_indexed_part(&v1, &t1, 1, Some("p1".into()))
            .unwrap();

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

    #[test]
    fn simd_rast_unsigned_u32_high_bit_and_mask_select_all_patterns() {
        use crate::simd_rast::{F32x4, I32x4};

        // Unsigned u32 tie-break across sign-bit boundary (0, 0x7FFF_FFFF, 0x8000_0000, u32::MAX).
        let eq_z = F32x4::splat(2.0);
        let old_vis = [0u32, 0x7FFF_FFFF, 0x8000_0000, u32::MAX];
        // new_vis = 0x8000_0000 < lane 3 only (u32::MAX) -> bit 3 set (0b1000).
        assert_eq!(
            F32x4::depth_wins_u32(eq_z, eq_z, 0x8000_0000, &old_vis).movemask(),
            0b1000
        );
        // new_vis = 0x7FFF_FFFF < lanes 2 and 3 -> 0b1100.
        assert_eq!(
            F32x4::depth_wins_u32(eq_z, eq_z, 0x7FFF_FFFF, &old_vis).movemask(),
            0b1100
        );
        // new_vis = 0 < lanes 1, 2, 3 -> 0b1110.
        assert_eq!(
            F32x4::depth_wins_u32(eq_z, eq_z, 0, &old_vis).movemask(),
            0b1110
        );

        // Mask4::select_f32 and Mask4::store_u32_splat over all 16 bitmask combinations.
        let a = F32x4::from_array([10.0, 20.0, 30.0, 40.0]);
        let b = F32x4::from_array([1.0, 2.0, 3.0, 4.0]);
        let z0 = I32x4::splat(0);
        for pat in 0u32..16 {
            let v = I32x4::from_array([
                if (pat & 1) != 0 { 0 } else { -1 },
                if (pat & 2) != 0 { 0 } else { -1 },
                if (pat & 4) != 0 { 0 } else { -1 },
                if (pat & 8) != 0 { 0 } else { -1 },
            ]);
            let m = I32x4::all_nonneg3(v, z0, z0);
            assert_eq!(m.movemask(), pat);
            let sel = m.select_f32(a, b).to_array();
            let mut dst = [99u32; 4];
            m.store_u32_splat(77, &mut dst);
            for lane in 0..4 {
                let on = ((pat >> lane) & 1) != 0;
                assert_eq!(
                    sel[lane],
                    if on {
                        (lane as f32 + 1.0) * 10.0
                    } else {
                        lane as f32 + 1.0
                    }
                );
                assert_eq!(dst[lane], if on { 77 } else { 99 });
            }
        }
    }

    #[test]
    fn tile_rast_guard_band_nonfinite_boundary_dedup_and_grid_modes() {
        use crate::tile_rast::{guard_band_clip_2d, TileStateGrid, TriSetup};

        // Bug #1: guard_band_clip_2d rejects +/-Inf and NaN cleanly instead of inventing vertices.
        let (n_inf, _) = guard_band_clip_2d(
            [f32::INFINITY, 0.0, 1.0],
            [10.0, 10.0, 1.0],
            [0.0, 10.0, 1.0],
            128,
            128,
        );
        assert_eq!(n_inf, 0);
        let (n_nan, _) = guard_band_clip_2d(
            [f32::NAN, 0.0, 1.0],
            [10.0, 10.0, 1.0],
            [0.0, 10.0, 1.0],
            128,
            128,
        );
        assert_eq!(n_nan, 0);

        // Bug #6: Vertex lying strictly on the guard-band boundary (-16384.0) clipped across
        // multiple planes must deduplicate boundary points so <= 5 fan triangles cover the whole polygon.
        let (nc, ctris) = guard_band_clip_2d(
            [-16_384.0, -20_000.0, 1.0],
            [20_000.0, 20_000.0, 1.0],
            [-20_000.0, 20_000.0, 1.0],
            128,
            128,
        );
        assert!((1..=5).contains(&nc));
        for &(p0, p1, p2) in &ctris[..nc] {
            assert!(p0[0].is_finite() && p1[0].is_finite() && p2[0].is_finite());
        }

        // TileStateGrid<16, 256, 16> (AaMode::None): trivial-accept occluder + micro-triangle Early-Z (Opt #4).
        let mut grid16: TileStateGrid<16, 256, 16> = TileStateGrid::new();
        grid16.reset(16);
        let big_front = TriSetup::build(
            1, 0.0, 0.0, 1.0, 16.0, 0.0, 1.0, 0.0, 16.0, 1.0, 32, 32, false, false,
        )
        .unwrap();
        let big_front2 = TriSetup::build(
            2, 16.0, 0.0, 1.0, 16.0, 16.0, 1.0, 0.0, 16.0, 1.0, 32, 32, false, false,
        )
        .unwrap();
        grid16.rasterize_tri(&big_front, 0, 0, 16, 16);
        grid16.rasterize_tri(&big_front2, 0, 0, 16, 16);
        assert!(grid16.vis.iter().all(|&v| v == 1 || v == 2));

        // Occluded micro-triangle behind z=1.0 must not overwrite any pixel.
        let micro_behind = TriSetup::build(
            99, 4.1, 4.1, 5.0, 5.9, 4.1, 5.0, 4.1, 5.9, 5.0, 32, 32, false, false,
        )
        .unwrap();
        grid16.rasterize_tri(&micro_behind, 0, 0, 16, 16);
        assert!(grid16.vis.iter().all(|&v| v != 99));

        // TileStateGrid<32, 1024, 64> (AaMode::Grid4x4) + extreme Z (Bug #13).
        let mut grid32: TileStateGrid<32, 1024, 64> = TileStateGrid::new();
        grid32.reset(32);
        let extreme_z = TriSetup::build(
            7, 0.0, 0.0, -1e37, 32.0, 0.0, 1e37, 0.0, 32.0, 0.0, 32, 32, false, false,
        )
        .unwrap();
        grid32.rasterize_tri(&extreme_z, 0, 0, 32, 32);
        assert!(grid32.vis.contains(&7));
    }

    #[test]
    fn meshlet_incoherent_morton_sort_active_vertex_mask_and_persp_cull() {
        use crate::camera::{CameraSpec, ProjectionMode};
        use crate::rasterizer::{render_single_camera, RenderBackend};

        // Build a closed > 4096-tri sphere, then shuffle triangle indices deterministically to
        // trigger `!is_spatially_coherent`, branchless `morton20`, and `radix_sort_morton20`.
        let (rings, segs) = (64usize, 128usize);
        let mut verts = vec![[0.0f32, 0.0, 50.0]];
        for r in 1..rings {
            let th = std::f32::consts::PI * (r as f32) / (rings as f32);
            let z = 50.0 * th.cos();
            let rad = 50.0 * th.sin();
            for s in 0..segs {
                let ph = 2.0 * std::f32::consts::PI * (s as f32) / (segs as f32);
                verts.push([rad * ph.cos(), rad * ph.sin(), z]);
            }
        }
        verts.push([0.0, 0.0, -50.0]);
        let bot = (verts.len() - 1) as u32;
        let mut tris = Vec::new();
        for s in 0..segs {
            let s2 = (s + 1) % segs;
            tris.push([0, (1 + s) as u32, (1 + s2) as u32]);
        }
        for r in 0..(rings - 2) {
            let r0 = 1 + r * segs;
            let r1 = r0 + segs;
            for s in 0..segs {
                let s2 = (s + 1) % segs;
                tris.push([(r0 + s) as u32, (r1 + s) as u32, (r1 + s2) as u32]);
                tris.push([(r0 + s) as u32, (r1 + s2) as u32, (r0 + s2) as u32]);
            }
        }
        let last = 1 + (rings - 2) * segs;
        for s in 0..segs {
            let s2 = (s + 1) % segs;
            tris.push([(last + s) as u32, bot, (last + s2) as u32]);
        }

        // Deterministic stride permutation breaks spatial coherence.
        let mut shuffled = Vec::with_capacity(tris.len());
        let step = 997usize;
        let mut cur = 0usize;
        for _ in 0..tris.len() {
            shuffled.push(tris[cur]);
            cur = (cur + step) % tris.len();
        }
        let scene =
            Scene::from_owned_mesh(verts, shuffled, 0, Some("shuffled_sphere".into())).unwrap();
        let ml = scene.get_or_build_meshlets().expect("meshlets built");
        assert!(
            !ml.tri_order.is_empty(),
            "Shuffled sphere should trigger Morton sorting (non-empty tri_order)"
        );
        assert_eq!(ml.tri_order.len(), scene.triangle_count());

        // Perspective meshlet normal-cone culling vs non-culled render must both succeed cleanly.
        let persp_cam = CameraSpec::Orbit {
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
        let opts_cull = RenderOptions {
            width: 96,
            height: 96,
            aa_mode: AaMode::Rgss4,
            backface_culling: true,
            backend: RenderBackend::Raster,
            ..RenderOptions::default()
        };
        let p_cull = render_single_camera(&scene, &persp_cam, &opts_cull).unwrap();
        assert!(p_cull.starts_with(b"\x89PNG\r\n\x1a\n"));

        // >= 16,384 vertices with tight zoomed-in view exercises `active_vertex_block_mask`.
        let mut big_v = Vec::with_capacity(18_000);
        let mut big_t = Vec::with_capacity(6_000);
        for i in 0..6000u32 {
            let x = (i % 100) as f32 * 10.0;
            let z = (i / 100) as f32 * 10.0;
            let b = big_v.len() as u32;
            big_v.push([x, 0.0, z]);
            big_v.push([x + 8.0, 0.0, z]);
            big_v.push([x + 4.0, 0.0, z + 8.0]);
            big_t.push([b, b + 1, b + 2]);
        }
        let big_scene = Scene::from_owned_mesh(big_v, big_t, 0, None).unwrap();
        let zoom_cam = CameraSpec::Preset {
            name: "front".into(),
            zoom: 8.0,
        };
        let p_zoom = render_single_camera(&big_scene, &zoom_cam, &opts_cull).unwrap();
        assert!(p_zoom.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn bvh4_edge_cases_empty_single_tri_parallel_neg_zero_telephoto_and_multiwindow() {
        use crate::bvh::Bvh4;
        use crate::camera::{CameraSpec, ProjectionMode};
        use crate::math::Vec3;
        use crate::rasterizer::{render_single_camera, RenderBackend};

        // Empty scene -> Bvh4::build returns None.
        let empty = Scene::new();
        assert!(Bvh4::build(&empty).is_none());

        // Single-triangle scene (root is directly a leaf).
        let single = Scene::from_owned_mesh(
            vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 0.0, 10.0]],
            vec![[0, 1, 2]],
            0,
            None,
        )
        .unwrap();
        let bvh_single = Bvh4::build(&single).expect("single tri BVH4");
        assert!(bvh_single.memory_bytes() > 0);

        // Multi-window streaming BVH4 (height = 300 > STREAM_WINDOW_ROWS=128) with cavity=true.
        let (cv, ct) = make_unit_cube();
        let cube = Scene::from_owned_mesh(cv, ct, 0, Some("cube".into())).unwrap();
        let opts_mw = RenderOptions {
            width: 64,
            height: 300,
            aa_mode: AaMode::Rgss4,
            cavity: true,
            backend: RenderBackend::Bvh4,
            ..RenderOptions::default()
        };
        let p_mw = render_single_camera(
            &cube,
            &CameraSpec::Preset {
                name: "iso".into(),
                zoom: 1.0,
            },
            &opts_mw,
        )
        .unwrap();
        assert!(p_mw.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Bug #3: 20x20 planar grid strictly on x=0 (scene center) at telephoto distance 1e6.
        let mut gv = Vec::new();
        let mut gt = Vec::new();
        let n = 20usize;
        for iz in 0..=n {
            for iy in 0..=n {
                let y = -10.0 + 20.0 * (iy as f32 / n as f32);
                let z = -10.0 + 20.0 * (iz as f32 / n as f32);
                gv.push([0.0, y, z]);
            }
        }
        for iz in 0..n {
            for iy in 0..n {
                let a = (iz * (n + 1) + iy) as u32;
                let b = a + 1;
                let c = a + (n + 1) as u32;
                let d = c + 1;
                gt.push([a, b, d]);
                gt.push([a, d, c]);
            }
        }
        let plane = Scene::from_owned_mesh(gv, gt, 0, None).unwrap();
        let tele_cam = CameraSpec::LookAt {
            position: Vec3::new(-1e6, -1e6, 1e6),
            target: Some(Vec3::new(0.0, 0.0, 0.0)),
            up: Vec3::new(0.0, 0.0, 1.0),
            projection: ProjectionMode::Perspective,
            fov_deg: 0.002,
            ortho_half_extent: None,
            near: 0.0,
        };
        let opts_tele = RenderOptions {
            width: 96,
            height: 96,
            aa_mode: AaMode::None,
            cavity: false,
            backend: RenderBackend::Bvh4,
            ..RenderOptions::default()
        };
        let png_tele = render_single_camera(&plane, &tele_cam, &opts_tele).unwrap();
        assert!(png_tele.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn raster_large_streaming_paths_and_wide_binning() {
        use crate::camera::CameraSpec;
        use crate::rasterizer::{render_single_camera, RenderBackend};

        let (cv, ct) = make_unit_cube();
        let cube = Scene::from_owned_mesh(cv, ct, 0, Some("cube".into())).unwrap();
        let cam = CameraSpec::Preset {
            name: "iso".into(),
            zoom: 1.0,
        };

        // Streaming O(W) single-view path (> 1024*1024 px) for both raster and bvh4.
        for backend in [RenderBackend::Raster, RenderBackend::Bvh4] {
            let opts = RenderOptions {
                width: 1025,
                height: 1025,
                aa_mode: AaMode::None,
                cavity: true,
                backend,
                ..RenderOptions::default()
            };
            let png = render_single_camera(&cube, &cam, &opts).unwrap();
            assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
        }

        // Wide-triangle binning across > 32 tile columns (width=600 -> 38 tiles wide).
        let opts_wide = RenderOptions {
            width: 600,
            height: 64,
            aa_mode: AaMode::Rgss4,
            cavity: false,
            backend: RenderBackend::Raster,
            ..RenderOptions::default()
        };
        let png_wide = render_single_camera(&cube, &cam, &opts_wide).unwrap();
        assert!(png_wide.starts_with(b"\x89PNG\r\n\x1a\n"));
    }

    #[test]
    fn mesh_flat_buffers_clone_validation_transforms_and_tilted_z_fighting() {
        use crate::math::{Affine3MF, Vec3};
        use crate::mesh::PartSpan;

        // from_flat_buffers positive & negative.
        let ok = Scene::from_flat_buffers(
            &[0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 10.0],
            &[0, 1, 2],
            0,
            Some("flat".into()),
        )
        .unwrap();
        assert_eq!(ok.triangle_count(), 1);
        assert!(Scene::from_flat_buffers(&[0.0, 1.0], &[0, 1, 2], 0, None).is_err());
        assert!(Scene::from_flat_buffers(&[0.0; 9], &[0, 1], 0, None).is_err());

        // clone() resets accel cache cleanly; invalidate_accel() works.
        let (cv, ct) = make_unit_cube();
        let mut sc = Scene::from_owned_mesh(cv, ct, 0, None).unwrap();
        let mem_before = sc.memory_bytes();
        let _ = sc.get_or_build_bvh4().unwrap();
        assert!(sc.memory_bytes() > mem_before);
        let cloned = sc.clone();
        assert_eq!(cloned.memory_bytes(), mem_before);
        sc.invalidate_accel();
        assert_eq!(sc.memory_bytes(), mem_before);

        // validate_structure negative cases: empty parts, bad vert_end, invalid aabb.
        let mut bad = sc.clone();
        bad.parts.clear();
        assert!(bad.validate_structure().is_err());
        let mut bad_v = sc.clone();
        bad_v.parts = vec![PartSpan {
            tri_start: 0,
            tri_end: 12,
            vert_start: 0,
            vert_end: 99,
            part_index: 0,
            name: None,
            color: None,
        }];
        assert!(bad_v.validate_structure().is_err());

        // push_transformed_part negative (NaN transform) & positive reflection.
        let mut tf_nan = Affine3MF::identity();
        tf_nan.m[0] = f64::NAN;
        assert!(sc
            .push_transformed_part(
                &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                &[[0, 1, 2]],
                &tf_nan,
                1,
                None
            )
            .is_err());
        let mut tf_refl = Affine3MF::identity();
        tf_refl.m[0] = -1.0;
        assert!(sc
            .push_transformed_part(
                &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                &[[0, 1, 2]],
                &tf_refl,
                1,
                None
            )
            .is_ok());

        // Bug #8: Large 100mm flat face + small 2mm patch 0.01mm above tilted 1 deg MUST be caught!
        let mut zsc = Scene::new();
        let big_v = vec![[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [0.0, 50.0, 0.0]];
        let tilt_dz = 2.0f32 * (1.0f32.to_radians()).sin();
        let small_v = vec![
            [-1.0, -1.0, 0.01],
            [1.0, -1.0, 0.01 + tilt_dz],
            [0.0, 1.0, 0.01],
        ];
        zsc.push_indexed_part(&big_v, &[[0, 1, 2]], 0, Some("big".into()))
            .unwrap();
        zsc.push_indexed_part(&small_v, &[[0, 1, 2]], 1, Some("small".into()))
            .unwrap();
        let rep = zsc.detect_z_fighting(0.15, 12.0, false).unwrap();
        assert_eq!(
            rep.conflict_pairs, 1,
            "Bug #8: small tilted patch on big face was missed!"
        );

        // include_same_part=true catches duplicate coplanar triangles inside one part.
        let dup_same = Scene::from_owned_mesh(
            vec![[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 10.0, 0.0]],
            vec![[0, 1, 2], [0, 1, 2]],
            0,
            None,
        )
        .unwrap();
        assert_eq!(
            dup_same
                .detect_z_fighting(0.15, 12.0, false)
                .unwrap()
                .conflict_pairs,
            0
        );
        assert_eq!(
            dup_same
                .detect_z_fighting(0.15, 12.0, true)
                .unwrap()
                .conflict_pairs,
            1
        );
        let _ = Vec3::new(0.0, 0.0, 0.0);
    }

    #[test]
    fn camera_and_math_edge_and_negative_cases_bugs_5_and_14() {
        use crate::camera::{CameraSpec, ProjectionMode};
        use crate::math::{Affine3MF, Vec3};
        use crate::rasterizer::render_single_camera;

        // Bug #5: 1e-10 mm micro-box and degenerate point FocusBox resolve & render cleanly.
        let s = 1e-10f32;
        let micro_v = vec![
            [0.0, 0.0, 0.0],
            [s, 0.0, 0.0],
            [s, s, 0.0],
            [0.0, s, 0.0],
            [0.0, 0.0, s],
            [s, 0.0, s],
            [s, s, s],
            [0.0, s, s],
        ];
        let (_, ct) = make_unit_cube();
        let micro = Scene::from_owned_mesh(micro_v, ct, 0, None).unwrap();
        let orbit = CameraSpec::Orbit {
            azimuth_deg: 35.0,
            elevation_deg: 25.0,
            target: None,
            distance: None,
            up: Some(Vec3::new(0.0, 1.0, 0.0)),
            projection: ProjectionMode::Perspective,
            fov_deg: 45.0,
            zoom: 1.0,
            near: 0.0,
        };
        let resolved = orbit.resolve(&micro.aabb, 0.15, 64, 64).unwrap();
        match resolved.projection {
            crate::camera::ResolvedProjection::Perspective { near, .. } => {
                assert!(
                    near < 1e-10,
                    "Bug #5: adaptive_near ({near}) clipped 1e-10 micro scene!"
                );
            }
            _ => panic!("expected perspective"),
        }
        let png = render_single_camera(
            &micro,
            &orbit,
            &RenderOptions {
                width: 32,
                height: 32,
                ..RenderOptions::default()
            },
        )
        .unwrap();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        // Degenerate point FocusBox resolves cleanly without clipping near > dist.
        let pt_focus = CameraSpec::FocusBox {
            box_min: Vec3::new(5.0, 5.0, 5.0),
            box_max: Vec3::new(5.0, 5.0, 5.0),
            azimuth_deg: 35.0,
            elevation_deg: 25.0,
            projection: ProjectionMode::Perspective,
            fov_deg: 45.0,
            padding: 0.15,
        };
        assert!(pt_focus.resolve(&micro.aabb, 0.15, 64, 64).is_ok());

        // Negative camera checks: inverted FocusBox, zero up, bad padding, bad zoom.
        let inv_focus = CameraSpec::FocusBox {
            box_min: Vec3::new(10.0, 0.0, 0.0),
            box_max: Vec3::new(0.0, 10.0, 10.0),
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            projection: ProjectionMode::Orthographic,
            fov_deg: 45.0,
            padding: 0.1,
        };
        assert!(inv_focus.resolve(&micro.aabb, 0.15, 64, 64).is_err());

        let bad_look = CameraSpec::LookAt {
            position: Vec3::new(0.0, 0.0, 10.0),
            target: Some(Vec3::new(0.0, 0.0, 0.0)),
            up: Vec3::new(0.0, 0.0, 0.0),
            projection: ProjectionMode::Perspective,
            fov_deg: 45.0,
            ortho_half_extent: None,
            near: 0.0,
        };
        assert!(bad_look.resolve(&micro.aabb, 0.15, 64, 64).is_err());

        // Bug #14: Affine3MF::parse_str extreme uniform scales 1e-160 / 1e160 + negative cases.
        assert!(Affine3MF::parse_str("1e-160 0 0 0 1e-160 0 0 0 1e-160 0 0 0").is_ok());
        assert!(Affine3MF::parse_str("1e160 0 0 0 1e160 0 0 0 1e160 0 0 0").is_ok());
        assert!(Affine3MF::parse_str("1 0 0 0 1 0 0 0 1 0 0").is_err()); // 11 tokens
        assert!(Affine3MF::parse_str("0 0 0 0 0 0 0 0 0 0 0 0").is_err()); // singular
        assert!(Affine3MF::parse_str("NaN 0 0 0 1 0 0 0 1 0 0 0").is_err());
    }

    #[test]
    fn threemf_streaming_event_limit_spec_checks_and_export_bugs_2_7_11_12() {
        use crate::threemf::{
            export_3mf_file, export_3mf_writer, parse_3mf_bytes_with_limits, ParseLimits,
        };
        use std::io::{Cursor, Write};

        let make_zip = |files: &[(&str, &str)]| -> Vec<u8> {
            let mut cur = Cursor::new(Vec::new());
            {
                let mut zf = zip::ZipWriter::new(&mut cur);
                let opts = zip::write::SimpleFileOptions::default();
                for &(name, body) in files {
                    zf.start_file(name, opts).unwrap();
                    zf.write_all(body.as_bytes()).unwrap();
                }
                zf.finish().unwrap();
            }
            cur.into_inner()
        };

        // Bug #2: Giant 200 KiB XML comment is rejected while streaming under max_event_bytes=4096.
        let giant_comment = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <!-- {} -->
  <resources><object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices><triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh></object></resources>
  <build><item objectid="1"/></build>
</model>"#,
            "A".repeat(200_000)
        );
        let z_giant = make_zip(&[("3D/3dmodel.model", &giant_comment)]);
        let lim = ParseLimits {
            max_event_bytes: 4096,
            ..ParseLimits::default()
        };
        assert!(parse_3mf_bytes_with_limits(&z_giant, lim).is_err());

        // Duplicate <vertices>, duplicate <build>, and missing <build> rejected.
        let dup_verts = r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices><vertices/><triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh></object></resources>
  <build><item objectid="1"/></build>
</model>"#;
        assert!(parse_3mf_bytes_with_limits(
            &make_zip(&[("3D/3dmodel.model", dup_verts)]),
            ParseLimits::default()
        )
        .is_err());

        let dup_build = r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources><object id="1"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/><vertex x="0" y="1" z="0"/></vertices><triangles><triangle v1="0" v2="1" v3="2"/></triangles></mesh></object></resources>
  <build><item objectid="1"/></build><build><item objectid="1"/></build>
</model>"#;
        assert!(parse_3mf_bytes_with_limits(
            &make_zip(&[("3D/3dmodel.model", dup_build)]),
            ParseLimits::default()
        )
        .is_err());

        // Bug #12: export_3mf_writer rejects NaN vertices even without verify=true.
        let (cv, ct) = make_unit_cube();
        let mut nan_sc = Scene::from_owned_mesh(cv.clone(), ct.clone(), 0, None).unwrap();
        nan_sc.vertices[0][0] = f32::NAN;
        assert!(export_3mf_writer(&nan_sc, Cursor::new(Vec::new())).is_err());

        // Bug #7: High-offset closed cube at (1.1e6, 2.2e6, 3.3e6) exports as type="model".
        let off = [1_100_000.0f32, 2_200_000.0, 3_300_000.0];
        let shifted_v: Vec<[f32; 3]> = cv
            .iter()
            .map(|&[x, y, z]| [off[0] + x * 0.25, off[1] + y * 0.25, off[2] + z * 0.25])
            .collect();
        let shifted_sc = Scene::from_owned_mesh(shifted_v, ct, 0, Some("high_off".into())).unwrap();
        let exported = export_3mf_bytes(&shifted_sc, true).unwrap();
        let mut za = zip::ZipArchive::new(Cursor::new(exported)).unwrap();
        let mut xml = String::new();
        std::io::Read::read_to_string(&mut za.by_name("3D/3dmodel.model").unwrap(), &mut xml)
            .unwrap();
        assert!(
            xml.contains(r#"type="model""#),
            "Bug #7: high-offset closed solid downgraded to surface!"
        );

        // Bug #11: Concurrent export_3mf_file calls in the same process never collide on temp filename.
        let tmp_dir = std::env::temp_dir().join(format!("modelator_t11_{}", std::process::id()));
        let p1 = tmp_dir.join("a.3mf");
        let p2 = tmp_dir.join("b.3mf");
        std::thread::scope(|s| {
            let h1 = s.spawn(|| export_3mf_file(&shifted_sc, &p1, true));
            let h2 = s.spawn(|| export_3mf_file(&shifted_sc, &p2, true));
            h1.join().unwrap().unwrap();
            h2.join().unwrap().unwrap();
        });
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn original_cad_font_metrics_and_antialiasing() {
        use crate::font::{
            badge_size_px, draw_badge_in_band, draw_text_in_band, text_height_px, text_width_px,
            FontWeight,
        };
        assert_eq!(text_width_px("", 14.0, FontWeight::Regular), 0);
        let w_reg = text_width_px("FRONT 120×80 mm", 14.0, FontWeight::Regular);
        let h_reg = text_height_px(14.0, FontWeight::Regular);
        assert!(w_reg > 80 && h_reg >= 12);

        let (bw, bh) = badge_size_px("GRID: 20 mm (X/Z)", 13.0, FontWeight::Bold, 6, 3);
        assert!(bw > 100 && bh >= 18);

        let img_w = 240usize;
        let band_h = 40usize;
        let mut band = vec![245u8; img_w * band_h * 3];
        draw_badge_in_band(
            &mut band,
            img_w,
            0,
            band_h,
            "FRONT 120×80°±0.5",
            6,
            6,
            0,
            img_w,
            14.0,
            FontWeight::Bold,
            6,
            3,
            [24, 34, 48],
            [250, 251, 253],
            230,
            [180, 192, 208],
        );
        // Must have dark ink pixels AND smooth intermediate AA shades.
        let mut dark = 0usize;
        let mut mid = 0usize;
        for px in band.chunks_exact(3) {
            if px[0] < 60 {
                dark += 1;
            } else if px[0] > 70 && px[0] < 210 {
                mid += 1;
            }
        }
        assert!(dark > 40, "expected glyph ink pixels, got {dark}");
        assert!(mid > 20, "expected smooth AA transition pixels, got {mid}");

        // Band out of vertical range is a clean no-op.
        let mut untouched = vec![123u8; img_w * 10 * 3];
        draw_text_in_band(
            &mut untouched,
            img_w,
            100,
            10,
            "ABC",
            0,
            0,
            0,
            img_w,
            14.0,
            FontWeight::Regular,
            [0, 0, 0],
        );
        assert!(untouched.iter().all(|&b| b == 123));
    }

    #[test]
    fn threemf_embedded_colors_basematerials_colorgroup_and_roundtrip() {
        use crate::threemf::{export_3mf_bytes, parse_3mf_bytes};
        use std::io::{Cursor, Write};
        use zip::write::SimpleFileOptions;

        let make_zip = |xml: &str| -> Vec<u8> {
            let mut cur = Cursor::new(Vec::new());
            {
                let mut z = zip::ZipWriter::new(&mut cur);
                z.start_file("3D/3dmodel.model", SimpleFileOptions::default())
                    .unwrap();
                z.write_all(xml.as_bytes()).unwrap();
                z.finish().unwrap();
            }
            cur.into_inner()
        };

        // 1) Core <basematerials> + Materials Extension <m:colorgroup> + per-object & per-triangle colors.
        let xml = r##"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter"
       xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
       xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"
       requiredextensions="m">
  <resources>
    <basematerials id="1">
      <base name="red" displaycolor="#E03020"/>
      <base name="green" displaycolor="#20C040FF"/>
    </basematerials>
    <m:colorgroup id="2">
      <m:color color="#3060F0"/>
      <m:color color="#F0D020"/>
    </m:colorgroup>
    <object id="3" type="surface" name="base_part" pid="1" pindex="0">
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="0"/>
          <vertex x="10" y="0" z="0"/>
          <vertex x="10" y="10" z="0"/>
          <vertex x="0" y="10" z="0"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="1" v3="2"/>
          <triangle v1="0" v2="2" v3="3" pid="2" p1="0"/>
        </triangles>
      </mesh>
    </object>
    <object id="4" type="surface" name="cg_part" pid="2" pindex="1">
      <mesh>
        <vertices>
          <vertex x="0" y="0" z="5"/>
          <vertex x="10" y="0" z="5"/>
          <vertex x="10" y="10" z="5"/>
        </vertices>
        <triangles>
          <triangle v1="0" v2="1" v3="2"/>
        </triangles>
      </mesh>
    </object>
  </resources>
  <build>
    <item objectid="3"/>
    <item objectid="4"/>
  </build>
</model>"##;
        let scene = parse_3mf_bytes(&make_zip(xml)).unwrap();
        assert!(scene.has_embedded_colors());
        assert_eq!(scene.parts[0].color, Some([0xE0, 0x30, 0x20]));
        assert_eq!(scene.parts[1].color, Some([0xF0, 0xD0, 0x20]));
        assert_eq!(
            scene.triangle_embedded_color(0, scene.parts[0].color),
            Some([0xE0, 0x30, 0x20])
        );
        assert_eq!(
            scene.triangle_embedded_color(1, scene.parts[0].color),
            Some([0x30, 0x60, 0xF0])
        );

        // Round-trip export must preserve both part and per-triangle embedded colors!
        let exported = export_3mf_bytes(&scene, true).unwrap();
        let reopened = parse_3mf_bytes(&exported).unwrap();
        assert!(reopened.has_embedded_colors());
        assert_eq!(reopened.parts[0].color, Some([0xE0, 0x30, 0x20]));
        assert_eq!(reopened.parts[1].color, Some([0xF0, 0xD0, 0x20]));
        assert_eq!(
            reopened.triangle_embedded_color(1, reopened.parts[0].color),
            Some([0x30, 0x60, 0xF0])
        );

        // Unsupported required extension still rejected.
        let bad_ext = xml.replace(r#"requiredextensions="m""#, r#"requiredextensions="m p""#);
        assert!(parse_3mf_bytes(&make_zip(&bad_ext)).is_err());

        // Invalid hex color rejected.
        let bad_hex = xml.replace("#E03020", "#ZZZZZZ");
        assert!(parse_3mf_bytes(&make_zip(&bad_hex)).is_err());
    }

    #[test]
    fn custom_lighting_and_clip_plane_work_in_both_raster_and_bvh4() {
        use crate::camera::CameraSpec;
        use crate::rasterizer::{
            render_single_camera, AaMode, ClipPlane, LightConfig, RenderBackend, RenderOptions,
        };

        let (cv, ct) = make_unit_cube();
        let sc = Scene::from_owned_mesh(cv, ct, 0, Some("cube".into())).unwrap();
        let cam = CameraSpec::Orbit {
            azimuth_deg: 35.0,
            elevation_deg: 25.0,
            target: None,
            distance: None,
            up: None,
            projection: crate::camera::ProjectionMode::Orthographic,
            fov_deg: 45.0,
            zoom: 1.0,
            near: 0.0,
        };

        // Light validation & presets.
        assert!(LightConfig::preset("nonexistent").is_err());
        let bad_light = LightConfig {
            key_dir: [0.0, 0.0, 0.0],
            ..LightConfig::default()
        };
        assert!(bad_light.validate().is_err());

        // ClipPlane validation.
        assert!(ClipPlane::axis("w", 0.0, false, None).is_err());
        assert!(ClipPlane::new([0.0, 0.0, 0.0], 0.0, None).is_err());

        for backend in [RenderBackend::Raster, RenderBackend::Bvh4] {
            let base_opts = RenderOptions {
                width: 96,
                height: 96,
                aa_mode: AaMode::None,
                cavity: false,
                backend,
                ..RenderOptions::default()
            };
            let png_cad = render_single_camera(&sc, &cam, &base_opts).unwrap();
            let png_dram = render_single_camera(
                &sc,
                &cam,
                &RenderOptions {
                    light: LightConfig::preset("dramatic").unwrap(),
                    ..base_opts.clone()
                },
            )
            .unwrap();
            assert_ne!(png_cad, png_dram, "Lighting preset must affect {backend:?}");

            // Cut cube in half at X = 0.5 (keep X >= 0.5) with custom copper section tint.
            let cut = ClipPlane::axis("x", 0.5, false, Some([210, 110, 90])).unwrap();
            let png_cut = render_single_camera(
                &sc,
                &cam,
                &RenderOptions {
                    clip_plane: Some(cut),
                    ..base_opts.clone()
                },
            )
            .unwrap();
            assert_ne!(png_cad, png_cut, "ClipPlane must cut cube in {backend:?}");

            // Clip everything away (X >= 10.0) -> blank background PNG still valid!
            let cut_all = ClipPlane::axis("x", 10.0, false, None).unwrap();
            let png_empty = render_single_camera(
                &sc,
                &cam,
                &RenderOptions {
                    clip_plane: Some(cut_all),
                    ..base_opts
                },
            )
            .unwrap();
            assert!(png_empty.starts_with(b"\x89PNG\r\n\x1a\n"));
            assert_ne!(png_cut, png_empty);
        }
    }

    #[test]
    fn regression_v030_review_backlit_specular_memory_tri_props_and_font_inf() {
        use crate::camera::CameraSpec;
        use crate::font::{
            badge_size_px, draw_badge_in_band, draw_text_in_band, text_height_px, text_width_px,
            FontWeight,
        };
        use crate::rasterizer::{
            render_single_camera, AaMode, LightConfig, RenderBackend, RenderOptions,
        };
        use crate::threemf::parse_3mf_bytes;
        use std::io::{Cursor, Write};
        use zip::write::SimpleFileOptions;

        // #2: Backlit key_dir=(0, 0, +1) must produce zero specular flash in both backends.
        let (cv, ct) = make_unit_cube();
        let sc = Scene::from_owned_mesh(cv, ct, 0, None).unwrap();
        let cam = CameraSpec::Preset {
            name: "front".into(),
            zoom: 1.0,
        };
        let backlit_spec = LightConfig {
            key_dir: [0.0, 0.0, 1.0],
            specular: 0.5,
            ambient: 0.2,
            rim: 0.0,
            ..LightConfig::default()
        };
        let backlit_nospec = LightConfig {
            specular: 0.0,
            ..backlit_spec
        };
        for backend in [RenderBackend::Raster, RenderBackend::Bvh4] {
            let p_spec = render_single_camera(
                &sc,
                &cam,
                &RenderOptions {
                    width: 64,
                    height: 64,
                    aa_mode: AaMode::None,
                    cavity: false,
                    backend,
                    light: backlit_spec,
                    ..RenderOptions::default()
                },
            )
            .unwrap();
            let p_no = render_single_camera(
                &sc,
                &cam,
                &RenderOptions {
                    width: 64,
                    height: 64,
                    aa_mode: AaMode::None,
                    cavity: false,
                    backend,
                    light: backlit_nospec,
                    ..RenderOptions::default()
                },
            )
            .unwrap();
            assert_eq!(
                p_spec, p_no,
                "Backlit specular flash detected in {backend:?}"
            );
        }

        // #5 & #6: tri_colors memory_bytes accounting, pid="0" rejected, partial p1+p2 averages (c1, c2, c1).
        let make_zip = |xml: &str| -> Vec<u8> {
            let mut cur = Cursor::new(Vec::new());
            {
                let mut z = zip::ZipWriter::new(&mut cur);
                z.start_file("3D/3dmodel.model", SimpleFileOptions::default())
                    .unwrap();
                z.write_all(xml.as_bytes()).unwrap();
                z.finish().unwrap();
            }
            cur.into_inner()
        };
        let partial_p2 = r##"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>
    <basematerials id="1">
      <base name="black" displaycolor="#000000"/>
      <base name="white" displaycolor="#FFFFFF"/>
    </basematerials>
    <object id="2" type="surface" pid="1" pindex="0">
      <mesh>
        <vertices><vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/><vertex x="0" y="10" z="0"/></vertices>
        <triangles><triangle v1="0" v2="1" v3="2" p1="0" p2="1"/></triangles>
      </mesh>
    </object>
  </resources>
  <build><item objectid="2"/></build>
</model>"##;
        let sc_p2 = parse_3mf_bytes(&make_zip(partial_p2)).unwrap();
        // (0 + 255 + 0 + 1) / 3 = 85
        assert_eq!(
            sc_p2.triangle_embedded_color(0, sc_p2.parts[0].color),
            Some([85, 85, 85])
        );
        let mut sc_uncolored = sc_p2.clone();
        sc_uncolored.tri_colors.clear();
        sc_uncolored.tri_colors.shrink_to_fit();
        assert!(sc_p2.memory_bytes() > sc_uncolored.memory_bytes());

        let bad_pid0 = partial_p2.replace(r#"p1="0" p2="1""#, r#"pid="0" p1="0""#);
        assert!(parse_3mf_bytes(&make_zip(&bad_pid0)).is_err());

        // #10: Non-finite size_px in font.rs never panics or overflows.
        for bad_sz in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 0.0, -5.0] {
            let _ = text_width_px("ABC", bad_sz, FontWeight::Regular);
            let _ = text_height_px(bad_sz, FontWeight::Bold);
            let _ = badge_size_px("ABC", bad_sz, FontWeight::Bold, 4, 2);
            let mut band = vec![240u8; 32 * 16 * 3];
            draw_text_in_band(
                &mut band,
                32,
                0,
                16,
                "ABC",
                0,
                0,
                0,
                32,
                bad_sz,
                FontWeight::Regular,
                [0, 0, 0],
            );
            draw_badge_in_band(
                &mut band,
                32,
                0,
                16,
                "ABC",
                usize::MAX - 2,
                usize::MAX - 2,
                0,
                32,
                bad_sz,
                FontWeight::Bold,
                4,
                2,
                [0, 0, 0],
                [255, 255, 255],
                200,
                [128, 128, 128],
            );
        }
    }
}
