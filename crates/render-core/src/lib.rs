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
}
