//! Pure Rust CPU renderer core for 3MF assemblies and triangle meshes.
//!
//! This crate intentionally has no Python/PyO3 dependencies so it can be tested,
//! benchmarked, and reused directly from Rust (`cargo test`).

pub mod camera;
mod font;
mod grid;
pub mod math;
pub mod mesh;
mod png_stream;
pub mod rasterizer;
pub mod threemf;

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
}
