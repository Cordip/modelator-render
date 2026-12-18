use std::collections::{HashMap, HashSet};
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, Write};
use std::path::Path;

use quick_xml::events::Event;
use quick_xml::Reader;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::math::Affine3MF;
use crate::mesh::Scene;

const MAX_COMPONENT_DEPTH: usize = 32;
const MAX_TOTAL_TRIANGLES: usize = 20_000_000;
const MAX_TOTAL_VERTICES: usize = 20_000_000;

const CORE_NS: &[u8] = b"http://schemas.microsoft.com/3dmanufacturing/core/2015/02";
const REL_TYPE_3DMODEL: &str = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel";

#[derive(Default)]
struct ObjectDef {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    components: Vec<(String, Affine3MF)>,
    name: Option<String>,
}

struct BuildItem {
    object_id: String,
    transform: Affine3MF,
}

/// Stream-parse a `.3mf` archive from any `Read + Seek` source (e.g. `File` or `Cursor<&[u8]>`).
/// Never materializes the full XML string in RAM.
pub fn parse_3mf_reader<R: Read + Seek>(reader: R) -> Result<Scene, String> {
    let mut archive =
        ZipArchive::new(reader).map_err(|e| format!("Invalid 3MF ZIP archive: {e}"))?;

    let entry_idx = find_start_model_index(&mut archive)?;
    let file = archive
        .by_index(entry_idx)
        .map_err(|e| format!("Failed opening .model entry: {e}"))?;
    let buf_reader = BufReader::with_capacity(16 * 1024, file);

    parse_model_xml_stream(buf_reader)
}

pub fn parse_3mf_bytes(data: &[u8]) -> Result<Scene, String> {
    parse_3mf_reader(Cursor::new(data))
}

/// Locate the primary `.model` entry by first inspecting `_rels/.rels` (StartPart),
/// falling back to `3D/3dmodel.model` or the sole `.model` entry (UTF-8 safe!).
fn find_start_model_index<R: Read + Seek>(archive: &mut ZipArchive<R>) -> Result<usize, String> {
    let mut rels_idx: Option<usize> = None;
    let mut std_model_idx: Option<usize> = None;
    let mut fallback_model_idx: Option<usize> = None;

    for i in 0..archive.len() {
        let file = archive
            .by_index(i)
            .map_err(|e| format!("Failed reading ZIP entry {i}: {e}"))?;
        let name = file.name();
        let trimmed = name.trim_start_matches('/');
        if trimmed.eq_ignore_ascii_case("_rels/.rels") {
            rels_idx = Some(i);
        } else if trimmed.eq_ignore_ascii_case("3d/3dmodel.model") {
            std_model_idx = Some(i);
        } else if Path::new(trimmed)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("model"))
            && fallback_model_idx.is_none()
        {
            fallback_model_idx = Some(i);
        }
    }

    if let Some(ri) = rels_idx {
        if let Some(target_path) = parse_rels_start_part(archive, ri)? {
            let norm_target = target_path.trim_start_matches('/');
            for i in 0..archive.len() {
                let file = archive
                    .by_index(i)
                    .map_err(|e| format!("Failed reading ZIP entry {i}: {e}"))?;
                if file.name().trim_start_matches('/').eq_ignore_ascii_case(norm_target) {
                    return Ok(i);
                }
            }
            return Err(format!(
                "3MF _rels/.rels points to missing StartPart '{target_path}'"
            ));
        }
    }

    std_model_idx
        .or(fallback_model_idx)
        .ok_or_else(|| "No .model file found inside 3MF archive".to_string())
}

fn parse_rels_start_part<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    rels_idx: usize,
) -> Result<Option<String>, String> {
    let file = archive
        .by_index(rels_idx)
        .map_err(|e| format!("Failed opening _rels/.rels: {e}"))?;
    let mut reader = Reader::from_reader(BufReader::with_capacity(4 * 1024, file));
    reader.config_mut().check_end_names = true;
    let mut buf = Vec::with_capacity(1024);

    loop {
        buf.clear();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                if local_name_bytes(e.name().as_ref()) == b"Relationship" {
                    let mut rel_type: Option<String> = None;
                    let mut target: Option<String> = None;
                    for attr_res in e.attributes() {
                        let attr = attr_res
                            .map_err(|err| format!("Malformed attribute in _rels/.rels: {err}"))?;
                        let val = attr
                            .unescape_value()
                            .map_err(|err| format!("Invalid XML escape in _rels/.rels: {err}"))?;
                        match local_name_bytes(attr.key.as_ref()) {
                            b"Type" => rel_type = Some(val.trim().to_string()),
                            b"Target" => target = Some(val.trim().to_string()),
                            _ => {}
                        }
                    }
                    if rel_type.as_deref() == Some(REL_TYPE_3DMODEL) {
                        if let Some(t) = target {
                            return Ok(Some(t));
                        }
                    }
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("XML parse error in _rels/.rels: {e}")),
            _ => {}
        }
    }
    Ok(None)
}

fn unit_to_mm_scale(unit: &str) -> Result<f32, String> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "micron" => Ok(0.001),
        "millimeter" => Ok(1.0),
        "centimeter" => Ok(10.0),
        "inch" => Ok(25.4),
        "foot" => Ok(304.8),
        "meter" => Ok(1000.0),
        other => Err(format!(
            "Unsupported 3MF model unit '{other}'. Expected micron, millimeter, centimeter, inch, foot, or meter."
        )),
    }
}

fn parse_model_xml_stream<R: std::io::BufRead>(reader_src: R) -> Result<Scene, String> {
    let mut reader = Reader::from_reader(reader_src);
    reader.config_mut().trim_text(false);
    reader.config_mut().check_end_names = true;

    let mut buf = Vec::with_capacity(4 * 1024);
    let mut objects: HashMap<String, ObjectDef> = HashMap::new();
    let mut build_items: Vec<BuildItem> = Vec::new();
    let mut unit_scale: f32 = 1.0;

    let mut current_obj_id: Option<String> = None;
    let mut current_obj: Option<ObjectDef> = None;

    loop {
        buf.clear();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                handle_element(
                    e,
                    false,
                    &mut unit_scale,
                    &mut current_obj_id,
                    &mut current_obj,
                    &mut build_items,
                )?;
            }
            Ok(Event::Empty(ref e)) => {
                handle_element(
                    e,
                    true,
                    &mut unit_scale,
                    &mut current_obj_id,
                    &mut current_obj,
                    &mut build_items,
                )?;
            }
            Ok(Event::End(ref e)) => {
                if local_name_bytes(e.name().as_ref()) == b"object" {
                    if let (Some(id), Some(obj)) = (current_obj_id.take(), current_obj.take()) {
                        if objects.contains_key(&id) {
                            return Err(format!("Duplicate 3MF object id '{id}'"));
                        }
                        objects.insert(id, obj);
                    }
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("XML parse error in 3MF model: {e}")),
            _ => {}
        }
    }

    if build_items.is_empty() {
        return Err("3MF file contains no <build> items".to_string());
    }

    // Apply unit scale ONCE to all raw vertices and transform translations.
    if (unit_scale - 1.0).abs() > 1e-12 {
        for obj in objects.values_mut() {
            for v in &mut obj.vertices {
                v[0] *= unit_scale;
                v[1] *= unit_scale;
                v[2] *= unit_scale;
            }
            for (_, tf) in &mut obj.components {
                *tf = tf.with_scaled_translation(unit_scale);
            }
        }
        for item in &mut build_items {
            item.transform = item.transform.with_scaled_translation(unit_scale);
        }
    }

    // True zero-copy fast path: single mesh object referenced once with identity transform.
    if build_items.len() == 1
        && build_items[0].transform.is_identity()
        && objects
            .get(&build_items[0].object_id)
            .is_some_and(|o| o.components.is_empty() && !o.triangles.is_empty())
    {
        if let Some(obj) = objects.remove(&build_items[0].object_id) {
            if obj.vertices.len() > MAX_TOTAL_VERTICES || obj.triangles.len() > MAX_TOTAL_TRIANGLES
            {
                return Err("3MF model exceeds maximum supported geometry limit".to_string());
            }
            return Scene::from_owned_mesh(obj.vertices, obj.triangles, 0, obj.name);
        }
    }

    // Pre-validate graph for cycles, missing refs, depth limit, and exponential expansion blow-up.
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut visiting: HashSet<&str> = HashSet::new();
    for item in &build_items {
        validate_object_graph(
            &item.object_id,
            &objects,
            &mut visiting,
            0,
            &mut total_verts,
            &mut total_tris,
        )?;
    }

    let mut scene = Scene::new();
    scene.vertices.reserve(total_verts);
    scene.indices.reserve(total_tris);
    let mut part_counter = 0u32;

    for item in &build_items {
        emit_object(
            &item.object_id,
            &objects,
            &item.transform,
            &mut part_counter,
            &mut scene,
            0,
        )?;
    }

    if scene.is_empty() {
        return Err("3MF file contains no valid triangles".to_string());
    }
    Ok(scene)
}

fn handle_element(
    e: &quick_xml::events::BytesStart<'_>,
    is_empty: bool,
    unit_scale: &mut f32,
    current_obj_id: &mut Option<String>,
    current_obj: &mut Option<ObjectDef>,
    build_items: &mut Vec<BuildItem>,
) -> Result<(), String> {
    match local_name_bytes(e.name().as_ref()) {
        b"model" => {
            for attr_res in e.attributes() {
                let attr =
                    attr_res.map_err(|err| format!("Malformed attribute on <model>: {err}"))?;
                let val = attr
                    .unescape_value()
                    .map_err(|err| format!("Invalid XML escape on <model>: {err}"))?;
                match local_name_bytes(attr.key.as_ref()) {
                    b"unit" => {
                        *unit_scale = unit_to_mm_scale(&val)?;
                    }
                    b"requiredextensions" => {
                        let req = val.trim();
                        if !req.is_empty() {
                            return Err(format!(
                                "Unsupported 3MF requiredextensions '{req}' (only core 3MF is supported)"
                            ));
                        }
                    }
                    b"xmlns" => {
                        // Allow standard 3MF core namespace (ignore if omitted in minimal files).
                        let ns = val.trim().as_bytes();
                        if !ns.is_empty() && ns != CORE_NS {
                            // Keep permissive for minor XML tooling variants unless requiredextensions is set.
                        }
                    }
                    _ => {}
                }
            }
        }
        b"object" => {
            if is_empty {
                return Ok(());
            }
            let mut id = None;
            let mut name = None;
            for attr_res in e.attributes() {
                let attr =
                    attr_res.map_err(|err| format!("Malformed attribute on <object>: {err}"))?;
                let val = attr
                    .unescape_value()
                    .map_err(|err| format!("Invalid XML escape on <object>: {err}"))?;
                match local_name_bytes(attr.key.as_ref()) {
                    b"id" => id = Some(val.trim().to_string()),
                    b"name" => name = Some(val.trim().to_string()),
                    _ => {}
                }
            }
            let obj_id =
                id.filter(|s| !s.is_empty()).ok_or_else(|| "<object> missing id attribute".to_string())?;
            *current_obj_id = Some(obj_id);
            *current_obj = Some(ObjectDef {
                name,
                ..ObjectDef::default()
            });
        }
        b"vertex" => {
            if let Some(obj) = current_obj.as_mut() {
                let v_idx = obj.vertices.len();
                let v = parse_vertex_attrs(e, current_obj_id.as_deref().unwrap_or("?"), v_idx)?;
                obj.vertices.push(v);
            }
        }
        b"triangle" => {
            if let Some(obj) = current_obj.as_mut() {
                let t_idx = obj.triangles.len();
                let tri = parse_triangle_attrs(e, current_obj_id.as_deref().unwrap_or("?"), t_idx)?;
                obj.triangles.push(tri);
            }
        }
        b"component" => {
            if let Some(obj) = current_obj.as_mut() {
                let comp = parse_ref_attrs(e, "component")?;
                obj.components.push(comp);
            }
        }
        b"item" => {
            let (object_id, transform) = parse_ref_attrs(e, "item")?;
            build_items.push(BuildItem {
                object_id,
                transform,
            });
        }
        _ => {}
    }
    Ok(())
}

fn validate_object_graph<'a>(
    id: &'a str,
    objects: &'a HashMap<String, ObjectDef>,
    visiting: &mut HashSet<&'a str>,
    depth: usize,
    total_verts: &mut usize,
    total_tris: &mut usize,
) -> Result<(), String> {
    if depth > MAX_COMPONENT_DEPTH {
        return Err(format!(
            "3MF component nesting exceeds maximum depth ({MAX_COMPONENT_DEPTH})"
        ));
    }
    if !visiting.insert(id) {
        return Err(format!("Cyclic 3MF component reference involving object '{id}'"));
    }
    let obj = objects
        .get(id)
        .ok_or_else(|| format!("3MF references missing object id '{id}'"))?;

    if !obj.triangles.is_empty() {
        *total_verts = total_verts
            .checked_add(obj.vertices.len())
            .ok_or_else(|| "3MF vertex count overflow".to_string())?;
        *total_tris = total_tris
            .checked_add(obj.triangles.len())
            .ok_or_else(|| "3MF triangle count overflow".to_string())?;
        if *total_verts > MAX_TOTAL_VERTICES || *total_tris > MAX_TOTAL_TRIANGLES {
            return Err(format!(
                "Expanded 3MF scene exceeds geometry limits ({MAX_TOTAL_VERTICES} verts / {MAX_TOTAL_TRIANGLES} tris)"
            ));
        }
    }

    for (child_id, _) in &obj.components {
        validate_object_graph(
            child_id.as_str(),
            objects,
            visiting,
            depth + 1,
            total_verts,
            total_tris,
        )?;
    }
    visiting.remove(id);
    Ok(())
}

fn emit_object(
    id: &str,
    objects: &HashMap<String, ObjectDef>,
    transform: &Affine3MF,
    part_counter: &mut u32,
    scene: &mut Scene,
    depth: usize,
) -> Result<(), String> {
    if depth > MAX_COMPONENT_DEPTH {
        return Err(format!(
            "3MF component nesting exceeds maximum depth ({MAX_COMPONENT_DEPTH})"
        ));
    }
    let obj = objects
        .get(id)
        .ok_or_else(|| format!("3MF references missing object id '{id}'"))?;

    if !obj.triangles.is_empty() {
        let part_idx = *part_counter;
        *part_counter += 1;
        scene.push_transformed_part(
            &obj.vertices,
            &obj.triangles,
            transform,
            part_idx,
            obj.name.clone(),
        )?;
    }

    for (child_id, child_tf) in &obj.components {
        let combined = child_tf.then(transform);
        emit_object(child_id, objects, &combined, part_counter, scene, depth + 1)?;
    }
    Ok(())
}

/// Export a `Scene` into a valid, spec-compliant `.3mf` ZIP archive (millimeters, Z-up).
/// Multi-part scenes are grouped under one `<components>` assembly object in `<build>`
/// so external viewers/slicers preserve relative part positions.
pub fn export_3mf_bytes(scene: &Scene, verify: bool) -> Result<Vec<u8>, String> {
    if scene.is_empty() {
        return Err("Cannot export empty scene to 3MF".to_string());
    }
    let mut out = Cursor::new(Vec::with_capacity(scene.indices.len() * 16 + 1024));
    {
        let mut zf = ZipWriter::new(&mut out);
        let opts = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);

        zf.start_file("[Content_Types].xml", opts)
            .map_err(|e| format!("3MF zip error: {e}"))?;
        zf.write_all(
            br#"<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"#,
        )
        .map_err(|e| format!("3MF write error: {e}"))?;

        zf.start_file("_rels/.rels", opts)
            .map_err(|e| format!("3MF zip error: {e}"))?;
        zf.write_all(
            br#"<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"#,
        )
        .map_err(|e| format!("3MF write error: {e}"))?;

        zf.start_file("3D/3dmodel.model", opts)
            .map_err(|e| format!("3MF zip error: {e}"))?;
        let mut w = BufWriter::with_capacity(16 * 1024, &mut zf);
        writeln!(
            w,
            r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>"#
        )
        .map_err(|e| format!("3MF write error: {e}"))?;

        let mut obj_ids = Vec::with_capacity(scene.parts.len());
        for (idx, part) in scene.parts.iter().enumerate() {
            let obj_id = idx + 1;
            obj_ids.push(obj_id);

            let tri_slice = &scene.indices[part.tri_start..part.tri_end];
            let vert_slice = &scene.vertices[part.vert_start..part.vert_end];
            let v_base = part.vert_start as u32;

            if let Some(ref name) = part.name {
                let escaped = xml_escape_attr(name);
                writeln!(
                    w,
                    r#"    <object id="{obj_id}" type="model" name="{escaped}">"#
                )
                .map_err(|e| format!("3MF write error: {e}"))?;
            } else {
                writeln!(w, r#"    <object id="{obj_id}" type="model">"#)
                    .map_err(|e| format!("3MF write error: {e}"))?;
            }

            writeln!(w, "      <mesh>\n        <vertices>")
                .map_err(|e| format!("3MF write error: {e}"))?;
            // Shortest lossless f32 representation (never truncates fine geometry!).
            for &[x, y, z] in vert_slice {
                writeln!(w, r#"          <vertex x="{x}" y="{y}" z="{z}"/>"#)
                    .map_err(|e| format!("3MF write error: {e}"))?;
            }
            writeln!(w, "        </vertices>\n        <triangles>")
                .map_err(|e| format!("3MF write error: {e}"))?;
            for &[i0, i1, i2] in tri_slice {
                let a = i0 - v_base;
                let b = i1 - v_base;
                let c = i2 - v_base;
                writeln!(w, r#"          <triangle v1="{a}" v2="{b}" v3="{c}"/>"#)
                    .map_err(|e| format!("3MF write error: {e}"))?;
            }
            writeln!(w, "        </triangles>\n      </mesh>\n    </object>")
                .map_err(|e| format!("3MF write error: {e}"))?;
        }

        if obj_ids.len() > 1 {
            let assembly_id = obj_ids.len() + 1;
            writeln!(w, r#"    <object id="{assembly_id}" type="model">"#)
                .map_err(|e| format!("3MF write error: {e}"))?;
            writeln!(w, "      <components>").map_err(|e| format!("3MF write error: {e}"))?;
            for obj_id in &obj_ids {
                writeln!(w, r#"        <component objectid="{obj_id}"/>"#)
                    .map_err(|e| format!("3MF write error: {e}"))?;
            }
            writeln!(w, "      </components>\n    </object>")
                .map_err(|e| format!("3MF write error: {e}"))?;
            writeln!(w, "  </resources>\n  <build>")
                .map_err(|e| format!("3MF write error: {e}"))?;
            writeln!(w, r#"    <item objectid="{assembly_id}"/>"#)
                .map_err(|e| format!("3MF write error: {e}"))?;
        } else {
            writeln!(w, "  </resources>\n  <build>")
                .map_err(|e| format!("3MF write error: {e}"))?;
            writeln!(w, r#"    <item objectid="{}"/>"#, obj_ids[0])
                .map_err(|e| format!("3MF write error: {e}"))?;
        }
        writeln!(w, "  </build>\n</model>").map_err(|e| format!("3MF write error: {e}"))?;
        w.flush().map_err(|e| format!("3MF flush error: {e}"))?;
        drop(w);
        zf.finish().map_err(|e| format!("3MF finish error: {e}"))?;
    }

    let bytes = out.into_inner();
    if verify {
        let reopened = parse_3mf_bytes(&bytes)
            .map_err(|e| format!("EXPORT_FAILED: round-trip parse failed: {e}"))?;
        if reopened.triangle_count() != scene.triangle_count() {
            return Err(format!(
                "EXPORT_FAILED: triangle count mismatch (expected {}, got {})",
                scene.triangle_count(),
                reopened.triangle_count()
            ));
        }
        let tol = scene.aabb.max_extent() * 1e-5 + 1e-6;
        let d_min = reopened.aabb.min.sub(scene.aabb.min);
        let d_max = reopened.aabb.max.sub(scene.aabb.max);
        if d_min.x.abs() > tol
            || d_min.y.abs() > tol
            || d_min.z.abs() > tol
            || d_max.x.abs() > tol
            || d_max.y.abs() > tol
            || d_max.z.abs() > tol
        {
            return Err("EXPORT_FAILED: bounding box mismatch after round-trip".to_string());
        }
    }
    Ok(bytes)
}

fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[inline(always)]
fn local_name_bytes(name: &[u8]) -> &[u8] {
    match name.iter().rposition(|&b| b == b':') {
        Some(pos) => &name[pos + 1..],
        None => name,
    }
}

#[inline(always)]
fn parse_u32_trimmed(s: &str) -> Option<u32> {
    let bytes = s.trim().as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut val = 0u32;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(d as u32)?;
    }
    Some(val)
}

fn parse_vertex_attrs(
    e: &quick_xml::events::BytesStart<'_>,
    obj_id: &str,
    v_idx: usize,
) -> Result<[f32; 3], String> {
    let (mut x, mut y, mut z) = (None, None, None);
    for attr_res in e.attributes() {
        let attr = attr_res
            .map_err(|err| format!("Malformed attribute on vertex {v_idx} of object '{obj_id}': {err}"))?;
        let val = attr
            .unescape_value()
            .map_err(|err| format!("Invalid XML escape on vertex {v_idx} of object '{obj_id}': {err}"))?;
        let trimmed = val.trim();
        match local_name_bytes(attr.key.as_ref()) {
            b"x" => {
                let parsed: f32 = fast_float2::parse(trimmed.as_bytes()).map_err(|_| {
                    format!("Invalid x='{trimmed}' on vertex {v_idx} of object '{obj_id}'")
                })?;
                x = Some(parsed);
            }
            b"y" => {
                let parsed: f32 = fast_float2::parse(trimmed.as_bytes()).map_err(|_| {
                    format!("Invalid y='{trimmed}' on vertex {v_idx} of object '{obj_id}'")
                })?;
                y = Some(parsed);
            }
            b"z" => {
                let parsed: f32 = fast_float2::parse(trimmed.as_bytes()).map_err(|_| {
                    format!("Invalid z='{trimmed}' on vertex {v_idx} of object '{obj_id}'")
                })?;
                z = Some(parsed);
            }
            _ => {}
        }
    }
    let (Some(xv), Some(yv), Some(zv)) = (x, y, z) else {
        return Err(format!(
            "Vertex {v_idx} of object '{obj_id}' is missing required x/y/z coordinate"
        ));
    };
    if !xv.is_finite() || !yv.is_finite() || !zv.is_finite() {
        return Err(format!(
            "Vertex {v_idx} of object '{obj_id}' has non-finite coordinates"
        ));
    }
    Ok([xv, yv, zv])
}

fn parse_triangle_attrs(
    e: &quick_xml::events::BytesStart<'_>,
    obj_id: &str,
    t_idx: usize,
) -> Result<[u32; 3], String> {
    let (mut v1, mut v2, mut v3) = (None, None, None);
    for attr_res in e.attributes() {
        let attr = attr_res.map_err(|err| {
            format!("Malformed attribute on triangle {t_idx} of object '{obj_id}': {err}")
        })?;
        let val = attr.unescape_value().map_err(|err| {
            format!("Invalid XML escape on triangle {t_idx} of object '{obj_id}': {err}")
        })?;
        match local_name_bytes(attr.key.as_ref()) {
            b"v1" => {
                v1 = Some(parse_u32_trimmed(&val).ok_or_else(|| {
                    format!("Invalid v1='{}' on triangle {t_idx} of object '{obj_id}'", val.trim())
                })?);
            }
            b"v2" => {
                v2 = Some(parse_u32_trimmed(&val).ok_or_else(|| {
                    format!("Invalid v2='{}' on triangle {t_idx} of object '{obj_id}'", val.trim())
                })?);
            }
            b"v3" => {
                v3 = Some(parse_u32_trimmed(&val).ok_or_else(|| {
                    format!("Invalid v3='{}' on triangle {t_idx} of object '{obj_id}'", val.trim())
                })?);
            }
            _ => {}
        }
    }
    let (Some(a), Some(b), Some(c)) = (v1, v2, v3) else {
        return Err(format!(
            "Triangle {t_idx} of object '{obj_id}' is missing required v1/v2/v3 attribute"
        ));
    };
    Ok([a, b, c])
}

fn parse_ref_attrs(
    e: &quick_xml::events::BytesStart<'_>,
    tag: &str,
) -> Result<(String, Affine3MF), String> {
    let mut object_id = None;
    let mut transform = Affine3MF::identity();
    for attr_res in e.attributes() {
        let attr =
            attr_res.map_err(|err| format!("Malformed attribute on <{tag}>: {err}"))?;
        let val = attr
            .unescape_value()
            .map_err(|err| format!("Invalid XML escape on <{tag}>: {err}"))?;
        match local_name_bytes(attr.key.as_ref()) {
            b"objectid" => object_id = Some(val.trim().to_string()),
            b"transform" => transform = Affine3MF::parse_str(&val)?,
            b"path" => {
                if !val.trim().is_empty() {
                    return Err(format!(
                        "Unsupported external 3MF production path '{}' on <{tag}>",
                        val.trim()
                    ));
                }
            }
            _ => {}
        }
    }
    let id = object_id
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("<{tag}> is missing required objectid attribute"))?;
    Ok((id, transform))
}
