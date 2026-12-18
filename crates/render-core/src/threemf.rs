use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufReader, BufWriter, Cursor, Read, Seek, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use quick_xml::events::{BytesStart, Event};
use quick_xml::name::{Namespace, ResolveResult};
use quick_xml::NsReader;
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::math::{Affine3MF, Vec3};
use crate::mesh::{pack_tri_color, unpack_tri_color, Scene};

pub const MAX_COMPONENT_DEPTH: usize = 32;
pub const MAX_TOTAL_TRIANGLES: usize = 20_000_000;
pub const MAX_TOTAL_VERTICES: usize = 20_000_000;

const CORE_NS: &[u8] = b"http://schemas.microsoft.com/3dmanufacturing/core/2015/02";
const MATERIALS_NS: &[u8] = b"http://schemas.microsoft.com/3dmanufacturing/material/2015/02";
const RELS_NS: &[u8] = b"http://schemas.openxmlformats.org/package/2006/relationships";
const REL_TYPE_3DMODEL: &str = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel";

/// Resource limits enforced during 3MF streaming import to prevent zip-bombs,
/// unused-resource memory exhaustion, and exponential component DAG blow-up.
#[derive(Clone, Copy, Debug)]
pub struct ParseLimits {
    pub max_rels_bytes: u64,
    pub max_model_xml_bytes: u64,
    pub max_event_bytes: usize,
    pub max_raw_vertices: usize,
    pub max_raw_triangles: usize,
    pub max_total_vertices: usize,
    pub max_total_triangles: usize,
    pub max_objects: usize,
    pub max_build_items: usize,
    pub max_component_refs: usize,
    pub max_expanded_parts: usize,
    pub max_name_bytes_total: usize,
    pub max_single_name_bytes: usize,
    pub max_component_depth: usize,
    pub max_xml_depth: usize,
}

impl Default for ParseLimits {
    fn default() -> Self {
        Self {
            max_rels_bytes: 1024 * 1024,
            max_model_xml_bytes: 2 * 1024 * 1024 * 1024,
            max_event_bytes: 1024 * 1024,
            max_raw_vertices: MAX_TOTAL_VERTICES,
            max_raw_triangles: MAX_TOTAL_TRIANGLES,
            max_total_vertices: MAX_TOTAL_VERTICES,
            max_total_triangles: MAX_TOTAL_TRIANGLES,
            max_objects: 1_000_000,
            max_build_items: 1_000_000,
            max_component_refs: 2_000_000,
            max_expanded_parts: 1_000_000,
            max_name_bytes_total: 64 * 1024 * 1024,
            max_single_name_bytes: 16 * 1024,
            max_component_depth: MAX_COMPONENT_DEPTH,
            max_xml_depth: 128,
        }
    }
}

/// Reader wrapper that counts decompressed bytes and returns an explicit `InvalidData`
/// error instead of silent EOF when `max_bytes` is exceeded.
struct LimitedReader<R> {
    inner: R,
    read_so_far: u64,
    max_bytes: u64,
    label: &'static str,
}

impl<R: Read> LimitedReader<R> {
    fn new(inner: R, max_bytes: u64, label: &'static str) -> Self {
        Self {
            inner,
            read_so_far: 0,
            max_bytes,
            label,
        }
    }
}

impl<R: Read> Read for LimitedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let n = self.inner.read(buf)?;
        self.read_so_far = self.read_so_far.saturating_add(n as u64);
        if self.read_so_far > self.max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "3MF {} exceeds maximum allowed decompressed size ({} bytes)",
                    self.label, self.max_bytes
                ),
            ));
        }
        Ok(n)
    }
}

/// Per-event bounded `BufRead` wrapper that enforces `max_event_bytes` *during* streaming
/// before `quick_xml` can grow its internal event buffer to gigabytes on a malicious giant
/// XML comment or attribute (Bug #2).
struct EventBoundedBufRead<R: BufRead> {
    inner: R,
    event_bytes: usize,
    max_event_bytes: usize,
    label: &'static str,
}

impl<R: BufRead> EventBoundedBufRead<R> {
    fn new(inner: R, max_event_bytes: usize, label: &'static str) -> Self {
        Self {
            inner,
            event_bytes: 0,
            max_event_bytes,
            label,
        }
    }

    #[inline(always)]
    fn reset_event(&mut self) {
        self.event_bytes = 0;
    }
}

impl<R: BufRead> Read for EventBoundedBufRead<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let avail = self.fill_buf()?;
        let n = avail.len().min(buf.len());
        buf[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl<R: BufRead> BufRead for EventBoundedBufRead<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.event_bytes > self.max_event_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "XML event in {} exceeds maximum allowed size ({} bytes)",
                    self.label, self.max_event_bytes
                ),
            ));
        }
        self.inner.fill_buf()
    }

    fn consume(&mut self, amt: usize) {
        self.event_bytes = self.event_bytes.saturating_add(amt);
        self.inner.consume(amt);
    }
}

const PROP_NONE: u32 = u32::MAX;

/// Compact 20-byte per-triangle property reference (`PROP_NONE` = unset).
#[derive(Clone, Copy)]
struct TriPropRef {
    tri_idx: u32,
    pid: u32,
    p1: u32,
    p2: u32,
    p3: u32,
}

#[derive(Default)]
struct ObjectDef {
    vertices: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    components: Vec<(u32, Affine3MF)>,
    name: Option<String>,
    pid: Option<u32>,
    pindex: Option<u32>,
    tri_props: Vec<TriPropRef>,
    has_mesh: bool,
    has_vertices: bool,
    has_triangles: bool,
    has_components: bool,
}

struct BuildItem {
    object_id: u32,
    transform: Affine3MF,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum XmlNode {
    Model,
    Resources,
    BaseMaterials,
    ColorGroup,
    Object,
    Mesh,
    Vertices,
    Triangles,
    Components,
    Build,
    Ignored,
}

#[derive(Clone, Copy, Debug)]
struct GraphSummary {
    verts: usize,
    tris: usize,
    parts: usize,
    name_bytes: usize,
    max_height: usize,
}

#[derive(Clone, Copy, Debug)]
enum VisitState {
    Visiting,
    Done(GraphSummary),
}

/// Stream-parse a `.3mf` archive from any `Read + Seek` source (e.g. `File` or `Cursor<&[u8]>`).
/// Never materializes the full XML string in RAM.
pub fn parse_3mf_reader<R: Read + Seek>(reader: R) -> Result<Scene, String> {
    parse_3mf_reader_with_limits(reader, ParseLimits::default())
}

pub fn parse_3mf_reader_with_limits<R: Read + Seek>(
    reader: R,
    limits: ParseLimits,
) -> Result<Scene, String> {
    let mut archive =
        ZipArchive::new(reader).map_err(|e| format!("Invalid 3MF ZIP archive: {e}"))?;

    let entry_idx = find_start_model_index(&mut archive, limits)?;
    let file = archive
        .by_index(entry_idx)
        .map_err(|e| format!("Failed opening .model entry: {e}"))?;
    let limited = LimitedReader::new(file, limits.max_model_xml_bytes, ".model XML");
    let buf_cap = limits.max_event_bytes.clamp(1024, 16 * 1024);
    let buf_reader = EventBoundedBufRead::new(
        BufReader::with_capacity(buf_cap, limited),
        limits.max_event_bytes,
        "3MF model",
    );

    parse_model_xml_stream(buf_reader, limits)
}

pub fn parse_3mf_bytes(data: &[u8]) -> Result<Scene, String> {
    parse_3mf_reader(Cursor::new(data))
}

pub fn parse_3mf_bytes_with_limits(data: &[u8], limits: ParseLimits) -> Result<Scene, String> {
    parse_3mf_reader_with_limits(Cursor::new(data), limits)
}

/// Locate the primary `.model` entry using central-directory names only (`file_names()`),
/// avoiding touching unrelated/encrypted ZIP entries.
fn find_start_model_index<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    limits: ParseLimits,
) -> Result<usize, String> {
    let mut rels_idx: Option<usize> = None;
    let mut std_model_idx: Option<usize> = None;
    let mut fallback_models: Vec<(usize, String)> = Vec::new();

    for (i, name) in archive.file_names().enumerate() {
        let trimmed = name.trim_start_matches('/');
        if trimmed.eq_ignore_ascii_case("_rels/.rels") {
            rels_idx = Some(i);
        } else if trimmed.eq_ignore_ascii_case("3d/3dmodel.model") {
            std_model_idx = Some(i);
        } else if Path::new(trimmed)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("model"))
        {
            fallback_models.push((i, name.to_string()));
        }
    }

    if let Some(ri) = rels_idx {
        if let Some(target_path) = parse_rels_start_part(archive, ri, limits)? {
            let norm_target = target_path.trim_start_matches('/');
            let mut matched: Option<usize> = None;
            for (i, name) in archive.file_names().enumerate() {
                if name
                    .trim_start_matches('/')
                    .eq_ignore_ascii_case(norm_target)
                {
                    matched = Some(i);
                    break;
                }
            }
            return matched.ok_or_else(|| {
                format!("3MF _rels/.rels points to missing StartPart '{target_path}'")
            });
        }
    }

    if let Some(idx) = std_model_idx {
        return Ok(idx);
    }

    match fallback_models.len() {
        0 => Err("No .model file found inside 3MF archive".to_string()),
        1 => Ok(fallback_models[0].0),
        n => Err(format!(
            "Ambiguous 3MF archive: found {n} fallback .model entries and no StartPart in _rels/.rels"
        )),
    }
}

fn is_rels_ns(ns: ResolveResult<'_>) -> bool {
    matches!(ns, ResolveResult::Unbound)
        || matches!(ns, ResolveResult::Bound(Namespace(b)) if b == RELS_NS)
}

fn is_core_ns(ns: &ResolveResult<'_>) -> bool {
    matches!(ns, ResolveResult::Unbound)
        || matches!(ns, ResolveResult::Bound(Namespace(b)) if *b == CORE_NS)
}

fn is_materials_ns(ns: &ResolveResult<'_>) -> bool {
    matches!(ns, ResolveResult::Bound(Namespace(b)) if *b == MATERIALS_NS)
}

/// Parse a 3MF sRGB hex color string `#RRGGBB` or `#RRGGBBAA` into `[r, g, b]`.
fn parse_srgb_hex(raw: &str) -> Result<[u8; 3], String> {
    let s = raw.trim();
    let bytes = s.as_bytes();
    if !(bytes.len() == 7 || bytes.len() == 9) || bytes[0] != b'#' {
        return Err(format!(
            "Invalid 3MF sRGB color '{s}' (expected #RRGGBB or #RRGGBBAA)"
        ));
    }
    let hex_byte = |hi: u8, lo: u8| -> Option<u8> {
        let h = match hi {
            b'0'..=b'9' => hi - b'0',
            b'a'..=b'f' => hi - b'a' + 10,
            b'A'..=b'F' => hi - b'A' + 10,
            _ => return None,
        };
        let l = match lo {
            b'0'..=b'9' => lo - b'0',
            b'a'..=b'f' => lo - b'a' + 10,
            b'A'..=b'F' => lo - b'A' + 10,
            _ => return None,
        };
        Some((h << 4) | l)
    };
    let r = hex_byte(bytes[1], bytes[2])
        .ok_or_else(|| format!("Invalid hex red channel in 3MF color '{s}'"))?;
    let g = hex_byte(bytes[3], bytes[4])
        .ok_or_else(|| format!("Invalid hex green channel in 3MF color '{s}'"))?;
    let b = hex_byte(bytes[5], bytes[6])
        .ok_or_else(|| format!("Invalid hex blue channel in 3MF color '{s}'"))?;
    if bytes.len() == 9 && hex_byte(bytes[7], bytes[8]).is_none() {
        return Err(format!("Invalid hex alpha channel in 3MF color '{s}'"));
    }
    Ok([r, g, b])
}

/// Resolve an object's embedded uniform part color and optional per-triangle color overrides.
fn resolve_object_colors(
    obj: &ObjectDef,
    color_groups: &HashMap<u32, Vec<[u8; 3]>>,
) -> (Option<[u8; 3]>, Option<Vec<u32>>) {
    let obj_color = obj
        .pid
        .zip(obj.pindex)
        .and_then(|(pid, pindex)| color_groups.get(&pid)?.get(pindex as usize).copied());

    if obj.tri_props.is_empty() || color_groups.is_empty() {
        return (obj_color, None);
    }

    let mut tri_colors = vec![0u32; obj.triangles.len()];
    let mut any_tri_color = false;
    for tp in &obj.tri_props {
        let pid = if tp.pid != PROP_NONE {
            tp.pid
        } else if let Some(obj_pid) = obj.pid {
            obj_pid
        } else {
            continue;
        };
        let Some(palette) = color_groups.get(&pid) else {
            continue;
        };
        let Some(c1) = palette.get(tp.p1 as usize).copied() else {
            continue;
        };
        // Per 3MF Core Spec §4.2.1.2, omitted p2/p3 default to p1.
        let c2 = if tp.p2 != PROP_NONE {
            palette.get(tp.p2 as usize).copied().unwrap_or(c1)
        } else {
            c1
        };
        let c3 = if tp.p3 != PROP_NONE {
            palette.get(tp.p3 as usize).copied().unwrap_or(c1)
        } else {
            c1
        };
        let rgb = if c2 != c1 || c3 != c1 {
            [
                ((c1[0] as u16 + c2[0] as u16 + c3[0] as u16 + 1) / 3) as u8,
                ((c1[1] as u16 + c2[1] as u16 + c3[1] as u16 + 1) / 3) as u8,
                ((c1[2] as u16 + c2[2] as u16 + c3[2] as u16 + 1) / 3) as u8,
            ]
        } else {
            c1
        };
        let ti = tp.tri_idx as usize;
        if ti < tri_colors.len() {
            tri_colors[ti] = pack_tri_color(rgb);
            any_tri_color = true;
        }
    }

    if any_tri_color {
        (obj_color, Some(tri_colors))
    } else {
        (obj_color, None)
    }
}

fn parse_rels_start_part<R: Read + Seek>(
    archive: &mut ZipArchive<R>,
    rels_idx: usize,
    limits: ParseLimits,
) -> Result<Option<String>, String> {
    let file = archive
        .by_index(rels_idx)
        .map_err(|e| format!("Failed opening _rels/.rels: {e}"))?;
    let limited = LimitedReader::new(file, limits.max_rels_bytes, "_rels/.rels");
    let rels_cap = limits.max_event_bytes.clamp(512, 4 * 1024);
    let bounded = EventBoundedBufRead::new(
        BufReader::with_capacity(rels_cap, limited),
        limits.max_event_bytes,
        "_rels/.rels",
    );
    let mut reader = NsReader::from_reader(bounded);
    reader.config_mut().check_end_names = true;
    let mut buf = Vec::with_capacity(1024);
    let mut depth: usize = 0;
    let mut start_target: Option<String> = None;

    loop {
        buf.clear();
        reader.get_mut().reset_event();
        let (ns, event) = reader
            .read_resolved_event_into(&mut buf)
            .map_err(|e| format!("XML parse error in _rels/.rels: {e}"))?;
        let mut hit_eof = false;
        match event {
            Event::Start(ref e) | Event::Empty(ref e) => {
                let is_start = matches!(event, Event::Start(_));
                if is_start {
                    depth += 1;
                    if depth > limits.max_xml_depth {
                        return Err("XML nesting depth exceeded in _rels/.rels".to_string());
                    }
                }
                if is_rels_ns(ns) && e.local_name().as_ref() == b"Relationship" {
                    let mut rel_type: Option<String> = None;
                    let mut target: Option<String> = None;
                    let mut target_mode: Option<String> = None;
                    for attr_res in e.attributes() {
                        let attr = attr_res
                            .map_err(|err| format!("Malformed attribute in _rels/.rels: {err}"))?;
                        if attr.key.prefix().is_some() {
                            continue;
                        }
                        let val = attr
                            .unescape_value()
                            .map_err(|err| format!("Invalid XML escape in _rels/.rels: {err}"))?;
                        match attr.key.local_name().as_ref() {
                            b"Type" => rel_type = Some(val.trim().to_string()),
                            b"Target" => target = Some(val.trim().to_string()),
                            b"TargetMode" => target_mode = Some(val.trim().to_string()),
                            _ => {}
                        }
                    }
                    if rel_type.as_deref() == Some(REL_TYPE_3DMODEL) {
                        if let Some(ref mode) = target_mode {
                            if !mode.eq_ignore_ascii_case("Internal") {
                                return Err(format!(
                                    "Unsupported 3MF StartPart TargetMode '{mode}' in _rels/.rels"
                                ));
                            }
                        }
                        let t = target.filter(|s| !s.is_empty()).ok_or_else(|| {
                            "3MF 3dmodel Relationship in _rels/.rels missing Target".to_string()
                        })?;
                        if let Some(ref prev) = start_target {
                            if !prev.eq_ignore_ascii_case(&t) {
                                return Err(format!(
                                    "Ambiguous _rels/.rels: multiple 3dmodel StartPart targets ('{prev}' and '{t}')"
                                ));
                            }
                        } else {
                            start_target = Some(t);
                        }
                    }
                }
            }
            Event::End(_) => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| "Unexpected closing tag in _rels/.rels".to_string())?;
            }
            Event::Eof => {
                if depth != 0 {
                    return Err("Truncated XML document in _rels/.rels (unclosed tags)".to_string());
                }
                hit_eof = true;
            }
            _ => {}
        }
        if buf.len() > limits.max_event_bytes {
            return Err("XML event in _rels/.rels exceeds maximum allowed size".to_string());
        }
        if hit_eof {
            break;
        }
    }
    Ok(start_target)
}

fn unit_to_mm_scale(unit: &str) -> Result<f64, String> {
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

fn parse_model_xml_stream<R: std::io::BufRead>(
    reader_src: EventBoundedBufRead<R>,
    limits: ParseLimits,
) -> Result<Scene, String> {
    let mut reader = NsReader::from_reader(reader_src);
    reader.config_mut().trim_text(false);
    reader.config_mut().check_end_names = true;

    let mut buf = Vec::with_capacity(4 * 1024);
    let mut stack: Vec<XmlNode> = Vec::with_capacity(16);
    let mut saw_model_root = false;
    let mut saw_model_end = false;
    let mut saw_resources = false;
    let mut saw_build = false;

    let mut objects: HashMap<u32, ObjectDef> = HashMap::new();
    let mut color_groups: HashMap<u32, Vec<[u8; 3]>> = HashMap::new();
    let mut build_items: Vec<BuildItem> = Vec::new();
    let mut unit_scale: f64 = 1.0;

    let mut current_obj_id: Option<u32> = None;
    let mut current_obj: Option<ObjectDef> = None;
    let mut current_color_group_id: Option<u32> = None;
    let mut current_color_group: Option<Vec<[u8; 3]>> = None;

    let mut raw_vertices_total: usize = 0;
    let mut raw_triangles_total: usize = 0;
    let mut raw_component_refs_total: usize = 0;
    let mut raw_name_bytes_total: usize = 0;
    let mut raw_colors_total: usize = 0;

    loop {
        buf.clear();
        reader.get_mut().reset_event();
        let (ns, event) = match reader.read_resolved_event_into(&mut buf) {
            Ok(v) => v,
            Err(e) => {
                return Err(format!(
                    "XML parse error in 3MF model at byte {}: {e}",
                    reader.buffer_position()
                ));
            }
        };
        let mut hit_eof = false;
        match event {
            Event::Start(ref e) => {
                if stack.len() >= limits.max_xml_depth {
                    return Err(format!(
                        "3MF XML nesting exceeds maximum depth ({})",
                        limits.max_xml_depth
                    ));
                }
                let node = handle_open_element(
                    ns,
                    e,
                    false,
                    &stack,
                    &mut saw_model_root,
                    saw_model_end,
                    &mut saw_resources,
                    &mut saw_build,
                    &mut unit_scale,
                    &mut current_obj_id,
                    &mut current_obj,
                    &mut current_color_group_id,
                    &mut current_color_group,
                    &mut objects,
                    &mut color_groups,
                    &mut build_items,
                    &mut raw_vertices_total,
                    &mut raw_triangles_total,
                    &mut raw_component_refs_total,
                    &mut raw_name_bytes_total,
                    &mut raw_colors_total,
                    limits,
                )?;
                stack.push(node);
            }
            Event::Empty(ref e) => {
                let _ = handle_open_element(
                    ns,
                    e,
                    true,
                    &stack,
                    &mut saw_model_root,
                    saw_model_end,
                    &mut saw_resources,
                    &mut saw_build,
                    &mut unit_scale,
                    &mut current_obj_id,
                    &mut current_obj,
                    &mut current_color_group_id,
                    &mut current_color_group,
                    &mut objects,
                    &mut color_groups,
                    &mut build_items,
                    &mut raw_vertices_total,
                    &mut raw_triangles_total,
                    &mut raw_component_refs_total,
                    &mut raw_name_bytes_total,
                    &mut raw_colors_total,
                    limits,
                )?;
            }
            Event::End(_) => {
                let Some(popped) = stack.pop() else {
                    return Err("Unexpected closing tag in 3MF model".to_string());
                };
                match popped {
                    XmlNode::Object => {
                        if let (Some(id), Some(obj)) = (current_obj_id.take(), current_obj.take()) {
                            if objects.contains_key(&id) || color_groups.contains_key(&id) {
                                return Err(format!("Duplicate 3MF resource id '{id}'"));
                            }
                            objects.insert(id, obj);
                        }
                    }
                    XmlNode::BaseMaterials | XmlNode::ColorGroup => {
                        if let (Some(id), Some(group)) =
                            (current_color_group_id.take(), current_color_group.take())
                        {
                            if objects.contains_key(&id) || color_groups.contains_key(&id) {
                                return Err(format!("Duplicate 3MF resource id '{id}'"));
                            }
                            color_groups.insert(id, group);
                        }
                    }
                    XmlNode::Model => {
                        saw_model_end = true;
                    }
                    _ => {}
                }
            }
            Event::Eof => {
                if !stack.is_empty() || !saw_model_root || !saw_model_end {
                    return Err(
                        "Truncated or incomplete 3MF XML document (unclosed <model> or child elements)"
                            .to_string(),
                    );
                }
                hit_eof = true;
            }
            _ => {}
        }
        if buf.len() > limits.max_event_bytes {
            return Err(format!(
                "XML event in 3MF model exceeds maximum allowed size ({} bytes)",
                limits.max_event_bytes
            ));
        }
        if hit_eof {
            break;
        }
    }

    if build_items.is_empty() {
        return Err("3MF file contains no <build> items".to_string());
    }

    // Apply unit scale in f64 without premature f32 rounding:
    // keep raw vertices unscaled until final transform composition (`unit_tf`),
    // and scale translation components of component/item transforms in f64.
    let has_unit_scale = (unit_scale - 1.0).abs() > 1e-12;
    let unit_tf = Affine3MF::uniform_scale(unit_scale);

    // Pre-validate object graph with O(V + E) memoization: detects cycles, missing refs,
    // depth overflow, geometry blow-up, and name-cloning blow-up even on shared empty DAGs.
    let mut visit_state: HashMap<u32, VisitState> = HashMap::with_capacity(objects.len());
    let mut total_verts = 0usize;
    let mut total_tris = 0usize;
    let mut total_parts = 0usize;
    let mut total_name_bytes = 0usize;

    for item in &build_items {
        let summary = validate_object_graph(item.object_id, &objects, &mut visit_state, limits, 0)?;
        if summary.max_height > limits.max_component_depth {
            return Err(format!(
                "3MF component nesting exceeds maximum depth ({})",
                limits.max_component_depth
            ));
        }
        total_verts = total_verts
            .checked_add(summary.verts)
            .ok_or_else(|| "3MF vertex count overflow".to_string())?;
        total_tris = total_tris
            .checked_add(summary.tris)
            .ok_or_else(|| "3MF triangle count overflow".to_string())?;
        total_parts = total_parts
            .checked_add(summary.parts)
            .ok_or_else(|| "3MF part count overflow".to_string())?;
        total_name_bytes = total_name_bytes
            .checked_add(summary.name_bytes)
            .ok_or_else(|| "3MF expanded name budget overflow".to_string())?;

        if total_verts > limits.max_total_vertices || total_tris > limits.max_total_triangles {
            return Err(format!(
                "Expanded 3MF scene exceeds geometry limits ({} verts / {} tris)",
                limits.max_total_vertices, limits.max_total_triangles
            ));
        }
        if total_parts > limits.max_expanded_parts {
            return Err(format!(
                "Expanded 3MF scene exceeds maximum part count ({})",
                limits.max_expanded_parts
            ));
        }
        if total_name_bytes > limits.max_name_bytes_total {
            return Err(format!(
                "Expanded 3MF scene exceeds maximum name memory budget ({} bytes)",
                limits.max_name_bytes_total
            ));
        }
    }

    if total_tris == 0 {
        return Err("3MF file contains no valid triangles".to_string());
    }

    // Zero-extra-copy fast path: single mesh object referenced once (even with transform/unit scale!).
    // Transform vertices and reflection winding in-place, then move Vecs straight into Scene.
    if build_items.len() == 1 {
        let item = &build_items[0];
        if objects
            .get(&item.object_id)
            .is_some_and(|o| o.components.is_empty() && !o.triangles.is_empty())
        {
            if let Some(mut obj) = objects.remove(&item.object_id) {
                drop(objects);
                let combined = if has_unit_scale {
                    let item_tf = item.transform.with_scaled_translation(unit_scale);
                    unit_tf.then(&item_tf)
                } else {
                    item.transform
                };
                if !combined.is_finite() {
                    return Err("3MF combined transform overflowed f64".to_string());
                }
                if !combined.is_identity() {
                    for (vi, v) in obj.vertices.iter_mut().enumerate() {
                        let tp = combined.transform_point(Vec3::from_array(*v));
                        if !tp.is_finite() {
                            return Err(format!(
                                "Transformed vertex {vi} of object '{}' is non-finite",
                                item.object_id
                            ));
                        }
                        *v = tp.to_array();
                    }
                    if combined.is_reflection() {
                        for tri in &mut obj.triangles {
                            tri.swap(1, 2);
                        }
                    }
                }
                let (obj_color, tri_colors) = resolve_object_colors(&obj, &color_groups);
                maybe_shrink_vec(&mut obj.vertices);
                maybe_shrink_vec(&mut obj.triangles);
                let mut scene = Scene::from_owned_mesh(obj.vertices, obj.triangles, 0, obj.name)?;
                scene.parts[0].color = obj_color;
                if let Some(tc) = tri_colors {
                    scene.tri_colors = tc;
                }
                return Ok(scene);
            }
        }
    }

    // Drop unreachable objects before emitting to reduce peak RAM on assemblies with unused defs.
    let reachable_ids: HashSet<u32> = visit_state.keys().copied().collect();
    objects.retain(|id, _| reachable_ids.contains(id));

    let mut scene = Scene::new();
    scene
        .vertices
        .try_reserve_exact(total_verts)
        .map_err(|_| "Out of memory allocating 3MF vertices".to_string())?;
    scene
        .indices
        .try_reserve_exact(total_tris)
        .map_err(|_| "Out of memory allocating 3MF triangles".to_string())?;
    let mut part_counter = 0u32;

    for item in &build_items {
        let item_tf = if has_unit_scale {
            item.transform.with_scaled_translation(unit_scale)
        } else {
            item.transform
        };
        emit_object(
            item.object_id,
            &objects,
            &color_groups,
            &visit_state,
            &item_tf,
            has_unit_scale,
            unit_scale,
            &unit_tf,
            &mut part_counter,
            &mut scene,
            0,
            limits.max_component_depth,
        )?;
    }

    if scene.is_empty() {
        return Err("3MF file contains no valid triangles".to_string());
    }
    Ok(scene)
}

#[inline]
fn maybe_shrink_vec<T>(v: &mut Vec<T>) {
    // Shrink only if wasted tail is substantial (>12.5% and >64 KiB) to avoid pointless reallocs.
    let len = v.len();
    let cap = v.capacity();
    if cap > len && (cap - len) * std::mem::size_of::<T>() > 64 * 1024 && cap > len + len / 8 {
        v.shrink_to_fit();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_open_element(
    ns: ResolveResult<'_>,
    e: &BytesStart<'_>,
    is_empty: bool,
    stack: &[XmlNode],
    saw_model_root: &mut bool,
    saw_model_end: bool,
    saw_resources: &mut bool,
    saw_build: &mut bool,
    unit_scale: &mut f64,
    current_obj_id: &mut Option<u32>,
    current_obj: &mut Option<ObjectDef>,
    current_color_group_id: &mut Option<u32>,
    current_color_group: &mut Option<Vec<[u8; 3]>>,
    objects: &mut HashMap<u32, ObjectDef>,
    color_groups: &mut HashMap<u32, Vec<[u8; 3]>>,
    build_items: &mut Vec<BuildItem>,
    raw_vertices_total: &mut usize,
    raw_triangles_total: &mut usize,
    raw_component_refs_total: &mut usize,
    raw_name_bytes_total: &mut usize,
    raw_colors_total: &mut usize,
    limits: ParseLimits,
) -> Result<XmlNode, String> {
    let parent = stack.last().copied();
    // Inside an ignored foreign/metadata subtree, keep ignoring children.
    if parent == Some(XmlNode::Ignored) {
        return Ok(XmlNode::Ignored);
    }

    // Handle 3MF Materials Extension elements (`<m:colorgroup>`, `<m:color>`).
    if is_materials_ns(&ns) {
        return match e.local_name().as_ref() {
            b"colorgroup" => {
                if parent != Some(XmlNode::Resources) {
                    return Ok(XmlNode::Ignored);
                }
                if color_groups.len() >= limits.max_objects {
                    return Err(format!(
                        "3MF exceeds maximum material/color group count ({})",
                        limits.max_objects
                    ));
                }
                let mut id: Option<u32> = None;
                for attr_res in e.attributes() {
                    let attr = attr_res
                        .map_err(|err| format!("Malformed attribute on <colorgroup>: {err}"))?;
                    if attr.key.prefix().is_some() {
                        continue;
                    }
                    if attr.key.local_name().as_ref() == b"id" {
                        let val = attr
                            .unescape_value()
                            .map_err(|err| format!("Invalid XML escape on <colorgroup>: {err}"))?;
                        id = Some(parse_positive_id(&val, "<colorgroup> id")?);
                    }
                }
                let gid = id.ok_or_else(|| "<colorgroup> missing id attribute".to_string())?;
                if objects.contains_key(&gid) || color_groups.contains_key(&gid) {
                    return Err(format!("Duplicate 3MF resource id '{gid}'"));
                }
                if is_empty {
                    color_groups.insert(gid, Vec::new());
                } else {
                    *current_color_group_id = Some(gid);
                    *current_color_group = Some(Vec::new());
                }
                Ok(XmlNode::ColorGroup)
            }
            b"color" => {
                if parent != Some(XmlNode::ColorGroup) {
                    return Ok(XmlNode::Ignored);
                }
                *raw_colors_total = raw_colors_total.saturating_add(1);
                if *raw_colors_total > limits.max_raw_vertices {
                    return Err("3MF exceeds maximum color entry limit".to_string());
                }
                let mut rgb: Option<[u8; 3]> = None;
                for attr_res in e.attributes() {
                    let attr =
                        attr_res.map_err(|err| format!("Malformed attribute on <color>: {err}"))?;
                    if attr.key.prefix().is_some() {
                        continue;
                    }
                    if attr.key.local_name().as_ref() == b"color" {
                        let val = attr
                            .unescape_value()
                            .map_err(|err| format!("Invalid XML escape on <color>: {err}"))?;
                        rgb = Some(parse_srgb_hex(&val)?);
                    }
                }
                let rgb = rgb.ok_or_else(|| "<color> missing color attribute".to_string())?;
                if let Some(group) = current_color_group.as_mut() {
                    group.push(rgb);
                }
                Ok(XmlNode::Ignored)
            }
            _ => Ok(XmlNode::Ignored),
        };
    }

    // Foreign-namespace elements are ignored (except root must be core <model>).
    if !is_core_ns(&ns) {
        if parent.is_none() {
            return Err("3MF root element is not in the 3MF Core namespace".to_string());
        }
        return Ok(XmlNode::Ignored);
    }

    match e.local_name().as_ref() {
        b"model" => {
            if parent.is_some() || *saw_model_root || saw_model_end {
                return Err("Unexpected or duplicate <model> root element".to_string());
            }
            if is_empty {
                return Err("Empty <model/> element has no <build> items".to_string());
            }
            *saw_model_root = true;
            let mut saw_unit = false;
            let mut materials_prefixes: Vec<String> = Vec::new();
            let mut required_exts: Option<String> = None;
            for attr_res in e.attributes() {
                let attr =
                    attr_res.map_err(|err| format!("Malformed attribute on <model>: {err}"))?;
                let val = attr
                    .unescape_value()
                    .map_err(|err| format!("Invalid XML escape on <model>: {err}"))?;
                if let Some(prefix) = attr.key.prefix() {
                    if prefix.as_ref() == b"xmlns" && val.as_bytes() == MATERIALS_NS {
                        if let Ok(local) = std::str::from_utf8(attr.key.local_name().as_ref()) {
                            materials_prefixes.push(local.to_string());
                        }
                    }
                    continue;
                }
                match attr.key.local_name().as_ref() {
                    b"unit" => {
                        if saw_unit {
                            return Err("Duplicate unit attribute on <model>".to_string());
                        }
                        saw_unit = true;
                        *unit_scale = unit_to_mm_scale(&val)?;
                    }
                    b"requiredextensions" => {
                        required_exts = Some(val.into_owned());
                    }
                    _ => {}
                }
            }
            if let Some(req_raw) = required_exts {
                for tok in req_raw.split_ascii_whitespace() {
                    if !materials_prefixes.iter().any(|p| p == tok) {
                        return Err(format!(
                            "Unsupported 3MF requiredextensions '{tok}' (supported: core + materials)"
                        ));
                    }
                }
            }
            Ok(XmlNode::Model)
        }
        b"resources" => {
            if parent != Some(XmlNode::Model) {
                return Err("<resources> is only valid directly inside <model>".to_string());
            }
            if *saw_resources {
                return Err("3MF <model> contains duplicate <resources> element".to_string());
            }
            *saw_resources = true;
            Ok(XmlNode::Resources)
        }
        b"basematerials" => {
            if parent != Some(XmlNode::Resources) {
                return Ok(XmlNode::Ignored);
            }
            if color_groups.len() >= limits.max_objects {
                return Err(format!(
                    "3MF exceeds maximum material/color group count ({})",
                    limits.max_objects
                ));
            }
            let mut id: Option<u32> = None;
            for attr_res in e.attributes() {
                let attr = attr_res
                    .map_err(|err| format!("Malformed attribute on <basematerials>: {err}"))?;
                if attr.key.prefix().is_some() {
                    continue;
                }
                if attr.key.local_name().as_ref() == b"id" {
                    let val = attr
                        .unescape_value()
                        .map_err(|err| format!("Invalid XML escape on <basematerials>: {err}"))?;
                    id = Some(parse_positive_id(&val, "<basematerials> id")?);
                }
            }
            let gid = id.ok_or_else(|| "<basematerials> missing id attribute".to_string())?;
            if objects.contains_key(&gid) || color_groups.contains_key(&gid) {
                return Err(format!("Duplicate 3MF resource id '{gid}'"));
            }
            if is_empty {
                color_groups.insert(gid, Vec::new());
            } else {
                *current_color_group_id = Some(gid);
                *current_color_group = Some(Vec::new());
            }
            Ok(XmlNode::BaseMaterials)
        }
        b"base" => {
            if parent != Some(XmlNode::BaseMaterials) {
                return Ok(XmlNode::Ignored);
            }
            *raw_colors_total = raw_colors_total.saturating_add(1);
            if *raw_colors_total > limits.max_raw_vertices {
                return Err("3MF exceeds maximum base material entry limit".to_string());
            }
            let mut rgb: Option<[u8; 3]> = None;
            for attr_res in e.attributes() {
                let attr =
                    attr_res.map_err(|err| format!("Malformed attribute on <base>: {err}"))?;
                if attr.key.prefix().is_some() {
                    continue;
                }
                if attr.key.local_name().as_ref() == b"displaycolor" {
                    let val = attr
                        .unescape_value()
                        .map_err(|err| format!("Invalid XML escape on <base>: {err}"))?;
                    rgb = Some(parse_srgb_hex(&val)?);
                }
            }
            let rgb = rgb.ok_or_else(|| "<base> missing displaycolor attribute".to_string())?;
            if let Some(group) = current_color_group.as_mut() {
                group.push(rgb);
            }
            Ok(XmlNode::Ignored)
        }
        b"object" => {
            if parent != Some(XmlNode::Resources) {
                return Err("<object> is only valid directly inside <resources>".to_string());
            }
            if objects.len() >= limits.max_objects {
                return Err(format!(
                    "3MF exceeds maximum object count ({})",
                    limits.max_objects
                ));
            }
            let mut id: Option<u32> = None;
            let mut name: Option<String> = None;
            let mut pid: Option<u32> = None;
            let mut pindex: Option<u32> = None;
            for attr_res in e.attributes() {
                let attr =
                    attr_res.map_err(|err| format!("Malformed attribute on <object>: {err}"))?;
                if attr.key.prefix().is_some() {
                    continue;
                }
                let val = attr
                    .unescape_value()
                    .map_err(|err| format!("Invalid XML escape on <object>: {err}"))?;
                match attr.key.local_name().as_ref() {
                    b"id" => {
                        if id.is_some() {
                            return Err("Duplicate id attribute on <object>".to_string());
                        }
                        id = Some(parse_positive_id(&val, "<object> id")?);
                    }
                    b"name" => {
                        if name.is_some() {
                            return Err("Duplicate name attribute on <object>".to_string());
                        }
                        let s = val.into_owned();
                        if s.len() > limits.max_single_name_bytes {
                            return Err(format!(
                                "<object> name exceeds maximum length ({} bytes)",
                                limits.max_single_name_bytes
                            ));
                        }
                        *raw_name_bytes_total = raw_name_bytes_total
                            .checked_add(s.len())
                            .ok_or_else(|| "3MF name memory budget overflow".to_string())?;
                        if *raw_name_bytes_total > limits.max_name_bytes_total {
                            return Err(format!(
                                "3MF exceeds maximum total name memory ({} bytes)",
                                limits.max_name_bytes_total
                            ));
                        }
                        name = Some(s);
                    }
                    b"pid" => {
                        pid = Some(parse_positive_id(&val, "<object> pid")?);
                    }
                    b"pindex" => {
                        pindex =
                            Some(parse_u32_trimmed(&val).ok_or_else(|| {
                                format!("Invalid <object> pindex '{}'", val.trim())
                            })?);
                    }
                    _ => {}
                }
            }
            let obj_id = id.ok_or_else(|| "<object> missing id attribute".to_string())?;
            if objects.contains_key(&obj_id) || color_groups.contains_key(&obj_id) {
                return Err(format!("Duplicate 3MF resource id '{obj_id}'"));
            }
            let def = ObjectDef {
                name,
                pid,
                pindex,
                ..ObjectDef::default()
            };
            if is_empty {
                objects.insert(obj_id, def);
            } else {
                *current_obj_id = Some(obj_id);
                *current_obj = Some(def);
            }
            Ok(XmlNode::Object)
        }
        b"mesh" => {
            if parent != Some(XmlNode::Object) {
                return Err("<mesh> is only valid directly inside <object>".to_string());
            }
            if let Some(obj) = current_obj.as_mut() {
                if obj.has_components {
                    return Err(format!(
                        "3MF object '{}' cannot contain both <mesh> and <components>",
                        current_obj_id.unwrap_or(0)
                    ));
                }
                if obj.has_mesh {
                    return Err(format!(
                        "3MF object '{}' contains duplicate <mesh> element",
                        current_obj_id.unwrap_or(0)
                    ));
                }
                obj.has_mesh = true;
            }
            Ok(XmlNode::Mesh)
        }
        b"vertices" => {
            if parent != Some(XmlNode::Mesh) {
                return Err("<vertices> is only valid directly inside <mesh>".to_string());
            }
            if let Some(obj) = current_obj.as_mut() {
                if obj.has_vertices {
                    return Err(format!(
                        "3MF object '{}' <mesh> contains duplicate <vertices> element",
                        current_obj_id.unwrap_or(0)
                    ));
                }
                obj.has_vertices = true;
            }
            Ok(XmlNode::Vertices)
        }
        b"triangles" => {
            if parent != Some(XmlNode::Mesh) {
                return Err("<triangles> is only valid directly inside <mesh>".to_string());
            }
            if let Some(obj) = current_obj.as_mut() {
                if obj.has_triangles {
                    return Err(format!(
                        "3MF object '{}' <mesh> contains duplicate <triangles> element",
                        current_obj_id.unwrap_or(0)
                    ));
                }
                obj.has_triangles = true;
            }
            Ok(XmlNode::Triangles)
        }
        b"components" => {
            if parent != Some(XmlNode::Object) {
                return Err("<components> is only valid directly inside <object>".to_string());
            }
            if let Some(obj) = current_obj.as_mut() {
                if obj.has_mesh {
                    return Err(format!(
                        "3MF object '{}' cannot contain both <mesh> and <components>",
                        current_obj_id.unwrap_or(0)
                    ));
                }
                if obj.has_components {
                    return Err(format!(
                        "3MF object '{}' contains duplicate <components> element",
                        current_obj_id.unwrap_or(0)
                    ));
                }
                obj.has_components = true;
            }
            Ok(XmlNode::Components)
        }
        b"vertex" => {
            if parent != Some(XmlNode::Vertices) {
                return Err("<vertex> is only valid directly inside <vertices>".to_string());
            }
            *raw_vertices_total = raw_vertices_total
                .checked_add(1)
                .ok_or_else(|| "3MF raw vertex count overflow".to_string())?;
            if *raw_vertices_total > limits.max_raw_vertices {
                return Err(format!(
                    "3MF exceeds maximum raw vertex limit ({})",
                    limits.max_raw_vertices
                ));
            }
            if let Some(obj) = current_obj.as_mut() {
                let v_idx = obj.vertices.len();
                let v = parse_vertex_attrs(e, current_obj_id.unwrap_or(0), v_idx)?;
                obj.vertices.push(v);
            }
            Ok(XmlNode::Ignored)
        }
        b"triangle" => {
            if parent != Some(XmlNode::Triangles) {
                return Err("<triangle> is only valid directly inside <triangles>".to_string());
            }
            *raw_triangles_total = raw_triangles_total
                .checked_add(1)
                .ok_or_else(|| "3MF raw triangle count overflow".to_string())?;
            if *raw_triangles_total > limits.max_raw_triangles {
                return Err(format!(
                    "3MF exceeds maximum raw triangle limit ({})",
                    limits.max_raw_triangles
                ));
            }
            if let Some(obj) = current_obj.as_mut() {
                let t_idx = obj.triangles.len();
                let (tri, prop_ref) = parse_triangle_attrs(e, current_obj_id.unwrap_or(0), t_idx)?;
                obj.triangles.push(tri);
                if let Some(pr) = prop_ref {
                    obj.tri_props.push(pr);
                }
            }
            Ok(XmlNode::Ignored)
        }
        b"component" => {
            if parent != Some(XmlNode::Components) {
                return Err("<component> is only valid directly inside <components>".to_string());
            }
            *raw_component_refs_total = raw_component_refs_total
                .checked_add(1)
                .ok_or_else(|| "3MF component reference count overflow".to_string())?;
            if *raw_component_refs_total > limits.max_component_refs {
                return Err(format!(
                    "3MF exceeds maximum component reference limit ({})",
                    limits.max_component_refs
                ));
            }
            if let Some(obj) = current_obj.as_mut() {
                let comp = parse_ref_attrs(e, "component")?;
                obj.components.push(comp);
            }
            Ok(XmlNode::Ignored)
        }
        b"build" => {
            if parent != Some(XmlNode::Model) {
                return Err("<build> is only valid directly inside <model>".to_string());
            }
            if *saw_build {
                return Err("3MF <model> contains duplicate <build> element".to_string());
            }
            *saw_build = true;
            Ok(XmlNode::Build)
        }
        b"item" => {
            if parent != Some(XmlNode::Build) {
                return Err("<item> is only valid directly inside <build>".to_string());
            }
            if build_items.len() >= limits.max_build_items {
                return Err(format!(
                    "3MF exceeds maximum build item limit ({})",
                    limits.max_build_items
                ));
            }
            let (object_id, transform) = parse_ref_attrs(e, "item")?;
            build_items.push(BuildItem {
                object_id,
                transform,
            });
            Ok(XmlNode::Ignored)
        }
        _ => {
            if parent.is_none() {
                return Err("3MF root element must be <model>".to_string());
            }
            // Allow metadata / basematerials / other optional non-geometry core containers.
            Ok(XmlNode::Ignored)
        }
    }
}

fn validate_object_graph(
    id: u32,
    objects: &HashMap<u32, ObjectDef>,
    state: &mut HashMap<u32, VisitState>,
    limits: ParseLimits,
    depth: usize,
) -> Result<GraphSummary, String> {
    if depth > limits.max_component_depth {
        return Err(format!(
            "3MF component nesting exceeds maximum depth ({})",
            limits.max_component_depth
        ));
    }
    if let Some(&st) = state.get(&id) {
        return match st {
            VisitState::Visiting => Err(format!(
                "Cyclic 3MF component reference involving object '{id}'"
            )),
            VisitState::Done(summary) => {
                if depth.saturating_add(summary.max_height) > limits.max_component_depth {
                    return Err(format!(
                        "3MF component nesting exceeds maximum depth ({})",
                        limits.max_component_depth
                    ));
                }
                Ok(summary)
            }
        };
    }

    let obj = objects
        .get(&id)
        .ok_or_else(|| format!("3MF references missing object id '{id}'"))?;

    state.insert(id, VisitState::Visiting);

    let mut summary = if !obj.triangles.is_empty() {
        GraphSummary {
            verts: obj.vertices.len(),
            tris: obj.triangles.len(),
            parts: 1,
            name_bytes: obj.name.as_ref().map_or(0, String::len),
            max_height: 0,
        }
    } else {
        GraphSummary {
            verts: 0,
            tris: 0,
            parts: 0,
            name_bytes: 0,
            max_height: 0,
        }
    };

    for &(child_id, _) in &obj.components {
        let child = validate_object_graph(child_id, objects, state, limits, depth + 1)?;
        let child_height = child
            .max_height
            .checked_add(1)
            .ok_or_else(|| "3MF component depth overflow".to_string())?;
        if child_height > limits.max_component_depth {
            return Err(format!(
                "3MF component nesting exceeds maximum depth ({})",
                limits.max_component_depth
            ));
        }
        summary.max_height = summary.max_height.max(child_height);
        summary.verts = summary
            .verts
            .checked_add(child.verts)
            .ok_or_else(|| "3MF vertex count overflow".to_string())?;
        summary.tris = summary
            .tris
            .checked_add(child.tris)
            .ok_or_else(|| "3MF triangle count overflow".to_string())?;
        summary.parts = summary
            .parts
            .checked_add(child.parts)
            .ok_or_else(|| "3MF part count overflow".to_string())?;
        summary.name_bytes = summary
            .name_bytes
            .checked_add(child.name_bytes)
            .ok_or_else(|| "3MF name memory budget overflow".to_string())?;

        if summary.verts > limits.max_total_vertices || summary.tris > limits.max_total_triangles {
            return Err(format!(
                "Expanded 3MF scene exceeds geometry limits ({} verts / {} tris)",
                limits.max_total_vertices, limits.max_total_triangles
            ));
        }
        if summary.parts > limits.max_expanded_parts {
            return Err(format!(
                "Expanded 3MF scene exceeds maximum part count ({})",
                limits.max_expanded_parts
            ));
        }
        if summary.name_bytes > limits.max_name_bytes_total {
            return Err(format!(
                "Expanded 3MF scene exceeds maximum name memory budget ({} bytes)",
                limits.max_name_bytes_total
            ));
        }
    }

    state.insert(id, VisitState::Done(summary));
    Ok(summary)
}

#[allow(clippy::too_many_arguments)]
fn emit_object(
    id: u32,
    objects: &HashMap<u32, ObjectDef>,
    color_groups: &HashMap<u32, Vec<[u8; 3]>>,
    visit_state: &HashMap<u32, VisitState>,
    transform: &Affine3MF,
    has_unit_scale: bool,
    unit_scale: f64,
    unit_tf: &Affine3MF,
    part_counter: &mut u32,
    scene: &mut Scene,
    depth: usize,
    max_depth: usize,
) -> Result<(), String> {
    if depth > max_depth {
        return Err(format!(
            "3MF component nesting exceeds maximum depth ({max_depth})"
        ));
    }
    // Skip empty subgraphs completely so shared empty DAGs never cause exponential work.
    if let Some(VisitState::Done(summary)) = visit_state.get(&id) {
        if summary.tris == 0 {
            return Ok(());
        }
    }
    let obj = objects
        .get(&id)
        .ok_or_else(|| format!("3MF references missing object id '{id}'"))?;

    if !obj.triangles.is_empty() {
        let part_idx = *part_counter;
        *part_counter += 1;
        let final_tf = if has_unit_scale {
            unit_tf.then(transform)
        } else {
            *transform
        };
        if !final_tf.is_finite() {
            return Err(format!(
                "Combined transform for 3MF object '{id}' overflowed f64"
            ));
        }
        let (obj_color, tri_colors) = resolve_object_colors(obj, color_groups);
        scene.push_transformed_part_colored(
            &obj.vertices,
            &obj.triangles,
            &final_tf,
            part_idx,
            obj.name.clone(),
            obj_color,
            tri_colors.as_deref(),
        )?;
    }

    for &(child_id, ref raw_child_tf) in &obj.components {
        let child_tf = if has_unit_scale {
            raw_child_tf.with_scaled_translation(unit_scale)
        } else {
            *raw_child_tf
        };
        let combined = child_tf.then(transform);
        emit_object(
            child_id,
            objects,
            color_groups,
            visit_state,
            &combined,
            has_unit_scale,
            unit_scale,
            unit_tf,
            part_counter,
            scene,
            depth + 1,
            max_depth,
        )?;
    }
    Ok(())
}

/// Check if a part mesh is a closed, consistently oriented 2-manifold with positive signed volume
/// (required by 3MF Core §4.1 for `type="model"`; otherwise `type="surface"` is emitted).
/// Uses a packed `Vec<u64>` sort instead of `HashMap` for ~10x faster export on large meshes.
fn is_closed_oriented_model(vertices: &[[f32; 3]], tris: &[[u32; 3]], v_base: u32) -> bool {
    if tris.len() < 4 || vertices.len() > (1usize << 31) {
        return false;
    }
    let mut half_edges: Vec<u64> = Vec::with_capacity(tris.len() * 3);
    let mut signed_vol6 = 0.0f64;

    for &[i0, i1, i2] in tris {
        let Some(a) = i0.checked_sub(v_base) else {
            return false;
        };
        let Some(b) = i1.checked_sub(v_base) else {
            return false;
        };
        let Some(c) = i2.checked_sub(v_base) else {
            return false;
        };
        let Some(&p0) = vertices.get(a as usize) else {
            return false;
        };
        let Some(&p1) = vertices.get(b as usize) else {
            return false;
        };
        let Some(&p2) = vertices.get(c as usize) else {
            return false;
        };

        for (u, v) in [(a, b), (b, c), (c, a)] {
            if u < v {
                half_edges.push(((u as u64) << 33) | ((v as u64) << 1));
            } else {
                half_edges.push(((v as u64) << 33) | ((u as u64) << 1) | 1);
            }
        }

        // Translate relative to part-local origin to avoid catastrophic cancellation in signed
        // volume on high-offset closed meshes (Bug #7).
        let orig = vertices[0];
        let ax = p0[0] as f64 - orig[0] as f64;
        let ay = p0[1] as f64 - orig[1] as f64;
        let az = p0[2] as f64 - orig[2] as f64;
        let bx = p1[0] as f64 - orig[0] as f64;
        let by = p1[1] as f64 - orig[1] as f64;
        let bz = p1[2] as f64 - orig[2] as f64;
        let cx = p2[0] as f64 - orig[0] as f64;
        let cy = p2[1] as f64 - orig[1] as f64;
        let cz = p2[2] as f64 - orig[2] as f64;
        signed_vol6 +=
            ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
    }

    if !signed_vol6.is_finite() || signed_vol6 <= 0.0 {
        return false;
    }
    if half_edges.len() % 2 != 0 {
        return false;
    }
    half_edges.sort_unstable();
    // Every undirected edge must appear strictly twice: once forward (bit0=0), once reverse (bit0=1),
    // and never 4+ times (no non-manifold edge).
    let mut prev_key = u64::MAX;
    for pair in half_edges.chunks_exact(2) {
        let e0 = pair[0];
        let e1 = pair[1];
        if (e0 ^ e1) != 1 {
            return false;
        }
        let key = e0 >> 1;
        if key == prev_key {
            return false;
        }
        prev_key = key;
    }
    true
}

fn validate_and_escape_xml_attr(s: &str, part_idx: usize) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        // XML 1.0 §2.2 Char production forbids C0 controls other than TAB, LF, CR, plus U+FFFE/U+FFFF.
        let code = ch as u32;
        let valid_xml10 = matches!(
            code,
            0x09 | 0x0A | 0x0D | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF
        );
        if !valid_xml10 {
            return Err(format!(
                "Part {part_idx} name contains illegal XML 1.0 character U+{code:04X}"
            ));
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' => out.push_str("&#x9;"),
            '\n' => out.push_str("&#xA;"),
            '\r' => out.push_str("&#xD;"),
            _ => out.push(ch),
        }
    }
    Ok(out)
}

fn verify_roundtrip_scene(scene: &Scene, reopened: &Scene) -> Result<(), String> {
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
    Ok(())
}

/// Write a `Scene` directly into any `Write + Seek` target (in-memory `Cursor` or on-disk `File`)
/// without requiring a full in-memory copy of the ZIP archive.
pub fn export_3mf_writer<W: Write + Seek>(scene: &Scene, writer: W) -> Result<(), String> {
    if scene.is_empty() || scene.parts.is_empty() {
        return Err("Cannot export empty scene to 3MF".to_string());
    }
    scene.validate_structure()?;

    // Pre-validate part spans, finite vertices, triangle bounds, and names before writing anything (Bug #12).
    let mut part_types: Vec<&'static str> = Vec::with_capacity(scene.parts.len());
    let mut escaped_names: Vec<Option<String>> = Vec::with_capacity(scene.parts.len());
    for (idx, part) in scene.parts.iter().enumerate() {
        if part.tri_start > part.tri_end
            || part.tri_end > scene.indices.len()
            || part.vert_start > part.vert_end
            || part.vert_end > scene.vertices.len()
        {
            return Err(format!("Part {idx} has out-of-range vertex/triangle span"));
        }
        let tri_slice = &scene.indices[part.tri_start..part.tri_end];
        let vert_slice = &scene.vertices[part.vert_start..part.vert_end];
        for (vi, &[x, y, z]) in vert_slice.iter().enumerate() {
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(format!(
                    "Part {idx} vertex {vi} has non-finite coordinate [{x}, {y}, {z}]"
                ));
            }
        }
        let v_base = u32::try_from(part.vert_start)
            .map_err(|_| format!("Part {idx} vertex offset exceeds u32::MAX"))?;
        let local_vlen = vert_slice.len() as u32;
        for (ti, &[i0, i1, i2]) in tri_slice.iter().enumerate() {
            let a = i0
                .checked_sub(v_base)
                .ok_or_else(|| format!("Part {idx} triangle {ti} index below vert_start"))?;
            let b = i1
                .checked_sub(v_base)
                .ok_or_else(|| format!("Part {idx} triangle {ti} index below vert_start"))?;
            let c = i2
                .checked_sub(v_base)
                .ok_or_else(|| format!("Part {idx} triangle {ti} index below vert_start"))?;
            if a >= local_vlen || b >= local_vlen || c >= local_vlen {
                return Err(format!(
                    "Part {idx} triangle {ti} references vertex outside part span"
                ));
            }
        }
        let obj_type = if is_closed_oriented_model(vert_slice, tri_slice, v_base) {
            "model"
        } else {
            "surface"
        };
        part_types.push(obj_type);
        if let Some(ref name) = part.name {
            escaped_names.push(Some(validate_and_escape_xml_attr(name, idx)?));
        } else {
            escaped_names.push(None);
        }
    }

    let mut zf = ZipWriter::new(writer);
    let opts = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .large_file(scene.triangle_count() > 40_000_000);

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
    let mut w = BufWriter::with_capacity(64 * 1024, &mut zf);
    writeln!(
        w,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
  <resources>"#
    )
    .map_err(|e| format!("3MF write error: {e}"))?;

    // Collect optional embedded colors into a deduplicated `<basematerials id="1">` table.
    let mut color_palette: Vec<[u8; 3]> = Vec::new();
    let mut color_to_idx: HashMap<[u8; 3], usize> = HashMap::new();
    let mut intern_color = |rgb: [u8; 3]| -> usize {
        if let Some(&idx) = color_to_idx.get(&rgb) {
            return idx;
        }
        let idx = color_palette.len();
        color_palette.push(rgb);
        color_to_idx.insert(rgb, idx);
        idx
    };
    if scene.has_embedded_colors() {
        for part in &scene.parts {
            if let Some(rgb) = part.color {
                intern_color(rgb);
            }
        }
        for &packed in &scene.tri_colors {
            if let Some(rgb) = unpack_tri_color(packed) {
                intern_color(rgb);
            }
        }
    }
    let has_base_materials = !color_palette.is_empty();
    let id_offset = if has_base_materials { 2usize } else { 1usize };

    if has_base_materials {
        writeln!(w, r#"    <basematerials id="1">"#)
            .map_err(|e| format!("3MF write error: {e}"))?;
        for (ci, &[r, g, b]) in color_palette.iter().enumerate() {
            writeln!(
                w,
                "      <base name=\"color_{ci}\" displaycolor=\"#{r:02X}{g:02X}{b:02X}\"/>"
            )
            .map_err(|e| format!("3MF write error: {e}"))?;
        }
        writeln!(w, "    </basematerials>").map_err(|e| format!("3MF write error: {e}"))?;
    }

    let mut obj_ids = Vec::with_capacity(scene.parts.len());
    for (idx, part) in scene.parts.iter().enumerate() {
        let obj_id = idx + id_offset;
        obj_ids.push(obj_id);

        let tri_slice = &scene.indices[part.tri_start..part.tri_end];
        let vert_slice = &scene.vertices[part.vert_start..part.vert_end];
        let v_base = part.vert_start as u32;
        let obj_type = part_types[idx];

        write!(w, r#"    <object id="{obj_id}" type="{obj_type}""#)
            .map_err(|e| format!("3MF write error: {e}"))?;
        if let Some(ref escaped) = escaped_names[idx] {
            write!(w, r#" name="{escaped}""#).map_err(|e| format!("3MF write error: {e}"))?;
        }
        if let Some(rgb) = part.color {
            if let Some(&pindex) = color_to_idx.get(&rgb) {
                write!(w, r#" pid="1" pindex="{pindex}""#)
                    .map_err(|e| format!("3MF write error: {e}"))?;
            }
        }
        writeln!(w, ">").map_err(|e| format!("3MF write error: {e}"))?;

        writeln!(w, "      <mesh>\n        <vertices>")
            .map_err(|e| format!("3MF write error: {e}"))?;
        for &[x, y, z] in vert_slice {
            writeln!(w, r#"          <vertex x="{x}" y="{y}" z="{z}"/>"#)
                .map_err(|e| format!("3MF write error: {e}"))?;
        }
        writeln!(w, "        </vertices>\n        <triangles>")
            .map_err(|e| format!("3MF write error: {e}"))?;
        let has_tri_colors = !scene.tri_colors.is_empty();
        for (local_ti, &[i0, i1, i2]) in tri_slice.iter().enumerate() {
            let a = i0
                .checked_sub(v_base)
                .ok_or_else(|| format!("Part {idx} triangle index below vert_start"))?;
            let b = i1
                .checked_sub(v_base)
                .ok_or_else(|| format!("Part {idx} triangle index below vert_start"))?;
            let c = i2
                .checked_sub(v_base)
                .ok_or_else(|| format!("Part {idx} triangle index below vert_start"))?;
            let tri_c_idx = if has_tri_colors {
                unpack_tri_color(scene.tri_colors[part.tri_start + local_ti])
                    .and_then(|rgb| color_to_idx.get(&rgb).copied())
            } else {
                None
            };
            if let Some(p1) = tri_c_idx {
                writeln!(
                    w,
                    r#"          <triangle v1="{a}" v2="{b}" v3="{c}" pid="1" p1="{p1}"/>"#
                )
                .map_err(|e| format!("3MF write error: {e}"))?;
            } else {
                writeln!(w, r#"          <triangle v1="{a}" v2="{b}" v3="{c}"/>"#)
                    .map_err(|e| format!("3MF write error: {e}"))?;
            }
        }
        writeln!(w, "        </triangles>\n      </mesh>\n    </object>")
            .map_err(|e| format!("3MF write error: {e}"))?;
    }

    if obj_ids.len() > 1 {
        let assembly_id = obj_ids.len() + id_offset;
        let assembly_type = if part_types.iter().all(|&t| t == "model") {
            "model"
        } else {
            "other"
        };
        writeln!(
            w,
            r#"    <object id="{assembly_id}" type="{assembly_type}">"#
        )
        .map_err(|e| format!("3MF write error: {e}"))?;
        writeln!(w, "      <components>").map_err(|e| format!("3MF write error: {e}"))?;
        for obj_id in &obj_ids {
            writeln!(w, r#"        <component objectid="{obj_id}"/>"#)
                .map_err(|e| format!("3MF write error: {e}"))?;
        }
        writeln!(w, "      </components>\n    </object>")
            .map_err(|e| format!("3MF write error: {e}"))?;
        writeln!(w, "  </resources>\n  <build>").map_err(|e| format!("3MF write error: {e}"))?;
        writeln!(w, r#"    <item objectid="{assembly_id}"/>"#)
            .map_err(|e| format!("3MF write error: {e}"))?;
    } else {
        writeln!(w, "  </resources>\n  <build>").map_err(|e| format!("3MF write error: {e}"))?;
        writeln!(w, r#"    <item objectid="{}"/>"#, obj_ids[0])
            .map_err(|e| format!("3MF write error: {e}"))?;
    }
    writeln!(w, "  </build>\n</model>").map_err(|e| format!("3MF write error: {e}"))?;
    w.flush().map_err(|e| format!("3MF flush error: {e}"))?;
    drop(w);
    zf.finish().map_err(|e| format!("3MF finish error: {e}"))?;
    Ok(())
}

/// Export a `Scene` into a valid, spec-compliant `.3mf` ZIP archive (millimeters, Z-up).
pub fn export_3mf_bytes(scene: &Scene, verify: bool) -> Result<Vec<u8>, String> {
    if scene.is_empty() || scene.parts.is_empty() {
        return Err("Cannot export empty scene to 3MF".to_string());
    }
    if verify
        && (scene.vertex_count() > MAX_TOTAL_VERTICES
            || scene.triangle_count() > MAX_TOTAL_TRIANGLES)
    {
        return Err(format!(
            "EXPORT_FAILED: scene ({} verts / {} tris) exceeds verified 3MF importer limits ({MAX_TOTAL_VERTICES} verts / {MAX_TOTAL_TRIANGLES} tris); pass verify=False to skip round-trip verification",
            scene.vertex_count(),
            scene.triangle_count()
        ));
    }
    let init_cap = scene.indices.len().saturating_mul(16).min(32 * 1024 * 1024) + 1024;
    let mut out = Cursor::new(Vec::with_capacity(init_cap));
    export_3mf_writer(scene, &mut out)?;

    let bytes = out.into_inner();
    if verify {
        let reopened = parse_3mf_bytes(&bytes)
            .map_err(|e| format!("EXPORT_FAILED: round-trip parse failed: {e}"))?;
        verify_roundtrip_scene(scene, &reopened)?;
    }
    Ok(bytes)
}

/// Stream-export a `Scene` directly to a file on disk using atomic temp-file + fsync + rename,
/// avoiding holding the full compressed ZIP archive in memory.
pub fn export_3mf_file(scene: &Scene, path: &Path, verify: bool) -> Result<(), String> {
    if scene.is_empty() || scene.parts.is_empty() {
        return Err("Cannot export empty scene to 3MF".to_string());
    }
    if verify
        && (scene.vertex_count() > MAX_TOTAL_VERTICES
            || scene.triangle_count() > MAX_TOTAL_TRIANGLES)
    {
        return Err(format!(
            "EXPORT_FAILED: scene ({} verts / {} tris) exceeds verified 3MF importer limits ({MAX_TOTAL_VERTICES} verts / {MAX_TOTAL_TRIANGLES} tris)",
            scene.vertex_count(),
            scene.triangle_count()
        ));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .map_err(|e| format!("Failed creating output directory: {e}"))?;

    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.3mf");
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_path = parent.join(format!(".{stem}.{pid}.{nanos}.{seq}.tmp"));

    let write_res = (|| -> Result<(), String> {
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .read(true)
            .open(&tmp_path)
            .map_err(|e| format!("Failed creating temp 3MF file: {e}"))?;
        export_3mf_writer(scene, &mut f)?;
        f.sync_all()
            .map_err(|e| format!("Failed syncing temp 3MF file: {e}"))?;
        if verify {
            f.seek(io::SeekFrom::Start(0))
                .map_err(|e| format!("EXPORT_FAILED: seek error: {e}"))?;
            let reopened = parse_3mf_reader(&mut f)
                .map_err(|e| format!("EXPORT_FAILED: round-trip parse failed: {e}"))?;
            verify_roundtrip_scene(scene, &reopened)?;
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(e) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("Failed publishing 3MF file: {e}"));
    }
    Ok(())
}

#[inline(always)]
fn trim_ascii_bytes(mut bytes: &[u8]) -> &[u8] {
    while let Some(&b) = bytes.first() {
        if b.is_ascii_whitespace() {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = bytes.last() {
        if b.is_ascii_whitespace() {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

#[inline(always)]
fn parse_u32_bytes(bytes: &[u8]) -> Option<u32> {
    let bytes = trim_ascii_bytes(bytes);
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

#[inline(always)]
fn parse_u32_trimmed(s: &str) -> Option<u32> {
    parse_u32_bytes(s.as_bytes())
}

#[inline(always)]
fn parse_attr_f32(
    attr: &quick_xml::events::attributes::Attribute<'_>,
    field: &str,
) -> Result<f32, String> {
    let raw = attr.value.as_ref();
    if !raw.contains(&b'&') {
        let trimmed = trim_ascii_bytes(raw);
        return fast_float2::parse(trimmed)
            .map_err(|_| format!("Invalid {field}='{}'", String::from_utf8_lossy(trimmed)));
    }
    let val = attr
        .unescape_value()
        .map_err(|err| format!("Invalid XML escape: {err}"))?;
    let trimmed = val.trim();
    fast_float2::parse(trimmed.as_bytes()).map_err(|_| format!("Invalid {field}='{trimmed}'"))
}

#[inline(always)]
fn parse_attr_u32(
    attr: &quick_xml::events::attributes::Attribute<'_>,
    field: &str,
) -> Result<u32, String> {
    let raw = attr.value.as_ref();
    if !raw.contains(&b'&') {
        return parse_u32_bytes(raw).ok_or_else(|| {
            format!(
                "Invalid {field}='{}'",
                String::from_utf8_lossy(trim_ascii_bytes(raw))
            )
        });
    }
    let val = attr
        .unescape_value()
        .map_err(|err| format!("Invalid XML escape: {err}"))?;
    parse_u32_trimmed(&val).ok_or_else(|| format!("Invalid {field}='{}'", val.trim()))
}

/// 3MF Core ST_ResourceID: positive integer in `1..=i32::MAX` (normalizes `"01"` == `"1"`).
fn parse_positive_id(s: &str, ctx: &str) -> Result<u32, String> {
    let trimmed = s.trim();
    let val = parse_u32_trimmed(trimmed)
        .ok_or_else(|| format!("Invalid {ctx} '{trimmed}' (expected positive integer)"))?;
    if val == 0 || val > i32::MAX as u32 {
        return Err(format!(
            "Invalid {ctx} '{trimmed}' (must be in 1..={})",
            i32::MAX
        ));
    }
    Ok(val)
}

fn parse_vertex_attrs(e: &BytesStart<'_>, obj_id: u32, v_idx: usize) -> Result<[f32; 3], String> {
    let (mut x, mut y, mut z) = (None, None, None);
    for attr_res in e.attributes() {
        let attr = attr_res.map_err(|err| {
            format!("Malformed attribute on vertex {v_idx} of object '{obj_id}': {err}")
        })?;
        // 3MF Core vertex coordinates are unprefixed attributes; ignore vendor-prefixed attrs (`v:x`).
        if attr.key.prefix().is_some() {
            continue;
        }
        match attr.key.local_name().as_ref() {
            b"x" => {
                if x.is_some() {
                    return Err(format!(
                        "Duplicate x attribute on vertex {v_idx} of object '{obj_id}'"
                    ));
                }
                let parsed = parse_attr_f32(&attr, "x")
                    .map_err(|e| format!("{e} on vertex {v_idx} of object '{obj_id}'"))?;
                x = Some(parsed);
            }
            b"y" => {
                if y.is_some() {
                    return Err(format!(
                        "Duplicate y attribute on vertex {v_idx} of object '{obj_id}'"
                    ));
                }
                let parsed = parse_attr_f32(&attr, "y")
                    .map_err(|e| format!("{e} on vertex {v_idx} of object '{obj_id}'"))?;
                y = Some(parsed);
            }
            b"z" => {
                if z.is_some() {
                    return Err(format!(
                        "Duplicate z attribute on vertex {v_idx} of object '{obj_id}'"
                    ));
                }
                let parsed = parse_attr_f32(&attr, "z")
                    .map_err(|e| format!("{e} on vertex {v_idx} of object '{obj_id}'"))?;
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
    e: &BytesStart<'_>,
    obj_id: u32,
    t_idx: usize,
) -> Result<([u32; 3], Option<TriPropRef>), String> {
    let (mut v1, mut v2, mut v3) = (None, None, None);
    let (mut pid, mut p1, mut p2, mut p3) = (None, None, None, None);
    for attr_res in e.attributes() {
        let attr = attr_res.map_err(|err| {
            format!("Malformed attribute on triangle {t_idx} of object '{obj_id}': {err}")
        })?;
        // 3MF Core triangle attributes are unprefixed; ignore vendor-prefixed attrs (`v:v1`).
        if attr.key.prefix().is_some() {
            continue;
        }
        match attr.key.local_name().as_ref() {
            b"v1" => {
                if v1.is_some() {
                    return Err(format!(
                        "Duplicate v1 attribute on triangle {t_idx} of object '{obj_id}'"
                    ));
                }
                v1 = Some(
                    parse_attr_u32(&attr, "v1")
                        .map_err(|e| format!("{e} on triangle {t_idx} of object '{obj_id}'"))?,
                );
            }
            b"v2" => {
                if v2.is_some() {
                    return Err(format!(
                        "Duplicate v2 attribute on triangle {t_idx} of object '{obj_id}'"
                    ));
                }
                v2 = Some(
                    parse_attr_u32(&attr, "v2")
                        .map_err(|e| format!("{e} on triangle {t_idx} of object '{obj_id}'"))?,
                );
            }
            b"v3" => {
                if v3.is_some() {
                    return Err(format!(
                        "Duplicate v3 attribute on triangle {t_idx} of object '{obj_id}'"
                    ));
                }
                v3 = Some(
                    parse_attr_u32(&attr, "v3")
                        .map_err(|e| format!("{e} on triangle {t_idx} of object '{obj_id}'"))?,
                );
            }
            b"pid" => {
                let v = parse_attr_u32(&attr, "pid")
                    .map_err(|e| format!("{e} on triangle {t_idx} of object '{obj_id}'"))?;
                if v == 0 || v > i32::MAX as u32 {
                    return Err(format!(
                        "Invalid pid='{v}' on triangle {t_idx} of object '{obj_id}' (must be in 1..={})",
                        i32::MAX
                    ));
                }
                pid = Some(v);
            }
            b"p1" => {
                p1 = Some(
                    parse_attr_u32(&attr, "p1")
                        .map_err(|e| format!("{e} on triangle {t_idx} of object '{obj_id}'"))?,
                );
            }
            b"p2" => {
                p2 = Some(
                    parse_attr_u32(&attr, "p2")
                        .map_err(|e| format!("{e} on triangle {t_idx} of object '{obj_id}'"))?,
                );
            }
            b"p3" => {
                p3 = Some(
                    parse_attr_u32(&attr, "p3")
                        .map_err(|e| format!("{e} on triangle {t_idx} of object '{obj_id}'"))?,
                );
            }
            _ => {}
        }
    }
    let (Some(a), Some(b), Some(c)) = (v1, v2, v3) else {
        return Err(format!(
            "Triangle {t_idx} of object '{obj_id}' is missing required v1/v2/v3 attribute"
        ));
    };
    let prop_ref = match p1 {
        Some(p1_val) => {
            let tri_u32 = u32::try_from(t_idx)
                .map_err(|_| format!("Triangle index {t_idx} exceeds u32::MAX"))?;
            Some(TriPropRef {
                tri_idx: tri_u32,
                pid: pid.unwrap_or(PROP_NONE),
                p1: p1_val,
                p2: p2.unwrap_or(PROP_NONE),
                p3: p3.unwrap_or(PROP_NONE),
            })
        }
        None => None,
    };
    Ok(([a, b, c], prop_ref))
}

fn parse_ref_attrs(e: &BytesStart<'_>, tag: &str) -> Result<(u32, Affine3MF), String> {
    let mut object_id: Option<u32> = None;
    let mut transform = Affine3MF::identity();
    let mut saw_transform = false;
    for attr_res in e.attributes() {
        let attr = attr_res.map_err(|err| format!("Malformed attribute on <{tag}>: {err}"))?;
        let val = attr
            .unescape_value()
            .map_err(|err| format!("Invalid XML escape on <{tag}>: {err}"))?;
        // Production extension external path (`p:path` or `path`) must still be rejected.
        if attr.key.local_name().as_ref() == b"path" {
            if !val.trim().is_empty() {
                return Err(format!(
                    "Unsupported external 3MF production path '{}' on <{tag}>",
                    val.trim()
                ));
            }
            continue;
        }
        // Core attributes (`objectid`, `transform`) must be unprefixed.
        if attr.key.prefix().is_some() {
            continue;
        }
        match attr.key.local_name().as_ref() {
            b"objectid" => {
                if object_id.is_some() {
                    return Err(format!("Duplicate objectid attribute on <{tag}>"));
                }
                object_id = Some(parse_positive_id(&val, &format!("<{tag}> objectid"))?);
            }
            b"transform" => {
                if saw_transform {
                    return Err(format!("Duplicate transform attribute on <{tag}>"));
                }
                saw_transform = true;
                transform = Affine3MF::parse_str(&val)?;
            }
            _ => {}
        }
    }
    let id = object_id.ok_or_else(|| format!("<{tag}> is missing required objectid attribute"))?;
    Ok((id, transform))
}
