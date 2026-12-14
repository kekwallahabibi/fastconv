//! Minimal, allocation-conscious parser for `uiautomator dump` XML.
//!
//! The dump is a flat `<node ...>` forest where every attribute is quoted.
//! Only the attributes the gate needs are extracted, and malformed input is
//! tolerated (the nodes parsed so far are returned) because the dump is
//! written by the device while the UI may still be settling.

/// One `<node>` element from the dump.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct UiNode {
    pub(crate) text: String,
    pub(crate) content_desc: String,
    pub(crate) resource_id: String,
    pub(crate) class: String,
    pub(crate) package: String,
    pub(crate) bounds: Option<Bounds>,
}

/// Integer screen rectangle from `bounds="[x1,y1][x2,y2]"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    pub(crate) x1: i32,
    pub(crate) y1: i32,
    pub(crate) x2: i32,
    pub(crate) y2: i32,
}

impl Bounds {
    pub(crate) fn width(self) -> i32 {
        self.x2 - self.x1
    }

    pub(crate) fn height(self) -> i32 {
        self.y2 - self.y1
    }

    pub(crate) fn is_valid(self) -> bool {
        self.x2 > self.x1 && self.y2 > self.y1
    }

    pub(crate) fn center(self) -> (i32, i32) {
        (self.x1 + self.width() / 2, self.y1 + self.height() / 2)
    }
}

/// Parse every `<node>` element, ignoring hierarchy nesting.
pub(crate) fn parse(xml: &str) -> Vec<UiNode> {
    let mut nodes = Vec::new();
    let mut cursor = 0_usize;
    while let Some(offset) = xml[cursor..].find("<node") {
        let tag_start = cursor + offset;
        let start = tag_start + "<node".len();
        let is_node_tag = xml
            .as_bytes()
            .get(start)
            .is_some_and(|&byte| byte.is_ascii_whitespace() || byte == b'>' || byte == b'/');
        if !is_node_tag {
            cursor = start;
            continue;
        }
        let Some(end) = tag_end(xml, start) else {
            break;
        };
        let attributes = &xml[start..end];
        nodes.push(parse_attributes(attributes));
        cursor = end + 1;
    }
    nodes
}

/// Index of the closing `>` of the tag, ignoring `>` inside quoted values.
fn tag_end(xml: &str, start: usize) -> Option<usize> {
    let bytes = xml.as_bytes();
    let mut quote: Option<u8> = None;
    let mut index = start;
    while let Some(&byte) = bytes.get(index) {
        if let Some(active) = quote {
            if byte == active {
                quote = None;
            }
        } else if byte == b'"' || byte == b'\'' {
            quote = Some(byte);
        } else if byte == b'>' {
            return Some(index);
        }
        index += 1;
    }
    None
}

fn parse_attributes(raw: &str) -> UiNode {
    let mut node = UiNode::default();
    let bytes = raw.as_bytes();
    let mut index = 0_usize;
    while index < bytes.len() {
        while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
            index += 1;
        }
        let name_start = index;
        while bytes
            .get(index)
            .is_some_and(|&byte| byte != b'=' && !byte.is_ascii_whitespace())
        {
            index += 1;
        }
        let name = &raw[name_start..index];
        while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
            index += 1;
        }
        if bytes.get(index) != Some(&b'=') {
            // Not a name="value" pair (e.g. a stray '/'); skip it.
            if name.is_empty() {
                index += 1;
            }
            continue;
        }
        index += 1;
        while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
            index += 1;
        }
        let Some(&quote) = bytes.get(index) else {
            break;
        };
        if quote != b'"' && quote != b'\'' {
            // Unquoted value: consume until whitespace.
            let value_start = index;
            while bytes
                .get(index)
                .is_some_and(|&byte| !byte.is_ascii_whitespace())
            {
                index += 1;
            }
            assign(&mut node, name, &raw[value_start..index]);
            continue;
        }
        index += 1;
        let value_start = index;
        while bytes.get(index).is_some_and(|&byte| byte != quote) {
            index += 1;
        }
        let value_end = index.min(raw.len());
        assign(&mut node, name, &raw[value_start..value_end]);
        if index < raw.len() {
            index += 1;
        }
    }
    node
}

fn assign(node: &mut UiNode, name: &str, raw_value: &str) {
    let value = decode_entities(raw_value);
    match name {
        "text" => node.text = value,
        "content-desc" => node.content_desc = value,
        "resource-id" => node.resource_id = value,
        "class" => node.class = value,
        "package" => node.package = value,
        "bounds" => node.bounds = parse_bounds(&value),
        _ => {}
    }
}

/// Decode XML character/entity references without ever panicking.
pub(crate) fn decode_entities(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(offset) = rest.find('&') {
        out.push_str(&rest[..offset]);
        let after = &rest[offset..];
        if let Some(end) = after.find(';')
            && let Some(decoded) = decode_entity(&after[1..end])
        {
            out.push(decoded);
            rest = &after[end + 1..];
            continue;
        }
        out.push('&');
        rest = &after[1..];
    }
    out.push_str(rest);
    out
}

fn decode_entity(entity: &str) -> Option<char> {
    match entity {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        _ => entity
            .strip_prefix("#x")
            .or_else(|| entity.strip_prefix("#X"))
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
            .or_else(|| {
                entity
                    .strip_prefix('#')
                    .and_then(|dec| dec.parse::<u32>().ok())
            })
            .and_then(char::from_u32),
    }
}

fn parse_bounds(value: &str) -> Option<Bounds> {
    let rest = value.trim().strip_prefix('[')?;
    let (x1, rest) = rest.split_once(',')?;
    let (y1, rest) = rest.split_once(']')?;
    let rest = rest.strip_prefix('[')?;
    let (x2, rest) = rest.split_once(',')?;
    let (y2, rest) = rest.split_once(']')?;
    if !rest.is_empty() {
        return None;
    }
    Some(Bounds {
        x1: x1.trim().parse().ok()?,
        y1: y1.trim().parse().ok()?,
        x2: x2.trim().parse().ok()?,
        y2: y2.trim().parse().ok()?,
    })
}

/// Does any node's visible text carry `needle` (case-sensitive substring)?
pub(crate) fn has_text(nodes: &[UiNode], needle: &str) -> bool {
    nodes
        .iter()
        .any(|node| node.text.contains(needle) || node.content_desc.contains(needle))
}

/// Bounding box of the whole hierarchy (the largest node rectangle).
pub(crate) fn screen_size(nodes: &[UiNode]) -> (i32, i32) {
    nodes
        .iter()
        .filter_map(|node| node.bounds)
        .fold((0, 0), |(width, height), bounds| {
            (width.max(bounds.x2), height.max(bounds.y2))
        })
}

/// Locate a navigation tab by its label and prefer the bottom bar (compact)
/// or the left rail (expanded) over same-named headers on the workspace.
pub(crate) fn find_tab_bounds(
    nodes: &[UiNode],
    label: &str,
    screen_width: i32,
    screen_height: i32,
) -> Option<Bounds> {
    let matches_label = |node: &UiNode, exact: bool| {
        let text = node.text.trim();
        let desc = node.content_desc.trim();
        if exact {
            text == label || desc == label
        } else {
            text.contains(label) || desc.contains(label)
        }
    };
    let collect = |exact: bool| -> Vec<Bounds> {
        nodes
            .iter()
            .filter(|node| matches_label(node, exact))
            .filter_map(|node| node.bounds.filter(|bounds| bounds.is_valid()))
            .collect()
    };
    let mut candidates = collect(true);
    if candidates.is_empty() {
        candidates = collect(false);
    }
    if candidates.is_empty() {
        return None;
    }
    let bottom_bar: Vec<Bounds> = candidates
        .iter()
        .copied()
        .filter(|bounds| bounds.y1 > screen_height / 4 * 3)
        .collect();
    if let Some(best) = bottom_bar.into_iter().max_by_key(|bounds| bounds.y1) {
        return Some(best);
    }
    let rail: Vec<Bounds> = candidates
        .iter()
        .copied()
        .filter(|bounds| bounds.x2 < screen_width / 4)
        .collect();
    if let Some(best) = rail.into_iter().min_by_key(|bounds| bounds.x1) {
        return Some(best);
    }
    candidates.first().copied()
}

#[cfg(test)]
mod tests {
    use super::{Bounds, find_tab_bounds, has_text, parse};

    const SAMPLE: &str = r#"<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>
<hierarchy rotation="0">
  <node index="0" text="" resource-id="" class="android.widget.FrameLayout" package="com.fastconv.Fastconv" content-desc="" bounds="[0,0][1080,2400]">
    <node index="1" text="Bring your media" resource-id="com.fastconv.Fastconv:id/title" class="android.widget.TextView" package="com.fastconv.Fastconv" content-desc="Open &amp; convert" bounds="[40,300][1040,400]" />
    <node index="2" text="Convert" class="android.widget.TextView" package="com.fastconv.Fastconv" content-desc="" bounds="[20,2280][240,2360]" />
    <node index="3" text="Frames" class="android.widget.TextView" package="com.fastconv.Fastconv" content-desc="" bounds="[280,2280][500,2360]" />
    <node index="4" text="Settings" class="android.widget.TextView" package="com.fastconv.Fastconv" content-desc="" bounds="[800,100][1000,180]" />
    <node index="5" text="Settings" class="android.widget.TextView" package="com.fastconv.Fastconv" content-desc="" bounds="[820,2280][1040,2360]" />
  </node>
</hierarchy>"#;

    #[test]
    fn parses_nodes_entities_and_bounds() {
        let nodes = parse(SAMPLE);
        assert_eq!(nodes.len(), 6);
        assert!(has_text(&nodes, "Bring your media"));
        assert!(has_text(&nodes, "Open & convert"));
        let first = nodes.first();
        assert!(first.is_some());
        if let Some(first) = first {
            assert_eq!(
                first.bounds,
                Some(Bounds {
                    x1: 0,
                    y1: 0,
                    x2: 1080,
                    y2: 2400
                })
            );
        }
    }

    #[test]
    fn tab_lookup_prefers_the_bottom_bar_over_a_header() {
        let nodes = parse(SAMPLE);
        let bounds = find_tab_bounds(&nodes, "Settings", 1080, 2400);
        assert_eq!(
            bounds,
            Some(Bounds {
                x1: 820,
                y1: 2280,
                x2: 1040,
                y2: 2360
            })
        );
    }

    #[test]
    fn tab_lookup_finds_frames() {
        let nodes = parse(SAMPLE);
        let bounds = find_tab_bounds(&nodes, "Frames", 1080, 2400);
        assert_eq!(
            bounds,
            Some(Bounds {
                x1: 280,
                y1: 2280,
                x2: 500,
                y2: 2360
            })
        );
    }

    #[test]
    fn malformed_xml_returns_partial_nodes_without_panicking() {
        let xml = r#"<hierarchy><node text="first" bounds="[0,0][10,10]"><node text="unterminated"#;
        let nodes = parse(xml);
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].text, "first");
    }

    #[test]
    fn quoted_greater_than_does_not_end_the_tag() {
        let xml = r#"<node text="a > b" bounds="[0,0][10,20]" />"#;
        let nodes = parse(xml);
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].text, "a > b");
    }

    #[test]
    fn invalid_bounds_are_ignored() {
        let xml = r#"<node text="x" bounds="garbage" /><node text="y" bounds="[10,10][5,5]" />"#;
        let nodes = parse(xml);
        assert_eq!(nodes.len(), 2);
        assert_eq!(nodes[0].bounds, None);
        assert!(nodes[1].bounds.is_some_and(|bounds| !bounds.is_valid()));
    }

    #[test]
    fn numeric_entities_decode() {
        assert_eq!(super::decode_entities("a&#10;b&#x41;c"), "a\nbAc");
        assert_eq!(super::decode_entities("&unknown; &"), "&unknown; &");
    }
}
