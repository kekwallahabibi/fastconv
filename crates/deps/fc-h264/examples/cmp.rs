//! Temporary conformance harness (not shipped): feed an Annex-B file NAL by
//! NAL, collect frames in decode order tagged by POC, sort by POC and diff
//! against an ffmpeg-decoded raw YUV420P oracle. Usage: cmp <in.h264> <oracle.yuv>
use fc_h264::Decoder;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).unwrap();
    let oracle = std::fs::read(&args[2]).unwrap();
    // Split into NAL chunks preserving start codes.
    let mut starts: Vec<usize> = Vec::new();
    let mut i = 0;
    while i + 3 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i);
            i += 3;
        } else if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 0 && data[i + 3] == 1 {
            starts.push(i);
            i += 4;
        } else {
            i += 1;
        }
    }
    let mut dec = Decoder::new();
    let mut frames: Vec<(i32, fc_h264::YuvFrame)> = Vec::new();
    let mut bounds = starts.clone();
    bounds.push(data.len());
    for pair in bounds.windows(2) {
        let (s, e) = (pair[0], pair[1]);
        let chunk = &data[s..e];
        match dec.decode(chunk) {
            Ok(Some(f)) => frames.push((dec.last_poc(), f)),
            Ok(None) => {}
            Err(e) => {
                eprintln!("DECODE ERROR at byte {s}: {e}");
                break;
            }
        }
    }
    frames.sort_by_key(|(p, _)| *p);
    if let Ok(path) = std::env::var("DUMP_YUV") {
        let mut out = Vec::new();
        for (_, f) in &frames {
            out.extend_from_slice(&f.y);
            out.extend_from_slice(&f.u);
            out.extend_from_slice(&f.v);
        }
        let _ = std::fs::write(path, out);
    }
    eprintln!("decoded {} frames", frames.len());
    let (w, h) = (
        args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128),
        args.get(4).and_then(|s| s.parse().ok()).unwrap_or(96),
    );
    let fsz = w * h * 3 / 2;
    for (idx, (_, f)) in frames.iter().enumerate() {
        let off = idx * fsz;
        if off + fsz > oracle.len() {
            eprintln!("frame {idx}: no oracle");
            break;
        }
        let oy = &oracle[off..off + w * h];
        let ou = &oracle[off + w * h..off + w * h * 5 / 4];
        let ov = &oracle[off + w * h * 5 / 4..off + fsz];
        let (mut dy, mut du, mut dv) = (0i64, 0i64, 0i64);
        let (mut my, mut mu, mut mv) = (0i32, 0i32, 0i32);
        let mut exact_y = true;
        for k in 0..w * h {
            let d = i32::from(f.y[k]) - i32::from(oy[k]);
            dy += i64::from(d * d);
            my = my.max(d.abs());
            if d != 0 { exact_y = false; }
        }
        for k in 0..(w / 2) * (h / 2) {
            let d = i32::from(f.u[k]) - i32::from(ou[k]);
            du += i64::from(d * d);
            mu = mu.max(d.abs());
            let d2 = i32::from(f.v[k]) - i32::from(ov[k]);
            dv += i64::from(d2 * d2);
            mv = mv.max(d2.abs());
        }
        println!(
            "frame {idx} poc={} exactY={exact_y} maxY={my} maxU={mu} maxV={mv} sseY={dy} sseU={du} sseV={dv}",
            frames[idx].0
        );
        if idx == 0 || du > 0 || dv > 0 {
            // worst chroma MBs
            let (mbw, mbh) = (w / 16, h / 16);
            let mut scores: Vec<(i64, usize, usize)> = Vec::new();
            for myy in 0..mbh {
                for mxx in 0..mbw {
                    let mut s = 0i64;
                    for y in 0..8 {
                        for x in 0..8 {
                            let k = (myy * 8 + y) * (w / 2) + mxx * 8 + x;
                            let du2 = i64::from(i32::from(f.u[k]) - i32::from(ou[k]));
                            let dv2 = i64::from(i32::from(f.v[k]) - i32::from(ov[k]));
                            s += du2 * du2 + dv2 * dv2;
                        }
                    }
                    scores.push((s, mxx, myy));
                }
            }
            scores.sort_by(|a, b| b.0.cmp(&a.0));
            println!("  worst chroma MBs: {:?}", &scores[..5.min(scores.len())]);
        }
    }
}
