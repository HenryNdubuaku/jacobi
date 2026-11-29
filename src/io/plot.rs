use std::fs;
use std::path::Path;

use crate::error::{Error, Result};
use crate::io::image::{base64, encode_png, host_image_bytes};
use crate::runtime::HostTensor;
use crate::tensor::Tensor;

const PALETTE: [&str; 8] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum SeriesKind {
    Line,
    Scatter,
    Bar,
}

struct Series {
    kind: SeriesKind,
    label: Option<String>,
    x: Vec<f64>,
    y: Vec<f64>,
}

/// Minimalist matplotlib-style SVG figure builder.
#[derive(Default)]
pub struct Figure {
    title: Option<String>,
    xlabel: Option<String>,
    ylabel: Option<String>,
    series: Vec<Series>,
    image: Option<HostTensor>,
}

impl Figure {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    pub fn xlabel(mut self, label: impl Into<String>) -> Self {
        self.xlabel = Some(label.into());
        self
    }

    pub fn ylabel(mut self, label: impl Into<String>) -> Self {
        self.ylabel = Some(label.into());
        self
    }

    pub fn plot(mut self, x: &Tensor, y: &Tensor, label: Option<&str>) -> Result<Self> {
        let xs = x.to_vec_f64()?;
        let ys = y.to_vec_f64()?;
        if xs.len() != ys.len() {
            return Err(Error::msg(format!(
                "plot x and y lengths differ: {} vs {}",
                xs.len(),
                ys.len()
            )));
        }
        self.series.push(Series {
            kind: SeriesKind::Line,
            label: label.map(String::from),
            x: xs,
            y: ys,
        });
        Ok(self)
    }

    pub fn scatter(mut self, x: &Tensor, y: &Tensor, label: Option<&str>) -> Result<Self> {
        let xs = x.to_vec_f64()?;
        let ys = y.to_vec_f64()?;
        if xs.len() != ys.len() {
            return Err(Error::msg(format!(
                "scatter x and y lengths differ: {} vs {}",
                xs.len(),
                ys.len()
            )));
        }
        self.series.push(Series {
            kind: SeriesKind::Scatter,
            label: label.map(String::from),
            x: xs,
            y: ys,
        });
        Ok(self)
    }

    pub fn bar(mut self, x: &Tensor, y: &Tensor, label: Option<&str>) -> Result<Self> {
        let xs = x.to_vec_f64()?;
        let ys = y.to_vec_f64()?;
        if xs.len() != ys.len() {
            return Err(Error::msg(format!(
                "bar x and y lengths differ: {} vs {}",
                xs.len(),
                ys.len()
            )));
        }
        self.series.push(Series {
            kind: SeriesKind::Bar,
            label: label.map(String::from),
            x: xs,
            y: ys,
        });
        Ok(self)
    }

    pub fn imshow(mut self, img: &Tensor) -> Result<Self> {
        self.image = Some(img.to_host()?);
        Ok(self)
    }

    pub fn render_svg(&self) -> Result<String> {
        if let Some(ref img) = self.image {
            return self.render_image(img);
        }
        if self.series.is_empty() {
            return Err(Error::msg("figure has no series or image"));
        }
        let (w, h) = (640.0, 480.0);
        let (ml, mr, mt, mb) = (62.0, 22.0, 44.0, 50.0);
        let (pw, ph) = (w - ml - mr, h - mt - mb);

        let points: Vec<(f64, f64)> = self
            .series
            .iter()
            .flat_map(|s| {
                s.x.iter()
                    .zip(&s.y)
                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                    .map(|(&x, &y)| (x, y))
            })
            .collect();
        if points.is_empty() {
            return Err(Error::msg("plot data has no finite values"));
        }
        let (x0, x1) = pad_range(
            points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min),
            points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max),
        );
        let (y0, y1) = pad_range(
            points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min),
            points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max),
        );
        let sx = |v: f64| ml + (v - x0) / (x1 - x0) * pw;
        let sy = |v: f64| mt + ph - (v - y0) / (y1 - y0) * ph;

        let mut s = String::new();
        s.push_str(&format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"Helvetica, Arial, sans-serif\">\n"
        ));
        s.push_str(&format!(
            "<rect width=\"{w}\" height=\"{h}\" fill=\"white\"/>\n"
        ));
        let (xticks, xstep) = ticks(x0, x1);
        for t in &xticks {
            let px = sx(*t);
            s.push_str(&format!(
                "<line x1=\"{px:.2}\" y1=\"{mt}\" x2=\"{px:.2}\" y2=\"{:.2}\" stroke=\"#e6e6e6\"/>\n",
                mt + ph
            ));
            s.push_str(&format!(
                "<text x=\"{px:.2}\" y=\"{:.2}\" font-size=\"11\" fill=\"#333\" text-anchor=\"middle\">{}</text>\n",
                mt + ph + 17.0, fmt_tick(*t, xstep)
            ));
        }
        let (yticks, ystep) = ticks(y0, y1);
        for t in &yticks {
            let py = sy(*t);
            s.push_str(&format!(
                "<line x1=\"{ml}\" y1=\"{py:.2}\" x2=\"{:.2}\" y2=\"{py:.2}\" stroke=\"#e6e6e6\"/>\n",
                ml + pw
            ));
            s.push_str(&format!(
                "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"11\" fill=\"#333\" text-anchor=\"end\">{}</text>\n",
                ml - 8.0, py + 4.0, fmt_tick(*t, ystep)
            ));
        }
        s.push_str(&format!(
            "<rect x=\"{ml}\" y=\"{mt}\" width=\"{pw}\" height=\"{ph}\" fill=\"none\" stroke=\"#333\"/>\n"
        ));
        for (i, spec) in self.series.iter().enumerate() {
            let color = PALETTE[i % PALETTE.len()];
            let pairs: Vec<(f64, f64)> = spec
                .x
                .iter()
                .zip(&spec.y)
                .filter(|(x, y)| x.is_finite() && y.is_finite())
                .map(|(&x, &y)| (x, y))
                .collect();
            match spec.kind {
                SeriesKind::Scatter => {
                    for (x, y) in pairs {
                        s.push_str(&format!(
                            "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"3\" fill=\"{color}\"/>\n",
                            sx(x),
                            sy(y)
                        ));
                    }
                }
                SeriesKind::Bar => {
                    let bar_w = if pairs.len() > 1 {
                        (pw / pairs.len() as f64 * 0.65).clamp(4.0, 48.0)
                    } else {
                        24.0
                    };
                    let base_y = sy(0.0f64.clamp(y0, y1));
                    for (x, y) in pairs {
                        let py = sy(y);
                        let top = py.min(base_y);
                        let height = (py - base_y).abs().max(1.0);
                        s.push_str(&format!(
                            "<rect x=\"{:.2}\" y=\"{top:.2}\" width=\"{bar_w:.2}\" height=\"{height:.2}\" fill=\"{color}\" fill-opacity=\"0.82\"/>\n",
                            sx(x) - bar_w * 0.5
                        ));
                    }
                }
                SeriesKind::Line => {
                    let pts: Vec<String> = pairs
                        .iter()
                        .map(|(x, y)| format!("{:.2},{:.2}", sx(*x), sy(*y)))
                        .collect();
                    s.push_str(&format!(
                        "<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"2\" points=\"{}\"/>\n",
                        pts.join(" ")
                    ));
                }
            }
        }
        let labeled: Vec<(usize, &str)> = self
            .series
            .iter()
            .enumerate()
            .filter_map(|(i, spec)| spec.label.as_deref().map(|l| (i, l)))
            .collect();
        if !labeled.is_empty() {
            let widest = labeled
                .iter()
                .map(|(_, l)| l.chars().count())
                .max()
                .unwrap();
            let bw = widest as f64 * 7.2 + 44.0;
            let bh = labeled.len() as f64 * 18.0 + 10.0;
            let (bx, by) = (ml + pw - bw - 10.0, mt + 10.0);
            s.push_str(&format!(
                "<rect x=\"{bx:.2}\" y=\"{by:.2}\" width=\"{bw:.2}\" height=\"{bh:.2}\" rx=\"3\" fill=\"white\" stroke=\"#ccc\"/>\n"
            ));
            for (row, (i, label)) in labeled.iter().enumerate() {
                let cy = by + 14.0 + row as f64 * 18.0;
                let color = PALETTE[i % PALETTE.len()];
                match self.series[*i].kind {
                    SeriesKind::Scatter => {
                        s.push_str(&format!(
                            "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"3\" fill=\"{color}\"/>\n",
                            bx + 16.0,
                            cy - 4.0
                        ));
                    }
                    SeriesKind::Bar => {
                        s.push_str(&format!(
                            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"12\" height=\"8\" fill=\"{color}\" fill-opacity=\"0.82\"/>\n",
                            bx + 10.0,
                            cy - 8.0
                        ));
                    }
                    SeriesKind::Line => {
                        s.push_str(&format!(
                            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{color}\" stroke-width=\"2\"/>\n",
                            bx + 8.0, cy - 4.0, bx + 24.0, cy - 4.0
                        ));
                    }
                }
                s.push_str(&format!(
                    "<text x=\"{:.2}\" y=\"{cy:.2}\" font-size=\"12\" fill=\"#333\">{}</text>\n",
                    bx + 30.0,
                    escape(label)
                ));
            }
        }
        self.decorations(&mut s, ml, pw, mt, ph, h);
        s.push_str("</svg>\n");
        Ok(s)
    }

    fn render_image(&self, t: &HostTensor) -> Result<String> {
        let (w, h) = (640.0, 480.0);
        let (ml, mr, mt, mb) = (62.0, 22.0, 44.0, 50.0);
        let (pw, ph) = (w - ml - mr, h - mt - mb);
        let (ih, iw, c, pixels) = host_image_bytes(t)?;
        let png = encode_png(iw, ih, c, &pixels);
        let b64 = base64(&png);
        let scale = (pw / iw as f64).min(ph / ih as f64);
        let (dw, dh) = (iw as f64 * scale, ih as f64 * scale);
        let (ix, iy) = (ml + (pw - dw) / 2.0, mt + (ph - dh) / 2.0);
        let mut s = String::new();
        s.push_str(&format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"Helvetica, Arial, sans-serif\">\n"
        ));
        s.push_str(&format!(
            "<rect width=\"{w}\" height=\"{h}\" fill=\"white\"/>\n"
        ));
        s.push_str(&format!(
            "<image x=\"{ix:.2}\" y=\"{iy:.2}\" width=\"{dw:.2}\" height=\"{dh:.2}\" preserveAspectRatio=\"none\" style=\"image-rendering:pixelated\" href=\"data:image/png;base64,{b64}\"/>\n"
        ));
        s.push_str(&format!(
            "<rect x=\"{ix:.2}\" y=\"{iy:.2}\" width=\"{dw:.2}\" height=\"{dh:.2}\" fill=\"none\" stroke=\"#333\"/>\n"
        ));
        self.decorations(&mut s, ml, pw, mt, ph, h);
        s.push_str("</svg>\n");
        Ok(s)
    }

    fn decorations(&self, s: &mut String, ml: f64, pw: f64, mt: f64, ph: f64, h: f64) {
        if let Some(t) = &self.title {
            s.push_str(&format!(
                "<text x=\"{:.2}\" y=\"27\" font-size=\"15\" font-weight=\"600\" fill=\"#111\" text-anchor=\"middle\">{}</text>\n",
                ml + pw / 2.0, escape(t)
            ));
        }
        if let Some(t) = &self.xlabel {
            s.push_str(&format!(
                "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"13\" fill=\"#333\" text-anchor=\"middle\">{}</text>\n",
                ml + pw / 2.0, h - 12.0, escape(t)
            ));
        }
        if let Some(t) = &self.ylabel {
            let cy = mt + ph / 2.0;
            s.push_str(&format!(
                "<text x=\"16\" y=\"{cy:.2}\" font-size=\"13\" fill=\"#333\" text-anchor=\"middle\" transform=\"rotate(-90 16 {cy:.2})\">{}</text>\n",
                escape(t)
            ));
        }
    }

    pub fn save_svg(&self, path: impl AsRef<Path>) -> Result<()> {
        let svg = self.render_svg()?;
        fs::write(path, svg)?;
        Ok(())
    }

    /// Render this figure inline in Jupyter and VS Code notebooks via `evcxr_jupyter`.
    pub fn evcxr_display(&self) {
        match self.render_svg() {
            Ok(svg) => println!(
                "EVCXR_BEGIN_CONTENT image/svg+xml\n{}\nEVCXR_END_CONTENT",
                svg
            ),
            Err(e) => println!(
                "EVCXR_BEGIN_CONTENT text/plain\nFigure error: {}\nEVCXR_END_CONTENT",
                e
            ),
        }
    }
}

fn escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            c => out.push(c),
        }
    }
    out
}

fn nice_num(range: f64, round: bool) -> f64 {
    let exp = range.log10().floor();
    let f = range / 10f64.powf(exp);
    let nf = if round {
        if f < 1.5 {
            1.0
        } else if f < 3.0 {
            2.0
        } else if f < 7.0 {
            5.0
        } else {
            10.0
        }
    } else if f <= 1.0 {
        1.0
    } else if f <= 2.0 {
        2.0
    } else if f <= 5.0 {
        5.0
    } else {
        10.0
    };
    nf * 10f64.powf(exp)
}

fn ticks(lo: f64, hi: f64) -> (Vec<f64>, f64) {
    let range = nice_num(hi - lo, false);
    let step = nice_num(range / 4.0, true);
    let start = (lo / step).ceil() * step;
    let mut out = Vec::new();
    let mut v = start;
    while v <= hi + step * 1e-6 {
        out.push(v);
        v += step;
    }
    (out, step)
}

fn fmt_tick(v: f64, step: f64) -> String {
    let decimals = if step >= 1.0 {
        0
    } else {
        (-step.log10().floor()) as usize
    };
    let s = format!("{:.*}", decimals, v);
    if s == "-0" { "0".to_string() } else { s }
}

fn pad_range(lo: f64, hi: f64) -> (f64, f64) {
    if lo == hi {
        (lo - 1.0, hi + 1.0)
    } else {
        let pad = (hi - lo) * 0.05;
        (lo - pad, hi + pad)
    }
}
